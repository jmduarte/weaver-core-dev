#!/usr/bin/env python3
"""INT8 (QDQ, S8S8) and FP16 versions of the GloParT v3 ONNX model.

Each step is a subcommand; ``all`` runs them in order and writes the report.

  inspect    op census, pair-feature / pair-embedding nodes, CPU-EP profile by op type and region
  make-data  calibration + held-out jets built with weaver from the training data config
  quantize   one static-PTQ model (QDQ, per-channel symmetric S8 weights, symmetric S8 activations,
             MatMul/Gemm only) with a chosen calibration method, optional SmoothQuant and FP32 fallbacks
  debug      qdq_loss_debug: rank the quantized MatMuls of an INT8 model by SQNR
  search     MinMax vs Percentile vs Entropy -> SmoothQuant -> SQNR-guided FP32 fallback until the
             outputs agree with FP32; writes the final INT8 model
  fp16       FP16 model for the ORT CUDA EP (LayerNorm, Softmax, Log and the pair features in FP32)
  validate   compare models to FP32 on held-out jets (output diffs, ROC/rejection, mass regression)
  bench      latency / throughput on the CPU EP (and the CUDA / TensorRT EPs when available)
  report     write the markdown report from work/results.json

Typical use (from quant/, after fetch_gloparts_data.py):
  .venv/bin/python quantize_gloparts.py all
"""
import argparse
import collections
import copy
import json
import os
import re
import sys
import tempfile
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
N_PHYS, N_HID = 22, 256
COLLECTIONS = ('cpf', 'npf', 'sv')
CALIB_METHODS = ('minmax', 'percentile', 'entropy')
LAYERNORM_SCOPE = re.compile(r'(norm|embed\.[036])$')  # scopes that hold a decomposed LayerNorm


# ----------------------------------------------------------------------------------------------
# small utilities
# ----------------------------------------------------------------------------------------------
def log(*a):
    print('[%s]' % time.strftime('%H:%M:%S'), *a, flush=True)


def load_results(args):
    p = os.path.join(args.work_dir, 'results.json')
    return json.load(open(p)) if os.path.exists(p) else {}


def save_results(args, key, value):
    res = load_results(args)
    res[key] = value
    with open(os.path.join(args.work_dir, 'results.json'), 'w') as f:
        json.dump(res, f, indent=1, default=float)


def providers_for(name, fp16=False, trt_shapes=None, work_dir='.'):
    name = name.lower()
    if name == 'cpu':
        return ['CPUExecutionProvider']
    if name == 'cuda':
        return [('CUDAExecutionProvider', {}), 'CPUExecutionProvider']
    if name == 'coreml':
        return ['CoreMLExecutionProvider', 'CPUExecutionProvider']
    if name in ('trt', 'tensorrt'):
        opts = {'trt_fp16_enable': True, 'trt_engine_cache_enable': True,
                'trt_engine_cache_path': os.path.join(work_dir, 'trt_cache')}
        if trt_shapes:  # explicit optimization profile = the benchmark shape
            s = ','.join('%s:%s' % (k, 'x'.join(map(str, v))) for k, v in trt_shapes.items())
            opts.update(trt_profile_min_shapes=s, trt_profile_opt_shapes=s, trt_profile_max_shapes=s)
        return [('TensorrtExecutionProvider', opts), ('CUDAExecutionProvider', {}), 'CPUExecutionProvider']
    raise ValueError(name)


def make_session(path, threads=0, providers=('CPUExecutionProvider',), profile_prefix=None,
                 opt_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = opt_level
    so.log_severity_level = 3
    if profile_prefix:
        so.enable_profiling = True
        so.profile_file_prefix = profile_prefix
    return ort.InferenceSession(str(path), so, providers=list(providers))


def graph_maps(g):
    prod = {o: n for n in g.node for o in n.output}
    cons = collections.defaultdict(list)
    for n in g.node:
        for i in n.input:
            cons[i].append(n)
    return prod, cons


def layernorm_nodes(g):
    """Names of all nodes inside decomposed-LayerNorm scopes (found from their ReduceMean nodes)."""
    scopes = {n.name.rsplit('/', 1)[0] + '/' for n in g.node if n.op_type == 'ReduceMean'}
    scopes = {s for s in scopes if LAYERNORM_SCOPE.search(s.rstrip('/'))}
    return [n.name for n in g.node if any(n.name.startswith(s) for s in scopes)]


def pair_feature_nodes(g, vector_inputs=('cpf_vectors', 'npf_vectors', 'sv_vectors')):
    """Forward cone of the 4-vector inputs up to (not including) the pair-embedding MLP:
    the Log/Atan/Sqrt/... pair-feature math that needs FP32 (E^2 overflows FP16)."""
    _, cons = graph_maps(g)
    seen, todo = set(), list(vector_inputs)
    while todo:
        t = todo.pop()
        for n in cons.get(t, []):
            # Shape only reads dimensions; following it would pull in every Reshape of the network
            if n.name in seen or '/pair_embed/embed/' in n.name or n.op_type == 'Shape':
                continue
            seen.add(n.name)
            todo.extend(n.output)
    # plus the rest of the pair-feature scope (mask casts etc.), so no FP16/FP32 boundary falls inside it
    return [n.name for n in g.node if n.name in seen or
            (n.name.startswith('/main/part/pair_embed/') and '/pair_embed/embed/' not in n.name)]


def head_nodes(g):
    return [n.name for n in g.node if n.op_type in ('MatMul', 'Gemm')
            and (n.name.startswith('/fc/') or n.name.startswith('/main/part/fc/'))]


def head_cone_nodes(g):
    """Output heads (Gemm) and everything downstream of them up to the graph outputs (Softmax, the
    probWithMass ratios, concatenation): tiny tensors, but ratios of small probabilities underflow in FP16."""
    _, cons = graph_maps(g)
    seen = set(head_nodes(g))
    todo = [o for n in g.node if n.name in seen for o in n.output]
    while todo:
        t = todo.pop()
        for n in cons.get(t, []):
            if n.name not in seen:
                seen.add(n.name)
                todo.extend(n.output)
    return [n.name for n in g.node if n.name in seen]


def region_of(name):
    if '/pair_embed/embed/' in name:
        return 'pair-embedding MLP (BN+Conv1x1+GELU)'
    if '/pair_embed/' in name:
        return 'pair-feature math'
    if '/input_embeds' in name:
        return 'particle embedding MLPs'
    if re.search(r'/blocks\.\d+/attn/', name):
        return 'particle attention (qkv, QK^T, softmax, PV, out_proj)'
    if re.search(r'/cls_blocks\.\d+/attn/', name):
        return 'class attention'
    if re.search(r'blocks\.\d+/(fc1|fc1_g|fc2|act|Mul)', name):
        return 'SwiGLU MLPs'
    if 'norm' in name:
        return 'LayerNorm'
    if name.startswith('/fc') or '/part/fc/' in name or name.startswith('/Softmax'):
        return 'output heads'
    return 'other (reshape/mask/residual/...)'


# ----------------------------------------------------------------------------------------------
# data: weaver -> npz, batching with per-batch trimming
# ----------------------------------------------------------------------------------------------
OBSERVERS = ['event_no', 'fj_label', 'fj_pt', 'fj_eta', 'fj_mass', 'fj_sdmass', 'fj_gen_mass',
             'fj_genparts_mass', 'fj_genjet_sdmass', 'fj_genjet_nomu_sdmass', 'sample_isQCD']


def load_data_config(args, input_names=None):
    """weaver DataConfig of the backbone training (--data-config). The exported model is the beta4.1 backbone plus the
    nonMD fine-tuned head, which also takes `jet_features`: input groups the backbone yaml lacks are taken, with the
    new_variables they need, from the fine-tune yaml (--finetune-data-config). Selection and labels stay the backbone's."""
    import yaml
    sys.path.insert(0, os.path.abspath(args.weaver_dir))
    from utils.data.config import DataConfig
    opts = yaml.safe_load(open(args.data_config))
    grafted = []
    if input_names and args.finetune_data_config:
        ft = yaml.safe_load(open(args.finetune_data_config))
        for grp in input_names:
            if grp not in opts['inputs'] and grp in ft['inputs']:
                opts['inputs'][grp] = ft['inputs'][grp]
                grafted.append(grp)
                for v in ft['inputs'][grp]['vars']:
                    v = v if isinstance(v, str) else v[0]
                    if v in ft.get('new_variables', {}) and v not in opts['new_variables']:
                        opts['new_variables'][v] = ft['new_variables'][v]
        opts['inputs'] = {k: opts['inputs'][k] for k in input_names}  # same order as the ONNX inputs
    opts['observers'] = OBSERVERS
    dc = DataConfig(print_info=False, **opts)
    dc.grafted_inputs = grafted
    return dc


def check_preprocess(dc, pjson):
    """Cross-check the yaml standardization against preprocess.json shipped with the model."""
    bad = []
    for grp in pjson['input_names']:
        names, info = dc.input_dicts[grp], pjson[grp]
        if len(names) != len(info['var_names']):
            bad.append('%s: %d vs %d variables' % (grp, len(names), len(info['var_names'])))
            continue
        for yn, jn in zip(names, info['var_names']):
            p, j = dc.preprocess_params[yn], info['var_infos'][jn]
            if p['length'] is not None and p['length'] != info['max_length']:
                bad.append('%s length %s vs %s' % (yn, p['length'], info['max_length']))
            c = 0 if p['center'] is None else p['center']
            s = 1 if p['center'] is None else p['scale']
            if not np.isclose(c, j['median']) or not np.isclose(s, j['norm_factor']):
                bad.append('%s: center/scale %s/%s vs json %s/%s' % (yn, c, s, j['median'], j['norm_factor']))
    return bad


# Branches the v8 ntuples lack; weaver's fileio._read_root zero-fills them for samples other than Spin0ToTT/DiH1OrHpm
# (its `specific_vars` rule, switched off in the current checkout). They only enter label definitions.
ZERO_FILL = ('fj_gen_pid', 'fj_gendau1_pid')


def read_sample(dc, files, load_range, training_selection=True, filled=None):
    import awkward as ak
    from utils.data.fileio import _read_files
    from utils.dataset import _preprocess
    table = _read_files(files, dc.load_branches, load_ranges=[load_range] * len(files))
    missing = sorted(set(dc.load_branches) - set(table.fields))
    if set(missing) - set(ZERO_FILL):
        raise RuntimeError('branches missing from %s: %s' % (files, missing))
    for b in missing:
        table = ak.with_field(table, np.zeros(len(table), dtype=np.int32), b)
    if filled is not None and missing:
        filled[os.path.basename(os.path.dirname(files[0]))] = missing
    res = _preprocess(table, dc, {'training': training_selection, 'reweight': False, 'shuffle': False})
    return None if len(res) == 0 else res[0]


def build_set(args, dc, manifest, input_names, counts, load_range, rng):
    out = collections.defaultdict(list)
    composition = {}
    for i_tag, (tag, n_want) in enumerate(counts.items()):
        files = [os.path.join(args.data_dir, r) for r in manifest[tag]]
        log('  %-14s reading %s entries %s' % (tag, [os.path.basename(f) for f in files], load_range))
        t = read_sample(dc, files, load_range)
        if t is None:
            log('    no jets pass the selection, skipping')
            continue
        n = len(t['fj_label'])
        sel = np.sort(rng.choice(n, size=min(n, n_want), replace=False))
        composition[tag] = int(len(sel))
        log('    %d jets selected of %d passing' % (len(sel), n))
        for k in input_names:
            out[k].append(t['_' + k][sel].astype(np.float32))
        for k in OBSERVERS + ['target_res_mass_factor', 'target_parts_mass_factor']:
            out[k].append(np.asarray(t[k])[sel])
        out['tag'].append(np.full(len(sel), i_tag, dtype=np.int16))
    arrays = {k: np.concatenate(v) for k, v in out.items()}
    return arrays, composition


def load_npz(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


class Batcher:
    """Batches of jets sorted by multiplicity and trimmed per batch to clip(max n, min_length, max_length),
    like the dynamic input lengths used in CMSSW. Trailing entries are weaver's wrap padding (masked)."""

    def __init__(self, data, pjson, batch_size, indices=None, sort=True, fixed_lengths=None):
        self.data, self.names = data, pjson['input_names']
        idx = np.arange(len(data['fj_label'])) if indices is None else np.asarray(indices)
        self.lim = {c: (pjson[c + '_mask']['min_length'], pjson[c + '_mask']['max_length']) for c in COLLECTIONS}
        self.n = {c: data[c + '_mask'][:, 0, :].sum(-1).astype(int) for c in COLLECTIONS}
        if sort:
            idx = idx[np.lexsort((self.n['npf'][idx], self.n['cpf'][idx]))]
        self.order = idx
        self.batches = [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
        self.fixed = fixed_lengths

    def __len__(self):
        return len(self.batches)

    def lengths(self, b):
        if self.fixed:
            return self.fixed
        return {c: int(np.clip(self.n[c][b].max(), *self.lim[c])) for c in COLLECTIONS}

    def feed(self, i):
        b = self.batches[i]
        L = self.lengths(b)
        return {k: np.ascontiguousarray(self.data[k][b][..., :L[k.split('_')[0]]] if k.split('_')[0] in L
                                        else self.data[k][b]) for k in self.names}


from onnxruntime.quantization import CalibrationDataReader  # noqa: E402


class Reader(CalibrationDataReader):
    def __init__(self, batcher):
        self.b, self.i, self.end = batcher, 0, len(batcher)

    def get_next(self):
        if self.i >= self.end:
            return None
        self.i += 1
        return self.b.feed(self.i - 1)

    def rewind(self):
        self.i, self.end = 0, len(self.b)

    def set_range(self, start_index, end_index):  # used by ORT's CalibStridedMinMax
        self.i, self.end = start_index, min(end_index, len(self.b))

    def __len__(self):
        return len(self.b)


def run_model(sess, batcher):
    outs = [None] * len(batcher)
    t0 = time.time()
    for i in range(len(batcher)):
        outs[i] = sess.run(None, batcher.feed(i))[0]
    dt = time.time() - t0
    # rows come out in batch (multiplicity-sorted) order; return them ordered by dataset index
    res = np.empty((len(batcher.order), outs[0].shape[1]), dtype=np.float32)
    res[np.argsort(np.argsort(batcher.order))] = np.concatenate(outs)
    return res, dt


# ----------------------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------------------
def is_qcd(l):
    return (l >= 309) & (l < 314)


def is_wlike(meta):
    """W(qq) from top decays, plus X->qq/cs resonances with a W-like generated mass (65-95 GeV)."""
    l, gm = meta['fj_label'], meta['fj_gen_mass']
    return ((l >= 10) & (l < 12)) | (np.isin(l, [20, 23]) & (gm > 65) & (gm < 95))


SIGNAL_CLASSES = {  # truth definitions (functions of the jet metadata)
    'Xbb': lambda m: m['fj_label'] == 17,
    'Xcc': lambda m: m['fj_label'] == 18,
    'Xqq': lambda m: m['fj_label'] == 20,
    'Top': lambda m: (m['fj_label'] >= 0) & (m['fj_label'] < 2),
    'W': is_wlike,
}


def tagger_defs(idx):
    def ratio(a):
        return lambda o: o[:, idx[a]] / np.maximum(o[:, idx[a]] + o[:, idx['probQCD']], 1e-20)
    return {
        'Xbb vs QCD': (SIGNAL_CLASSES['Xbb'], ratio('probXbb')),
        'Xcc vs QCD': (SIGNAL_CLASSES['Xcc'], ratio('probXcc')),
        'Xqq vs QCD': (SIGNAL_CLASSES['Xqq'], ratio('probXqq')),
        'Top vs QCD': (SIGNAL_CLASSES['Top'], lambda o: o[:, idx['probWithMassTopvsQCD']]),
        'W vs QCD': (SIGNAL_CLASSES['W'], lambda o: o[:, idx['probWithMassWvsQCD']]),
    }


MASS_CATS = {
    'X->2 prong (labels 17-24)': lambda l: (l >= 17) & (l <= 24),
    'top bWqq': lambda l: (l >= 0) & (l < 2),
    'W(qq) from top': lambda l: (l >= 10) & (l < 12),
    'QCD': is_qcd,
}
SIG_EFFS = (0.3, 0.5)
MIN_BKG_PASS = 50  # rejection changes are used for the agreement check only with >= this many FP32 bkg jets passing


def physics_metrics(out, meta, idx):
    from sklearn.metrics import roc_auc_score, roc_curve
    lab = meta['fj_label']
    res = {'roc': {}, 'mass': {}}
    bkg = is_qcd(lab)
    for name, (sig_fn, score_fn) in tagger_defs(idx).items():
        sig = sig_fn(meta)
        m = sig | bkg
        if sig.sum() < 20 or bkg.sum() < 20:
            continue
        y, s = sig[m].astype(int), score_fn(out[m])
        fpr, tpr, _ = roc_curve(y, s)
        r = {'n_sig': int(sig.sum()), 'n_bkg': int(bkg.sum()), 'auc': float(roc_auc_score(y, s))}
        for e in SIG_EFFS:
            f = float(np.interp(e, tpr, fpr))
            r['rej@%g' % e] = 1.0 / f if f > 0 else float('inf')
            r['nbkg@%g' % e] = f * r['n_bkg']  # background jets passing: statistical reach of the rejection
        res['roc'][name] = r
    for reg, out_name, tgt in (('X2p', 'massCorrX2p', 'target_res_mass_factor'),
                               ('Generic', 'massCorrGeneric', 'target_parts_mass_factor')):
        for cat, fn in MASS_CATS.items():
            m = fn(lab) & (meta[tgt] * meta['fj_mass'] > 10) & np.isfinite(meta[tgt])
            if m.sum() < 50:
                continue
            resp = out[m, idx[out_name]] / meta[tgt][m]  # = m_reg / m_true
            q16, q50, q84 = np.percentile(resp, [16, 50, 84])
            res['mass']['%s | %s' % (reg, cat)] = {'n': int(m.sum()), 'median': float(q50),
                                                   'resolution': float((q84 - q16) / 2 / q50)}
    return res


def compare_outputs(ref, out, meta, idx, names, ref_phys=None):
    """Per-jet differences and physics-level deltas of `out` w.r.t. the FP32 reference."""
    finite = bool(np.isfinite(out).all())
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)  # keep the metrics computable; `finite` flags it
    d = np.abs(out - ref)
    per_out = {names[i]: {'max': float(d[:, i].max()), 'mean': float(d[:, i].mean())} for i in range(N_PHYS)}
    hid = d[:, N_PHYS:N_PHYS + N_HID]
    hid_scale = ref[:, N_PHYS:N_PHYS + N_HID].std(0).mean()
    probs = [i for i in range(N_PHYS) if names[i].startswith('prob')]
    res = {
        'finite': finite,
        'per_output': per_out,
        'phys_prob_max': float(d[:, probs].max()), 'phys_prob_mean': float(d[:, probs].mean()),
        'phys_max': float(d[:, :N_PHYS].max()), 'phys_mean': float(d[:, :N_PHYS].mean()),
        'hid_max': float(hid.max()), 'hid_mean': float(hid.mean()), 'hid_mean_rel': float(hid.mean() / hid_scale),
    }
    dp_jet = d[:, probs].max(1)  # per-jet largest probability change: the tail the averages hide
    res['tail'] = {'%g' % t: float((dp_jet > t).mean()) for t in (0.01, 0.05, 0.1, 0.5)}
    for k in ('massCorrX2p', 'massCorrGeneric'):
        rel = d[:, idx[k]] / np.maximum(np.abs(ref[:, idx[k]]), 1e-6)
        res['rel_' + k] = {'mean': float(rel.mean()), 'max': float(rel.max())}
    phys = physics_metrics(out, meta, idx)
    ref_phys = ref_phys or physics_metrics(ref, meta, idx)
    res['physics'] = phys
    dauc, drej, dres = {}, {}, {}
    for k, r in phys['roc'].items():
        r0 = ref_phys['roc'][k]
        dauc[k] = r['auc'] - r0['auc']
        # the change in rejection is only meaningful when enough background jets pass in FP32 (MIN_BKG_PASS)
        drej[k] = {e: (r[e] / r0[e] - 1 if r0['nbkg@' + e[4:]] >= MIN_BKG_PASS and np.isfinite(r[e]) else None)
                   for e in r if e.startswith('rej@')}
    for k, r in phys['mass'].items():
        r0 = ref_phys['mass'][k]
        dres[k] = {'median': r['median'] - r0['median'], 'resolution_rel': r['resolution'] / r0['resolution'] - 1}
    res.update(dauc=dauc, drej=drej, dmass=dres)
    res['worst_dauc'] = float(max(abs(v) for v in dauc.values()))
    res['worst_drej'] = float(max([abs(v) for d_ in drej.values() for v in d_.values() if v is not None] or [0.0]))
    sig_cats = [k for k in dres if not k.endswith('QCD')]  # QCD mass responses are broad: reported, not a criterion
    res['worst_dres'] = float(max(abs(dres[k]['resolution_rel']) for k in sig_cats))
    res['worst_dmedian'] = float(max(abs(dres[k]['median']) for k in sig_cats))
    return res


def agrees(c, args):
    return (c['finite'] and c['worst_dauc'] <= args.max_dauc and c['worst_drej'] <= args.max_drej
            and c['worst_dres'] <= args.max_dres and c['worst_dmedian'] <= args.max_dmedian)


def badness(c):
    """Scalar used to rank variants: worst deltas normalized to the default tolerances."""
    return max(c['worst_dauc'] / 1e-3, c['worst_drej'] / 0.05, c['worst_dres'] / 0.03,
               c['worst_dmedian'] / 0.005) if c['finite'] else float('inf')


# ----------------------------------------------------------------------------------------------
# preprocessing, SmoothQuant, static PTQ, qdq_loss_debug
# ----------------------------------------------------------------------------------------------
def preprocessed_model(args):
    """quant_pre_process with ORT basic optimization (constant folding) + ONNX shape inference. Symbolic shape
    inference is skipped: on the exported graph it asserts on a Reshape whose target shape is computed at runtime,
    and run after constant folding it mis-merges the shapes of the two `If` (squeeze-if-dim-is-1) branches and
    writes value_info that makes the model unloadable. The quantizer only needs initializer shapes."""
    from onnxruntime.quantization.shape_inference import quant_pre_process
    out = os.path.join(args.work_dir, 'model.pre.onnx')
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(args.model):
        log('quant_pre_process (ORT basic optimization + ONNX shape inference, no symbolic shape inference)')
        quant_pre_process(args.model, out, skip_symbolic_shape=True)
    return out


def collect_channel_absmax(model, tensors, reader):
    m = copy.deepcopy(model)
    existing = {o.name for o in m.graph.output}
    for t in tensors:
        if t not in existing:
            m.graph.output.append(helper.make_tensor_value_info(t, TensorProto.FLOAT, None))
    sess = ort.InferenceSession(m.SerializeToString(), providers=['CPUExecutionProvider'])
    amax = {}
    reader.rewind()
    while (feed := reader.get_next()) is not None:
        for t, x in zip(tensors, sess.run(tensors, feed)):
            a = np.abs(x.reshape(-1, x.shape[-1])).max(0)
            amax[t] = a if t not in amax else np.maximum(amax[t], a)
    reader.rewind()
    return amax


def smooth_quant(model_path, out_path, reader, alpha, exclude=()):
    """SmoothQuant (Xiao et al. 2022) for MatMuls with constant weights: X W = (X / s) (s W) with
    s_k = max|X_k|^alpha / max|W_k|^(1-alpha). The 1/s is folded exactly into the preceding LayerNorm
    gamma/beta or into the fc1 columns feeding the SwiGLU product; otherwise a Mul node is inserted."""
    m = onnx.load(model_path)
    g = m.graph
    inits = {t.name: t for t in g.initializer}
    use_count = collections.Counter(i for n in g.node for i in n.input)
    prod, cons = graph_maps(g)
    groups = collections.OrderedDict()
    for n in g.node:
        if (n.op_type == 'MatMul' and n.input[1] in inits and n.name not in exclude
                and len(inits[n.input[1]].dims) == 2):
            groups.setdefault(n.input[0], []).append(n)
    amax = collect_channel_absmax(m, list(groups), reader)

    def get(name):
        return numpy_helper.to_array(inits[name])

    def set_(node, i_in, arr):
        """Write a new value for node.input[i_in], cloning the initializer if it is shared."""
        name = node.input[i_in]
        if use_count[name] > 1:
            new = name + '_sq_' + str(len(inits))
            use_count[name] -= 1
            use_count[new] = 1
            node.input[i_in] = new
            name = new
            t = numpy_helper.from_array(arr.astype(np.float32), name)
            g.initializer.append(t)
            inits[name] = t
        else:
            inits[name].CopyFrom(numpy_helper.from_array(arr.astype(np.float32), name))

    def only_consumed_by(t, nodes):
        names = {n.name for n in nodes}
        return all(c.name in names or c.op_type == 'Shape' for c in cons[t])

    def const_input(node):
        for i, t in enumerate(node.input):
            if t in inits:
                return i
        return None

    def fold_layernorm(x, s, nodes):
        p = prod.get(x)
        if p is None or p.op_type != 'Add' or not only_consumed_by(x, nodes):
            return False
        ib = const_input(p)
        if ib is None:
            return False
        mul = prod.get(p.input[1 - ib])
        if mul is None or mul.op_type != 'Mul' or len(cons[mul.output[0]]) != 1:
            return False
        ig = const_input(mul)
        if ig is None or get(p.input[ib]).shape != s.shape or get(mul.input[ig]).shape != s.shape:
            return False
        set_(p, ib, get(p.input[ib]) / s)
        set_(mul, ig, get(mul.input[ig]) / s)
        return 'LayerNorm gamma/beta'

    def fold_linear(x, s, nodes):
        p = prod.get(x)
        if p is None or p.op_type != 'Mul' or not only_consumed_by(x, nodes) or const_input(p) is not None:
            return False
        for q in p.input:
            add = prod.get(q)
            if add is None or add.op_type != 'Add' or len(cons[q]) != 1:
                continue
            ib = const_input(add)
            if ib is None:
                continue
            mm = prod.get(add.input[1 - ib])
            if mm is None or mm.op_type != 'MatMul' or mm.input[1] not in inits or len(cons[mm.output[0]]) != 1:
                continue
            W, b = get(mm.input[1]), get(add.input[ib])
            if W.shape[-1] != s.shape[0] or b.shape != s.shape:
                continue
            set_(mm, 1, W / s[None, :])
            set_(add, ib, b / s)
            return 'columns of %s' % mm.name
        return False

    report = []
    inserted = []  # (name of first consumer, Mul node); spliced into g.node at the end
    for x, nodes in groups.items():
        Ws = [get(n.input[1]) for n in nodes]
        a = amax[x]
        w = np.max([np.abs(W).max(1) for W in Ws], axis=0)
        s = np.power(np.maximum(a, 1e-8), alpha) / np.power(np.maximum(w, 1e-8), 1 - alpha)
        s = np.clip(np.where((a > 0) & (w > 0), s, 1.0), 1e-4, 1e4).astype(np.float32)
        for n, W in zip(nodes, Ws):
            set_(n, 1, W * s[:, None])
        how = fold_layernorm(x, s, nodes) or fold_linear(x, s, nodes)
        if not how:
            xs = x + '_smooth'
            inv = numpy_helper.from_array((1.0 / s).astype(np.float32), xs + '_inv')
            g.initializer.append(inv)
            mul = helper.make_node('Mul', [x, inv.name], [xs], name=nodes[0].name.rsplit('/', 1)[0] + '/SmoothQuantMul')
            for n in nodes:
                n.input[0] = xs
            inserted.append((nodes[0].name, mul))
            how = 'inserted Mul'
        report.append({'matmuls': [n.name for n in nodes], 'fold': how,
                       'act_absmax_ratio': float(a.max() / max(np.median(a), 1e-12))})
    if inserted:
        before = collections.defaultdict(list)
        for first, mul in inserted:
            before[first].append(mul)
        new_nodes = []
        for n in g.node:
            new_nodes.extend(before.get(n.name, []))
            new_nodes.append(n)
        del g.node[:]
        g.node.extend(new_nodes)
    onnx.save(m, out_path)
    return report, [mul.name for _, mul in inserted]


def quantize_int8(args, src_model, out_model, calib_batcher, method, exclude, act_matmul=False, cache_tag=None):
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    methods = {'minmax': CalibrationMethod.MinMax, 'percentile': CalibrationMethod.Percentile,
               'entropy': CalibrationMethod.Entropy}
    extra = {
        'ActivationSymmetric': True, 'WeightSymmetric': True,
        'MatMulConstBOnly': not act_matmul,
        'QDQOpTypePerChannelSupportToAxis': {'MatMul': 1},
        'CalibTensorRangeSymmetric': True,
        # Feed the calibrator one stride (of batches) per collect_data call. ORT 1.32 needs this here: with
        # CalibMaxIntermediateOutputs, MinMax drops buffered batches without merging their ranges, and the histogram
        # calibrators np.asarray() all buffered batches at once, which fails for multiplicity-trimmed batches.
        'CalibStridedMinMax': args.calib_stride,
        'CalibPercentile': args.percentile,
    }
    exclude = set(exclude)
    if not act_matmul:
        # MatMulConstBOnly is only honored by the QOperator quantizer in ORT 1.32, not in QDQ mode: exclude the
        # activation x activation (attention QK^T / PV) MatMuls by name
        g = onnx.load(src_model).graph
        inits = {t.name for t in g.initializer}
        exclude |= {n.name for n in g.node if n.op_type == 'MatMul' and n.input[1] not in inits}
    cache = None
    if cache_tag:  # ranges depend only on the FP32 graph, the method and the calibration set (make-data clears it)
        import hashlib
        h = hashlib.md5(open(src_model, 'rb').read()).hexdigest()[:10]
        os.makedirs(os.path.join(args.work_dir, 'calib_cache'), exist_ok=True)
        cache = os.path.join(args.work_dir, 'calib_cache', '%s.%s.%s.p%g.json' % (cache_tag, h, method, args.percentile))
    quantize_static(src_model, out_model, Reader(calib_batcher), quant_format=QuantFormat.QDQ,
                    op_types_to_quantize=['MatMul', 'Gemm'], per_channel=True, reduce_range=False,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    nodes_to_exclude=sorted(set(exclude)), calibrate_method=methods[method],
                    extra_options=extra, calibration_cache_path=cache)
    return out_model


def quantized_matmuls(qdq_model_path):
    """Names of MatMul/Gemm nodes whose inputs pass through DequantizeLinear."""
    g = onnx.load(qdq_model_path).graph
    prod, _ = graph_maps(g)
    return [n.name for n in g.node if n.op_type in ('MatMul', 'Gemm')
            and any(prod.get(i) is not None and prod[i].op_type == 'DequantizeLinear' for i in n.input[:2])]


def sqnr_rank(args, float_model, qdq_model, batcher):
    """qdq_loss_debug: SQNR of each quantized MatMul's activation input (pre vs post QDQ), its weight, and the
    cross-model SQNR of its output w.r.t. the FP32 model. Lower = worse."""
    from onnxruntime.quantization.qdq_loss_debug import (collect_activations, compute_activation_error,
                                                         compute_signal_to_quantization_noice_ratio,
                                                         compute_weight_error, create_activation_matching,
                                                         create_weight_matching,
                                                         modify_model_output_intermediate_tensors)
    tmp = tempfile.mkdtemp(dir=args.work_dir, prefix='dbg_')
    aug_f, aug_q = os.path.join(tmp, 'float_aug.onnx'), os.path.join(tmp, 'qdq_aug.onnx')
    modify_model_output_intermediate_tensors(float_model, aug_f, op_types_for_saving=['MatMul', 'Gemm'])
    # QuantizeLinear too: its input is the pre-QDQ activation (the MatMul only sees the DequantizeLinear output)
    modify_model_output_intermediate_tensors(qdq_model, aug_q, op_types_for_saving=['MatMul', 'Gemm', 'QuantizeLinear'])
    fa = collect_activations(aug_f, Reader(batcher))
    qa = collect_activations(aug_q, Reader(batcher))
    aerr = compute_activation_error(create_activation_matching(qa, fa))
    werr = compute_weight_error(create_weight_matching(float_model, qdq_model))
    gf = onnx.load(float_model).graph
    nodes = {n.name: n for n in gf.node}
    rows = []
    for name in quantized_matmuls(qdq_model):
        n = nodes[name]
        a_in = aerr.get(n.input[0], {})
        w = werr.get(n.input[1])
        r = {'node': name, 'act_sqnr': a_in.get('qdq_err'), 'weight_sqnr': w,
             'out_xmodel_sqnr': (compute_signal_to_quantization_noice_ratio(fa[n.output[0]], qa[n.output[0]])
                                 if n.output[0] in fa and n.output[0] in qa else None)}
        vals = [v for v in (r['act_sqnr'], r['weight_sqnr']) if v is not None]
        if n.input[1] in aerr:  # activation x activation MatMul
            vals.append(aerr[n.input[1]].get('qdq_err'))
            r['actB_sqnr'] = aerr[n.input[1]].get('qdq_err')
        r['min_sqnr'] = float(min(vals)) if vals else float('inf')
        rows.append(r)
    for f in (aug_f, aug_q):
        os.remove(f)
    os.rmdir(tmp)
    return sorted(rows, key=lambda r: r['min_sqnr'])


# ----------------------------------------------------------------------------------------------
# subcommands
# ----------------------------------------------------------------------------------------------
def synthetic_inputs(pjson, n, lengths, seed=0):
    """Plausible random jets (for profiling / benchmarking only)."""
    rng = np.random.default_rng(seed)
    feed = {}
    for c in COLLECTIONS:
        L = lengths[c]
        nf = len(pjson[c + '_features']['var_names'])
        feed[c + '_features'] = rng.normal(0, 1, (n, nf, L)).astype(np.float32).clip(-5, 5)
        pt = rng.exponential(20, (n, L)) + 1
        eta, phi = rng.normal(0, 0.3, (n, L)), rng.normal(0, 0.3, (n, L))
        feed[c + '_vectors'] = np.stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta),
                                         pt * np.cosh(eta)], 1).astype(np.float32)
        feed[c + '_mask'] = np.ones((n, 1, L), np.float32)
    feed['jet_features'] = rng.normal(0, 1, (n, 3, 1)).astype(np.float32)
    return feed


def max_lengths(pjson):
    return {c: pjson[c + '_mask']['max_length'] for c in COLLECTIONS}


def bench_inputs(args, pjson, batch, mode):
    """Benchmark inputs: held-out jets if available (else synthetic), padded to max or median lengths."""
    test_path = os.path.join(args.work_dir, 'test.npz')
    if os.path.exists(test_path):
        data = load_npz(test_path)
        L = max_lengths(pjson)
        if mode == 'p50':
            lim = {c: (pjson[c + '_mask']['min_length'], pjson[c + '_mask']['max_length']) for c in COLLECTIONS}
            L = {c: int(np.clip(np.median(data[c + '_mask'][:, 0].sum(-1)), *lim[c])) for c in COLLECTIONS}
        b = Batcher(data, pjson, batch, indices=np.arange(batch), sort=False, fixed_lengths=L)
        return b.feed(0), L, 'held-out jets'
    L = max_lengths(pjson)
    return synthetic_inputs(pjson, batch, L), L, 'synthetic jets'


def profile_model(args, model, pjson, batch, threads, n_iter=20):
    feed, L, src = bench_inputs(args, pjson, batch, 'max')
    prefix = os.path.join(args.work_dir, 'profile_b%d_t%d' % (batch, threads))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.optimized_model_filepath = prefix + '_opt.onnx'
    ort.InferenceSession(str(model), so, providers=['CPUExecutionProvider'])
    opt = onnx.load(prefix + '_opt.onnx').graph  # fused nodes (Gelu_token_*, ...) lose their scope names
    opt_nodes, (opt_prod, _) = {n.name: n for n in opt.node}, graph_maps(opt)
    os.remove(prefix + '_opt.onnx')

    def node_region(name, depth=0):
        n = opt_nodes.get(name)
        if '/' in name or n is None or depth > 8 or not n.input or n.input[0] not in opt_prod:
            return region_of(name)
        return node_region(opt_prod[n.input[0]].name, depth + 1)

    sess = make_session(model, threads=threads, profile_prefix=prefix)
    n_warm = 3
    for _ in range(n_warm + n_iter):
        sess.run(None, feed)
    pfile = sess.end_profiling()
    ev = json.load(open(pfile))
    runs = sorted((e['ts'], e['ts'] + e['dur']) for e in ev if e.get('cat') == 'Session' and e['name'] == 'model_run')
    t_min = runs[n_warm][0] if len(runs) > n_warm else 0  # drop warm-up runs
    by_op, by_region, by_node = collections.Counter(), collections.Counter(), collections.Counter()
    for e in ev:
        if e.get('cat') == 'Node' and e['name'].endswith('_kernel_time') and e['ts'] >= t_min:
            name = e['name'][:-len('_kernel_time')]
            by_op[e['args']['op_name']] += e['dur']
            by_region[node_region(name)] += e['dur']
            by_node[name] += e['dur']
    os.remove(pfile)
    tot = sum(by_op.values())
    wall = np.median([b - a for a, b in runs[n_warm:]]) / 1e3 if len(runs) > n_warm else float('nan')
    return {'batch': batch, 'threads': threads, 'lengths': L, 'inputs': src,
            'ms_per_batch': tot / n_iter / 1e3, 'wall_ms_per_batch': float(wall),
            'by_op': {k: v / tot for k, v in by_op.most_common()},
            'by_region': {k: v / tot for k, v in by_region.most_common()},
            'top_nodes': {k: v / tot for k, v in by_node.most_common(15)}}


def cmd_inspect(args):
    pjson = json.load(open(args.preprocess_json))
    m = onnx.load(args.model)
    g = m.graph
    inits = {t.name: t for t in g.initializer}
    res = {'opset': m.opset_import[0].version, 'n_nodes': len(g.node),
           'n_params': int(sum(np.prod(t.dims) for t in g.initializer)),
           'op_counts': dict(collections.Counter(n.op_type for n in g.node).most_common())}
    res['particle_blocks'] = len({re.search(r'/blocks\.(\d+)/', n.name).group(1) for n in g.node
                                  if re.search(r'/part/blocks\.(\d+)/', n.name)})
    res['class_blocks'] = len({re.search(r'cls_blocks\.(\d+)/', n.name).group(1) for n in g.node
                               if 'cls_blocks.' in n.name})
    pf = pair_feature_nodes(g)
    res['pair_feature_ops'] = dict(collections.Counter(n.op_type for n in g.node if n.name in set(pf)).most_common())
    res['pair_feature_math'] = [n.name for n in g.node if n.name in set(pf) and n.op_type in ('Log', 'Sqrt', 'Atan', 'Floor')]
    res['pair_embed_convs'] = [{'node': n.name, 'weight': list(inits[n.input[1]].dims)}
                               for n in g.node if n.op_type == 'Conv']
    mm = [n for n in g.node if n.op_type in ('MatMul', 'Gemm')]
    res['matmul_const_weight'] = sum(1 for n in mm if n.op_type == 'MatMul' and n.input[1] in inits)
    res['matmul_act_act'] = sum(1 for n in mm if n.op_type == 'MatMul' and n.input[1] not in inits)
    res['gemm'] = [n.name for n in mm if n.op_type == 'Gemm']
    res['gemm_shapes'] = {n.name: list(inits[n.input[1]].dims) for n in mm if n.op_type == 'Gemm'}
    res['layernorm_scopes'] = len({n.rsplit('/', 1)[0] for n in layernorm_nodes(g)})
    log('ops:', res['op_counts'])
    log('blocks: %d particle-attention + %d class-attention' % (res['particle_blocks'], res['class_blocks']))
    log('pair-feature cone ops:', res['pair_feature_ops'])
    log('pair-embedding convs:', res['pair_embed_convs'])
    res['profile'] = []
    for batch, threads in args.profile_configs:
        p = profile_model(args, args.model, pjson, batch, threads)
        log('profile batch %d threads %d: %.1f ms/batch (summed kernel time)' % (batch, threads, p['ms_per_batch']))
        for k, v in list(p['by_op'].items())[:8]:
            log('   %-28s %5.1f%%' % (k, 100 * v))
        for k, v in p['by_region'].items():
            log('   %-50s %5.1f%%' % (k, 100 * v))
        res['profile'].append(p)
    int8 = os.path.join(args.out_dir, 'model_int8.onnx')
    if os.path.exists(int8):  # where the INT8 model spends its time (QDQ overhead, integer GEMMs, FP32 leftovers)
        res['profile_int8'] = [profile_model(args, int8, pjson, b, t) for b, t in args.profile_configs]
        for p in res['profile_int8']:
            log('INT8 profile batch %d threads %d: %.1f ms wall; %s' % (p['batch'], p['threads'], p['wall_ms_per_batch'],
                ', '.join('%s %.0f%%' % (k, 100 * v) for k, v in list(p['by_op'].items())[:6])))
    save_results(args, 'inspect', res)


def cmd_make_data(args):
    pjson = json.load(open(args.preprocess_json))
    import shutil
    manifest = json.load(open(os.path.join(args.data_dir, 'manifest.json')))
    dc = load_data_config(args, pjson['input_names'])
    log('input groups taken from %s: %s' % (os.path.basename(args.finetune_data_config), dc.grafted_inputs))
    bad = check_preprocess(dc, pjson)
    log('yaml vs preprocess.json standardization:', 'consistent' if not bad else bad)
    shutil.rmtree(os.path.join(args.work_dir, 'calib_cache'), ignore_errors=True)
    rng = np.random.default_rng(args.seed)
    sig = [t for t in manifest if not t.startswith('qcd')]
    qcd = [t for t in manifest if t.startswith('qcd')]
    n_sig = int(round(args.calib_jets * args.calib_sig_frac / len(sig)))
    n_qcd = int(round(args.calib_jets * (1 - args.calib_sig_frac) / len(qcd)))
    info = {'data_config': os.path.relpath(args.data_config, HERE), 'preprocess_check': bad, 'tags': list(manifest),
            'finetune_data_config': os.path.relpath(args.finetune_data_config, HERE), 'grafted_inputs': dc.grafted_inputs}
    for role, rng_, counts in (
            ('calib', tuple(args.calib_range), {**{t: n_sig for t in sig}, **{t: n_qcd for t in qcd}}),
            ('test', tuple(args.test_range), {**{t: args.test_jets_sig for t in sig}, **{t: args.test_jets_qcd for t in qcd}})):
        log('building %s set from entries %s of each file' % (role, rng_))
        arrays, comp = build_set(args, dc, manifest, pjson['input_names'], counts, rng_, rng)
        arrays['tag_names'] = np.array(list(counts))
        np.savez(os.path.join(args.work_dir, role + '.npz'), **arrays)
        info[role] = {'range': rng_, 'composition': comp, 'n_jets': int(sum(comp.values()))}
        log('%s: %d jets %s' % (role, info[role]['n_jets'], comp))
    save_results(args, 'data', info)


def get_sets(args, pjson):
    calib = load_npz(os.path.join(args.work_dir, 'calib.npz'))
    test = load_npz(os.path.join(args.work_dir, 'test.npz'))
    rng = np.random.default_rng(args.seed + 1)
    quick = []  # stratified: up to --quick-sig jets per signal class + --quick-qcd QCD jets spread over the pT bins
    for fn in SIGNAL_CLASSES.values():
        ii = np.flatnonzero(fn(test))
        quick.append(rng.choice(ii, size=min(len(ii), args.quick_sig), replace=False))
    qcd_tags = np.unique(test['tag'][is_qcd(test['fj_label'])])
    for t in qcd_tags:
        ii = np.flatnonzero(is_qcd(test['fj_label']) & (test['tag'] == t))
        quick.append(rng.choice(ii, size=min(len(ii), args.quick_qcd // len(qcd_tags)), replace=False))
    quick = np.unique(np.concatenate(quick))
    dbg = np.sort(rng.choice(len(calib['fj_label']), size=min(len(calib['fj_label']), args.debug_jets), replace=False))
    return {
        'calib': Batcher(calib, pjson, args.calib_batch),
        'debug': Batcher(calib, pjson, args.calib_batch, indices=dbg),
        'quick': Batcher(test, pjson, args.eval_batch, indices=quick),
        'test': Batcher(test, pjson, args.eval_batch),
        'test_data': test,
    }


class Evaluator:
    """Runs models on one Batcher and compares them to a reference (FP32) model."""

    def __init__(self, args, pjson, batcher, data, ref_model):
        self.args, self.b = args, batcher
        self.idx = {k: i for i, k in enumerate(pjson['output_names'])}
        self.names = pjson['output_names']
        self.sel = np.sort(batcher.order)  # run_model returns rows in this order
        self.meta = {k: data[k][self.sel] for k in
                     ('fj_label', 'fj_mass', 'fj_gen_mass', 'target_res_mass_factor', 'target_parts_mass_factor', 'fj_pt')}
        self.ref, self.ref_time = self.run(ref_model)
        self.ref_phys = physics_metrics(self.ref, self.meta, self.idx)

    def run(self, model, providers=('CPUExecutionProvider',)):
        return run_model(make_session(model, threads=self.args.threads, providers=providers), self.b)

    def compare(self, model, out=None):
        out = self.run(model)[0] if out is None else out
        return compare_outputs(self.ref, out, self.meta, self.idx, self.names, self.ref_phys), out


def summarize(c):
    return ('dAUC %.1e  dRej %.1f%%  dRes %.1f%%  dMed %.1e  |dP| max %.3f mean %.1e  hid mean %.1e%s' %
            (c['worst_dauc'], 100 * c['worst_drej'], 100 * c['worst_dres'], c['worst_dmedian'],
             c['phys_prob_max'], c['phys_prob_mean'], c['hid_mean'], '' if c['finite'] else '  NON-FINITE'))


def strip_physics(c):
    """Compact copy of a comparison for results.json (drop the per-output table)."""
    return {k: v for k, v in c.items() if k not in ('per_output',)}


def cmd_quantize(args):
    pjson = json.load(open(args.preprocess_json))
    sets = get_sets(args, pjson)
    pre = preprocessed_model(args)
    src = pre
    if args.smoothquant:
        src = os.path.join(args.work_dir, 'model.sq%g.onnx' % args.sq_alpha)
        smooth_quant(pre, src, Reader(sets['calib']), args.sq_alpha, exclude=head_nodes(onnx.load(pre).graph))
    exclude = set(args.exclude or [])
    if not args.quantize_heads:
        exclude |= set(head_nodes(onnx.load(pre).graph))
    out = args.output or os.path.join(args.out_dir, 'model_int8.onnx')
    quantize_int8(args, src, out, sets['calib'], args.calib_method, exclude, act_matmul=args.act_matmul,
                  cache_tag=os.path.basename(src))
    onnx.save(strip_unused_opsets(onnx.load(out)), out)
    log('wrote', out, '(%d quantized MatMul/Gemm)' % len(quantized_matmuls(out)))


def cmd_debug(args):
    pjson = json.load(open(args.preprocess_json))
    sets = get_sets(args, pjson)
    rows = sqnr_rank(args, args.float_model or preprocessed_model(args), args.int8_model, sets['debug'])
    for r in rows[:args.top]:
        log('%-50s min %.1f dB  act %s  weight %s  out(xmodel) %s' % (
            r['node'], r['min_sqnr'], *('%.1f' % r[k] if r.get(k) is not None else '-' for k in
                                        ('act_sqnr', 'weight_sqnr', 'out_xmodel_sqnr'))))
    save_results(args, 'debug', rows)


def layer_sensitivity(args, src, method, base_excl, candidates, calib_batcher, ev_small, act_matmul, cache_path):
    """Quantize one MatMul at a time (all other candidates FP32) and measure the mean |output - FP32| over the
    22 physics outputs on a small held-out subset. Returns rows sorted from most to least sensitive."""
    if os.path.exists(cache_path) and not args.no_resume:
        rows = json.load(open(cache_path))
        if {r['node'] for r in rows} == set(candidates):
            return rows
    tmp = os.path.join(args.work_dir, 'int8', '_one_layer.onnx')
    rows = []
    for i, name in enumerate(candidates):
        quantize_int8(args, src, tmp, calib_batcher, method, base_excl | (set(candidates) - {name}),
                      act_matmul=act_matmul, cache_tag=os.path.basename(src))
        out, _ = ev_small.run(tmp)
        d = np.abs(out - ev_small.ref)
        rows.append({'node': name, 'phys_mean_absdiff': float(d[:, :N_PHYS].mean()),
                     'hid_mean_absdiff': float(d[:, N_PHYS:].mean())})
        if (i + 1) % 10 == 0:
            log('   sensitivity %d/%d' % (i + 1, len(candidates)))
    os.remove(tmp)
    rows.sort(key=lambda r: -r['phys_mean_absdiff'])
    with open(cache_path, 'w') as f:
        json.dump(rows, f, indent=1)
    return rows


def cmd_search(args):
    """MinMax/Percentile/Entropy -> SmoothQuant -> FP32 fallback of the worst MatMuls until the INT8 outputs agree
    with FP32 within the --max-* tolerances on the quick held-out set. The fallback is tried in the qdq_loss_debug
    SQNR order and in measured single-layer sensitivity order; the final model is the agreeing one with the most
    INT8 MatMuls."""
    pjson = json.load(open(args.preprocess_json))
    sets = get_sets(args, pjson)
    pre = preprocessed_model(args)
    heads = set(head_nodes(onnx.load(pre).graph))
    base_excl = set(args.exclude or []) | (set() if args.quantize_heads else heads)
    qdir = os.path.join(args.work_dir, 'int8')
    os.makedirs(qdir, exist_ok=True)
    ev = Evaluator(args, pjson, sets['quick'], sets['test_data'], pre)
    log('FP32 reference on %d quick jets: %.1fs' % (len(ev.sel), ev.ref_time))
    import hashlib
    quick_key = hashlib.md5(ev.sel.tobytes()).hexdigest()[:12]
    steps, results = [], {'quick_jets': int(len(ev.sel)), 'criteria': {
        'max_dauc': args.max_dauc, 'max_drej': args.max_drej, 'max_dres': args.max_dres, 'max_dmedian': args.max_dmedian}}

    def trial(label, src, method, excl, act_matmul=False, extra=None):
        path = os.path.join(qdir, re.sub(r'[^A-Za-z0-9_.+-]', '_', label) + '.onnx')
        memo = path[:-5] + '.json'
        if not args.no_resume and os.path.exists(memo) and os.path.exists(path):
            s = json.load(open(memo))
            if sorted(s['fp32_fallback']) == sorted(set(excl) - heads) and s['src'] == src and s.get('quick_key') == quick_key:
                s['agrees'] = agrees(s['cmp'], args)
                log('%-36s %s  -> %s  (cached)' % (label, summarize(s['cmp']), 'AGREES' if s['agrees'] else 'no'))
                steps.append(s)
                return s
        t0 = time.time()
        quantize_int8(args, src, path, sets['calib'], method, excl, act_matmul=act_matmul,
                      cache_tag=os.path.basename(src))
        tq = time.time() - t0
        c, _ = ev.compare(path)
        ok = agrees(c, args)
        log('%-36s %s  -> %s  (quantize %.0fs)' % (label, summarize(c), 'AGREES' if ok else 'no', tq))
        s = {'label': label, 'model': path, 'src': src, 'method': method, 'act_matmul': act_matmul,
             'n_quantized': len(quantized_matmuls(path)), 'n_fp32_fallback': len(set(excl) - heads),
             'fp32_fallback': sorted(set(excl) - heads), 'agrees': ok, 'badness': badness(c),
             'cmp': strip_physics(c), 'quick_key': quick_key, **(extra or {})}
        with open(memo, 'w') as f:
            json.dump(s, f, indent=1, default=float)
        steps.append(s)
        return s

    # 1) calibration methods
    cands = [trial('base_%s' % m, pre, m, base_excl) for m in args.methods]
    if args.try_act_matmul:
        best_m = min(cands, key=lambda s: s['badness'])['method']
        trial('base_%s_attnmatmul' % best_m, pre, best_m, base_excl, act_matmul=True)
    best = min(cands, key=lambda s: s['badness'])

    # 2) SmoothQuant
    if not best['agrees'] and not args.no_smoothquant:
        for alpha in args.sq_alphas:
            sq_path = os.path.join(args.work_dir, 'model.sq%g.onnx' % alpha)
            sq_info = sq_path[:-5] + '.json'
            if not args.no_resume and os.path.exists(sq_path) and os.path.exists(sq_info):
                rep, inserted = json.load(open(sq_info))
            else:
                rep, inserted = smooth_quant(pre, sq_path, Reader(sets['calib']), alpha, exclude=heads)
                with open(sq_info, 'w') as f:
                    json.dump([rep, inserted], f)
            c_eq, _ = ev.compare(sq_path)  # SmoothQuant must be an exact FP32 rewrite
            log('SmoothQuant alpha=%g FP32 rewrite: max |dout| %.2e, %d folds into LN, %d into fc1, %d Mul inserted' % (
                alpha, c_eq['phys_max'], sum('LayerNorm' in r['fold'] for r in rep),
                sum('columns' in r['fold'] for r in rep), len(inserted)))
            results.setdefault('smoothquant', {})[str(alpha)] = {
                'fp32_rewrite_maxdiff': c_eq['phys_max'], 'ln_folds': sum('LayerNorm' in r['fold'] for r in rep),
                'fc1_folds': sum('columns' in r['fold'] for r in rep), 'mul_inserted': len(inserted)}
            for m in (args.methods if args.sq_all_methods else [best['method']]):
                s = trial('sq%g_%s' % (alpha, m), sq_path, m, base_excl, extra={'sq_alpha': alpha})
                if s['badness'] < best['badness']:
                    best = s
            if best['agrees']:
                break

    # 3) FP32 fallback on top of the best variant so far, in SQNR order and in sensitivity order
    if not best['agrees']:
        extra = {k_: best[k_] for k_ in ('sq_alpha',) if k_ in best}
        cand = quantized_matmuls(best['model'])
        results['fallback_base'] = best['label']
        orders = {}
        if 'sqnr' in args.fallback_orders:
            log('ranking the %d INT8 MatMuls of %s by SQNR (qdq_loss_debug, %d calibration jets)' % (
                len(cand), best['label'], len(sets['debug'].order)))
            rows = sqnr_rank(args, best['src'], best['model'], sets['debug'])
            results['sqnr'] = rows
            for r in rows[:12]:
                log('   %-46s min %5.1f dB (act %s, w %s, out vs FP32 %s)' % (
                    r['node'], r['min_sqnr'], *('%.1f' % r[k] if r.get(k) is not None else '-'
                                                for k in ('act_sqnr', 'weight_sqnr', 'out_xmodel_sqnr'))))
            orders['sqnr'] = [r['node'] for r in rows]
        if 'sensitivity' in args.fallback_orders:
            n_s = min(args.sens_jets, len(ev.sel))
            b_s = Batcher(sets['test_data'], pjson, args.eval_batch, indices=ev.sel[:: max(1, len(ev.sel) // n_s)][:n_s])
            ev_s = Evaluator(args, pjson, b_s, sets['test_data'], best['src'])
            log('measuring single-layer sensitivity of the %d INT8 MatMuls on %d held-out jets' % (len(cand), len(ev_s.sel)))
            rows = layer_sensitivity(args, best['src'], best['method'], base_excl, cand, sets['calib'], ev_s,
                                     best['act_matmul'], os.path.join(qdir, 'sensitivity_%s.json' % best['label']))
            results['sensitivity'] = rows
            for r in rows[:12]:
                log('   %-46s mean |dout| %.2e' % (r['node'], r['phys_mean_absdiff']))
            orders['sensitivity'] = [r['node'] for r in rows]
        tag = {'sqnr': 'fp32x', 'sensitivity': 'sensx'}
        for oname, order in orders.items():
            prev, after = 0, None
            for k in args.fallback_schedule:
                k = min(k, len(order))
                if k == prev:
                    continue
                prev = k
                s = trial('%s_%s%d' % (best['label'], tag[oname], k), best['src'], best['method'],
                          base_excl | set(order[:k]), act_matmul=best['act_matmul'],
                          extra={**extra, 'fallback_order': oname, 'fallback_k': k})
                if after is not None:
                    after -= 1
                elif s['agrees']:
                    after = args.fallback_continue  # a few more points to show the trend / margin
                if after is not None and after <= 0:
                    break

    ok = [s for s in steps if s['agrees']]
    if ok:  # most INT8 MatMuls; among equals the smallest deviation
        final = max(ok, key=lambda s: (s['n_quantized'], -s['badness']))
    else:
        final = min(steps, key=lambda s: s['badness'])
        log('WARNING: no variant met the tolerances; keeping the best one (%s)' % final['label'])
    out = os.path.join(args.out_dir, 'model_int8.onnx')
    onnx.save(strip_unused_opsets(onnx.load(final['model'])), out)
    log('final INT8 model: %s (%d INT8 MatMuls) -> %s' % (final['label'], final['n_quantized'], out))
    results.update(steps=steps, final=final['label'], final_model=out)
    # conservative alternative: the last agreeing point of the same fallback order (more MatMuls in FP32)
    more = [s for s in ok if s.get('fallback_order') and s.get('fallback_order') == final.get('fallback_order')
            and s['fallback_k'] > final.get('fallback_k', 0) and s['n_quantized'] > 0]
    cons = os.path.join(args.out_dir, 'model_int8_conservative.onnx')
    if more:
        c = max(more, key=lambda s: s['fallback_k'])
        onnx.save(strip_unused_opsets(onnx.load(c['model'])), cons)
        results.update(conservative=c['label'], conservative_model=cons)
        log('conservative INT8 model: %s (%d INT8 MatMuls) -> %s' % (c['label'], c['n_quantized'], cons))
    save_results(args, 'search', results)


def strip_unused_opsets(model):
    """Drop opset imports of domains no node uses (ORT's optimizer adds com.microsoft, org.pytorch.aten, ...)."""
    used = {n.domain for n in model.graph.node} | {''}
    keep = [o for o in model.opset_import if o.domain in used or (o.domain == 'ai.onnx' and '' in used)]
    del model.opset_import[:]
    model.opset_import.extend(keep)
    return model


def unshare_small_initializers(g, max_elems=4096):
    """Give every consumer its own copy of small shared float initializers. ORT constant sharing (run by
    quant_pre_process) dedupes scalars like 1.0/0.5 across the graph; a constant feeding both an FP32-kept node and an
    FP16 node cannot be typed by the FP16 converter."""
    inits = {t.name: t for t in g.initializer}
    uses = collections.Counter(i for n in g.node for i in n.input)
    seen = collections.Counter()
    for n in g.node:
        for k, i in enumerate(n.input):
            t = inits.get(i)
            if t is None or uses[i] < 2 or t.data_type != TensorProto.FLOAT or np.prod(t.dims) > max_elems:
                continue
            seen[i] += 1
            if seen[i] == 1:
                continue  # first consumer keeps the original
            c = copy.deepcopy(t)
            c.name = '%s_u%d' % (i, seen[i])
            g.initializer.append(c)
            n.input[k] = c.name


def remove_cast_roundtrips(g):
    """onnxconverter_common casts every graph input and every output of a blocked node to FP16 and casts it back to
    FP32 in front of the next blocked node, so tensors *inside* the FP32 regions still get rounded to FP16. Wire each
    Cast(to=FP32)(Cast(to=FP16)(x)) back to x and drop the dead Casts."""
    prod, cons = graph_maps(g)
    graph_outputs = {o.name for o in g.output}

    def cast_to(n):
        return n.attribute[0].i if n.op_type == 'Cast' else None
    removed, rewired = set(), 0
    for c32 in list(g.node):
        if cast_to(c32) != TensorProto.FLOAT or c32.output[0] in graph_outputs:
            continue
        c16 = prod.get(c32.input[0])
        if c16 is None or cast_to(c16) != TensorProto.FLOAT16:
            continue
        x = c16.input[0]  # FP32 tensor before the round trip
        for n in cons[c32.output[0]]:
            for k, i in enumerate(n.input):
                if i == c32.output[0]:
                    n.input[k] = x
                    rewired += 1
        removed.add(c32.name)
    # drop Cast16 nodes that no longer feed anything
    used = collections.Counter(i for n in g.node if n.name not in removed for i in n.input)
    for n in g.node:
        if cast_to(n) == TensorProto.FLOAT16 and all(used[o] == 0 and o not in graph_outputs for o in n.output):
            removed.add(n.name)
    dead = {o for n in g.node if n.name in removed for o in n.output}
    keep = [n for n in g.node if n.name not in removed]
    del g.node[:]
    g.node.extend(keep)
    keep_vi = [v for v in g.value_info if v.name not in dead]
    del g.value_info[:]
    g.value_info.extend(keep_vi)
    return len(removed), rewired


def cmd_fp16(args):
    from onnxconverter_common import float16
    pre = preprocessed_model(args)
    m = onnx.load(pre)
    g = m.graph
    unshare_small_initializers(g)
    # onnxconverter_common 1.16 retypes the outputs of unblocked nodes to FP16 but never rewrites Cast(to=FLOAT);
    # blocking those Casts makes it insert a Cast-to-FP16 after them instead (integer Casts stay untouched)
    cast_f = [n.name for n in g.node if n.op_type == 'Cast' and n.attribute[0].i == TensorProto.FLOAT]
    ln, pf = layernorm_nodes(g), (pair_feature_nodes(g) if not args.fp16_pair_features else [])
    hd = head_cone_nodes(g) if not args.fp16_heads else []
    block_nodes = ln + pf + hd + cast_f
    op_block = list(float16.DEFAULT_OP_BLOCK_LIST) + ['Softmax', 'Log']
    m16 = float16.convert_float_to_float16(m, keep_io_types=True, op_block_list=op_block,
                                           node_block_list=block_nodes)
    casts_before = sum(n.op_type == 'Cast' for n in m16.graph.node)
    n_rm, n_rw = remove_cast_roundtrips(m16.graph)
    out = args.output or os.path.join(args.out_dir, 'model_fp16.onnx')
    onnx.save(strip_unused_opsets(m16), out)
    ops16 = collections.Counter(n.op_type for n in m16.graph.node)
    info = {'model': out, 'fp32_nodes': len(block_nodes), 'op_block_list_extra': ['Softmax', 'Log'],
            'layernorm_nodes': len(ln), 'pair_feature_nodes_fp32': len(pf), 'head_nodes_fp32': len(hd),
            'cast_to_float_nodes': len(cast_f),
            'casts_from_converter': casts_before, 'casts_removed': n_rm, 'casts_after': ops16['Cast']}
    log('wrote %s (%d LayerNorm + %d pair-feature + %d output-head + %d Cast(to=FLOAT) nodes blocked by name, '
        'Softmax/Log by op type; removed %d of %d Casts that round-tripped FP32 tensors through FP16)' % (
            out, len(ln), len(pf), len(hd), len(cast_f), n_rm, casts_before))
    save_results(args, 'fp16', info)


def cmd_validate(args):
    pjson = json.load(open(args.preprocess_json))
    sets = get_sets(args, pjson)
    test = sets['test_data']
    models = args.models or [os.path.join(args.out_dir, f) for f in
                             ('model_int8.onnx', 'model_int8_conservative.onnx', 'model_fp16.onnx')
                             if os.path.exists(os.path.join(args.out_dir, f))]
    # sanity: trimming to the batch multiplicity must not change the FP32 outputs
    b_full = Batcher(test, pjson, args.eval_batch, indices=np.arange(min(256, len(test['fj_label']))),
                     fixed_lengths=max_lengths(pjson))
    b_trim = Batcher(test, pjson, args.eval_batch, indices=np.arange(min(256, len(test['fj_label']))))
    s = make_session(args.model, threads=args.threads)
    trim_diff = float(np.abs(run_model(s, b_full)[0] - run_model(s, b_trim)[0]).max())
    log('FP32 max |output(full length) - output(trimmed)| on 256 jets: %.2e' % trim_diff)
    ev = Evaluator(args, pjson, sets['test'], test, args.model)
    log('FP32 on %d held-out jets: %.1fs' % (len(ev.sel), ev.ref_time))
    res = {'n_jets': int(len(ev.sel)), 'trim_check_maxdiff': trim_diff, 'fp32': ev.ref_phys, 'models': {}}
    for mp in models:
        providers = ['CPUExecutionProvider']
        try:
            c, _ = ev.compare(mp)
        except Exception as e:  # e.g. an FP16 kernel missing on the CPU EP
            log('could not run %s on %s: %s' % (mp, providers, str(e).splitlines()[0]))
            res['models'][os.path.basename(mp)] = {'error': str(e).splitlines()[0]}
            continue
        log('%-20s %s -> %s' % (os.path.basename(mp), summarize(c), 'AGREES' if agrees(c, args) else 'outside tolerance'))
        res['models'][os.path.basename(mp)] = {**c, 'agrees': agrees(c, args)}
    save_results(args, 'validate', res)


def cmd_bench(args):
    pjson = json.load(open(args.preprocess_json))
    models = args.models or [p for p in [args.model] + [os.path.join(args.out_dir, f) for f in (
        'model_int8.onnx', 'model_int8_conservative.onnx', 'model_fp16.onnx')] if os.path.exists(p)]
    avail = ort.get_available_providers()

    def main_ep(e):
        p = providers_for(e)[0]
        return p[0] if isinstance(p, tuple) else p
    eps = [e for e in args.providers if main_ep(e) in avail]
    skipped = [e for e in args.providers if e not in eps]
    if skipped:
        log('execution providers not available here, skipped:', skipped, '(available: %s)' % avail)
    rows = []
    for ep in eps:
        for mode in args.length_modes:
            for threads in (args.bench_threads if ep == 'cpu' else [0]):
                for batch in args.batches:
                    feed, L, src = bench_inputs(args, pjson, batch, mode)
                    shapes = {k: v.shape for k, v in feed.items()}
                    sess = {}
                    for mp in models:
                        if ep == 'cpu' and 'fp16' in os.path.basename(mp) and not args.bench_fp16_cpu:
                            continue
                        try:
                            sess[mp] = make_session(mp, threads=threads,
                                                    providers=providers_for(ep, trt_shapes=shapes, work_dir=args.work_dir))
                        except Exception as e:
                            log('cannot create %s session for %s: %s' % (ep, mp, str(e).splitlines()[0]))
                            continue
                        for _ in range(args.warmup):
                            sess[mp].run(None, feed)
                    # interleave the models in short rounds (rotating order) so thermal / background drift is shared
                    ts = {mp: [] for mp in sess}
                    order = list(sess)
                    for r in range(args.bench_rounds):
                        for mp in order[r % len(order):] + order[:r % len(order)]:
                            t_start = time.perf_counter()
                            n0 = len(ts[mp])
                            while (len(ts[mp]) - n0 < max(1, args.min_iters // args.bench_rounds)
                                   or time.perf_counter() - t_start < args.bench_seconds / args.bench_rounds):
                                t0 = time.perf_counter()
                                sess[mp].run(None, feed)
                                ts[mp].append(time.perf_counter() - t0)
                    for mp in sess:
                        t = np.array(ts[mp]) * 1e3
                        r = {'ep': ep, 'model': os.path.basename(mp), 'lengths': mode, 'L': L, 'threads': threads,
                             'batch': batch, 'median_ms': float(np.median(t)), 'p90_ms': float(np.percentile(t, 90)),
                             'jets_per_s': float(batch / np.median(t) * 1e3), 'iters': len(t)}
                        rows.append(r)
                        log('%-5s %-28s %-4s thr %2d  b %3d  %8.2f ms  (p90 %.2f)  %8.0f jets/s' % (
                            ep, r['model'], mode, threads, batch, r['median_ms'], r['p90_ms'], r['jets_per_s']))
    sizes = {os.path.basename(p): os.path.getsize(p) for p in
             [args.model] + sorted(os.path.join(args.out_dir, f) for f in os.listdir(args.out_dir)
                                   if f.endswith('.onnx') and os.path.join(args.out_dir, f) != args.model)}
    save_results(args, 'bench', {'rows': rows, 'sizes': sizes, 'skipped_eps': skipped, 'available_eps': avail,
                                 'cpu': cpu_name(), 'ort': ort.__version__})


def cpu_name():
    try:
        import subprocess
        return subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string']).decode().strip()
    except Exception:
        import platform
        return platform.processor()


# ----------------------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------------------
def md_table(header, rows):
    def cell(x):
        return str(x).replace('|', '\\|')  # |Δp| etc. must not split the column
    out = ['| ' + ' | '.join(cell(h) for h in header) + ' |', '|' + '|'.join('---' for _ in header) + '|']
    out += ['| ' + ' | '.join(cell(x) for x in r) + ' |' for r in rows]
    return '\n'.join(out)


def fmt(x, spec='.2e'):
    return '-' if x is None else format(x, spec)


def int8_ceiling(ins, k=3.0):
    """Amdahl bound on the INT8 speed-up from the FP32 and INT8 profiles of the same configuration.

    The FP32 time of the quantized MatMuls is the FP32 MatMul time minus the MatMul time left in the INT8 model
    (attention QK^T/PV and the FP32 fallback layers run in both). The bound assumes free Q/DQ."""
    pf = {(p['batch'], p['threads']): p for p in (ins or {}).get('profile', [])}
    fp_mm = ('MatMul', 'FusedMatMul')
    q_ops = ('QLinearMatMul', 'MatMulIntegerToFloat', 'QuantizeLinear', 'DequantizeLinear', 'DynamicQuantizeLinear')
    out = []
    for p in (ins or {}).get('profile_int8', []):
        f = pf.get((p['batch'], p['threads']))
        if not f:
            continue
        q_fp32 = (sum(f['by_op'].get(o, 0) for o in fp_mm) * f['ms_per_batch']
                  - sum(p['by_op'].get(o, 0) for o in fp_mm) * p['ms_per_batch'])
        share = q_fp32 / f['wall_ms_per_batch']
        out.append(dict(batch=p['batch'], threads=p['threads'], q_fp32=q_fp32, wall=f['wall_ms_per_batch'], share=share,
                        q_int8=sum(p['by_op'].get(o, 0) for o in q_ops) * p['ms_per_batch'],
                        ceiling=1 / (1 - share), ceiling_k=1 / (1 - share + share / k), k=k))
    return out


def cmd_report(args):
    R = load_results(args)
    L = ['# GloParT v3: INT8 and FP16 ONNX models', '']
    ins, data, search, val, bench, f16 = (R.get(k, {}) for k in ('inspect', 'data', 'search', 'validate', 'bench', 'fp16'))
    final = next((s for s in search.get('steps', []) if s['label'] == search.get('final')), None)
    sizes = bench.get('sizes', {})
    # summary
    L += ['## Summary', '']
    if final and val:
        vi = val['models'].get('model_int8.onnx', {})
        L.append('- **INT8** (`model_int8.onnx`, QDQ S8S8, per-channel weights): %s calibration%s, %d MatMuls in INT8, '
                 '%d MatMuls kept in FP32 beyond the output heads. On %d held-out jets the worst |ΔAUC| is %s, '
                 'the worst change in background rejection is %.1f%%, and the worst change in mass resolution is %.1f%%.' % (
                     final['method'], ' + SmoothQuant (α=%g)' % final['sq_alpha'] if 'sq_alpha' in final else '',
                     final['n_quantized'], final['n_fp32_fallback'], val['n_jets'], fmt(vi.get('worst_dauc')),
                     100 * vi.get('worst_drej', float('nan')), 100 * vi.get('worst_dres', float('nan'))))
        vc = val['models'].get('model_int8_conservative.onnx', {})
        if vc and 'error' not in vc:
            L.append('- **INT8, conservative** (`model_int8_conservative.onnx`): the next point of the same fallback, with '
                     '10 MatMuls in FP32 (57 INT8). Worst |ΔAUC| %s, mean |Δp| %s (vs %s), worst Δ mass resolution %.1f%%.' % (
                         fmt(vc['worst_dauc']), fmt(vc['phys_prob_mean']), fmt(vi.get('phys_prob_mean')), 100 * vc['worst_dres']))
        vf = val['models'].get('model_fp16.onnx', {})
        if vf and 'error' not in vf:
            L.append('- **FP16** (`model_fp16.onnx`, for the CUDA EP): worst |ΔAUC| %s, mean |Δp| %s. It was validated on the '
                     'CPU EP here (FP16 kernels on Apple silicon); it was not run on a GPU.' % (
                         fmt(vf['worst_dauc']), fmt(vf['phys_prob_mean'])))
        L.append('- The qdq_loss_debug SQNR ordering never converged short of putting all 67 MatMuls back in FP32. The '
                 'final model uses the measured single-layer sensitivity ordering instead (Section 3).')
    if bench.get('rows'):
        d = {(r['model'], r['lengths'], r['threads'], r['batch']): r for r in bench['rows']}
        parts = []
        for thr, b in ((1, 1), (6, 64)):
            f, q = d.get(('model.onnx', 'p50', thr, b)), d.get(('model_int8.onnx', 'p50', thr, b))
            if f and q:
                parts.append('batch %d with %d thread(s): %.2f → %.2f ms per batch (%.2f×)' % (
                    b, thr, f['median_ms'], q['median_ms'], f['median_ms'] / q['median_ms']))
        if parts:
            L.append('- CPU EP on %s, median-multiplicity jets: %s. Sizes: %s.' % (
                bench['cpu'], '; '.join(parts), ', '.join('%s %.1f MB' % (k, v / 1e6) for k, v in sizes.items())))
        ce = int8_ceiling(ins)
        if ce:
            L.append('- Other hardware (estimate, not measured): the quantized MatMuls take only %s of the FP32 time, so '
                     'even free INT8 GEMMs would give at most %s end to end. The best chances are x86 CPUs with VNNI/AMX and TensorRT; '
                     'on the CUDA EP the INT8 model is slower than FP32 (Section 5).' % (
                         ' to '.join('%.0f%%' % (100 * c['share']) for c in ce),
                         ' to '.join('%.2f×' % c['ceiling'] for c in ce)))
    L.append('')
    # inspection
    if ins:
        L += ['## 1. Model inspection', '']
        L.append('Opset %d, %d nodes, %.1fM parameters. There are %d particle-attention blocks and %d class-attention '
                 'blocks. All %d Gemms are output heads. There are %d MatMuls with constant weights and %d attention '
                 'MatMuls that multiply two activations (QKᵀ, PV).' % (
                     ins['opset'], ins['n_nodes'], ins['n_params'] / 1e6, ins['particle_blocks'], ins['class_blocks'],
                     len(ins['gemm']), ins['matmul_const_weight'], ins['matmul_act_act']))
        L += ['', 'Op census: ' + ', '.join('%s %d' % kv for kv in ins['op_counts'].items()) + '.', '']
        plumbing = {'Constant', 'Shape', 'Unsqueeze', 'Reshape', 'Gather', 'Concat', 'Slice', 'Split', 'Cast', 'Squeeze'}
        L.append('Pair-feature math (`/main/part/pair_embed/` plus an unnamed Δφ-wrap subgraph), from the 4-vectors to the '
                 'pair-embedding MLP: %s, plus shape plumbing. Kept in FP32 in both models.' % (
                     ', '.join('%s×%d' % kv for kv in ins['pair_feature_ops'].items() if kv[0] not in plumbing)))
        L.append('Pair-embedding Convs (1×1): ' + ', '.join('%s %s' % (c['node'].split('/')[-2], 'x'.join(map(str, c['weight'])))
                                                     for c in ins['pair_embed_convs']) + '.')
        profs = ins.get('profile', [])
        if profs:
            hdr = ['batch %d, %d thr' % (p['batch'], p['threads']) for p in profs]
            L += ['', '**CPU-EP profile of the FP32 model** (ORT_ENABLE_ALL, inputs padded to %s particles, %s). Share of '
                  'summed kernel time; wall time per batch: %s.' % (
                      '/'.join(str(profs[0]['lengths'][c]) for c in COLLECTIONS), profs[0]['inputs'],
                      ', '.join('%.1f ms (%s)' % (p['wall_ms_per_batch'], h) for p, h in zip(profs, hdr))), '']
            ops = list(profs[0]['by_op'])[:10]
            L.append(md_table(['op type'] + hdr, [[o] + ['%.1f%%' % (100 * p['by_op'].get(o, 0)) for p in profs] for o in ops]))
            regs = list(profs[0]['by_region'])
            L += ['', md_table(['region'] + hdr, [[r] + ['%.1f%%' % (100 * p['by_region'].get(r, 0)) for p in profs]
                                                  for r in regs])]
        L.append('')
    if data:
        L += ['## 2. Data', '']
        L.append('Inputs are built with weaver from `%s`, the yaml `${config}` points to for the v3beta4 runs, using '
                 'the training selection. Standardization agrees with `preprocess.json`: %s. weaver trains on entries [0, 0.8) of '
                 'every file (`--train-val-split 0.8`). Calibration jets come from entries %s and held-out jets from '
                 'entries %s, which training never saw. Batches are sorted by multiplicity and trimmed to '
                 'clip(n, min_length, max_length), as in CMSSW.' % (
                     data['data_config'], 'yes' if not data['preprocess_check'] else data['preprocess_check'],
                     data['calib']['range'], data['test']['range']))
        L += ['', md_table(['sample', 'calibration jets', 'held-out jets'],
                           [(t, data['calib']['composition'].get(t, 0), data['test']['composition'].get(t, 0)) for t in data['tags']]
                           + [('**total**', data['calib']['n_jets'], data['test']['n_jets'])]), '']
    if search:
        cr = search['criteria']
        L += ['## 3. Static PTQ search', '']
        L.append('All variants use QDQ format, per-channel symmetric INT8 weights (axis 1), symmetric INT8 activations '
                 'and MatMul/Gemm only. The output-head Gemms, LayerNorm, Softmax and the pair features stay in FP32. '
                 'Variants are scored on a stratified set of %d held-out jets (up to 1500 per signal class plus 6000 QCD). '
                 '"Agrees" means |ΔAUC| ≤ %g for every tagger, |Δ rejection| ≤ %g%% wherever at least %d FP32 QCD jets '
                 'pass, and, for the signal mass categories, |Δ resolution| ≤ %g%% and |Δ response median| ≤ %g.' % (
                     search['quick_jets'], cr['max_dauc'], 100 * cr['max_drej'], MIN_BKG_PASS, 100 * cr['max_dres'],
                     cr['max_dmedian']))
        def cols(c):
            return [fmt(c['worst_dauc']), '%.1f%%' % (100 * c['worst_drej']), '%.1f%%' % (100 * c['worst_dres']),
                    fmt(c['worst_dmedian']), fmt(c['phys_prob_mean']), fmt(c['hid_mean'])]
        base = [s for s in search['steps'] if 'fallback_order' not in s and '_fp32x' not in s['label'] and '_sensx' not in s['label']]
        L += ['', md_table(['variant (all 67 MatMuls INT8)', 'worst ΔAUC', 'worst Δrej', 'worst Δres', 'worst Δmedian',
                            'mean |Δp|', 'mean |Δhid|', 'agrees'],
                           [[s['label']] + cols(s['cmp']) + ['yes' if s['agrees'] else 'no'] for s in base]), '']
        fb = [s for s in search['steps'] if s.get('fallback_order')]
        if fb:
            ks = sorted({s['fallback_k'] for s in fb})
            by = {(s['fallback_order'], s['fallback_k']): s for s in fb}
            rows = []
            for k in ks:
                row = [k, 67 - k]
                for o in ('sqnr', 'sensitivity'):
                    s_ = by.get((o, k))
                    row += (['-'] * 4 if s_ is None else
                            [fmt(s_['cmp']['worst_dauc']), '%.1f%%' % (100 * s_['cmp']['worst_dres']),
                             fmt(s_['cmp']['phys_prob_mean']), 'yes' if s_['agrees'] else 'no'])
                rows.append(row)
            L += ['FP32 fallback on top of `%s`. The k worst MatMuls go back to FP32, either in qdq_loss_debug SQNR '
                  'order (lowest SQNR of activation input or weight) or in measured single-layer sensitivity order '
                  '(mean |Δ| of the 22 physics outputs when only that MatMul is INT8, on 2048 held-out jets):' % search.get('fallback_base', '?'), '',
                  md_table(['k FP32', 'INT8 MatMuls', 'SQNR: ΔAUC', 'Δres', 'mean |Δp|', 'agrees',
                            'sensitivity: ΔAUC', 'Δres', 'mean |Δp|', 'agrees'], rows), '']
        if search.get('sqnr') and search.get('sensitivity'):
            sq, se = search['sqnr'][:10], search['sensitivity'][:10]
            L += ['Top of both rankings. Low SQNR (fc2 inputs, i.e. the SwiGLU product) does not mean high sensitivity. '
                  'The cross-model SQNR collapses inside attention instead. The most sensitive layers are the '
                  'charged-particle input embedding, block-0 fc2 and the class-attention blocks:', '',
                  md_table(['#', 'lowest SQNR', 'min / act / weight / out-vs-FP32 [dB]', 'most sensitive', 'mean |Δout|'],
                           [[i + 1, a['node'].replace('/main/', ''),
                             '%s / %s / %s / %s' % tuple(fmt(a.get(k), '.1f') for k in ('min_sqnr', 'act_sqnr', 'weight_sqnr', 'out_xmodel_sqnr')),
                             b['node'].replace('/main/', ''), fmt(b['phys_mean_absdiff'])] for i, (a, b) in enumerate(zip(sq, se))]), '']
        for a_, v in sorted(search.get('smoothquant', {}).items()):
            L.append('- SmoothQuant α=%s: the rewritten FP32 model reproduces the original to %.1e; %d scales folded into '
                     'LayerNorm, %d into fc1 columns, %d explicit Mul nodes (before out_proj).' % (
                         a_, v['fp32_rewrite_maxdiff'], v['ln_folds'], v['fc1_folds'], v['mul_inserted']))
        L.append('')
        if final and final['fp32_fallback']:
            L += ['MatMuls kept in FP32 in the final model: ' + ', '.join('`%s`' % n for n in final['fp32_fallback']), '']
    if val:
        L += ['## 4. Validation against FP32 (%d held-out jets)' % val['n_jets'], '']
        L.append('Sanity check: trimming inputs to each batch\'s multiplicity changes the FP32 outputs by at most %s.' % fmt(val['trim_check_maxdiff']))
        mods = [m for m in val['models'] if 'error' not in val['models'][m]]
        if mods:
            L += ['', '**Per-jet differences**, |model − FP32|:', '']
            rows = []
            names = list(val['models'][mods[0]]['per_output'])
            for n in names:
                rows.append([n] + sum([[fmt(val['models'][m]['per_output'][n]['max']), fmt(val['models'][m]['per_output'][n]['mean'])] for m in mods], []))
            rows.append(['256 hidden neurons'] + sum([[fmt(val['models'][m]['hid_max']), fmt(val['models'][m]['hid_mean'])] for m in mods], []))
            L.append(md_table(['output'] + sum([['%s max' % m, '%s mean' % m] for m in mods], []), rows))
            if all('tail' in val['models'][m] for m in mods):
                L += ['', 'Fraction of jets whose largest probability change exceeds a threshold:', '',
                      md_table(['model'] + ['> %s' % t for t in ('0.01', '0.05', '0.1', '0.5')],
                               [[m] + ['%.2e' % val['models'][m]['tail'][t] for t in ('0.01', '0.05', '0.1', '0.5')] for m in mods])]
            L += ['', 'Mean |Δ| of the hidden neurons relative to their average FP32 standard deviation: ' +
                  ', '.join('%s %.1e' % (m, val['models'][m]['hid_mean_rel']) for m in mods) + '.', '']
            L += ['**Tagging performance.** Rejection = 1/ε_B. QCD is unweighted across the 10 pT bins. Truth: '
                  'Xbb/Xcc/Xqq = H→bb/cc/qq labels (17/18/20); top = bWqq (0–1); W = W(qq) from top (10–11) plus '
                  'X→qq/cs with 65 < m_gen < 95 GeV. Scores: probX/(probX+probQCD) for X; probWithMassTop/WvsQCD for top/W. '
                  '">N" means no QCD jet passes.', '']
            rows = []
            for t, r0 in val['fp32']['roc'].items():
                row = [t, '%d/%d' % (r0['n_sig'], r0['n_bkg']), '%.5f' % r0['auc']]
                for m in mods:
                    rm = val['models'][m]['physics']['roc'][t]
                    row.append('%.5f (%+.1e)' % (rm['auc'], rm['auc'] - r0['auc']))
                for e in SIG_EFFS:
                    k = 'rej@%g' % e
                    row.append('%.1f' % r0[k] if np.isfinite(r0[k]) else '>%d' % r0['n_bkg'])
                    for m in mods:
                        rv, dv = val['models'][m]['physics']['roc'][t][k], val['models'][m]['drej'][t][k]
                        row.append('%.1f (%+.1f%%)' % (rv, 100 * dv) if dv is not None else
                                   ('%.1f' % rv if np.isfinite(rv) else '>%d' % r0['n_bkg']))
                rows.append(row)
            hdr = ['tagger', 'n sig/bkg', 'AUC FP32'] + ['AUC %s' % m for m in mods]
            for e in SIG_EFFS:
                hdr += ['rej@ε_S=%g FP32' % e] + ['%s' % m for m in mods]
            L += [md_table(hdr, rows), '',
                  'Rejection changes of 3–4% are at the statistical floor of this set: where they are quoted, only '
                  'about 50–80 QCD jets pass. FP16, whose per-jet changes are about 10× smaller than INT8\'s, moves '
                  'Xcc rejection at ε_S=0.5 by the same −3.6%.', '']
            L += ['**Mass regression.** Response = m_reg / m_true, where m_reg = massCorr × fj_mass and m_true comes from '
                  'the training targets. Resolution = half the 16–84% width / median. The QCD rows are informational '
                  '(broad responses) and are not used in the agreement test.', '']
            rows = []
            for k, r0 in val['fp32']['mass'].items():
                row = [k, r0['n'], '%.4f' % r0['median'], '%.4f' % r0['resolution']]
                for m in mods:
                    rm = val['models'][m]['physics']['mass'][k]
                    row += ['%.4f' % rm['median'], '%.4f (%+.1f%%)' % (rm['resolution'], 100 * val['models'][m]['dmass'][k]['resolution_rel'])]
                rows.append(row)
            hdr = ['regression | category', 'n', 'median FP32', 'resolution FP32'] + sum([['median %s' % m, 'resolution %s' % m] for m in mods], [])
            L += [md_table(hdr, rows), '']
        for m, v in val['models'].items():
            if 'error' in v:
                L += ['`%s` could not be run on the CPU EP here: %s' % (m, v['error']), '']
    if bench:
        L += ['## 5. Performance', '', 'ONNX Runtime %s on %s. Available EPs: %s.' % (
            bench['ort'], bench['cpu'], ', '.join(bench['available_eps'])), '']
        if bench['skipped_eps']:
            L += ['Not run (no GPU on this machine): %s. Run `quantize_gloparts.py bench --providers cuda tensorrt` on a GPU node.' % ', '.join(bench['skipped_eps']), '']
        rows = collections.OrderedDict()
        shown = [r for r in bench['rows'] if r['ep'] != 'cpu' or r['threads'] in args.report_threads]
        if len(shown) < len(bench['rows']):
            L += ['CPU rows are shown for %s thread(s). Runs with all 18 cores (6 performance + 12 efficiency) gave erratic '
                  'timings on this shared laptop (p90 up to 4× the median); they are kept in `work/results.json`.' %
                  ' and '.join(map(str, args.report_threads)), '']
        for r in shown:
            key = (r['ep'], r['lengths'], r['threads'], r['batch'])
            rows.setdefault(key, {})[r['model']] = r
        pref = ['model.onnx', 'model_int8.onnx', 'model_int8_conservative.onnx', 'model_fp16.onnx']
        models = sorted({r['model'] for r in bench['rows']}, key=lambda m: pref.index(m) if m in pref else 99)
        out, spd = [], []
        for (ep, lm, thr, b), d in rows.items():
            row = [ep, lm, thr, b]
            for m in models:
                r = d.get(m)
                row.append('-' if r is None else '%.2f / %.0f' % (r['median_ms'], r['jets_per_s']))
            if 'model.onnx' in d and 'model_int8.onnx' in d:
                spd.append(d['model.onnx']['median_ms'] / d['model_int8.onnx']['median_ms'])
                row.append('%.2f×' % spd[-1])
            else:
                row.append('-')
            out.append(row)
        Ls = {r['lengths']: '/'.join(str(v) for v in r['L'].values()) for r in bench['rows']}
        L.append('FP32 and INT8 sessions are timed in interleaved rounds for each configuration, so background load '
                 'and thermal drift hit both equally. Absolute numbers still vary by about ±10% between runs on this '
                 'shared laptop (more at max length and batch 64); the p50 INT8/FP32 ratios reproduced within a few '
                 'percent across two runs.')
        L.append('Median latency per batch [ms] / throughput [jets/s]. "max" pads every jet to the maximum '
                 'cpf/npf/sv lengths (%s); "p50" uses the median held-out multiplicity (%s), clipped to '
                 '[min_length, max_length].' % (Ls.get('max', '-'), Ls.get('p50', '-')))
        L += ['', md_table(['EP', 'lengths', 'threads', 'batch'] + models + ['INT8 speed-up'], out), '']
        pi = ins.get('profile_int8') if ins else None
        if pi:
            pf = {(p['batch'], p['threads']): p for p in ins.get('profile', [])}
            hdr = []
            for p in pi:
                hdr += ['FP32 b%d/%dt' % (p['batch'], p['threads']), 'INT8 b%d/%dt' % (p['batch'], p['threads'])]
            ops = []
            for p in pi + list(pf.values()):
                ops += [o for o in list(p['by_op'])[:8] if o not in ops]
            rows = []
            for o in ops:
                row = [o]
                for p in pi:
                    f = pf.get((p['batch'], p['threads']))
                    row += ['%.1f' % (f['by_op'].get(o, 0) * f['ms_per_batch']) if f else '-', '%.1f' % (p['by_op'].get(o, 0) * p['ms_per_batch'])]
                rows.append(row)
            rows.append(['**wall time per batch**'] + sum([['%.1f' % pf[(p['batch'], p['threads'])]['wall_ms_per_batch'] if (p['batch'], p['threads']) in pf else '-',
                                                              '%.1f' % p['wall_ms_per_batch']] for p in pi], []))
            gem = ('MatMul', 'QLinearMatMul', 'MatMulIntegerToFloat', 'QuantizeLinear', 'DequantizeLinear', 'DynamicQuantizeLinear')
            cmp_ = []
            for p in pi:
                f = pf.get((p['batch'], p['threads']))
                if f:
                    cmp_.append('%.1f ms (INT8) vs %.1f ms (FP32) at batch %d / %d thread(s)' % (
                        sum(p['by_op'].get(o, 0) for o in gem) * p['ms_per_batch'],
                        sum(f['by_op'].get(o, 0) for o in gem) * f['ms_per_batch'], p['batch'], p['threads']))
            L += ['Kernel time by op type [ms per batch, max-length inputs], FP32 vs INT8 (profiled back to back). The ops '
                  'left in FP32 cost the same in both models. All MatMul work, including the INT8 QLinearMatMul, the '
                  'remaining FP32 MatMuls and Q/DQ, takes %s. On this CPU the FP32 GEMMs run on the SME2 matrix units '
                  '(KleidiAI kernels in MLAS), while the S8S8 integer GEMMs use NEON SDOT. With the pair-embedding '
                  'Conv/GELU (about 30%%) and LayerNorm unquantized by design, INT8 cannot win on this CPU. Other '
                  'hardware is estimated below.' % '; '.join(cmp_),
                  '', md_table(['op type'] + hdr, rows), '']
            ce = int8_ceiling(ins)
            if ce:
                k = ce[0]['k']
                L += ['**Other hardware (estimate, not measured).** INT8 speeds up only the quantized MatMuls. Their FP32 '
                      'time is the FP32 MatMul time minus the MatMul time left in the INT8 model (attention QKᵀ/PV and '
                      'the FP32 fallback layers run in both). If they are a fraction f of the FP32 time and INT8 makes '
                      'them k times faster with free Q/DQ, the end-to-end speed-up is at most 1 / ((1 − f) + f/k):', '',
                      md_table(['profile (max-length inputs)', 'quantized MatMuls, FP32 [ms]', 'f (share of FP32 wall time)',
                                'INT8 cost here (QLinearMatMul + Q/DQ) [ms]', 'ceiling, k = ∞', 'k = %g' % k],
                               [['batch %d / %d thread(s)' % (c['batch'], c['threads']), '%.1f' % c['q_fp32'],
                                 '%.1f%%' % (100 * c['share']), '%.1f (%.1f× the FP32 time)' % (c['q_int8'], c['q_int8'] / c['q_fp32']),
                                 '%.2f×' % c['ceiling'], '%.2f×' % c['ceiling_k']] for c in ce]), '',
                      'CMSSW evaluates a few jets per event on one thread per stream, which is the batch-1 row and the '
                      'lowest ceiling. These shares are measured where the FP32 GEMMs are unusually fast (SME2). On CPUs '
                      'without FP32 matrix units f is larger and so is the ceiling: f = 40%% and k = 3 would give %.2f×.' % (
                          1 / (0.6 + 0.4 / 3)), '',
                      md_table(['hardware', 'INT8 GEMM path in ONNX Runtime', 'expected for model_int8.onnx'], [
                          ['Apple M4/M5 (%s here)' % bench['cpu'], 'FP32 on SME2 (KleidiAI), INT8 on NEON SDOT',
                           'slower: measured %.2f–%.2f× FP32 speed' % (min(spd), max(spd)) if spd else 'slower'],
                          ['Apple M1–M3; ARM servers without SME (Graviton 3/4, Grace)', 'INT8 SDOT/I8MM vs FP32 NEON FMA',
                           'INT8 GEMMs faster than FP32; small end-to-end gain likely'],
                          ['x86 without VNNI (AMD Zen 2/3; Intel Skylake-SP and older)', 'VPMADDUBSW, 16-bit intermediate sums',
                           'little or no gain; the 16-bit sums can saturate (ORT docs warn of accuracy loss), so re-run `validate`'],
                          ['x86 with AVX-512 VNNI or AVX-VNNI (Intel Cascade Lake, Ice Lake, Alder Lake and later; AMD Zen 4/5)',
                           'VPDPBUSD', 'most likely CPU gain, mainly at large batch'],
                          ['x86 with AMX (Intel Sapphire Rapids and later)', 'AMX-INT8 tiles; FP32 GEMMs stay on AVX-512',
                           'largest GEMM speed-up, still capped by f'],
                          ['NVIDIA GPU, CUDA EP', 'none for QDQ models: Q/DQ kernels plus FP32 MatMul (ORT runs INT8 on GPU '
                           'through TensorRT)', 'slower than FP32; use model_fp16.onnx'],
                          ['NVIDIA GPU, TensorRT EP', 'INT8 tensor cores (explicit QDQ)',
                           'compare with TensorRT FP16, not FP32: modest gain at large batch, little at a few jets per event'],
                      ]), '',
                      'The INT8 file is still 2.5× smaller than FP32, which can matter on its own. For CPU deployment, '
                      'keep FP32 unless a benchmark on the target nodes shows a gain; on GPU, use FP16, and INT8 with '
                      'TensorRT only if FP16 is not fast enough. To check a node: `lscpu | grep -o '
                      '\'avx512_vnni\\|avx_vnni\\|amx_int8\' | sort -u`, then `quantize_gloparts.py bench --providers cpu '
                      'cuda tensorrt`. Without `work/test.npz` the bench uses synthetic max-length jets, so the p50 rows '
                      'repeat the max rows.', '']
        L += [md_table(['file', 'size [MB]'], [(k, '%.1f' % (v / 1e6)) for k, v in sizes.items()]), '']
    if f16:
        L += ['## 6. FP16 model', '', 'Made with `onnxconverter_common.float16` and `keep_io_types=True`. Softmax and Log '
              'stay in FP32 by op type, and %d LayerNorm nodes stay in FP32 by name. %s' % (
                  f16['layernorm_nodes'],
                  'The %d pair-feature nodes also stay in FP32: the pair features need E², which overflows FP16 above 256 GeV.' % f16['pair_feature_nodes_fp32']
                  if f16['pair_feature_nodes_fp32'] else '') + (
                  ' The %d output-head nodes (head Gemms, Softmax, probWithMass ratios) stay in FP32 too. Without that, '
                  '14 of 66k jets (leptonic tops, H→μμ) change a probWithMass…vsQCD output by more than 0.5, because '
                  'both small probabilities underflow in FP16.' % f16['head_nodes_fp32'] if f16.get('head_nodes_fp32') else ''), '']
    L += ['## 7. Notes', '']
    notes = []
    if ins:
        notes.append('**Which model this is.** `model.onnx` has %d particle-attention blocks plus %d class-attention '
                     'blocks (12 attention blocks in total), a 2048-wide classifier with %s outputs, and an outer '
                     '259→256→256→28 head that also takes `jet_features`. That matches the "final model" in '
                     '`cmd_stage3.md` (24.10.12): the v3beta4.1 backbone (`-o num_layers 10`) plus the nonMD head '
                     'fine-tuned with `scripts/aux/train_GloParT_v3beta4_nonMD.sh`.' % (
                         ins['particle_blocks'], ins['class_blocks'],
                         next((str(v[0]) for k, v in ins.get('gemm_shapes', {}).items() if k.startswith('/main/part/fc/fc.1')), '?')))
    if data:
        notes.append('**Data config.** The backbone yaml (`%s`) has no `jet_features`. That group (`fj_pt_log`, '
                     '`fj_mass_log`, `fj_eta`) and its two `new_variables` come from the head\'s fine-tune yaml '
                     '(`%s`). The nine particle input groups are identical in both yamls. `fj_gen_pid` and '
                     '`fj_gendau1_pid` are missing from the v8 ntuples and are zero-filled, as weaver\'s '
                     '`fileio._read_root` used to do. They only enter label definitions.' % (
                         data['data_config'], data.get('finetune_data_config', '-')))
    notes.append('**quant_pre_process** runs with `skip_symbolic_shape=True`. Symbolic shape inference asserts on a '
                 'runtime-shaped Reshape in the exported graph. Run after constant folding, it mis-merges the shapes '
                 'of the two squeeze-if-dim-is-1 `If` nodes and writes an unloadable model. The pre-processed FP32 '
                 'model reproduces `model.onnx` bit for bit.')
    notes.append('**Two onnxruntime 1.32 quirks.** (1) `MatMulConstBOnly` is ignored in QDQ format (only the '
                 'QOperator quantizer reads it), so the 28 attention QKᵀ/PV MatMuls are excluded by name unless '
                 'requested. (2) With `CalibMaxIntermediateOutputs`, the MinMax calibrator drops buffered batches '
                 'without merging their ranges, and the histogram calibrators stack all batches with `np.asarray`. '
                 'That fails for multiplicity-trimmed batches. Calibration therefore uses `CalibStridedMinMax=1`: one '
                 '`collect_data` call per batch, with ranges and histograms merged across calls, for all three methods.')
    notes.append('**SmoothQuant** is implemented in the script. ORT\'s `extra_options={"SmoothQuant": True}` imports '
                 '`neural_compressor.adaptor.ox_utils`, which only exists in neural-compressor 2.x, and that pins numpy '
                 '1.26 (incompatible with this environment). The scales are folded exactly into the LayerNorm '
                 'gamma/beta (qkv, fc1, fc1_g) and into the fc1 columns that feed the SwiGLU product (fc2). out_proj '
                 'gets an explicit Mul. The script checks that the rewritten FP32 model reproduces the original.')
    if f16:
        notes.append('**FP16 converter fixes.** onnxconverter_common 1.16 needed three fixes to give a correct model. '
                     '(1) Small initializers shared by FP32 and FP16 nodes are duplicated per consumer first. '
                     '(2) The %d `Cast(to=FLOAT)` nodes are blocked, because the converter retypes their outputs to '
                     'FP16 without changing `to`. (3) It casts every graph input, and every output of a blocked node, to '
                     'FP16 and back before the next blocked node. That rounds the 4-vector inputs and every tensor inside '
                     'LayerNorm and the pair features to FP16. The script removes %d such round-trip Casts afterwards. '
                     'Without (3), the mean |Δp| is about 0.03.' % (f16.get('cast_to_float_nodes', 0), f16.get('casts_removed', 0)))
    notes.append('**TensorRT compatibility.** The INT8 model uses only standard ONNX QuantizeLinear/DequantizeLinear '
                 'with zero point 0 (symmetric S8 activations and weights) and per-channel weight scales on the '
                 'output-channel axis. That is the explicit-quantization form TensorRT consumes. It was not run on a '
                 'GPU here.')
    L += ['- ' + n for n in notes] + ['']
    L += ['## 8. Reproduce', '', '```bash', 'cd quant',
          'uv venv --python 3.12 .venv && VIRTUAL_ENV=$PWD/.venv uv pip install onnx onnxruntime onnxconverter-common '
          'numpy scipy scikit-learn pandas uproot awkward vector pyyaml tqdm lz4 xxhash numba torch xrootd fsspec-xrootd',
          '.venv/bin/python fetch_gloparts_data.py          # 16 dnnTuples from EOS (needs a CERN Kerberos ticket)',
          '.venv/bin/python quantize_gloparts.py all          # about 1 h on an M5 Max; trials are cached in work/',
          '# on a GPU node with onnxruntime-gpu (TensorRT EP):',
          'python quantize_gloparts.py bench --providers cuda tensorrt', '```', '']
    with open(args.report, 'w') as f:
        f.write('\n'.join(L) + '\n')
    log('wrote', args.report)


def cmd_all(args):
    if not os.path.exists(os.path.join(args.work_dir, 'test.npz')) or args.remake_data:
        cmd_make_data(args)
    cmd_inspect(args)
    cmd_search(args)
    cmd_fp16(args)
    cmd_validate(args)
    cmd_bench(args)
    cmd_report(args)


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(add_help=False)  # options shared by every subcommand
    ap.add_argument('--model', default=os.path.join(HERE, 'GloParT_v3', 'model.onnx'))
    ap.add_argument('--preprocess-json', default=os.path.join(HERE, 'GloParT_v3', 'preprocess.json'))
    ap.add_argument('--data-config', default=os.path.join(HERE, '..', 'weaver', 'data_new', 'inclv10',
                                                         'ak8_MD_inclv10beta4_ul_manual.yaml'),
                    help='backbone training config (${config} of scripts/train_GloParT_v3beta4.sh)')
    ap.add_argument('--finetune-data-config', default=os.path.join(
        HERE, '..', 'weaver', 'data_new', 'inclv10_aux', 'ak8_MD_inclv10_nonmd_witheta_manual.yaml'),
        help='config of the nonMD head fine-tune (scripts/aux/train_GloParT_v3beta4_nonMD.sh); '
             'supplies input groups missing from --data-config (jet_features)')
    ap.add_argument('--weaver-dir', default=os.path.join(HERE, '..', 'weaver'))
    ap.add_argument('--data-dir', default=os.path.join(HERE, 'data'), help='output of fetch_gloparts_data.py')
    ap.add_argument('--work-dir', default=os.path.join(HERE, 'work'))
    ap.add_argument('--out-dir', default=os.path.join(HERE, 'GloParT_v3'))
    ap.add_argument('--report', default=os.path.join(HERE, 'quantization_report.md'))
    ap.add_argument('--threads', type=int, default=0, help='intra-op threads for calibration/validation (0 = ORT default)')
    ap.add_argument('--seed', type=int, default=42)
    # data
    ap.add_argument('--calib-jets', type=int, default=2000)
    ap.add_argument('--calib-sig-frac', type=float, default=0.6, help='fraction of calibration jets from signal samples')
    ap.add_argument('--calib-range', type=float, nargs=2, default=(0.0, 0.1), help='entry fraction for calibration')
    ap.add_argument('--test-range', type=float, nargs=2, default=(0.8, 1.0), help='entry fraction for held-out jets')
    ap.add_argument('--test-jets-sig', type=int, default=6000, help='held-out jets per signal sample')
    ap.add_argument('--test-jets-qcd', type=int, default=3000, help='held-out jets per QCD pT bin')
    ap.add_argument('--remake-data', action='store_true')
    # quantization
    ap.add_argument('--calib-batch', type=int, default=32)
    ap.add_argument('--calib-stride', type=int, default=1, help='batches per calibrator collect_data call (CalibStridedMinMax)')
    ap.add_argument('--percentile', type=float, default=99.999)
    ap.add_argument('--methods', nargs='+', default=list(CALIB_METHODS), choices=CALIB_METHODS)
    ap.add_argument('--exclude', nargs='*', help='extra node names to keep in FP32')
    ap.add_argument('--quantize-heads', action='store_true', help='also quantize the output-head Gemms')
    ap.add_argument('--try-act-matmul', action=argparse.BooleanOptionalAction, default=True,
                    help='also try quantizing the attention QK^T/PV MatMuls (one extra variant)')
    ap.add_argument('--no-smoothquant', action='store_true')
    ap.add_argument('--sq-alphas', type=float, nargs='+', default=[0.5, 0.8])
    ap.add_argument('--sq-all-methods', action=argparse.BooleanOptionalAction, default=True,
                    help='try SmoothQuant with every calibration method (else only the best one)')
    ap.add_argument('--fallback-schedule', type=int, nargs='+', default=[2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48, 67])
    ap.add_argument('--fallback-orders', nargs='+', default=['sqnr', 'sensitivity'], choices=['sqnr', 'sensitivity'],
                    help='orders in which MatMuls are moved back to FP32')
    ap.add_argument('--fallback-continue', type=int, default=2,
                    help='schedule points evaluated after the first agreeing one (trend/margin; not chosen)')
    ap.add_argument('--sens-jets', type=int, default=2048, help='held-out jets for the single-layer sensitivity scan')
    ap.add_argument('--no-resume', action='store_true', help='recompute search trials even if cached in work/int8')
    ap.add_argument('--debug-jets', type=int, default=128, help='calibration jets used by qdq_loss_debug (memory heavy)')
    ap.add_argument('--quick-sig', type=int, default=1500, help='held-out jets per signal class used to score variants in search')
    ap.add_argument('--quick-qcd', type=int, default=6000, help='held-out QCD jets (spread over the pT bins) used in search')
    ap.add_argument('--eval-batch', type=int, default=128)
    # agreement tolerances
    ap.add_argument('--max-dauc', type=float, default=1e-3, help='|change of ROC AUC| per tagger')
    ap.add_argument('--max-drej', type=float, default=0.05,
                    help='relative change of 1/eps_B at eps_S = 0.3, 0.5 (where >= %d FP32 bkg jets pass)' % MIN_BKG_PASS)
    ap.add_argument('--max-dres', type=float, default=0.03, help='relative change of the mass resolution (signal categories)')
    ap.add_argument('--max-dmedian', type=float, default=0.005, help='absolute change of the mass-response median (signal)')
    # fp16
    ap.add_argument('--fp16-pair-features', action='store_true', help='convert the pair-feature math to FP16 too (unsafe)')
    ap.add_argument('--fp16-heads', action='store_true', help='convert the output heads / post-softmax ratios to FP16 too')
    # bench / profile
    ap.add_argument('--providers', nargs='+', default=['cpu', 'cuda', 'tensorrt'])
    ap.add_argument('--bench-threads', type=int, nargs='+', default=[1, 6])
    ap.add_argument('--batches', type=int, nargs='+', default=[1, 4, 64])
    ap.add_argument('--length-modes', nargs='+', default=['max', 'p50'], choices=['max', 'p50'])
    ap.add_argument('--bench-seconds', type=float, default=3.0)
    ap.add_argument('--min-iters', type=int, default=10)
    ap.add_argument('--bench-rounds', type=int, default=4, help='interleaved measurement rounds per model and config')
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--bench-fp16-cpu', action='store_true', help='also time the FP16 model on the CPU EP')
    ap.add_argument('--report-threads', type=int, nargs='+', default=[1, 6], help='CPU thread counts shown in the report')
    ap.add_argument('--profile-configs', type=lambda s: tuple(map(int, s.split('x'))), nargs='+',
                    default=[(1, 1), (64, 6)], help='batchxthreads for the CPU-EP profile, e.g. 1x1 64x6')

    top = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = top.add_subparsers(dest='cmd', required=True)
    helps = {'inspect': 'op census + CPU-EP profile', 'make-data': 'build calibration/held-out npz with weaver',
             'quantize': 'make one INT8 model', 'debug': 'rank INT8 MatMuls by SQNR', 'search': 'find the INT8 model',
             'fp16': 'make the FP16 model', 'validate': 'compare models with FP32', 'bench': 'latency/throughput',
             'report': 'write the markdown report', 'all': 'run everything'}
    for name, h in helps.items():
        sp = sub.add_parser(name, parents=[ap], help=h, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        if name in ('validate', 'bench'):
            sp.add_argument('--models', nargs='*', help='models to compare/time (default: FP32, INT8, FP16 in --out-dir)')
        if name in ('fp16', 'quantize'):
            sp.add_argument('--output')
        if name == 'quantize':
            sp.add_argument('--calib-method', default='minmax', choices=CALIB_METHODS)
            sp.add_argument('--smoothquant', action='store_true')
            sp.add_argument('--sq-alpha', type=float, default=0.5)
            sp.add_argument('--act-matmul', action='store_true', help='quantize the activation x activation MatMuls too')
        if name == 'debug':
            sp.add_argument('--int8-model', required=True)
            sp.add_argument('--float-model', help='FP32 graph the INT8 model was made from (default: preprocessed model)')
            sp.add_argument('--top', type=int, default=20)

    args = top.parse_args()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    {'inspect': cmd_inspect, 'make-data': cmd_make_data, 'quantize': cmd_quantize, 'debug': cmd_debug,
     'search': cmd_search, 'fp16': cmd_fp16, 'validate': cmd_validate, 'bench': cmd_bench,
     'report': cmd_report, 'all': cmd_all}[args.cmd](args)


if __name__ == '__main__':
    main()
