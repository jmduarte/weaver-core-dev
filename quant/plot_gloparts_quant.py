#!/usr/bin/env python3
"""CMS-style (mplhep) comparison of the GloParT v3 FP32 model with its quantized versions, following the
layout of the GloParT DP note (CMS-DP-2026/104) and the HH4b plotter
(LPC-HH/HH4b src/HH4b/boosted/plotter_240919_stage3_v10_snippet.ipynb):

  * ROC curves (background vs signal efficiency, log scale) for the mass-decorrelated H->bb/cc/qq, hadronic W
    and H->WW(4q) taggers and the fine-tuned (with-mass) t/W/Z taggers, in two jet-pT ranges, with a ratio
    panel eps_B(model) / eps_B(FP32);
  * mass regression ("generic" = massCorrGeneric * m_jet, "2-prong" = massCorrX2p * m_jet) for jets in the top
    30% of the corresponding tagger, with m_peak (Gaussian KDE), FWHM and the fraction within the peak window.

Inputs are built with weaver exactly as in quantize_gloparts.py (same data config), from any dnnTuple files:
by default the files fetched by fetch_gloparts_data.py, entries [0.8, 1) (never used in training). Model outputs
are cached in work/plot/, so re-styling does not re-run inference.

  .venv/bin/python plot_gloparts_quant.py                    # default models in GloParT_v3/, plots in plots/
  .venv/bin/python plot_gloparts_quant.py --files higlo='/path/infer/GluGluToBulkGraviton*RatioMGMH-8*/*.root' \\
        qcd='/path/infer/QCD_Pt_*/*.root' --range 0 1 --gen-mass 125   # fixed-mass test samples, as in the DP note
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import quantize_gloparts as qg  # noqa: E402

DEFAULT_MODELS = [
    ('GloParT v3 (FP32)', 'GloParT_v3/model.onnx'),
    ('GloParT v3 INT8', 'GloParT_v3/model_int8.onnx'),
    ('GloParT v3 INT8 (conservative)', 'GloParT_v3/model_int8_conservative.onnx'),
    ('GloParT v3 FP16', 'GloParT_v3/model_fp16.onnx'),
]
STYLES = [  # FP32 first; the rest follow the DP-note look (thin coloured lines, distinct dashes)
    dict(color='#832db6', ls='-', lw=2.0),
    dict(color='#bd1f01', ls='--', lw=2.0),
    dict(color='#ffa90e', ls='-.', lw=2.0),
    dict(color='#3f90da', ls=':', lw=2.4),
    dict(color='#94a4a2', ls=(0, (5, 1, 1, 1)), lw=2.0),
]
PT_HIGGS = [(400, 600), (600, 1000), (1000, 1500)]  # DP note: 400-600 and 1000-1500; 600-1000 added (statistics)
PT_TOP = [(400, 600), (600, 1000)]


# ----------------------------------------------------------------------------------------------
# truth definitions and discriminants (GloParT v3 fj_label numbering, see the beta4 yaml)
# ----------------------------------------------------------------------------------------------
def lab_in(m, *labels):
    return np.isin(m['fj_label'], labels)


def lab_range(m, lo, hi):
    return (m['fj_label'] >= lo) & (m['fj_label'] < hi)


def is_qcd(m):
    return lab_range(m, 309, 314)


def w_like(m):
    """Hadronic W: W(qq) from top decays plus X->qq/cs resonances with a W-like generated mass."""
    return lab_range(m, 10, 12) | (lab_in(m, 20, 23) & (m['fj_gen_mass'] > 65) & (m['fj_gen_mass'] < 95))


def z_like(m):
    """Hadronic Z proxy: X->bb/cc/ss/qq resonances with 80 < m_gen < 100 GeV."""
    return lab_in(m, 17, 18, 19, 20) & (m['fj_gen_mass'] > 80) & (m['fj_gen_mass'] < 100)


def relevant_signal(m):
    """Jets that enter some ROC or mass plot as signal (inference is only run on these and on QCD)."""
    return lab_in(m, 17, 18, 19, 20) | lab_range(m, 30, 33) | lab_range(m, 0, 2) | w_like(m) | z_like(m)


def make_defs(idx):
    def P(o, *names):
        return sum(o[:, idx[n]] for n in names)

    def md(*names):  # D = sum p_S / (sum p_S + p_QCD), the DP-note discriminant
        return lambda o: P(o, *names) / np.maximum(P(o, *names) + o[:, idx['probQCD']], 1e-20)

    def node(name):
        return lambda o: o[:, idx[name]]

    taggers = {
        'Xbb': dict(title=r'H$\rightarrow$b$\bar{\rm b}$ vs QCD', truth=lambda m: lab_in(m, 17), score=md('probXbb'),
                    msd=(60, 150), pt=PT_HIGGS, short='XbbvsQCD'),
        'Xcc': dict(title=r'H$\rightarrow$c$\bar{\rm c}$ vs QCD', truth=lambda m: lab_in(m, 18), score=md('probXcc'),
                    msd=(60, 150), pt=PT_HIGGS, short='XccvsQCD'),
        'Xqq': dict(title=r'H$\rightarrow$q$\bar{\rm q}$ vs QCD', truth=lambda m: lab_in(m, 19, 20), score=md('probXqq'),
                    msd=(60, 150), pt=PT_HIGGS, short='XqqvsQCD'),
        'W': dict(title='Hadronic W vs QCD', truth=w_like, score=md('probXcs', 'probXqq'),
                  msd=(50, 140), pt=PT_HIGGS, short='WvsQCD'),
        'HWW': dict(title=r'H$\rightarrow$WW 4q vs QCD', truth=lambda m: lab_range(m, 30, 33),
                    score=md('probXWW4q', 'probXWW3q'), msd=(60, 150), pt=PT_HIGGS, short='XWWvsQCD'),
        'Top': dict(title='Hadronic t vs QCD', truth=lambda m: lab_range(m, 0, 2), score=md('probTopbWqq', 'probTopbWq'),
                    msd=(90, 250), pt=PT_TOP, short='TopvsQCD'),
        'TopFT': dict(title='Hadronic t vs QCD (f.t. w/mass)', truth=lambda m: lab_range(m, 0, 2),
                      score=node('probWithMassTopvsQCD'), msd=(90, 250), pt=PT_TOP, short='TopvsQCD f.t.'),
        'WFT': dict(title='Hadronic W vs QCD (f.t. w/mass)', truth=w_like, score=node('probWithMassWvsQCD'),
                    msd=(50, 140), pt=PT_HIGGS, short='WvsQCD f.t.'),
        'ZFT': dict(title='Hadronic Z-like vs QCD (f.t. w/mass)', truth=z_like, score=node('probWithMassZvsQCD'),
                    msd=(50, 140), pt=PT_HIGGS, short='ZvsQCD f.t.'),
    }
    # mass-regression categories: (title, truth, tagger used for the eps_sig selection, pT ranges)
    mass_cats = {
        'Hbb': (r'H$\rightarrow$b$\bar{\rm b}$', taggers['Xbb']['truth'], 'Xbb', PT_HIGGS),
        'Hcc': (r'H$\rightarrow$c$\bar{\rm c}$', taggers['Xcc']['truth'], 'Xcc', PT_HIGGS),
        'Hqq': (r'H$\rightarrow$q$\bar{\rm q}$', taggers['Xqq']['truth'], 'Xqq', PT_HIGGS),
        'HWW': (r'Fully-hadronic H$\rightarrow$WW', taggers['HWW']['truth'], 'HWW', PT_HIGGS),
        'Top': ('Hadronic t', taggers['Top']['truth'], 'Top', PT_TOP),
        'W': ('Hadronic W', w_like, 'W', PT_HIGGS),
    }
    regressions = {'generic': ('massCorrGeneric', 'generic'), '2prong': ('massCorrX2p', '2-prong')}
    return taggers, mass_cats, regressions


# ----------------------------------------------------------------------------------------------
# data and model outputs
# ----------------------------------------------------------------------------------------------
META = qg.OBSERVERS + ['target_res_mass_factor', 'target_parts_mass_factor']


def file_sets(args):
    if args.files:
        sets = {}
        for spec in args.files:
            tag, pattern = spec.split('=', 1)
            sets.setdefault(tag, []).extend(sorted(glob.glob(os.path.expanduser(pattern))))
        empty = [t for t, f in sets.items() if not f]
        if empty:
            sys.exit('no files match for: %s' % empty)
        return sets
    manifest = json.load(open(os.path.join(args.data_dir, 'manifest.json')))
    return {tag: [os.path.join(args.data_dir, r) for r in rels] for tag, rels in manifest.items()}


def load_data(args, pjson):
    sets = file_sets(args)
    key = hashlib.md5(json.dumps([sets, args.range, args.pt_min, args.pt_max, args.max_jets, args.keep_all]).encode()
                      ).hexdigest()[:10]
    path = os.path.join(args.cache_dir, 'plotdata_%s.npz' % key)
    if os.path.exists(path) and not args.rebuild:
        qg.log('using cached inputs', path)
        return qg.load_npz(path), key
    dc = qg.load_data_config(args, pjson['input_names'])
    out = {k: [] for k in pjson['input_names'] + META + ['tag']}
    tags = list(sets)
    rng = np.random.default_rng(1)
    for i, (tag, files) in enumerate(sets.items()):
        qg.log('reading %-14s %d file(s), entries %s' % (tag, len(files), tuple(args.range)))
        t = qg.read_sample(dc, files, tuple(args.range))
        if t is None:
            continue
        m = {k: np.asarray(t[k]) for k in ('fj_label', 'fj_gen_mass', 'fj_sdmass')}
        useful = relevant_signal(m) | (is_qcd(m) & (m['fj_sdmass'] > 50) & (m['fj_sdmass'] < 250))
        keep = np.flatnonzero((np.abs(t['fj_eta']) < 2.4) & (t['fj_pt'] > args.pt_min) & (t['fj_pt'] < args.pt_max)
                              & (useful | args.keep_all))
        if args.max_jets and len(keep) > args.max_jets:
            keep = np.sort(rng.choice(keep, args.max_jets, replace=False))
        qg.log('   %d jets kept (|eta| < 2.4, %g < pT < %g GeV)' % (len(keep), args.pt_min, args.pt_max))
        for k in pjson['input_names']:
            out[k].append(t['_' + k][keep].astype(np.float32))
        for k in META:
            out[k].append(np.asarray(t[k])[keep])
        out['tag'].append(np.full(len(keep), i, dtype=np.int16))
    data = {k: np.concatenate(v) for k, v in out.items()}
    data['tag_names'] = np.array(tags)
    os.makedirs(args.cache_dir, exist_ok=True)
    np.savez(path, **data)
    return data, key


def model_outputs(args, pjson, data, data_key, path):
    h = hashlib.md5(open(path, 'rb').read()).hexdigest()[:10]
    cache = os.path.join(args.cache_dir, 'out_%s_%s.npy' % (data_key, h))
    if os.path.exists(cache) and not args.rebuild:
        return np.load(cache)
    b = qg.Batcher(data, pjson, args.batch)
    out, dt = qg.run_model(qg.make_session(path, threads=args.threads), b)
    qg.log('   %s: %d jets in %.0fs' % (os.path.basename(path), len(out), dt))
    out = out[:, :qg.N_PHYS].copy()  # physics outputs only
    np.save(cache, out)
    return out


# ----------------------------------------------------------------------------------------------
# plotting helpers
# ----------------------------------------------------------------------------------------------
def setup_style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import mplhep as hep
    plt.style.use(hep.style.CMS)
    return plt, hep


def cms_label(hep, ax, args):
    hep.cms.label(text=args.cms_text, data=False, loc=0, rlabel=args.rlabel, ax=ax, fontsize=args.label_size)


def text_block(ax, lines, x=0.04, y=0.60, dy=0.06, first_size=21, size=17):
    for i, l in enumerate(lines):
        ax.text(x, y - i * dy - (0.012 if i else 0), l, transform=ax.transAxes, fontsize=first_size if i == 0 else size,
                fontweight='bold' if i == 0 else 'normal', va='top')


def save(fig, args, sub, name):
    d = os.path.join(args.out_dir, sub)
    os.makedirs(d, exist_ok=True)
    for ext in args.formats:
        fig.savefig(os.path.join(d, '%s.%s' % (name, ext)), bbox_inches='tight')


def kde_metrics(x, lo, hi, window):
    """Peak (Gaussian KDE, bw 0.2 as in the HH4b plotter), FWHM and fraction within peak +- window."""
    from scipy.stats import gaussian_kde
    grid = np.linspace(lo, hi, 4001)
    y = gaussian_kde(x, bw_method=0.2)(grid)
    imax = int(np.argmax(y))
    half = y[imax] / 2
    left = int(np.argmin(np.abs(y[:imax] - half))) if imax > 0 else 0
    right = int(np.argmin(np.abs(y[imax:] - half))) + imax
    peak = grid[imax]
    return peak, grid[right] - grid[left], float(np.mean(np.abs(x - peak) < window))


# ----------------------------------------------------------------------------------------------
# ROC curves
# ----------------------------------------------------------------------------------------------
def plot_roc(plt, hep, args, key, tg, pt, outs, meta, labels, summary):
    from sklearn.metrics import roc_curve, auc as auc_fn
    sel = (meta['fj_pt'] > pt[0]) & (meta['fj_pt'] < pt[1]) & (meta['fj_sdmass'] > tg['msd'][0]) & \
          (meta['fj_sdmass'] < tg['msd'][1])
    sig, bkg = sel & tg['truth'](meta), sel & is_qcd(meta)
    if sig.sum() < args.min_jets or bkg.sum() < args.min_jets:
        qg.log('skip ROC %s pT %s: %d signal / %d QCD jets' % (key, pt, sig.sum(), bkg.sum()))
        return
    m = sig | bkg
    y = sig[m]
    if args.ratio:
        fig, (ax, rax) = plt.subplots(2, 1, figsize=(10, 12.5), sharex=True,
                                      gridspec_kw=dict(height_ratios=[3.2, 1], hspace=0.06))
    else:
        fig, ax = plt.subplots(figsize=(10, 10))
        rax = None
    cms_label(hep, ax, args)
    grid = np.linspace(0.005, 1.0, 800)
    ref = None
    rows = []
    for i, (lab, o) in enumerate(zip(labels, outs)):
        st = STYLES[i % len(STYLES)]
        fpr, tpr, _ = roc_curve(y, tg['score'](o[m]))
        a = auc_fn(fpr, tpr)
        ax.plot(tpr, fpr, label=r'%s  $\bf{(AUC: %.4f)}$' % (lab, a), **st)
        effs = {}
        for level, ls, col in ((1e-2, ':', 'grey'), (1e-3, '-.', 'darkgrey')):
            e = float(np.interp(level, fpr, tpr))
            effs[level] = e
            ax.plot([e, e], [args.roc_ymin, level], ls=ls, color=col, lw=1)
        rows.append({'model': lab, 'auc': a, 'eff@1e-2': effs[1e-2], 'eff@1e-3': effs[1e-3]})
        fg = np.interp(grid, tpr, fpr)
        if ref is None:
            ref = fg
        if rax is not None:
            with np.errstate(divide='ignore', invalid='ignore'):
                rax.plot(grid, np.where(ref > 0, fg / ref, np.nan), **st)
    ax.axhline(1e-2, ls=':', color='grey', lw=1)
    ax.axhline(1e-3, ls='-.', color='darkgrey', lw=1)
    ax.set_yscale('log')
    ax.set_xlim(0, 1)
    ax.set_ylim(args.roc_ymin, 1)
    ax.set_ylabel('Background efficiency')
    ax.legend(loc='upper left', fontsize=15, labelspacing=0.5, frameon=False)
    text_block(ax, [tg['title'], r'$%d < p_{\rm T} < %d$ GeV,  $|\eta| < 2.4$' % pt,
                    r'$%d < m_{\rm SD} < %d$ GeV' % tg['msd'],
                    r'$N_{\rm sig} = %d$,  $N_{\rm QCD} = %d$' % (sig.sum(), bkg.sum())], y=0.70)
    if rax is not None:
        rax.axhline(1, color='k', lw=1)
        # shade where fewer than 10 QCD jets pass in FP32: the ratio is statistical noise there
        few = ref * bkg.sum() < 10
        if few.any():
            rax.fill_between(grid, 0, 10, where=few, color='lightgrey', alpha=0.6, lw=0, step='mid')
        rax.set_ylim(*args.ratio_range)
        rax.set_ylabel(r'$\epsilon_{\rm B}$ / $\epsilon_{\rm B}^{\rm FP32}$', fontsize=20)
        rax.set_xlabel('Signal efficiency')
    else:
        ax.set_xlabel('Signal efficiency')
    save(fig, args, 'roc', 'roc_%s_pt%d-%d' % (key, *pt))
    plt.close(fig)
    summary['roc'].append({'tagger': key, 'title': tg['title'], 'pt': pt, 'msd': tg['msd'], 'n_sig': int(sig.sum()),
                           'n_bkg': int(bkg.sum()), 'rows': rows})


# ----------------------------------------------------------------------------------------------
# mass regression
# ----------------------------------------------------------------------------------------------
def plot_mass(plt, hep, args, key, cat, reg, pt, outs, meta, labels, taggers, idx, summary):
    title, truth, tkey, _ = cat
    out_name, reg_label = reg
    gm = meta['fj_gen_mass']
    base = (meta['fj_pt'] > pt[0]) & (meta['fj_pt'] < pt[1]) & truth(meta) & (gm > 0)
    if args.gen_mass is not None:
        base &= np.abs(gm / args.gen_mass - 1) < 1e-3
    if base.sum() * args.sig_eff < args.min_jets:
        qg.log('skip mass %s pT %s: %d jets before the %d%% selection' % (key, pt, base.sum(), round(100 * args.sig_eff)))
        return
    fixed = args.gen_mass is not None
    if fixed:  # DP-note axes: m_reco in GeV around the fixed generated mass
        lo, hi, nbin = args.gen_mass * 0.56, args.gen_mass * 1.44, 50
        window = 10.0
        xlabel = r'$m_{\rm reco}$ [GeV]'
        ref_line = args.gen_mass
    else:  # variable-mass samples: response m_reco / m_gen
        lo, hi = 0.4, 1.6
        nbin = int(np.clip(base.sum() * args.sig_eff / 8, 20, 60))  # ~8 jets per bin, 20-60 bins
        window = args.resp_window
        xlabel = r'$m_{\rm reco} / m_{\rm gen}$'
        ref_line = 1.0
    if args.ratio:
        fig, (ax, rax) = plt.subplots(2, 1, figsize=(10, 12.5), sharex=True,
                                      gridspec_kw=dict(height_ratios=[3.2, 1], hspace=0.06))
    else:
        fig, ax = plt.subplots(figsize=(10, 10))
        rax = None
    cms_label(hep, ax, args)
    edges = np.linspace(lo, hi, nbin + 1)
    ref_h, rows, n_sel = None, [], []
    score_ref = taggers[tkey]['score'](outs[0])
    for i, (lab, o) in enumerate(zip(labels, outs)):
        st = STYLES[i % len(STYLES)]
        score = score_ref if args.common_selection else taggers[tkey]['score'](o)
        thr = np.quantile(score[base], 1 - args.sig_eff)
        sel = base & (score >= thr)
        x = o[sel, idx[out_name]] * meta['fj_mass'][sel]
        if not fixed:
            x = x / gm[sel]
        peak, fwhm, eps = kde_metrics(x, lo, hi, window)
        cnt, _ = np.histogram(x, bins=edges)
        norm = max(cnt.sum(), 1)
        h, e = cnt / norm, np.sqrt(cnt) / norm
        fmt = (r'$\bf{(m_{peak}=%.1f,\ FWHM=%.1f,\ \epsilon_{m_{peak}\pm10}=%.1f\%%)}$' if fixed else
               r'$\bf{(r_{peak}=%.3f,\ FWHM=%.3f,\ \epsilon_{\pm%.2f}=%.1f\%%)}$')
        vals = (peak, fwhm, 100 * eps) if fixed else (peak, fwhm, window, 100 * eps)
        hep.histplot(h, bins=edges, yerr=e, ax=ax, label=lab + '  ' + fmt % vals, histtype='step',
                     color=st['color'], ls=st['ls'], lw=st['lw'])
        rows.append({'model': lab, 'peak': float(peak), 'fwhm': float(fwhm), 'eps': eps, 'n': int(sel.sum())})
        n_sel.append(int(sel.sum()))
        if rax is not None:
            if ref_h is None:  # grey band: FP32 statistical uncertainty (the models see mostly the same jets)
                ref_h = np.where(cnt >= 5, h, np.nan)  # ratios in bins with < 5 FP32 jets are not shown
                with np.errstate(divide='ignore', invalid='ignore'):
                    band = e / ref_h
                rax.stairs(1 + np.nan_to_num(band), edges, baseline=1 - np.nan_to_num(band), fill=True,
                           color='lightgrey', alpha=0.7, label='FP32 stat. unc.')
            with np.errstate(divide='ignore', invalid='ignore'):
                r = h / ref_h
            rax.stairs(r, edges, color=st['color'], ls=st['ls'], lw=st['lw'])
    ax.axvline(ref_line, ls='--', color='grey', lw=1.5)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.9)
    ax.set_ylabel('A.U.')
    ax.legend(loc='upper left', fontsize=12.5, labelspacing=0.4, frameon=False)
    sel_txt = 'GloParT v3 %s' % taggers[tkey]['short'] + (' (FP32)' if args.common_selection else ' (each model)')
    text_block(ax, ['%s, GloParT v3 (%s)' % (title, reg_label),
                    r'$\epsilon_{\rm sig} = %d\%%$ selected by %s' % (round(100 * args.sig_eff), sel_txt),
                    r'$%d < p_{\rm T} < %d$ GeV,  $|\eta| < 2.4$' % pt,
                    (r'$m_{\rm gen} = %g$ GeV' % args.gen_mass) if fixed else r'$N_{\rm jets} = %d$' % n_sel[0]],
               y=0.74, first_size=19, size=16)
    if rax is not None:
        rax.axhline(1, color='k', lw=1)
        rax.set_ylim(*args.mass_ratio_range)
        rax.set_ylabel('Ratio to FP32', fontsize=20)
        rax.set_xlabel(xlabel)
    else:
        ax.set_xlabel(xlabel)
    save(fig, args, 'mass', 'mass_%s_%s_pt%d-%d' % (key, reg_label.replace('-', ''), *pt))
    plt.close(fig)
    summary['mass'].append({'category': key, 'title': title, 'regression': reg_label, 'pt': pt, 'fixed_mass': fixed,
                            'window': window, 'rows': rows})


def write_summary(args, summary, labels):
    L = ['# GloParT v3: FP32 vs quantized, DP-style comparison', '',
         'Plots in `%s/roc` and `%s/mass`. ROC: AUC and signal efficiency at background efficiencies of 1e-2 / 1e-3. '
         'Mass: peak / FWHM / fraction within the peak window, for jets in the top %d%% of the tagger.' % (
             os.path.relpath(args.out_dir, HERE), os.path.relpath(args.out_dir, HERE), round(100 * args.sig_eff)), '']
    hdr = '| tagger | pT [GeV] | N sig / QCD | ' + ' | '.join(labels) + ' |'
    L += ['## ROC (AUC, ε_S at ε_B = 1e-2, 1e-3)', '', hdr, '|' + '---|' * (3 + len(labels))]
    for r in summary['roc']:
        cells = ['%.4f, %.3f, %.3f' % (x['auc'], x['eff@1e-2'], x['eff@1e-3']) for x in r['rows']]
        L.append('| %s | %d–%d | %d / %d | %s |' % (r['tagger'], *r['pt'], r['n_sig'], r['n_bkg'], ' | '.join(cells)))
    L += ['', '## Mass regression (peak / FWHM / ε)', '', '| category | regression | pT [GeV] | ' +
          ' | '.join(labels) + ' |', '|' + '---|' * (3 + len(labels))]
    for r in summary['mass']:
        f = '%.1f / %.1f / %.1f%%' if r['fixed_mass'] else '%.3f / %.3f / %.1f%%'
        cells = [f % (x['peak'], x['fwhm'], 100 * x['eps']) for x in r['rows']]
        L.append('| %s | %s | %d–%d | %s |' % (r['category'], r['regression'], *r['pt'], ' | '.join(cells)))
    with open(os.path.join(args.out_dir, 'summary.md'), 'w') as fo:
        fo.write('\n'.join(L) + '\n')
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as fo:
        json.dump(summary, fo, indent=1, default=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='+', metavar='LABEL=PATH',
                    help='models to compare; the first is the reference (default: FP32, INT8, INT8 conservative, FP16)')
    ap.add_argument('--files', nargs='+', metavar='TAG=GLOB', help='dnnTuples to use (default: data/manifest.json)')
    ap.add_argument('--data-dir', default=os.path.join(HERE, 'data'))
    ap.add_argument('--range', type=float, nargs=2, default=(0.8, 1.0), help='entry fraction of each file to use')
    ap.add_argument('--pt-min', type=float, default=400)
    ap.add_argument('--pt-max', type=float, default=1500)
    ap.add_argument('--max-jets', type=int, default=0, help='max jets per sample tag (0 = all)')
    ap.add_argument('--keep-all', action='store_true',
                    help='keep every jet (default: only plotted signal classes and QCD with 50 < mSD < 250)')
    ap.add_argument('--gen-mass', type=float, help='fixed generated resonance mass (DP-note samples): plot m_reco in GeV')
    ap.add_argument('--resp-window', type=float, default=0.08, help='peak window on m_reco/m_gen (0.08 ~ 10 GeV at 125)')
    ap.add_argument('--sig-eff', type=float, default=0.30, help='tagger signal efficiency for the mass plots')
    ap.add_argument('--common-selection', action='store_true',
                    help='select the mass-plot jets with the FP32 tagger for every model (default: each its own)')
    ap.add_argument('--taggers', nargs='+', help='subset of ROC taggers to plot')
    ap.add_argument('--mass-categories', nargs='+', help='subset of mass categories to plot')
    ap.add_argument('--cms-text', default='Work in progress',
                    help='text after "CMS Simulation" ("Preliminary" only for approved results)')
    ap.add_argument('--rlabel', default='2017 (13 TeV)')
    ap.add_argument('--label-size', type=float, default=22, help='font size of the CMS header')
    ap.add_argument('--no-ratio', dest='ratio', action='store_false', help='single panel, exactly like the DP note')
    ap.add_argument('--ratio-range', type=float, nargs=2, default=(0.8, 1.2))
    ap.add_argument('--mass-ratio-range', type=float, nargs=2, default=(0.7, 1.3))
    ap.add_argument('--roc-ymin', type=float, default=1e-4)
    ap.add_argument('--min-jets', type=int, default=50)
    ap.add_argument('--formats', nargs='+', default=['pdf', 'png'])
    ap.add_argument('--out-dir', default=os.path.join(HERE, 'plots'))
    ap.add_argument('--cache-dir', default=os.path.join(HERE, 'work', 'plot'))
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--rebuild', action='store_true', help='ignore cached inputs / outputs')
    ap.add_argument('--count-only', action='store_true', help='build the inputs and print jet counts per plot, then stop')
    ap.add_argument('--preprocess-json', default=os.path.join(HERE, 'GloParT_v3', 'preprocess.json'))
    ap.add_argument('--weaver-dir', default=os.path.join(HERE, '..', 'weaver'))
    ap.add_argument('--data-config', default=os.path.join(HERE, '..', 'weaver', 'data_new', 'inclv10',
                                                         'ak8_MD_inclv10beta4_ul_manual.yaml'))
    ap.add_argument('--finetune-data-config', default=os.path.join(
        HERE, '..', 'weaver', 'data_new', 'inclv10_aux', 'ak8_MD_inclv10_nonmd_witheta_manual.yaml'))
    args = ap.parse_args()

    models = [m.split('=', 1) for m in args.models] if args.models else \
        [(l, os.path.join(HERE, p)) for l, p in DEFAULT_MODELS if os.path.exists(os.path.join(HERE, p))]
    labels = [l for l, _ in models]
    pjson = json.load(open(args.preprocess_json))
    idx = {k: i for i, k in enumerate(pjson['output_names'])}
    taggers, mass_cats, regressions = make_defs(idx)

    data, key = load_data(args, pjson)
    meta = {k: data[k] for k in META}
    for k, tg in taggers.items():
        for pt in tg['pt']:
            sel = (meta['fj_pt'] > pt[0]) & (meta['fj_pt'] < pt[1]) & (meta['fj_sdmass'] > tg['msd'][0]) & \
                  (meta['fj_sdmass'] < tg['msd'][1])
            qg.log('   %-6s pT %4d-%-4d: %6d signal, %7d QCD jets' % (k, *pt, (sel & tg['truth'](meta)).sum(),
                                                                       (sel & is_qcd(meta)).sum()))
    if args.count_only:
        return
    qg.log('%d jets; running %d models' % (len(meta['fj_label']), len(models)))
    outs = [model_outputs(args, pjson, data, key, p) for _, p in models]
    del data

    plt, hep = setup_style()
    summary = {'models': [[n, os.path.relpath(m, HERE)] for n, m in models], 'roc': [], 'mass': []}
    for k in (args.taggers or taggers):
        for pt in taggers[k]['pt']:
            plot_roc(plt, hep, args, k, taggers[k], pt, outs, meta, labels, summary)
    for k in (args.mass_categories or mass_cats):
        for rk, reg in regressions.items():
            for pt in mass_cats[k][3]:
                plot_mass(plt, hep, args, k, mass_cats[k], reg, pt, outs, meta, labels, taggers, idx, summary)
    write_summary(args, summary, labels)
    qg.log('wrote %d ROC and %d mass plots to %s' % (len(summary['roc']), len(summary['mass']), args.out_dir))


if __name__ == '__main__':
    main()
