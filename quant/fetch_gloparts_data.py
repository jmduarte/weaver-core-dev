#!/usr/bin/env python3
"""Copy the GloParT v3 dnnTuples needed for INT8 calibration / validation from CERN EOS.

One file per sample is enough: weaver trained on entries [0, 0.8) of every file
(--train-val-split 0.8), so quantize_gloparts.py calibrates on that range and
validates on the untouched [0.8, 1) range.

Works from anywhere with the XRootD python bindings (``pip install xrootd``) and a
valid CERN Kerberos ticket (``kinit <user>@CERN.CH``) or grid proxy, or on lxplus
where /eos is mounted (falls back to a plain filesystem copy).

    python fetch_gloparts_data.py --dry-run         # show what would be copied
    python fetch_gloparts_data.py                   # copy into ./data
"""
import argparse
import json
import os
import re
import shutil
import sys

EOS_SERVER = 'root://eoscms.cern.ch'
EOS_BASE = '/eos/cms/store/group/phys_jetmet/coli/dnntuples/forGloParT3'
QCD_POOL = '20230504_ak8_UL17_v8/QCD_Pt_170toInf_ptBinned_TuneCP5_13TeV_pythia8'

# tag -> directory relative to EOS_BASE (tags follow weaver/scripts/train_GloParT_v3beta4.sh)
SAMPLES = {
    'h2p': '20230504_ak8_UL17_v8/BulkGravitonToHHTo4QGluLTau_MX-600to6000_MH-15to250',
    'h2phm': '20230504_ak8_UL17_v8_ext1/BulkGravitonToHHTo4QGluLTau_MX-Var_MH-260to650',
    'hww': '20230504_ak8_UL17_v8/BulkGravitonToHHTo4W_MX-600to6000_MH-15to250_JHUVariableWMass',
    'hzz': '20230504_ak8_UL17_v8/BulkGravitonToHHTo4Z_MX-600to6000_MH-15to250_JHUVariableZMass',
    'hpm2p': '20240929_ak8_UL17_v10/DiH1OrHpm_2HDM_HpmToBC_HpmToCS_H1ToBS_HT-600to6000_MH-15to250',
    'ttbar': '20240929_ak8_UL17_v10/Spin0ToTT_VariableMass_WhadOrlep_MX-600to6000_MH-15to250',
}
QCD_BINS = ['170to300', '300to470', '470to600', '600to800', '800to1000',
            '1000to1400', '1400to1800', '1800to2400', '2400to3200', '3200toInf']
for b in QCD_BINS:
    SAMPLES['qcd' + b.lower()] = '20230504_ak8_UL17_v8/QCD_Pt_%s_TuneCP5_13TeV_pythia8' % b


def _file_index(name):
    m = re.search(r'-(\d+)\.root$', name)
    return int(m.group(1)) if m else 10**9


class Lister:
    """List / stat / copy through the local /eos mount if present, else XRootD."""

    def __init__(self, server, base):
        self.base = base
        self.local = os.path.isdir(base)
        if not self.local:
            try:
                from XRootD import client
                from XRootD.client.flags import DirListFlags
            except ImportError:
                sys.exit('XRootD python bindings not found: `pip install xrootd` (or run on lxplus).')
            self.client, self.flags = client, DirListFlags
            self.server = server
            self.fs = client.FileSystem(server)

    def ls(self, rel):
        """Return [(name, size)] for the entries of base/rel (size of the link itself for symlinks)."""
        path = self.base + '/' + rel
        if self.local:
            return [(e.name, e.stat(follow_symlinks=True).st_size) for e in os.scandir(path)]
        st, lst = self.fs.dirlist(path, self.flags.STAT, timeout=120)
        if not st.ok:
            raise RuntimeError('cannot list %s: %s' % (path, st.message.strip()))
        return [(e.name, e.statinfo.size) for e in lst]

    def url(self, rel):
        return (self.base if self.local else self.server + '/' + self.base) + '/' + rel

    def copy(self, jobs, parallel):
        """jobs: list of (rel_source, local_target)."""
        for _, tgt in jobs:
            os.makedirs(os.path.dirname(tgt), exist_ok=True)
        if self.local:
            for i, (src, tgt) in enumerate(jobs):
                print('[%d/%d] %s' % (i + 1, len(jobs), src), flush=True)
                shutil.copyfile(self.url(src), tgt + '.part')
                os.replace(tgt + '.part', tgt)
            return True
        proc = self.client.CopyProcess()
        for src, tgt in jobs:
            proc.add_job(self.url(src), os.path.abspath(tgt), force=True)
        if hasattr(proc, 'parallel'):
            proc.parallel(parallel)

        class Progress(self.client.utils.CopyProgressHandler):
            def begin(self, jobId, total, source, target):
                print('[%d/%d] %s' % (jobId, total, source.path.split('/')[-1]), flush=True)

            def end(self, jobId, results):
                st = results.get('status')
                if st is not None and not st.ok:
                    print('   FAILED: %s' % st.message.strip(), flush=True)

        st = proc.prepare()
        if not st.ok:
            raise RuntimeError(st.message)
        st, results = proc.run(Progress())
        ok = st.ok and all(r['status'].ok for r in results)
        return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'),
                    help='local destination (mirrors the EOS layout, like weaver/datasets)')
    ap.add_argument('--samples', nargs='*', default=list(SAMPLES), help='sample tags to fetch (default: all)')
    ap.add_argument('--nfiles', type=int, default=1, help='files per sample')
    ap.add_argument('--skip', type=int, default=0, help='skip the first N files of each sample (pick other files)')
    ap.add_argument('--server', default=EOS_SERVER)
    ap.add_argument('--base', default=EOS_BASE)
    ap.add_argument('--parallel', type=int, default=4, help='parallel XRootD transfers')
    ap.add_argument('--dry-run', action='store_true', help='only print the plan')
    args = ap.parse_args()

    lister = Lister(args.server, args.base)
    pool_sizes = None
    plan, manifest, total = [], {}, 0
    for tag in args.samples:
        rel = SAMPLES[tag]
        entries = sorted([e for e in lister.ls(rel) if e[0].endswith('.root')], key=lambda e: _file_index(e[0]))
        chosen = entries[args.skip:args.skip + args.nfiles]
        manifest[tag] = []
        for name, size in chosen:
            src = rel + '/' + name
            if tag.startswith('qcd'):
                # QCD_Pt_<bin> dirs hold EOS symlinks into the ptBinned pool: copy the real file
                if pool_sizes is None:
                    pool_sizes = dict(lister.ls(QCD_POOL))
                if name not in pool_sizes:
                    raise RuntimeError('%s not found in %s' % (name, QCD_POOL))
                src, size = QCD_POOL + '/' + name, pool_sizes[name]
            tgt = os.path.join(args.out, rel, name)  # keep the per-bin directory locally
            manifest[tag].append(os.path.relpath(tgt, args.out))
            done = os.path.exists(tgt) and os.path.getsize(tgt) == size
            print('%-14s %-34s %8.1f MB  %s' % (tag, name, size / 1e6, 'have' if done else 'copy'))
            if not done:
                plan.append((src, tgt))
                total += size
    print('\n%d files to copy, %.2f GB, into %s' % (len(plan), total / 1e9, args.out))
    if args.dry_run:
        return
    os.makedirs(args.out, exist_ok=True)
    if plan and not lister.copy(plan, args.parallel):
        sys.exit('some transfers failed; rerun to resume')
    mpath = os.path.join(args.out, 'manifest.json')
    old = json.load(open(mpath)) if os.path.exists(mpath) else {}
    for tag, files in manifest.items():
        old[tag] = sorted(set(old.get(tag, [])) | set(files))
    with open(mpath, 'w') as f:
        json.dump(old, f, indent=2)
    print('wrote', mpath)


if __name__ == '__main__':
    main()
