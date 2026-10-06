# -*- coding: utf-8 -*-
"""Summarise confound_analysis.py output.  TEMPORARY SCRIPT, safe to delete.

    python confound_report.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

CSV = config.OUTPUTS / 'confound' / 'results.csv'
REAL = ('Choi', 'RAVDESS', 'CombinedDS-real', 'realai-real')


def med(s):
    s = pd.to_numeric(s, errors='coerce').dropna()
    return float(np.median(s)) if len(s) else np.nan


def main():
    if not CSV.exists():
        print('run confound_analysis.py first'); return
    df = pd.read_csv(CSV)
    df = df[df['ok'] == True].copy()
    print(f'{len(df)} clips over {df["source"].nunique()} sources\n')

    # ---------- 1. the confound: does fps predict the old grid call? ----------
    print('=' * 92)
    print('1.  FRAME-RATE CONFOUND  (old method: grid = whichever of 100/120 is more prominent)')
    print('=' * 92)
    df['old_grid'] = np.where(df['raw_120_prom'] >= df['raw_100_prom'], 60, 50)
    piv = df.pivot_table(index='fps_pts', columns='old_grid', values='clip',
                         aggfunc='count', fill_value=0)
    piv['n'] = piv.sum(axis=1)
    print(piv.to_string())
    print('\nIf a frame rate maps to exactly one grid, the label is reading fps, not the grid.')

    # ---------- 2. variable frame rate ----------
    print('\n' + '=' * 92)
    print('2.  TIMING  (header fps vs PTS-derived fps; VFR would smear the comb teeth)')
    print('=' * 92)
    t = df.groupby('source').agg(n=('clip', 'count'),
                                 hdr=('fps_hdr', 'median'), pts=('fps_pts', 'median'),
                                 jitter=('jitter', 'median'), vfr=('vfr', 'sum'))
    t['drift'] = (t['pts'] - t['hdr']).abs().round(4)
    print(t.to_string())

    # ---------- 3. null controls -> what does "no signal" score? ----------
    print('\n' + '=' * 92)
    print('3.  EMPIRICAL NULL  (comb-excess at frequencies that are neither grid nor tooth)')
    print('=' * 92)
    print('   Leave-one-out over the comb teeth: refit the envelope without a tooth,')
    print('   then score that tooth.  This is what a tooth scores BY CHANCE.\n')
    loo = pd.to_numeric(df.get('raw_loo_p95'), errors='coerce').dropna()
    loom = pd.to_numeric(df.get('raw_loo_med'), errors='coerce').dropna()
    if len(loo):
        THR = float(np.median(loo))
        print(f'   per-clip LOO median  {np.median(loom):.2f}   (should sit near 1.0)')
        print(f'   per-clip LOO p95     {THR:.2f}   <-- threshold for calling an excess real')
        print(f'   worst-case LOO max   {np.nanmax(pd.to_numeric(df.get("raw_loo_max"), errors="coerce")):.2f}')
    else:
        THR = 2.0
        print('   no LOO data; falling back to 2.0')

    # ---------- 4. the headline table ----------
    # off-comb null: what the local noise floor gives at frequencies with nothing there
    offn = pd.concat([pd.to_numeric(df[c], errors='coerce')
                      for c in df.columns if c.startswith('raw_null') and c.endswith('floor')]).dropna()
    FLOOR_THR = float(np.percentile(offn, 95)) if len(offn) else 10.0
    print(f'\n   off-comb null (floor-excess at empty frequencies): p95 = {FLOOR_THR:.1f}')
    print(f'   => off-comb lines need floor-excess > {FLOOR_THR:.1f}')

    print('\n' + '=' * 92)
    print('4.  DETECTION BY SOURCE')
    print('    ON-comb  lines judged by comb-excess vs the leave-one-out tooth null')
    print('    OFF-comb lines judged by floor-excess vs the empty-frequency null')
    print('=' * 92)
    hdr = (f'{"source":19s} {"n":>3s} {"fps":>7s} | {"100 exc":>8s} {"120 exc":>8s} '
           f'{"onComb":>7s} | {"100 flr":>8s} {"120 flr":>8s} | {"msk100":>7s} {"msk120":>7s} | DETECTED')
    print(hdr); print('-' * len(hdr))
    def detected(row):
        """Per-CLIP call.  Choi is bimodal (some videos carry strong ENF, some none),
        so a median hides a real detection rate inside a null verdict."""
        for L in (100, 120):
            on = str(row.get(f'raw_{L}_oncomb')).lower() == 'true'
            ex = pd.to_numeric(pd.Series([row.get(f'raw_{L}_excess')]), errors='coerce')[0]
            fl = pd.to_numeric(pd.Series([row.get(f'raw_{L}_floor')]), errors='coerce')[0]
            if on and np.isfinite(ex) and ex > THR:
                return L
            if (not on) and np.isfinite(fl) and fl > FLOOR_THR:
                return L
        return None

    df['det'] = df.apply(detected, axis=1)

    for src, g in df.groupby('source'):
        e100, e120 = med(g['raw_100_excess']), med(g['raw_120_excess'])
        f100, f120 = med(g['raw_100_floor']), med(g['raw_120_floor'])
        m100, m120 = med(g['msk_100_excess']), med(g['msk_120_excess'])
        ndet = int(g['det'].notna().sum())
        rate = f'{ndet}/{len(g)}'
        which = '/'.join(str(int(v)) for v in sorted(g['det'].dropna().unique())) or '-'
        on100 = g['raw_100_oncomb'].astype(str).str.lower().eq('true').any()
        on120 = g['raw_120_oncomb'].astype(str).str.lower().eq('true').any()
        oc = [s for s, on in (('100', on100), ('120', on120)) if on]
        # ON-comb  -> must beat the leave-one-out tooth null (THR)
        # OFF-comb -> comb-excess is meaningless; use the local noise floor instead
        calls = []
        for line, ex, fl, on in ((100, e100, f100, on100), (120, e120, f120, on120)):
            if on:
                if np.isfinite(ex) and ex > THR:
                    calls.append(f'{line}:comb')
            else:
                if np.isfinite(fl) and fl > FLOOR_THR:
                    calls.append(f'{line}:floor')
        print(f'{src[:19]:19s} {len(g):3d} {med(g["fps_pts"]):7.2f} | {e100:8.2f} {e120:8.2f} '
              f'{",".join(oc) or "-":>7s} | {f100:8.1f} {f120:8.1f} | {m100:7.2f} {m120:7.2f} | '
              f'{rate:>7s} @{which}')

    # ---------- 5. phase drift ----------
    print('\n' + '=' * 92)
    print('5.  PHASE DRIFT AT THE CANDIDATE LINE')
    print('    df ~ 0 and low wander  => locked to the camera clock (comb artefact)')
    print('    df != 0 and wandering  => locked to the grid (real ENF)')
    print('=' * 92)
    print(f'{"source":19s} {"line":>5s} {"df (Hz)":>9s} {"|df|":>8s} {"phase sd":>9s} {"coh":>6s}')
    print('-' * 62)
    for src, g in df.groupby('source'):
        for L in (100, 120):
            c = f'raw_{L}_df'
            if c not in g:
                continue
            d = pd.to_numeric(g[c], errors='coerce').dropna()
            if not len(d):
                continue
            print(f'{src[:19]:19s} {L:5d} {np.median(d):+9.4f} {np.median(np.abs(d)):8.4f} '
                  f'{med(g[f"raw_{L}_phsd"]):9.3f} {med(g[f"raw_{L}_coh"]):6.2f}')

    # ---------- 6. Choi control ----------
    print('\n' + '=' * 92)
    print('6.  CHOI CONTROL  (ground truth 60 Hz; must be detected or the method is broken)')
    print('=' * 92)
    ch = df[df['source'].str.contains('Choi')]
    if len(ch):
        for _, r in ch.iterrows():
            print(f'  fps {r["fps_pts"]:6.2f}  dur {r.get("dur_s", "?"):>6}  '
                  f'120 floor-excess {r["raw_120_floor"]:8.1f}  comb-excess {r["raw_120_excess"]}  '
                  f'oncomb {r["raw_120_oncomb"]}')
        print('\n  Choi 120 Hz is usually OFF the comb (23/28 fps), so read the FLOOR column.')
    else:
        print('  no Choi clips analysed yet')
    print('\nDone.')


if __name__ == '__main__':
    main()
