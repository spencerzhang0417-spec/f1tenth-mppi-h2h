#!/usr/bin/python3
"""Slide 5 again: gap 8 m after the corner, switchback on vs. baseline (switchback off), ordinary pass ON in both.

    /usr/bin/python3 figure.py          (the system Python: the venv's numpy does not fit the system matplotlib)

Reads on_<k>/ and off_<k>/ (scripts/sb_test.py results), writes summary.txt and switchback_vs_baseline.png.
Gap as on the slide: + = the ego (attacker) ahead, 8 m after the corner's lines are together again.
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = [('sbt_a', 5.0, 'tight_wide', 'Track A, tight, 5 m/s'),
         ('sbt_a', 6.0, 'tight_wide', 'Track A, tight, 6 m/s'),
         ('sbt_c', 6.0, 'acute_wide', 'Track C, acute, 6 m/s'),
         ('sbt_c', 6.0, 'square_mid', 'Track C, square, 6 m/s')]
CAR = 0.58
PRE = sys.argv[1] if len(sys.argv) > 1 else ''   # 'eq_': the runs with equal straights (run_equal.sh)
XMIN, XMAX = -6.5, 6.5


def load(arm):
    rows = []
    for f in sorted(glob.glob(os.path.join(HERE, f'{PRE}{arm}_*', '*_results.json'))):
        rows += json.load(open(f))
    return rows


def where(r):
    """where the attacker got half a car in front for good: 'corner' (from the apex on), 'straight' (before the
    apex, i.e. the ordinary pass), or '' (not in front at the end)"""
    if not r.get('overtook'):
        return ''
    return 'straight' if r.get('passed_after_apex', 0.0) < 0.0 else 'corner'


def main():
    data = {arm: load(arm) for arm in ('on', 'off')}
    lines, per = [], {}
    for arm in ('on', 'off'):
        for tr, v, c, label in CASES:
            rs = [r for r in data[arm] if r['track'] == tr and r['v_max'] == v and r['corner'] == c and 'gap_final' in r
                  and r.get('finished')]
            per[(arm, label)] = rs
    lines.append('gap 8 m after the corner [m], + = the attacker ahead (as on the slide); ordinary pass ON in both arms')
    tot = {'on': [0, 0, 0, 0, 0], 'off': [0, 0, 0, 0, 0]}     # runs, in front, of which in the corner, contacts, clean
    for tr, v, c, label in CASES:
        for arm, name in (('on', 'switchback on'), ('off', 'baseline (switchback off)')):
            rs = per[(arm, label)]
            g = [-r['gap_final'] for r in rs]
            w = [where(r) for r in rs]
            hits = sum(1 for r in rs if r['ego_collisions'] or r['opp_collisions'])
            trig = sum(1 for r in rs if r['triggered'])
            states = sorted({s for r in rs for s in r['states']})
            tot[arm][0] += len(rs)
            tot[arm][1] += sum(1 for x in w if x)
            tot[arm][2] += sum(1 for x in w if x == 'corner')
            tot[arm][3] += hits
            tot[arm][4] += sum(1 for r in rs if where(r) and not (r['ego_collisions'] or r['opp_collisions']))
            lines.append(f'{label:24s} {name:27s} n {len(rs)}  gaps ' + ' '.join(f'{x:+.1f}' for x in g)
                         + f'  | in front {sum(1 for x in w if x)}/{len(rs)} (in the corner {w.count("corner")}, '
                         f'on the straight {w.count("straight")})  switchback started {trig}/{len(rs)}  contacts {hits}'
                         f'  states {",".join(states)}')
    for arm, name in (('on', 'switchback on'), ('off', 'baseline')):
        n, f, fc, h, cl = tot[arm]
        lines.append(f'TOTAL {name:15s}: in front {f}/{n} (in the corner {fc}, on the straight {f - fc}), runs with contact {h}, '
                     f'in front without contact {cl}/{n}')
    open(os.path.join(HERE, f'summary{"_" + PRE.rstrip("_") if PRE else ""}.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    # ---- the figure, laid out as the slide's
    ink, ink2, grid = '#1f1f1d', '#5c5b55', '#dddcd5'
    c_on, c_off = '#2a78d6', '#8a8980'
    fig, ax = plt.subplots(figsize=(8.0, 3.9), dpi=200)
    hollow = crossed = False
    for i, (tr, v, c, label) in enumerate(CASES):
        y = len(CASES) - 1 - i
        for arm, col, dy in (('on', c_on, 0.14), ('off', c_off, -0.14)):
            rs = per[(arm, label)]
            for k, r in enumerate(rs):
                x = -r['gap_final']
                yy = y + dy + (k - (len(rs) - 1) / 2) * 0.035
                hit = bool(r['ego_collisions'] or r['opp_collisions'])
                xc = max(min(x, XMAX - 0.25), XMIN + 0.25)
                if xc != x:   # off the scale: at the edge, with its value
                    ax.annotate(f'{x:+.0f} m', (xc, yy), xytext=(-4 if x > 0 else 4, 7), textcoords='offset points',
                                ha='right' if x > 0 else 'left', fontsize=7.5, color=ink2)
                crossed = crossed or hit
                if hit:
                    ax.scatter([xc], [yy], s=52, marker='x', color=col, linewidth=2.0, zorder=3)
                else:
                    st = where(r) == 'straight'
                    hollow = hollow or st
                    ax.scatter([xc], [yy], s=46, zorder=3, facecolor='none' if st else col, edgecolor=col, linewidth=1.6)
    ax.axvline(0.0, color=ink2, linewidth=1.0, zorder=1)
    ax.axvspan(0.0, XMAX, color='#2a78d6', alpha=0.04, zorder=0)
    ax.set_yticks(range(len(CASES)))
    ax.set_yticklabels([c[3] for c in CASES][::-1], color=ink, fontsize=10)
    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(-0.6, len(CASES) - 0.4)
    ax.set_xlabel('← behind      gap after the corner [m]      ahead →', color=ink2, fontsize=10)
    ax.grid(axis='x', color=grid, linewidth=0.8)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(grid)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', colors=ink2)
    n_on, f_on, fc_on, h_on, cl_on = tot['on']
    n_off, f_off, fc_off, h_off, cl_off = tot['off']
    h = [plt.Line2D([], [], marker='o', linestyle='', markerfacecolor=c_on, markeredgecolor=c_on, markersize=7,
                    label=f'switchback on: {cl_on}/{n_on} in front, no contact'),
         plt.Line2D([], [], marker='o', linestyle='', markerfacecolor=c_off, markeredgecolor=c_off, markersize=7,
                    label=f'baseline, switchback off: {cl_off}/{n_off} in front, no contact'),
         ]
    if crossed:
        h.append(plt.Line2D([], [], marker='x', linestyle='', color=ink2, markersize=7, markeredgewidth=2.0,
                            label='x: run with car-to-car contact'))
    if hollow:
        h.append(plt.Line2D([], [], marker='o', linestyle='', markerfacecolor='none', markeredgecolor=ink2, markersize=7,
                            label='hollow: in front by the ordinary pass on the straight'))
    ax.legend(handles=h, loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=2, frameon=False, fontsize=8.5,
              labelcolor=ink)
    fig.tight_layout()
    out = os.path.join(HERE, f'switchback_vs_baseline{"_" + PRE.rstrip("_") if PRE else ""}.png')
    fig.savefig(out, facecolor='white')
    print(out)


if __name__ == '__main__':
    main()
