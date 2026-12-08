#!/usr/bin/env python3
"""What happened in one switchback corner, pass by pass, from the car's own log.

    scripts/sb_report.py levine_2nd_v4 corner2                      # the newest ~/h2h_logs/h2h_*.csv
    scripts/sb_report.py levine_2nd_v4 corner2 ~/h2h_logs/h2h_20261208_101500.csv
    scripts/sb_report.py levine_2nd_v4 corner2 ~/h2h_logs/bend_20261208_101500.csv   # a car alone (no h2h log)
    scripts/sb_report.py levine_v4all corner2 run/h2h.csv --tsv out.tsv

<line set> is mppi/waypoints/<line set>_raceline_apex.json, <corner> one of its corners. The log is the
csv mppi_node.py writes with h2h_log (h2h_car_launch.py log:=true: ~/h2h_logs/h2h_<time>.csv, one line
per control step, the ego only) -- or, for a car that drove alone (h2h:=false, role:=defender,
role:=attack), the bend_<time>.csv next to it, which has the pose and the speed.

One block per pass through the corner (from the start of its decision stretch to 8 m after the lines are
together again). Gaps are along the raceline, centre to centre, + = the other car is ahead; a car is
0.58 m long and 0.31 m wide. Nothing here is measured from outside the car: the other car is where the
ego's tracker had it.
"""
import argparse
import csv
import glob
import json
import os
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'mppi' / 'scripts'))
import lines  # noqa: E402

CAR_LENGTH, CAR_WIDTH = 0.58, 0.31


def num(row, key):
    try:
        return float(row[key])
    except (KeyError, ValueError, TypeError):
        return np.nan


def load(path, xy):
    """the log as arrays: t, s, d, v, state, gap, d_opp, v_opp, sb_lead"""
    rows = list(csv.DictReader(open(path)))
    if not rows:
        sys.exit(f'{path}: empty')
    out = {k: np.array([num(r, k) for r in rows]) for k in ('t', 'gap', 'd_opp', 'v_opp', 'sb_lead', 'v_cap', 'age_ms', 'step_ms')}
    if 's_e' in rows[0]:
        out.update(s=np.array([num(r, 's_e') for r in rows]), d=np.array([num(r, 'd_e') for r in rows]),
                   v=np.array([num(r, 'v_e') for r in rows]), state=np.array([r['state'] for r in rows]))
    else:
        # bend_<time>.csv: the pose; station and offset from the raceline here
        x, y = np.array([num(r, 'x') for r in rows]), np.array([num(r, 'y') for r in rows])
        yaw = lines.heading(xy)
        i = np.array([int(np.argmin(np.hypot(xy[:, 0] - a, xy[:, 1] - b))) if np.isfinite(a) else 0 for a, b in zip(x, y)])
        dx, dy = x - xy[i, 0], y - xy[i, 1]
        out.update(s=(i * 0.1 + dx * np.cos(yaw[i]) + dy * np.sin(yaw[i])) % (len(xy) * 0.1),
                   d=-dx * np.sin(yaw[i]) + dy * np.cos(yaw[i]),
                   v=np.array([num(r, 'v') for r in rows]), state=np.array(['-'] * len(rows)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('line_set')
    ap.add_argument('corner')
    ap.add_argument('log', nargs='?', default='', help='default: the newest ~/h2h_logs/h2h_*.csv')
    ap.add_argument('--tail', type=float, default=8.0, help='[m] a pass is followed this far after the lines are together again')
    ap.add_argument('--tsv', default='', help='also write one line per pass to this file')
    args = ap.parse_args()

    wp = HERE.parent / 'mppi' / 'waypoints'
    spec = json.loads((wp / f'{args.line_set}_raceline_apex.json').read_text())
    try:
        c = next(k for k in spec['corners'] if k['name'] == args.corner)
    except StopIteration:
        sys.exit(f"{args.line_set} has no {args.corner}; it has: {', '.join(k['name'] for k in spec['corners'])}")
    xy = lines.resample_closed(np.loadtxt(wp / spec['raceline'], delimiter=',', comments='#', ndmin=2)[:, :2])
    L = len(xy) * 0.1
    path = args.log
    if not path:
        found = sorted(glob.glob(os.path.expanduser('~/h2h_logs/h2h_*.csv')))
        if not found:
            sys.exit('no log given and no ~/h2h_logs/h2h_*.csv')
        path = found[-1]
    g = load(path, xy)

    # stations relative to the start of the decision stretch
    s0 = c['s_decide'][0]
    rel = lambda s: (np.asarray(s, dtype=float) - s0) % L
    marks = dict(decide=0.0, commit=float(rel(c['s_commit'])), apex=float(rel(c['s_apex'])), end=float(rel(c['s_end'])))
    marks['end+%g' % args.tail] = marks['end'] + args.tail
    span = marks['end'] + args.tail
    r = rel(g['s'])
    inside = r <= span
    # a pass: consecutive lines inside the stretch, moving forward
    passes, cur = [], []
    for k in np.nonzero(inside)[0]:
        if cur and (k != cur[-1] + 1 or r[k] < r[cur[-1]] - 2.0 or g['t'][k] - g['t'][cur[-1]] > 2.0):
            passes.append(cur)
            cur = []
        cur.append(k)
    if cur:
        passes.append(cur)
    passes = [np.array(p) for p in passes if r[p[0]] < marks['commit'] and r[p[-1]] > marks['apex'] + 1.0]

    print(f'{path}\n{args.line_set} {c["name"]}: decision stretch s {c["s_decide"][0]:.1f}-{c["s_decide"][1]:.1f} m, turn-in '
          f'{c["s_commit"]:.1f}, apex {c["s_apex"]:.1f}, lines together at {c["s_end"]:.1f} m; '
          f'the line set expects {c["gain_m"]:+.1f} m for equal cars at a_lat {spec["limits"]["a_lat"]}')
    # the response delay's first part, as this log has it (the simulator's rehearsal assumes the Jetson's
    # 85-100 ms from the pose's stamp to the command and 12-17 commands a second: h2h_sim_launch.py CAR_DELAYS)
    moving = g['v'] > 0.5
    lat = (g['age_ms'] + g['step_ms'])[moving]
    lat = lat[np.isfinite(lat)]
    dt = np.diff(g['t'][moving])
    dt = dt[(dt > 0.0) & (dt < 0.5)]
    if len(lat) > 10 and len(dt) > 10:
        print(f'pose stamp -> command out: {np.median(lat):.0f} ms median, {np.percentile(lat, 90):.0f} at the 90th percentile '
              f'(step alone {np.nanmedian(g["step_ms"][moving]):.0f}); {1.0 / np.median(dt):.1f} commands a second, '
              f'longest gap {1e3 * dt.max():.0f} ms')
    if not passes:
        print('no pass through this corner in the log')
        return
    table = []
    for n, p in enumerate(passes, 1):
        t, rr, v, st = g['t'][p], r[p], g['v'][p], g['state'][p]
        gap, d, do, vo = g['gap'][p], g['d'][p], g['d_opp'][p], g['v_opp'][p]
        at = lambda m: int(np.argmin(np.abs(rr - marks[m])))

        def where(k):
            x = marks['apex'] - rr[k]
            return f'{abs(x):.1f} m {"before" if x >= 0 else "after"} the apex'
        seq = [st[0]] + [b for a, b in zip(st[:-1], st[1:]) if b != a]
        print(f'\npass {n}  (t {t[0] - g["t"][0]:.1f} s of the log, {t[-1] - t[0]:.1f} s long)   {" > ".join(seq)}')
        row = dict(n=n, t=round(float(t[0] - g['t'][0]), 1), switchback=0, gap_decide=np.nan, gap_end=np.nan, gain=np.nan,
                   closest=np.nan, v_min=round(float(np.nanmin(v)), 2))
        k_sb = np.nonzero(st == 'SWITCHBACK')[0]
        if len(k_sb):
            k = k_sb[0]
            row['switchback'] = 1
            print(f'  switchback from {where(k)}: the other car '
                  f'{c["inside"] * do[k]:+.2f} m inside of the raceline, gap {gap[k]:+.2f} m, ego {v[k]:.2f} m/s')
            lead = g['sb_lead'][p][k_sb]
            if np.isfinite(lead).any():
                print(f'  at the crossing of the lines, as predicted on the way in: {np.nanmin(lead):+.1f} .. {np.nanmax(lead):+.1f} m')
        elif np.isfinite(gap).any():
            k = int(np.nanargmin(np.where(rr <= float(rel(c['s_decide'][1])), np.abs(gap), np.nan))) \
                if np.isfinite(gap[rr <= float(rel(c['s_decide'][1]))]).any() else None
            if k is not None:
                print(f'  NO switchback. In the decision stretch: the other car {c["inside"] * do[k]:+.2f} m inside '
                      f'(needs +0.20), gap {gap[k]:+.2f} m (needs 0.3 .. 3.0), ego {v[k]:.2f} m/s, it {vo[k]:.2f} m/s')
            else:
                print('  NO switchback: no car seen in the decision stretch')
        if np.isfinite(gap).any():
            txt = []
            for m in marks:
                k = at(m)
                near = np.nonzero(np.isfinite(gap) & (np.abs(rr - marks[m]) < 1.0))[0]
                val = gap[near[np.argmin(np.abs(rr[near] - marks[m]))]] if len(near) else np.nan
                txt.append(f'{m} {val:+.2f}' if np.isfinite(val) else f'{m}  -')
                if m == 'decide':
                    row['gap_decide'] = val
                if m == 'end':
                    row['gap_end'] = val
            row['gain'] = row['gap_decide'] - row['gap_end']
            print('  gap [m]:   ' + ' | '.join(txt) + (f'   -> gained {row["gain"]:+.2f} m to the end of the corner'
                                                     if np.isfinite(row['gain']) else ''))
            dist = np.hypot(gap, d - do)
            k = int(np.nanargmin(dist))
            row['closest'] = float(dist[k])
            touch = abs(gap[k]) < CAR_LENGTH + 0.05 and abs(d[k] - do[k]) < CAR_WIDTH + 0.05
            print(f'  closest:   {dist[k]:.2f} m centre to centre ({gap[k]:+.2f} along, {d[k] - do[k]:+.2f} sideways) '
                  f'{where(k)}' + ('   <-- BODIES OVERLAP' if touch else ''))
        k = int(np.nanargmin(v))
        ko = int(np.nanargmin(vo)) if np.isfinite(vo).any() else None
        print(f'  speed:     ego slowest {v[k]:.2f} m/s {where(k)}, '
              f'{v[at("end")]:.2f} at the end' + ('' if ko is None else f'; the other car slowest {vo[ko]:.2f}, {vo[at("end")]:.2f} at the end'))
        ka, kb = int(np.argmin(np.abs(rr - float(rel(c['s_split']))))), at('end')
        if kb > ka:
            row['time'] = round(float(t[kb] - t[ka]), 2)
            print(f'  time:      {t[kb] - t[ka]:.2f} s from s {c["s_split"]:.1f} to {c["s_end"]:.1f} m (line set, a_lat '
                  f'{spec["limits"]["a_lat"]}: raceline {c["t_raceline"]}, defender {c["t_defend"]}, attacker {c["t_attack"]} s); '
                  f'offset from the raceline {np.nanmin(d[ka:kb + 1]):+.2f} .. {np.nanmax(d[ka:kb + 1]):+.2f} m')
        table.append(row)
    sb = [x for x in table if x['switchback']]
    print(f'\n{len(table)} passes, switchback in {len(sb)}'
          + (f': gained {np.nanmean([x["gain"] for x in sb]):+.2f} m on average ({np.nanmin([x["gain"] for x in sb]):+.2f} .. '
             f'{np.nanmax([x["gain"] for x in sb]):+.2f}), closest {np.nanmin([x["closest"] for x in sb]):.2f} m' if sb else ''))
    if args.tsv:
        keys = ['n', 't', 'switchback', 'gap_decide', 'gap_end', 'gain', 'closest', 'v_min', 'time']
        with open(args.tsv, 'w') as f:
            f.write('\t'.join(keys) + '\n')
            f.writelines('\t'.join(str(x.get(k, '')) for k in keys) + '\n' for x in table)


if __name__ == '__main__':
    main()
