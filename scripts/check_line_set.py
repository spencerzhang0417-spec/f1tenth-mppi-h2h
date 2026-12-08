#!/usr/bin/env python3
"""Does a line set fit the map the car localizes on?

    scripts/check_line_set.py <map.yaml> <line set>
    scripts/check_line_set.py ~/maps/levine_2nd.yaml levine_2nd_v4b
    scripts/check_line_set.py mppi/maps/levine_2nd_0930.yaml levine_2nd_v4b --png /tmp/lines.png

The raceline and the switchback lines (mppi/waypoints/<line set>_raceline*.csv) are in the frame of the
map they were made on. This reads the map file the particle filter runs on and says how far each line
stays from its walls. A line set made on another map of the same place (another SLAM run: another
frame) fails here by metres, not centimetres; one made on an older copy of the same map differs where
the copies differ. Run it on the car before the first launch with a new line set.

Exit status 1 if a line leaves the free cells or comes closer than --min to a wall.
"""
import argparse
import json
import pathlib
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_track_bounds import load_map  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('map_yaml')
    ap.add_argument('line_set')
    ap.add_argument('--min', type=float, default=0.25, help='[m] closest a line may come to a wall (the car is 0.31 m wide)')
    ap.add_argument('--png', default='', help='write a picture of the lines on the map')
    args = ap.parse_args()

    free, res, (ox, oy) = load_map(args.map_yaml)        # row 0 at the bottom
    dist = distance_transform_edt(free) * res
    wp = HERE.parent / 'mppi' / 'waypoints'
    spec = json.loads((wp / f'{args.line_set}_raceline_apex.json').read_text())
    base = spec['raceline'][:-4]
    bad = False
    drawn = {}
    print(f'{args.map_yaml}: {free.shape[1]} x {free.shape[0]} cells of {res} m, origin ({ox:.2f}, {oy:.2f})')
    for label, name in (('raceline', f'{base}.csv'), ('defender', f'{base}_earlyapex.csv'), ('attacker', f'{base}_lateapex.csv')):
        w = np.loadtxt(wp / name, delimiter=',', comments='#', ndmin=2)
        drawn[label] = w
        c = np.floor((w[:, 0] - ox) / res).astype(int)
        r = np.floor((w[:, 1] - oy) / res).astype(int)
        inside = (c >= 0) & (c < free.shape[1]) & (r >= 0) & (r < free.shape[0])
        cl = np.zeros(len(w))
        cl[inside] = dist[r[inside], c[inside]]
        k = int(np.argmin(cl))
        seg = np.hypot(*np.diff(w[:, :2], axis=0).T)
        s = np.r_[0.0, np.cumsum(seg)]
        off = int(np.sum(cl <= 0.0))
        ok = off == 0 and cl[k] >= args.min
        bad |= not ok
        print(f'  {label:9s} {len(w)} points, {s[-1]:.1f} m: {off} not on free cells; closest to a wall {cl[k]:.2f} m at '
              f's = {s[k]:.1f} m (x {w[k, 0]:+.2f}, y {w[k, 1]:+.2f}); median {np.median(cl):.2f} m   {"ok" if ok else "<-- NOT OK"}')
    for c in spec['corners']:
        print(f'  {c["name"]}: apex at s = {c["s_apex"]} m, {"left" if c["inside"] > 0 else "right"} turn')
    if args.png:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(14, 12))
        ax.imshow(free, cmap='gray', origin='lower', extent=[ox, ox + free.shape[1] * res, oy, oy + free.shape[0] * res])
        for (label, w), col in zip(drawn.items(), ('k', 'tab:orange', 'tab:blue')):
            ax.plot(w[:, 0], w[:, 1], '-', color=col, lw=1.0, label=label)
        w = drawn['raceline']
        ax.set_xlim(w[:, 0].min() - 2, w[:, 0].max() + 2)
        ax.set_ylim(w[:, 1].min() - 2, w[:, 1].max() + 2)
        ax.legend()
        fig.savefig(args.png, dpi=110, bbox_inches='tight')
        print(f'wrote {args.png}')
    if bad:
        print('NOT OK: do not drive this line set on this map (wrong map or frame, or a wall that is not where the lines expect it)')
        sys.exit(1)
    print('ok')


if __name__ == '__main__':
    main()
