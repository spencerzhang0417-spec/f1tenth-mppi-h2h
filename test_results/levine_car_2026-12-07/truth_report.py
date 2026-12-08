#!/usr/bin/env python3
"""truth_report.py <run dir> [line set] [map]: where the simulator flagged a contact (tools/truthlog.py), and how far
the controller's own pose (h2h.csv s_e, d_e) was from the true one through the corner."""
import csv
import pathlib
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt

LAB = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / 'scripts'))
sys.path.insert(0, str(LAB / 'mppi' / 'scripts'))
import lines  # noqa: E402
from make_track_bounds import load_map  # noqa: E402

run = pathlib.Path(sys.argv[1])
line_set = sys.argv[2] if len(sys.argv) > 2 else 'levine_2nd_v4b'
free, res, (ox, oy) = load_map(str(LAB / 'mppi' / 'maps' / ((sys.argv[3] if len(sys.argv) > 3 else 'levine_2nd_0930') + '.yaml')))
wall = distance_transform_edt(free) * res
xy = lines.resample_closed(np.loadtxt(LAB / 'mppi' / 'waypoints' / f'{line_set}_raceline.csv', delimiter=',', comments='#', ndmin=2)[:, :2])
yaw = lines.heading(xy)
L = len(xy) * 0.1


def frenet(x, y):
    i = np.array([int(np.argmin(np.hypot(xy[:, 0] - a, xy[:, 1] - b))) for a, b in zip(x, y)])
    dx, dy = x - xy[i, 0], y - xy[i, 1]
    return (i * 0.1 + dx * np.cos(yaw[i]) + dy * np.sin(yaw[i])) % L, -dx * np.sin(yaw[i]) + dy * np.cos(yaw[i])


T = np.genfromtxt(run / 'truth.csv', delimiter=',', names=True)
T = T[np.isfinite(T['xo'])]
s, d = frenet(T['xe'], T['ye'])
so, do = frenet(T['xo'], T['yo'])
col = lambda x, y: wall[np.clip(np.floor((y - oy) / res).astype(int), 0, free.shape[0] - 1),
                        np.clip(np.floor((x - ox) / res).astype(int), 0, free.shape[1] - 1)]
we = col(T['xe'], T['ye'])
H = list(csv.DictReader(open(run / 'h2h.csv')))
ht = np.array([float(r['t']) for r in H])
hs = np.array([float(r['s_e']) for r in H])
hd = np.array([float(r['d_e']) for r in H])
hst = np.array([r['state'] for r in H])

print(f'{run.name}: {len(T)} lines, {T["t"][-1] - T["t"][0]:.0f} s')
n = 0
for car, key in (('ego', 'ce'), ('defender', 'co')):
    c = T[key].astype(int)
    for k in np.nonzero((c[1:] == 1) & (c[:-1] == 0))[0] + 1:
        gap = ((so[k] - s[k] + L / 2) % L) - L / 2
        cc = np.hypot(T['xe'][k] - T['xo'][k], T['ye'][k] - T['yo'][k])
        j = int(np.argmin(np.abs(ht - T['t'][k])))
        v0 = T['ve'][max(k - 3, 0)]
        if abs(T['ve'][k]) < 0.05 and v0 < 0.05:
            continue                                  # standing on the start pose
        n += 1
        print(f'  {car:8s} t {T["t"][k] - T["t"][0]:6.1f}  s {s[k]:5.1f}  d {d[k]:+.2f}  v {v0:.1f} m/s  wall {we[k]:.2f} m  '
              f'cars {cc:.2f} m apart (gap {gap:+.2f}, sideways {d[k] - do[k]:+.2f})  {hst[j]}  '
              f'-> {"CAR" if cc < 0.75 and we[k] > 0.25 else "wall"}')
print(f'  {n} contacts' if n else '  no contact')
# the controller's pose against the true one, moving, s 12 .. 30 (corner 1 exit to after corner 2)
ts, td = np.interp(ht, T['t'], np.unwrap(s * 2 * np.pi / L) * L / (2 * np.pi)), np.interp(ht, T['t'], d)
tv = np.interp(ht, T['t'], T['ve'])
m = (hs > 12) & (hs < 30) & (tv > 1.0)
es = ((hs - 0.165 - ts + L / 2) % L) - L / 2      # s_e is the body centre, 0.165 m ahead of the pose point
ed = hd - td
print(f'  controller pose - true pose, s 12-30 m: along {np.median(es[m]):+.2f} m median ({np.percentile(es[m], 5):+.2f} .. {np.percentile(es[m], 95):+.2f}), '
      f'sideways {np.median(ed[m]):+.2f} ({np.percentile(ed[m], 5):+.2f} .. {np.percentile(ed[m], 95):+.2f})')
m2 = (s > 14) & (s < 30) & (T['ve'] > 1.0)
print(f'  true ego s 14-30 m: closest to a wall {we[m2].min():.2f} m at s {s[m2][np.argmin(we[m2])]:.1f}; '
      f'offset {d[m2].min():+.2f} .. {d[m2].max():+.2f} m')
