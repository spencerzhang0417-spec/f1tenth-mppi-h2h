#!/usr/bin/env python3
"""The defender's line of a line set as one csv, with the speeds of one pace: x_m, y_m, yaw_rad, v_mps.

    scripts/defender_line.py levine_2nd_v4b --corners corner2 --v-max 2.5
    scripts/defender_line.py levine_2nd_v4b --corners corner2 --v-max 3.0 --a-lat 2.5 --slow 1.0
    scripts/defender_line.py levine_2nd_v4b --corners corner2 --v-max 2.5 --out /tmp/defender.csv

The line is the raceline of <line set>, with the early-apex line ("defend" in
mppi/waypoints/<line set>_raceline_apex.json) in the corners named, and the raceline elsewhere:
what `h2h_car_launch.py role:=defender sb_corners:=<corners>` drives. The speeds are the profile
the controller makes for that line (lines.speed_profile): sqrt(a_lat / slow^2 / curvature), between
v_min and v_max, accelerating and braking with a_lon.

Two uses:
  - a second car WITHOUT this package: any waypoint follower that reads x, y and a speed can drive
    the file (same frame as the map the line set was made on).
  - to see, before driving, what a pace means: lap time, the speed at each apex, the time through
    each corner (printed).

A car that runs this package does not need the file: role:=defender makes the same line itself.
Default output: mppi/waypoints/<line set>_defender_v<v_max x 10>[_s<slow x 10>].csv
"""
import argparse
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WP = HERE.parent / 'mppi' / 'waypoints'
sys.path.insert(0, str(HERE.parent / 'mppi' / 'scripts'))
import lines  # noqa: E402


def defender_offsets(ls, corners):
    """the 'defend' offsets of a line set, in `corners` only ([] = every corner of the set).
    The stretch of a corner is the one mppi_node.py takes for line_corners."""
    d = np.array(ls['defend'], dtype=float)
    if not corners:
        return d
    lap = len(d) * ls['ds']
    s, keep = np.arange(len(d)) * ls['ds'], np.zeros(len(d), dtype=bool)
    known = [c['name'] for c in ls['corners']]
    for name in corners:
        if name not in known:
            raise SystemExit(f"no corner '{name}' in this line set (it has: {', '.join(known)})")
    for c in ls['corners']:
        if c['name'] in corners:
            a = min(c['s_defend'], c['s_split'], key=lambda q: (q - c['s_apex']) % lap)
            b = max(c['s_end'], c.get('s_defend_end', c['s_end']), key=lambda q: (q - c['s_apex']) % lap)
            keep |= (s - a) % lap <= (b - a) % lap
    return np.where(keep, d, 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('line_set', help='<line set>_raceline.csv and <line set>_raceline_apex.json in mppi/waypoints')
    ap.add_argument('--corners', default='', help="'corner2' or 'a,b': the early-apex line only there ('' = every corner of the set)")
    ap.add_argument('--v-max', type=float, default=2.5, help='[m/s] top speed')
    ap.add_argument('--a-lat', type=float, default=2.5, help='[m/s^2] cornering of the car (h2h_car_launch.py a_lat)')
    ap.add_argument('--slow', type=float, default=1.3, help='this many times slower through corners than a_lat gives (defender_slow)')
    ap.add_argument('--a-lon', type=float, default=2.53, help='[m/s^2] accelerating / braking')
    ap.add_argument('--v-min', type=float, default=None, help='[m/s] floor of the profile (default: as the launch file, min(1.125, 0.6 v_max))')
    ap.add_argument('--zone', default='', metavar='FROM,TO,FACTOR',
                    help="one stretch slower: the speeds between these stations [m] times FACTOR, into and out of it at\n"
                         "a_lon (as mppi_node.py slow_zone). '17.0,22.5,0.7' = corner 2 of Levine at 0.7 of the pace")
    ap.add_argument('--out', default='', help='csv to write')
    ap.add_argument('--no-write', action='store_true', help='print the numbers only')
    a = ap.parse_args()

    raceline = WP / f'{a.line_set}_raceline.csv'
    ls = lines.load_line_set(WP / f'{a.line_set}_raceline_apex.json')
    base = lines.resample_closed(np.loadtxt(raceline, delimiter=',', comments='#', ndmin=2)[:, :2])
    corners = [c for c in a.corners.split(',') if c]
    d = lines.fit_offsets(defender_offsets(ls, corners), len(base))
    a_lat = a.a_lat / a.slow ** 2
    v_min = min(1.125, 0.6 * a.v_max) if a.v_min is None else a.v_min
    limits = dict(a_lat=a_lat, a_lon=a.a_lon, v_min=v_min, v_max=a.v_max)
    wp = lines.make_waypoints(base, d, **limits)
    ref = lines.make_waypoints(base, np.zeros(len(base)), a_lat=a.a_lat, a_lon=a.a_lon, v_min=v_min, v_max=a.v_max)

    ds = float(np.mean(np.hypot(*np.diff(base, axis=0).T)))
    lap, s = len(base) * ds, np.arange(len(base)) * ds

    if a.zone:
        z0, z1, zf = (float(q) for q in a.zone.split(','))
        v, n = wp[:, 3], len(wp)
        v[(s - z0) % lap <= (z1 - z0) % lap] *= zf
        for _ in range(2):
            for i in range(1, 2 * n):
                v[i % n] = min(v[i % n], np.sqrt(v[(i - 1) % n] ** 2 + 2.0 * a.a_lon * ds))
            for i in range(2 * n - 2, -1, -1):
                v[i % n] = min(v[i % n], np.sqrt(v[(i + 1) % n] ** 2 + 2.0 * a.a_lon * ds))

    def seconds(w, s0, s1):
        m = (s - s0) % lap <= (s1 - s0) % lap
        seg = np.hypot(*(np.roll(w[:, :2], -1, axis=0) - w[:, :2]).T)
        return float(np.sum(seg[m] / w[m, 3]))

    print(f'{a.line_set}: defender, v_max {a.v_max:g}, cornering {a_lat:.2f} m/s^2 (a_lat {a.a_lat:g} / {a.slow:g}^2), '
          f'a_lon {a.a_lon:g}, floor {v_min:.2f} m/s')
    print(f'  lap {seconds(wp, 0.0, lap - ds):.1f} s over {lap:.1f} m (the raceline at a_lat {a.a_lat:g}: {seconds(ref, 0.0, lap - ds):.1f} s), '
          f'speeds {wp[:, 3].min():.2f}-{wp[:, 3].max():.2f} m/s, up to {np.abs(d).max():.2f} m from the raceline')
    for c in ls['corners']:
        used = not corners or c['name'] in corners
        i = int(round(c['s_apex'] / ds)) % len(base)
        j = np.arange(i - 20, i + 21) % len(base)
        print(f"  {c['name']:<10} apex s {c['s_apex']:5.1f}: {'early apex' if used else 'raceline  '}  "
              f"slowest {wp[j, 3].min():.2f} m/s (raceline {ref[j, 3].min():.2f}), "
              f"s {c['s_split']:.1f}-{c['s_end']:.1f} in {seconds(wp, c['s_split'], c['s_end']):.2f} s (raceline {seconds(ref, c['s_split'], c['s_end']):.2f})")
    if a.no_write:
        return
    tag = f'v{round(a.v_max * 10):02d}' + ('' if abs(a.slow - 1.3) < 1e-6 else f'_s{round(a.slow * 10):02d}')
    if a.zone:
        tag += f'_z{round(zf * 10):02d}'
    out = pathlib.Path(a.out) if a.out else WP / f'{a.line_set}_defender_{tag}.csv'
    head = (f"x_m,y_m,yaw_rad,v_mps\n"
            f"defender's line of {a.line_set} ({'early apex in ' + ', '.join(corners) if corners else 'early apex in every corner'}; "
            f"scripts/defender_line.py): v_max {a.v_max:g}, a_lat {a.a_lat:g} / {a.slow:g}^2 = {a_lat:.2f}, a_lon {a.a_lon:g}, v_min {v_min:.2f}"
            + (f', x {zf:g} from s {z0:g} to {z1:g} m' if a.zone else ''))
    np.savetxt(out, wp, delimiter=',', fmt='%.4f', header=head)
    print(f'  -> {out}')


if __name__ == '__main__':
    main()
