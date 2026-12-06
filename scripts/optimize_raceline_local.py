#!/usr/bin/env python3
"""Re-optimize ONE stretch of a raceline for a gentler curvature; the rest of the lap is not touched.

    pip install numpy scipy pyyaml pillow matplotlib
    python3 scripts/optimize_raceline_local.py                       # final_track_v6 -> final_track_v7, s 49.5 .. 2.0 m
    python3 scripts/optimize_raceline_local.py --kappa 0.9 --out mppi/waypoints/final_track_v7b_raceline.csv

Why: scripts/optimize_raceline.py moves the whole lap (with a curvature limit of 0.82 1/m the lap went
from 63.9 m to 70.1 m). Here the line is offset sideways only between --s0 and --s1 (a cubic spline through
knots, zero offset and zero slope at both ends), with the same cost: lap time of the speed profile, a
penalty below `clearance` from the walls of the map, a penalty above the curvature limit, a small cost on
curvature change. Coarse knots first, then closer ones, by pattern search (as optimize_raceline.py).

final_track_v6, s 52-61: three corners in a row at R 0.90 m (left), 1.02 m (right), 0.84 m (left); the car
turns 0.71 m left / 0.83 m right at low speed. Bags of 2026-12-05: the steering at 0.33 rad or more in
24-69 % of the steps there, 0.4-0.5 m wide of the line, and three stops in the right-hander at s 56-57.

Output: the csv (points every 0.1 m; outside the stretch the line is unchanged) and
<out>.png: the map with both lines, their curvature and their speed over the stretch.
"""
import argparse
import pathlib
import sys
import time
import types

import numpy as np
from scipy.interpolate import CubicSpline

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent / 'mppi'
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(HERE))
import lines  # noqa: E402
from optimize_raceline import Problem  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--start', default=str(ROOT / 'waypoints' / 'final_track_v6_raceline.csv'))
    ap.add_argument('--out', default=str(ROOT / 'waypoints' / 'final_track_v7_raceline.csv'))
    ap.add_argument('--map', default=str(ROOT / 'maps' / 'final_track_fix1202.yaml'))
    ap.add_argument('--s0', type=float, default=49.5, help='[m] the stretch starts here')
    ap.add_argument('--s1', type=float, default=65.8, help='[m] ... and ends here (beyond the lap length = into the next lap)')
    ap.add_argument('--kappa', type=float, default=0.82, help='[1/m] curvature limit in the stretch (0.82 = R 1.22 m)')
    ap.add_argument('--clearance', type=float, default=0.45, help='[m] line to the nearest wall of the map')
    ap.add_argument('--a-lat', type=float, default=3.0)
    ap.add_argument('--a-lon', type=float, default=2.5)
    ap.add_argument('--v-max', type=float, default=5.0)
    ap.add_argument('--w-wall', type=float, default=400.0)
    ap.add_argument('--w-steer', type=float, default=200.0)
    ap.add_argument('--w-smooth', type=float, default=0.3)
    ap.add_argument('--pin-apex', type=float, default=-1.0, metavar='TOL',
                    help='[m] keep the line within TOL of the start line at its apexes in the stretch (curvature peaks\n'
                         'above --apex-kappa), so that the inside stays closed there; < 0 = free')
    ap.add_argument('--apex-kappa', type=float, default=0.7, help='[1/m] an apex is a peak of |curvature| above this')
    ap.add_argument('--apex-half', type=float, default=0.3, help='[m] pinned this far before and after each apex')
    ap.add_argument('--w-pin', type=float, default=2e4)
    ap.add_argument('--spacings', default='2.5,1.5,1.0,0.6', help='[m] between the knots, coarse to fine')
    ap.add_argument('--rounds', type=int, default=4, help='rounds per spacing, at most')
    ap.add_argument('--step', type=float, default=0.3, help='[m] largest sideways move per round')
    a = ap.parse_args()

    steer = float(np.arctan(0.33 * a.kappa / 0.97))     # Problem penalizes above 0.97 x tan(steer) / 0.33
    prob = Problem(a.map, types.SimpleNamespace(
        a_lat=a.a_lat, a_lon=a.a_lon, v_min=1.0, v_max=a.v_max, clearance=a.clearance, steer_left=steer,
        steer_right=steer, w_wall=a.w_wall, w_steer=a.w_steer, w_smooth=a.w_smooth))
    xy0 = np.loadtxt(a.start, delimiter=',', comments='#', ndmin=2)[:, :2]
    n = len(xy0)
    seg = np.hypot(*(np.roll(xy0, -1, axis=0) - xy0).T)
    ds = float(np.median(seg))
    i0, m = int(round(a.s0 / ds)), int(round((a.s1 - a.s0) / ds))
    idx = (i0 + np.arange(m + 1)) % n
    print(f'{pathlib.Path(a.start).name}: {n} points, lap {seg.sum():.1f} m; the stretch: {m * ds:.1f} m from s {a.s0:.1f} m '
          f'({len(idx)} points), |kappa| <= {a.kappa} 1/m, clearance >= {a.clearance} m')

    # the apexes of the start line in the stretch: peaks of |curvature|
    pin = np.zeros(0, dtype=int)
    if a.pin_apex >= 0.0:
        k0_ = np.abs(lines.curvature(xy0, smooth=0.2))[idx]
        peaks = [q for q in range(1, len(idx) - 1) if k0_[q] > a.apex_kappa and k0_[q] >= k0_[q - 1] and k0_[q] > k0_[q + 1]]
        h_ = max(int(round(a.apex_half / ds)), 0)
        pin = np.unique(np.concatenate([idx[max(q - h_, 0):q + h_ + 1] for q in peaks])) if peaks else pin
        print('apexes pinned within %.2f m: ' % a.pin_apex + ', '.join(
            f's {((a.s0 + q * ds) % seg.sum()):.1f} m (kappa {lines.curvature(xy0, smooth=0.2)[idx[q]]:+.2f}, wall {prob.clearance(xy0[idx[q]:idx[q] + 1])[0]:.2f} m)' for q in peaks))

    def pin_cost(xy):
        if not len(pin):
            return 0.0
        return a.w_pin * float(np.sum(np.maximum(np.hypot(*(xy[pin] - xy0[pin]).T) - a.pin_apex, 0.0) ** 2)) * ds

    def offsets(knots):
        """offset per point of the lap: a spline through the knots in the stretch, 0 (and flat) at its ends"""
        cs = CubicSpline(np.linspace(0.0, 1.0, len(knots) + 4), np.r_[0.0, 0.0, knots, 0.0, 0.0], bc_type='clamped')
        d = np.zeros(n)
        d[idx] = cs(np.linspace(0.0, 1.0, m + 1))
        return d

    def report(xy, tag):
        r = prob.report(xy)
        kap = lines.curvature(xy, smooth=0.2)[idx]
        if len(pin):
            tag += f' [apexes moved up to {np.hypot(*(xy[pin] - xy0[pin]).T).max():.2f} m]'
        print(f'{tag}: lap {r["lap"]:.2f} s, length {r["length"]:.2f} m; in the stretch: clearance {prob.clearance(xy[idx]).min():.2f} m, '
              f'kappa max {kap.max():.2f} left / {-kap.min():.2f} right 1/m (R {1 / max(kap.max(), 1e-6):.2f} / {1 / max(-kap.min(), 1e-6):.2f} m)',
              flush=True)

    report(xy0, 'start')
    xy, rnd, t_start = xy0.copy(), 0, time.time()
    for spacing in [float(q) for q in a.spacings.split(',')]:
        for _ in range(a.rounds):
            rnd += 1
            k = max(int(round(m * ds / spacing)) - 3, 2)

            def f(knots, xy=xy):
                xy_ = lines.offset_line(xy, offsets(knots))
                return prob.cost(xy_) + pin_cost(xy_)

            x, step, evals = np.zeros(k), a.step / 2.0, 0
            fx = f(x)
            while step >= 0.01:     # pattern search: each knot a step to either side, halve when nothing helps
                improved = False
                for j in np.random.default_rng(rnd).permutation(k):
                    for sgn in (1.0, -1.0):
                        y = x.copy()
                        y[j] = np.clip(y[j] + sgn * step, -a.step, a.step)
                        fy = f(y)
                        evals += 1
                        if fy < fx - 1e-5:
                            x, fx, improved = y, fy, True
                            break
                if not improved:
                    step *= 0.5
            xy = lines.offset_line(xy, offsets(x))
            report(xy, f'round {rnd} (knot every {spacing} m, moved up to {np.abs(x).max():.2f} m, {evals} evaluations, {time.time() - t_start:.0f} s)')
            if np.abs(x).max() < 0.02:
                break

    moved = np.hypot(*(xy - xy0).T)
    outside = np.delete(moved, idx)
    print(f'\nmoved by up to {moved.max():.2f} m in the stretch; outside of it by {outside.max() * 1e3:.1f} mm')
    report(xy0, 'before'); report(xy, 'after ')
    # the points every 0.1 m again, as every raceline here (the stretch got longer or shorter: the offsets
    # of a line set are stored per point and are for evenly spaced points)
    xy_plot = xy
    xy = lines.resample_closed(xy)
    _, v = prob.lap(xy)
    yaw = lines.heading(xy)
    with open(a.out, 'w') as fo:
        fo.write('# x_m,y_m,yaw_rad,v_mps\n')
        fo.write(f'# {pathlib.Path(a.start).name} with s {a.s0:.1f}-{a.s1:.1f} m re-optimized for |kappa| <= {a.kappa} 1/m '
                 f'(scripts/optimize_raceline_local.py: clearance {a.clearance}, a_lat {a.a_lat}, a_lon {a.a_lon}, v_max {a.v_max}) '
                 f'on {pathlib.Path(a.map).name}; the rest of the lap is unchanged\n')
        fo.writelines(f'{x:.4f},{y:.4f},{h:.4f},{s:.4f}\n' for (x, y), h, s in zip(xy, yaw, v))
    print(f'wrote {a.out} ({len(xy)} points, every 0.1 m)')

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        print(f'(no picture: {e})')
        return
    xy = xy_plot      # (the picture: point for point against the start line)
    _, v = prob.lap(xy)
    s_seg = a.s0 + np.arange(m + 1) * ds
    _, v0 = prob.lap(xy0)
    k0, k1 = lines.curvature(xy0, smooth=0.2), lines.curvature(xy, smooth=0.2)
    fig = plt.figure(figsize=(15, 8), dpi=110)
    ax = fig.add_axes([0.03, 0.05, 0.52, 0.9])
    free = prob.dist > 0
    ext = [prob.org[0], prob.org[0] + free.shape[1] * prob.res, prob.org[1], prob.org[1] + free.shape[0] * prob.res]
    ax.imshow(np.where(free, 1.0, 0.35), cmap='gray', origin='lower', extent=ext, vmin=0, vmax=1)
    ax.plot(xy0[idx, 0], xy0[idx, 1], 'k-', lw=1.5, label=pathlib.Path(a.start).stem)
    ax.plot(xy[idx, 0], xy[idx, 1], 'r-', lw=2.0, label=pathlib.Path(a.out).stem)
    for q in range(0, m + 1, 10):
        ax.text(xy[idx[q], 0], xy[idx[q], 1], f'{(a.s0 + q * ds) % seg.sum():.0f}', color='blue', fontsize=8)
    lo, hi = xy0[idx].min(axis=0) - 1.5, xy0[idx].max(axis=0) + 1.5
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect('equal'); ax.legend(loc='upper right')
    ax.set_title('the stretch on the map (numbers: station s [m])')
    ax2 = fig.add_axes([0.61, 0.56, 0.37, 0.38])
    ax2.plot(s_seg, k0[idx], 'k-', label='before'); ax2.plot(s_seg, k1[idx], 'r-', label='after')
    for sgn in (1, -1):
        ax2.axhline(sgn * a.kappa, color='gray', ls='--', lw=0.8)
    ax2.axhline(1 / 0.71, color='b', ls=':', lw=0.8); ax2.axhline(-1 / 0.83, color='b', ls=':', lw=0.8)
    ax2.set_ylabel('curvature [1/m] (left > 0)'); ax2.legend(); ax2.grid(alpha=0.3)
    ax2.set_title('dashed: the limit asked for; dotted: the car at full lock (low speed)')
    ax3 = fig.add_axes([0.61, 0.08, 0.37, 0.38])
    ax3.plot(s_seg, v0[idx], 'k-', label='before'); ax3.plot(s_seg, v[idx], 'r-', label='after')
    ax3.set_xlabel('s [m] (beyond the lap length: the next lap)'); ax3.set_ylabel('speed profile [m/s]'); ax3.legend(); ax3.grid(alpha=0.3)
    png = str(pathlib.Path(a.out).with_suffix('.png'))
    fig.savefig(png)
    print('wrote', png)


if __name__ == '__main__':
    main()
