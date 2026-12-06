#!/usr/bin/env python3
"""A line set (<raceline>_apex.json of make_apex_lines.py) carried over to a changed raceline.

    python3 scripts/transfer_line_set.py mppi/waypoints/final_track_v6_raceline.csv mppi/waypoints/final_track_v7_raceline.csv

The attack (late apex) and defend (early apex) lines stay where they are ON THE MAP; they are stored as
sideways offsets from the raceline per point, so for another raceline the offsets are worked out again:
for every point of the new raceline, the distance along its normal to the old attack / defend line. The
corners keep their place too: every station s_... of a corner becomes the station of the nearest point of
the new raceline. Nothing is optimized again. (As final_track_v6's set was made from v5's.)
The new raceline must have its points every 0.1 m (optimize_raceline*.py write it so).

    ... --drop corner7      a corner whose lines do not carry over: it is left out and the lines are the new
                            raceline there (offsets 0), as everywhere the raceline has moved

This only works for corners where the raceline has NOT moved. final_track_v7 (s 49.5-2.0 re-optimized, up to
0.84 m from v6): corner7's defend line came back 43 cm off and its s_end at 60.65 m instead of ~58 (the
nearest point of the new line is on the next bend of the S). Its lines were made around v6's line through
exactly that stretch; they have to be made again with make_apex_lines.py, not carried over.
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'mppi' / 'scripts'))
import lines  # noqa: E402


def signed_offset(base, line):
    """per point of `base`: how far `line` (closed polyline) is along base's left normal"""
    yaw = lines.heading(base)
    nx, ny = -np.sin(yaw), np.cos(yaw)
    a, b = line, np.roll(line, -1, axis=0)
    out = np.zeros(len(base))
    for i, p in enumerate(base):
        ab = b - a
        t = np.clip(np.sum((p - a) * ab, axis=1) / np.maximum(np.sum(ab * ab, axis=1), 1e-12), 0.0, 1.0)
        q = a + t[:, None] * ab
        k = int(np.argmin(np.hypot(*(q - p).T)))
        out[i] = (q[k, 0] - p[0]) * nx[i] + (q[k, 1] - p[1]) * ny[i]
    return out


def main():
    old_csv, new_csv = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    drop = sys.argv[sys.argv.index('--drop') + 1].split(',') if '--drop' in sys.argv else []
    old_json = old_csv.with_name(old_csv.stem + '_apex.json')
    new_json = new_csv.with_name(new_csv.stem + '_apex.json')
    old = np.loadtxt(old_csv, delimiter=',', comments='#', ndmin=2)[:, :2]
    new = np.loadtxt(new_csv, delimiter=',', comments='#', ndmin=2)[:, :2]
    seg = np.hypot(*(np.roll(new, -1, axis=0) - new).T)
    if seg.max() - seg.min() > 0.005:
        raise SystemExit(f'{new_csv.name}: the points are {seg.min():.3f}-{seg.max():.3f} m apart, not every 0.1 m')
    ls = json.load(open(old_json))
    if ls['n'] != len(old):
        raise SystemExit(f'{old_json.name} is for {ls["n"]} points, {old_csv.name} has {len(old)}')
    ds_old, ds_new = float(ls['ds']), float(seg.mean())
    out = dict(ls)
    out['raceline'], out['n'], out['ds'] = new_csv.name, len(new), round(ds_new, 6)
    # where the raceline has moved (further than 1 cm from the old one), and in the corners left out
    a_, b_ = old, np.roll(old, -1, axis=0)
    def to_old(p):
        ab = b_ - a_
        t = np.clip(np.sum((p - a_) * ab, axis=1) / np.maximum(np.sum(ab * ab, axis=1), 1e-12), 0.0, 1.0)
        d = np.hypot(*(a_ + t[:, None] * ab - p).T)
        k = int(np.argmin(d))
        return float(d[k]), k, float(t[k])
    near = [to_old(p) for p in new]
    moved = np.array([q[0] > 0.01 for q in near])
    i_old = np.array([q[1] for q in near])
    t_old = np.array([q[2] for q in near])
    zero = np.zeros(len(new), dtype=bool)
    for c in ls['corners']:
        if c['name'] in drop:
            sv = [v for k, v in c.items() if k.startswith('s_') and isinstance(v, (int, float))]
            lo, hi = int(min(sv) / ds_old), int(max(sv) / ds_old)
            zero |= (i_old >= lo) & (i_old <= hi)
    if drop:
        zero |= moved
    for key in ('attack', 'defend'):
        d_old = np.asarray(ls[key], dtype=float)
        line = lines.offset_line(old, d_old)
        d_new = signed_offset(new, line)
        # where the old line IS the old raceline, the new offset is the change of the raceline: 0 when it has not moved
        # where the raceline has not moved the offset is the old one, at the same place along the line
        # (exact; the distance along the normal is not, for a line 0.9 m away in a bend)
        same = (1.0 - t_old) * d_old[i_old] + t_old * d_old[(i_old + 1) % len(old)]
        d_new = np.where(moved, d_new, same)
        d_new[np.abs(d_new) < 1e-4] = 0.0
        d_new[zero] = 0.0
        keep = ~zero & ~moved
        back = lines.offset_line(new, d_new)
        err = np.array([np.hypot(*(line - p).T).min() for p in back])
        err = err[keep] if drop else err
        print(f'{key}: |offset| up to {np.abs(d_old).max():.2f} m from the old raceline, {np.abs(d_new).max():.2f} m from the new one; '
              f'the line from the new offsets is within {err.max() * 100:.1f} cm of the old line')
        out[key] = [round(float(q), 4) for q in d_new]
    s_new = np.arange(len(new)) * ds_new
    corners = []
    for c in ls['corners']:
        if c['name'] in drop:
            print(f"{c['name']}: left out")
            continue
        c2 = dict(c)
        for k, val in c.items():
            if k.startswith('s_') and isinstance(val, (int, float)):
                p = old[int(round(val / ds_old)) % len(old)]
                c2[k] = round(float(s_new[int(np.argmin(np.hypot(*(new - p).T)))]), 2)
        corners.append(c2)
        print(f"{c['name']}: " + ', '.join(f'{k} {c[k]} -> {c2[k]}' for k in c if k.startswith('s_') and isinstance(c[k], (int, float))))
    out['corners'] = corners
    json.dump(out, open(new_json, 'w'))
    print('wrote', new_json)


if __name__ == '__main__':
    main()
