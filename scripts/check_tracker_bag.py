#!/usr/bin/env python3
"""What the head-to-head tracker makes of a bag from the car, before it is allowed to drive.

    python3 scripts/check_tracker_bag.py <bag directory> --map mppi/maps/<map>.yaml \
        --raceline mppi/waypoints/<line set>_raceline.csv [--from 20 --to 80] [--all]

Needs /scan, /pf/pose/odom, /odom and /sensors/imu/raw in the bag (record them during a dry run:
h2h_car_launch.py dry_run:=true, the car driven by hand), ROS sourced and the workspace venv.
The poses go through the same PoseFuser as on the car, the scans through the same
OpponentTracker, with the map the car localizes on. Printed:

  - how much of the scan is NOT on the map's walls (it should be a few percent: more means the
    map does not fit, or the pose is late),
  - every object the tracker confirmed: when, for how long, where (x, y and station / offset on
    the raceline), its speed along the track, and in how many of its scans it counted as a
    MOVING car. Moving cars are followed and passed; everything else is a standing obstacle.

Alone on the track the list should be empty or all standing. Driven behind another car it should
show that car, moving, with the gap and the speed it really had.
(Race 2 track, bag wobble_1102_1939, no other car: 37 objects in 55 s of driving, things that
stand on the track and are not on the map, and in a third of their scans they counted as moving.)
"""
import argparse
import math
import pathlib
import sys

import numpy as np
import yaml
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'mppi' / 'scripts'))
import h2h as H  # noqa: E402
import lines  # noqa: E402
from pose_fusion import PoseFuser  # noqa: E402


def read_bag(bag):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    r = rosbag2_py.SequentialReader()
    storage = 'mcap' if list(pathlib.Path(bag).glob('*.mcap')) else 'sqlite3'
    r.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=storage), rosbag2_py.ConverterOptions('', ''))
    want = ('/scan', '/pf/pose/odom', '/odom', '/sensors/imu/raw')
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    missing = [t for t in want if t not in types]
    if missing:
        raise SystemExit(f'not in the bag: {", ".join(missing)}')
    r.set_filter(rosbag2_py.StorageFilter(topics=list(want)))
    cls = {t: get_message(types[t]) for t in want}
    ev, angles = [], None      # (receive time, kind, data)
    stamp = lambda h: h.stamp.sec + 1e-9 * h.stamp.nanosec
    while r.has_next():
        top, raw, t = r.read_next()
        m = deserialize_message(raw, cls[top])
        t *= 1e-9
        if top == '/scan':
            angles = m.angle_min + m.angle_increment * np.arange(len(m.ranges))
            ev.append((t, 'scan', (stamp(m.header), np.asarray(m.ranges, dtype=float))))
        elif top == '/pf/pose/odom':
            p, q = m.pose.pose.position, m.pose.pose.orientation
            ev.append((t, 'pf', (p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2)))))
        elif top == '/odom':
            ev.append((t, 'v', m.twist.twist.linear.x))
        else:
            ev.append((t, 'imu', m.angular_velocity.z))
    ev.sort(key=lambda e: e[0])
    return ev, angles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag')
    ap.add_argument('--map', required=True, help='the map yaml the particle filter ran on')
    ap.add_argument('--raceline', required=True, help='raceline csv in that map\'s frame')
    ap.add_argument('--from', dest='t0', type=float, default=0.0, help='[s] from the start of the bag')
    ap.add_argument('--to', dest='t1', type=float, default=1e9)
    ap.add_argument('--box', default='true', help='false: a cluster is a whole car body, not its rear box')
    ap.add_argument('--all', action='store_true', help='also list the objects that never counted as moving')
    args = ap.parse_args()

    xy = np.loadtxt(args.raceline, delimiter=',', comments='#', ndmin=2)[:, :2]
    frame = H.TrackFrame(lines.make_waypoints(xy, np.zeros(len(xy)), a_lat=4.3, a_lon=2.5, v_min=1.0, v_max=4.0))
    spec = yaml.safe_load(open(args.map))
    img = np.flipud(np.asarray(Image.open(pathlib.Path(args.map).parent / spec['image']).convert('L'), dtype=float))
    occ = (255.0 - img) / 255.0 if not spec.get('negate', 0) else img / 255.0
    # as the map server publishes it: occupied, free, and everything between = unknown = wall
    frame.set_map(~(occ < spec['free_thresh']), spec['resolution'], spec['origin'][0], spec['origin'][1])
    print(f'raceline {frame.length:.1f} m, track width {(frame.w_left + frame.w_right).min():.2f}-'
          f'{(frame.w_left + frame.w_right).max():.2f} m on the map')

    ev, angles = read_bag(args.bag)
    box = args.box == 'true'
    fuser = PoseFuser(lag=0.125, lever=0.27)       # the laser's pose, as the particle filter gives it
    trk = H.OpponentTracker(frame, depth=0.05 if box else 0.2, center_ahead=0.23 if box else 0.0)
    t_first = ev[0][0]
    v, bias, n_still, uid = 0.0, 0.0, 0, 0
    seen, off_wall, off_line = {}, [], []
    for t, kind, data in ev:
        if kind == 'v':
            v = data
        elif kind == 'imu':
            if abs(v) < 0.02:
                n_still += 1
                if n_still > 25:
                    bias += 0.02 * (data - bias)
            else:
                n_still = 0
            fuser.add_motion(t, v, math.pi / 180.0 * (data - bias))
        elif kind == 'pf':
            fuser.add_pose(t, *data)
        else:
            ts, r = data
            pose = fuser.pose(ts)
            if pose is None:
                continue
            x, y, yaw = pose
            conf = trk.update(r, angles, x, y, yaw, ts)
            if not (args.t0 <= t - t_first <= args.t1):
                continue
            ok = np.isfinite(r) & (r > 0.2) & (r < trk.max_range)
            cl = frame.clearance(x + r[ok] * np.cos(yaw + angles[ok]), y + r[ok] * np.sin(yaw + angles[ok]))
            off_wall.append(((cl > trk.wall_margin).sum(), ok.sum(), v))
            s_e, d_e = frame.frenet(x, y)
            off_line.append(abs(d_e))
            for tr in trk.tracks:
                if not hasattr(tr, 'uid'):
                    uid += 1
                    tr.uid = uid
            for tr in conf:
                seen.setdefault(tr.uid, []).append((t - t_first, v, float(frame.wrap(tr.s - s_e)), tr.d, tr.vs,
                                                    float(tr.moving), tr.x[0], tr.x[1], tr.s))
    if not off_wall:
        raise SystemExit('no scan with a pose in that time window')
    ow = np.array(off_wall, dtype=float)
    drv = ow[:, 2] > 0.5
    pct = lambda m: 100.0 * ow[m, 0].sum() / max(ow[m, 1].sum(), 1.0)
    print(f'{len(ow)} scans ({drv.sum()} while driving); returns within {trk.max_range:.0f} m that are not on a wall '
          f'of the map: {pct(drv):.1f} % driving, {pct(~drv):.1f} % standing')
    print(f'the laser was up to {max(off_line):.2f} m from the raceline (median {np.median(off_line):.2f} m)')
    rows = {k: np.array(q) for k, q in seen.items()}
    moving = {k: q for k, q in rows.items() if q[:, 5].any()}
    n_scan_moving = len({round(q[i, 0], 3) for q in moving.values() for i in np.nonzero(q[:, 5])[0]})
    print(f'{len(rows)} objects confirmed, {len(moving)} of them counted as a moving car at some time '
          f'(in {n_scan_moving} of the {len(ow)} scans)')
    show = rows if args.all else moving
    if show:
        print('  from   for  ego   gap first..last  offset  speed along the track  moving     x      y   station')
        print('   [s]   [s] [m/s]       [m]          [m]    median / max [m/s]    [% scans]  [m]    [m]    [m]')
    for k in sorted(show, key=lambda k: show[k][0, 0]):
        q = show[k]
        print(f'{q[0, 0]:6.1f} {q[-1, 0] - q[0, 0]:5.1f}  {q[:, 1].mean():4.1f}   {q[0, 2]:+5.1f} .. {q[-1, 2]:+5.1f}    '
              f'{np.median(q[:, 3]):+5.2f}      {np.median(q[:, 4]):+5.2f} / {q[:, 4].max():+5.2f}        '
              f'{100 * q[:, 5].mean():3.0f}    {np.median(q[:, 6]):6.2f} {np.median(q[:, 7]):6.2f}  {np.median(q[:, 8]):5.1f}')


if __name__ == '__main__':
    main()
