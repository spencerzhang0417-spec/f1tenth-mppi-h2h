#!/usr/bin/env python3
"""One closed lap of the car's own poses out of a bag: the start line for a new map.

    python3 scripts/lap_from_bag.py <bag directory> mppi/maps/<map>_centerline.csv

Drive one clean lap by hand (or with any controller) with the particle filter running on the new
map and record /pf/pose/odom. This takes the shortest stretch of the recording that comes back to
where it began after at least --min-length m, closes it and writes it every 0.1 m as

    # x_m, y_m

which is what scripts/sb_setup_map.sh wants as its start line (it only has to be a closed line
inside the track, in the map's frame and in driving direction: the raceline is optimized from it).
Needs ROS sourced (rosbag2_py).
"""
import argparse
import pathlib

import numpy as np


def read_poses(bag, topic):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    r = rosbag2_py.SequentialReader()
    storage = 'mcap' if list(pathlib.Path(bag).glob('*.mcap')) else 'sqlite3'
    r.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=storage), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    if topic not in types:
        raise SystemExit(f'{topic} is not in the bag (it has: {", ".join(sorted(types))})')
    r.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    cls, out = get_message(types[topic]), []
    while r.has_next():
        _, raw, _ = r.read_next()
        p = deserialize_message(raw, cls).pose.pose.position
        out.append((p.x, p.y))
    return np.array(out)


def first_lap(xy, min_length=8.0, close=0.5, step=0.1):
    """the shortest closed lap in a pose trace, resampled every `step` m, or None"""
    xy = xy[np.r_[True, np.hypot(*np.diff(xy, axis=0).T) > 0.02]]      # standing still: one point
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    best = None
    for i in range(0, len(xy), 5):
        far = np.nonzero(s - s[i] > min_length)[0]
        if len(far) == 0:
            break
        d = np.hypot(*(xy[far] - xy[i]).T)
        if d.min() > close:
            continue
        j = far[np.nonzero(d < close)[0][0]]
        j = j + int(np.argmin(np.hypot(*(xy[j:j + 60] - xy[i]).T)))     # the closest point of that approach
        # (the shortest such loop: from a start point the car only came back to two laps later,
        # the "lap" is two laps)
        if best is None or s[j] - s[i] < best[0]:
            best = (s[j] - s[i], i, j)
    if best is not None:
        _, i, j = best
        lap = np.vstack([xy[i:j], xy[i]])
        sl = np.r_[0.0, np.cumsum(np.hypot(*np.diff(lap, axis=0).T))]
        q = np.arange(0.0, sl[-1], step)
        return np.c_[np.interp(q, sl, lap[:, 0]), np.interp(q, sl, lap[:, 1])]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag')
    ap.add_argument('out')
    ap.add_argument('--topic', default='/pf/pose/odom')
    ap.add_argument('--min-length', type=float, default=8.0, help='[m] a lap is at least this long')
    ap.add_argument('--smooth', type=float, default=0.5, help='[m] moving average along the lap')
    args = ap.parse_args()
    xy = read_poses(args.bag, args.topic)
    lap = first_lap(xy, args.min_length)
    if lap is None:
        raise SystemExit(f'no closed lap in {len(xy)} poses: the car has to come back to within 0.5 m of a point it passed')
    n = max(int(args.smooth / 0.1) // 2, 0)
    if n:
        k = np.ones(2 * n + 1) / (2 * n + 1)
        lap = np.c_[[np.convolve(np.r_[c[-n:], c, c[:n]], k, mode='valid') for c in lap.T]].T
    area = 0.5 * np.sum(lap[:, 0] * np.roll(lap[:, 1], -1) - np.roll(lap[:, 0], -1) * lap[:, 1])
    with open(args.out, 'w') as f:
        f.write('# x_m,y_m\n')
        np.savetxt(f, lap, fmt='%.4f', delimiter=',')
    print(f'{args.out}: one lap of {0.1 * len(lap):.1f} m, {"counter-clockwise" if area > 0 else "clockwise"}, '
          f'from {len(xy)} poses on {args.topic}')


if __name__ == '__main__':
    main()
