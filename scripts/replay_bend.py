#!/usr/bin/env python3
"""Replay the detour planner of mppi_node.py on a bag from the car, step by step, off line.

    source ~/setup_ros2.bash && source ~/jax-env/bin/activate
    python3 scripts/replay_bend.py ~/f1tenth_ws/bags/run_1205_163113 --v-max 6
    python3 scripts/replay_bend.py <bag> --set bend_consistency=2.0      # try a parameter, same data

For every control step of the run it rebuilds what the node had: the pose (from the node's own
bend_<time>.csv), the scan it used (the one whose stamp is pose stamp - dt_trk of h2h_<time>.csv),
that scan brought to the pose (h2h_scan_motion), the obstacle grid with its memory (MapObstacles) and
the plan (detour_offsets). These are the node's own functions, imported from mppi/scripts/mppi_node.py,
with the parameters of mppi/launch/h2h_car_launch.py.

It reports
  1. how well the replay matches what the car computed (the plan logged in bend_<time>.csv): without a
     match nothing below means anything
  2. what must hold for every plan, whatever the parameters:
       start      the planned line starts at the car (its own sideways offset, to the planner's 0.1 m grid)
       free       a plan the planner calls free has no point closer than obs_radius + bend_extra to a blocked cell
       drivable   ... and no curve sharper than the car can turn (the planner's own limits)
  3. how much the plan changes from one step to the next (the planned line 1-5 m ahead, in the track's
     frame), split by whether the plan was free

Not replayed: the moving cars the tracker takes out of the scan (steps with a moving car are left out of
the comparison), and PASS / SWITCHBACK, which plan around another line.
"""
import argparse
import ast
import csv
import dataclasses
import glob
import importlib.util
import os
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
MPPI = HERE.parent / 'mppi'
sys.path.insert(0, str(MPPI / 'scripts'))


def load_csv(path):
    rows = list(csv.reader(open(path)))
    head, rows = rows[0], [r for r in rows[1:] if len(r) == len(rows[0])]
    out = {}
    for i, k in enumerate(head):
        col = [r[i] for r in rows]
        try:
            out[k] = np.array([float(c) for c in col])
        except ValueError:
            out[k] = np.array(col)
    return out


def node_defaults(src):
    """name -> default of every declare_parameter('name', <literal>) in mppi_node.py"""
    out = {}
    for name, val in re.findall(r"declare_parameter\('([A-Za-z0-9_]+)',\s*([^)\n#]+?)\)", src):
        try:
            out.setdefault(name, ast.literal_eval(val.strip()))
        except (ValueError, SyntaxError):
            pass
    return out


def launch_params(args):
    # only car_config() is used: stand-ins for the launch packages (the jax environment cannot import them)
    import types
    for name, attrs in (('launch', ('LaunchDescription',)), ('launch.actions', ('DeclareLaunchArgument', 'OpaqueFunction')),
                        ('launch.substitutions', ('LaunchConfiguration',)), ('launch_ros', ()), ('launch_ros.actions', ('Node',))):
        if name not in sys.modules:
            mod_ = types.ModuleType(name)
            for at in attrs:
                setattr(mod_, at, object)
            sys.modules[name] = mod_
    spec = importlib.util.spec_from_file_location('h2h_car_launch', str(MPPI / 'launch' / 'h2h_car_launch.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a = {name: default for name, default, _ in mod.ARGUMENTS}
    a.update(args)
    return mod.car_config(a)


def read_scans(bag):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import LaserScan
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id=''), rosbag2_py.ConverterOptions('', ''))
    r.set_filter(rosbag2_py.StorageFilter(topics=['/scan']))
    scans = []
    while r.has_next():
        _, data, _ = r.read_next()
        m = deserialize_message(data, LaserScan)
        rg = np.asarray(m.ranges, dtype=np.float64)
        scans.append((m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, rg,
                      m.angle_min + m.angle_increment * np.arange(len(rg)), float(m.range_min)))
    return scans


def load_map(yaml_path):
    txt = open(yaml_path).read()
    get = lambda k: re.search(rf'^{k}:\s*(.+)$', txt, re.M).group(1).strip()
    res = float(get('resolution'))
    org = ast.literal_eval(get('origin'))
    f = open(os.path.join(os.path.dirname(yaml_path), get('image')), 'rb')
    assert f.readline().strip() == b'P5'
    line = f.readline()
    while line.startswith(b'#'):
        line = f.readline()
    w, h = map(int, line.split())
    f.readline()
    img = np.frombuffer(f.read(), dtype=np.uint8).reshape(h, w)
    occ = (255 - img.astype(float)) / 255.0
    # as map_server (trinary): occupied above occupied_thresh, free below free_thresh, else unknown;
    # the node takes occupied and unknown as wall. Row 0 of the grid is the bottom of the picture
    wall = ~(occ < float(get('free_thresh')))
    return wall[::-1].copy(), res, float(org[0]), float(org[1])


def pose_at(buf, t):
    """mppi_node.MPPI.pose_at"""
    if t <= buf[0][0]:
        return buf[0][1:]
    if t >= buf[-1][0]:
        return buf[-1][1:]
    for i in range(len(buf) - 1, 0, -1):
        if buf[i - 1][0] <= t:
            (t0, x0, y0, a0), (t1, x1, y1, a1) = buf[i - 1], buf[i]
            f = (t - t0) / max(t1 - t0, 1e-6)
            da = np.arctan2(np.sin(a1 - a0), np.cos(a1 - a0))
            return x0 + f * (x1 - x0), y0 + f * (y1 - y0), a0 + f * da
    return buf[-1][1:]


def why_not_free(M, path, o_path, obs, cfg, opts, px, py, yaw, v, need):
    """Which rule of mppi_node.plan_lateral_offsets_curv the returned plan breaks: the same limits, worked
    out again for the plan it returned. -> dict(blocked points, grip limit in force, per-station excess)"""
    n_p = len(path)
    ds = float(np.mean(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))))
    offs_f = np.arange(-1.0, 1.0 + 1e-9, 0.05)
    lead = int(round((max(v, 0.0) * opts['lead_time'] + opts['lead_dist']) / ds))
    node = M._offset_costs(path, obs, cfg, need, offs_f, None, lead, opts['hold_blind'])
    mid = int(np.argmin(np.abs(offs_f)))
    on_line = np.nonzero(node[:, mid] >= 1e3)[0]          # the waypoints themselves are blocked there
    ay = opts['ay'] if len(on_line) else 0.0
    v_k = max(float(v), 0.5)
    k_l = opts['curv_scale'] * float(M.yaw_rate(v_k, cfg.MAX_STEER, cfg, np)) / v_k
    k_r = opts['curv_scale'] * -float(M.yaw_rate(v_k, cfg.MIN_STEER, cfg, np)) / v_k
    station, step = opts['station'], 0.1
    k_grip = 0.0
    if ay > 0.0:
        k_grip = ay / max(v, 1.0) ** 2
        k_l, k_r = min(k_l, k_grip), min(k_r, k_grip)
        station = max(station, float(np.sqrt(step / k_grip)))
    if opts.get('station_auto', False):
        station = max(station, float(np.sqrt(step / max(min(k_l, k_r), 1e-3))))
    L = max(1, int(round(station / ds)))
    sta = np.arange(0, n_p, L)
    if len(sta) < 3:
        return None
    nx, ny = -np.sin(path[:, 2]), np.cos(path[:, 2])

    def kappa(ax, ay_, bx, by, cx, cy):
        cross = (bx - ax) * (cy - ay_) - (by - ay_) * (cx - ax)
        den = np.hypot(bx - ax, by - ay_) * np.hypot(cx - bx, cy - by) * np.hypot(cx - ax, cy - ay_) + 1e-9
        return 2.0 * cross / den
    x0, y0 = path[sta, 0], path[sta, 1]
    k_base = np.zeros(len(sta))
    k_base[1:-1] = kappa(x0[:-2], y0[:-2], x0[1:-1], y0[1:-1], x0[2:], y0[2:])
    k_base[0] = k_base[1]
    lim_l, lim_r = np.maximum(k_l, 1.05 * k_base), np.maximum(k_r, -1.05 * k_base)
    o = o_path[sta]
    sx, sy = x0 + o * nx[sta], y0 + o * ny[sta]
    start = (px - path[0, 0]) * nx[0] + (py - path[0, 1]) * ny[0]
    slope = float(np.tan(np.clip(np.arctan2(np.sin(yaw - path[0, 2]), np.cos(yaw - path[0, 2])), -1.2, 1.2)))
    o_back = o[0] - slope * L * ds
    bx0 = path[0, 0] - L * ds * np.cos(path[0, 2]) + o_back * nx[0]
    by0 = path[0, 1] - L * ds * np.sin(path[0, 2]) + o_back * ny[0]
    kap = np.zeros(len(sta))
    kap[1:-1] = kappa(sx[:-2], sy[:-2], sx[1:-1], sy[1:-1], sx[2:], sy[2:])
    kap[0] = kappa(bx0, by0, sx[0], sy[0], sx[1], sy[1])
    jj = np.arange(len(sta) - 1)
    over = np.maximum(kap[jj] - lim_l[jj], 0.0) / lim_l[jj] + np.maximum(-kap[jj] - lim_r[jj], 0.0) / lim_r[jj]
    kf = np.clip(np.round((o_path + 1.0) / 0.05).astype(int), 0, len(offs_f) - 1)
    blocked = np.nonzero(node[np.arange(n_p), kf] >= 1e3)[0]
    return dict(blocked=blocked * ds, on_line=on_line * ds, grip=k_grip, station=L * ds, over=over, d=sta[jj] * ds,
                kap=kap[jj], lim=np.where(kap[jj] >= 0, lim_l[jj], lim_r[jj]), slope=slope, start=start,
                k_steer=(opts['curv_scale'] * float(M.yaw_rate(v_k, cfg.MAX_STEER, cfg, np)) / v_k))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('bag')
    ap.add_argument('--logs', default=os.path.expanduser('~/h2h_logs'))
    ap.add_argument('--log-tag', default='', help="h2h_<tag>.csv / bend_<tag>.csv ('' = the pair that starts closest to the bag)")
    ap.add_argument('--map', default=os.path.expanduser('~/f1tenth_ws/src/particle_filter/maps/final_track_filled.yaml'))
    ap.add_argument('--track', default='final_track_v6')
    # the launch arguments of the run (defaults: what ~/setup_ros2.bash h2h gives)
    ap.add_argument('--v-max', default='5.0')
    ap.add_argument('--a-lat', default='2.8')
    ap.add_argument('--understeer', default='true')
    ap.add_argument('--latency-split', default='true')
    ap.add_argument('--params', default='{"bend_ay": 3.7}', help='the params:= json of the run')
    ap.add_argument('--run-set', action='append', default=[], metavar='NAME=VALUE',
                    help='a node parameter the RUN had that the launch file no longer has (e.g. an older default)')
    ap.add_argument('--set', action='append', default=[], metavar='NAME=VALUE',
                    help='a node parameter to try instead of the one of the run (may be given more than once)')
    ap.add_argument('--out', default='', help='npz with every replayed plan')
    ap.add_argument('--why', action='store_true', help='for the plans that are not free: which rule they break')
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--pose-npz', default='', metavar='FILE:BLEND',
                    help='the poses of another pose fusion instead of the logged ones: F_t, F_rec, F_P, blends of an npz\n'
                         '(the fused poses of the bag, each with the pose a PoseFuser with that blend_yaw gives then).\n'
                         'The car drove what it drove: this only shows what the planner would have seen and planned')
    ap.add_argument('--window', default='', metavar='T0,T1', help='only the steps between these unix times')
    ap.add_argument('--dump', default='', metavar='T,T,...:FILE', help='the grid and the plan of the steps nearest these unix times, as a pickle')
    a = ap.parse_args()

    import mppi_node as M
    src = (MPPI / 'scripts' / 'mppi_node.py').read_text()
    defaults = node_defaults(src)
    par = launch_params(dict(track=a.track, v_max=a.v_max, a_lat=a.a_lat, understeer=a.understeer,
                             latency_split=a.latency_split, params=a.params, log='false'))
    for kv in a.run_set:
        k, v = kv.split('=', 1)
        par[k] = ast.literal_eval(v)
    tried = {}
    for kv in a.set:
        k, v = kv.split('=', 1)
        tried[k] = ast.literal_eval(v)
    par.update(tried)

    def P(name):
        if name in par:
            return par[name]
        if name in defaults:
            return defaults[name]
        raise KeyError(f'no value for parameter {name}')

    # ---- the config, as MPPI.__init__ builds it (the parts the grid and the planner read) ----
    left = float(P('max_steer_left')); right = float(P('max_steer_right')); ms = abs(float(P('max_steer')))
    cfg = dataclasses.replace(
        M.MPPIConfig(), WB=M.MPPIConfig.WB / float(np.clip(P('yaw_gain'), 0.5, 1.5)),
        UNDERSTEER_K=float(np.clip(P('understeer_k'), 0.0, 0.05)), UNDERSTEER_AY=max(float(P('understeer_ay')), 0.0),
        YAW_GAIN_LEFT=float(np.clip(P('yaw_gain_left'), 0.5, 1.5)), YAW_GAIN_RIGHT=float(np.clip(P('yaw_gain_right'), 0.5, 1.5)),
        MAX_STEER=left if left >= 0 else ms, MIN_STEER=-(right if right >= 0 else ms),
        OBS_CELLS=int(P('obs_cells')) if 'obs_cells' in par or 'obs_cells' in defaults else M.MPPIConfig.OBS_CELLS,
        OBS_RADIUS=float(P('obs_radius')), OBS_MARGIN=float(P('obs_margin')), OFFTRACK_PENALTY=0.0)
    lidar_offset = float(P('lidar_offset'))
    opts_wp = dict(M.WAYPOINTS['levine'])
    for k in ('v_min', 'v_max', 'a_lat', 'a_lon'):
        opts_wp[k] = float(P(k))
    opts_wp['ccw'] = None   # waypoint_direction 'keep'
    wp_path = str(MPPI / 'waypoints' / P('waypoint_file'))
    wps = M.load_waypoints(wp_path, *M.detect_columns(wp_path), **opts_wp)
    N, ds = len(wps), 0.1

    wall, res, ox, oy = load_map(a.map)
    map_obs = M.MapObstacles(wall, res, ox, oy, depth=float(P('obstacle_depth')), decay=float(P('obstacle_decay')),
                             mem_range=float(P('obstacle_range')), wall_margin=float(P('obstacle_wall_margin')))

    def lookahead_at(v):
        base, fast = float(P('bend_lookahead')), float(P('bend_lookahead_fast'))
        return base if fast <= base else float(np.clip(max(v, 0.0) * float(P('bend_look_time')), base, fast))

    def grid_ahead_at(v):
        ahead = float(P('map_grid_ahead'))
        if float(P('bend_lookahead_fast')) > 0.0:
            ahead = max(ahead, lookahead_at(v) - 0.5 * cfg.OBS_CELLS * cfg.OBS_RES)
        return ahead

    need = cfg.OBS_RADIUS + float(P('bend_extra'))

    # ---- the run ----
    scans = read_scans(a.bag)
    st = np.array([s[0] for s in scans])
    tag = a.log_tag
    if not tag:
        import time as _t
        tags = [g for g in (os.path.basename(f)[5:-4] for f in glob.glob(os.path.join(a.logs, 'bend_*.csv')))
                if re.fullmatch(r'\d{8}_\d{6}', g)]
        t_of = lambda g: _t.mktime(_t.strptime(g, '%Y%m%d_%H%M%S'))
        tags = [g for g in tags if t_of(g) < st[-1]]          # the node was started before the bag ended
        if not tags:
            raise SystemExit(f'no bend_<time>.csv in {a.logs} for this bag: give --log-tag')
        tag = min(tags, key=lambda g: abs(t_of(g) - st[0]))
    h = load_csv(os.path.join(a.logs, f'h2h_{tag}.csv'))
    b = load_csv(os.path.join(a.logs, f'bend_{tag}.csv'))
    print(f'bag {os.path.basename(a.bag.rstrip("/"))}: {len(scans)} scans; logs {tag}: {len(b["t"])} planned steps')
    print('parameters: ' + ', '.join(f'{k} {P(k)}' for k in (
        'v_max', 'a_lat', 'bend_ay', 'bend_lookahead', 'bend_lookahead_fast', 'bend_extra', 'bend_lead_time', 'bend_lead_dist',
        'bend_station', 'bend_station_auto', 'bend_consistency', 'bend_gentle', 'obs_radius', 'obstacle_wall_margin', 'map_grid_ahead'))
          + (f'   TRIED: {tried}' if tried else ''))
    for k in ('use_map_prior', 'shift_ref', 'bend_curvature', 'h2h_scan_motion'):
        if not P(k):
            raise SystemExit(f'{k} is off in this configuration: this replay is for the map-prior curvature planner')
    if float(P('grid_width')) > 0.0:
        raise SystemExit('grid_width > 0 is not replayed')

    hi = np.searchsorted(h['t'], b['t'], side='right') - 1     # h2h_ row of each bend_ row (t = the pose's stamp)
    okrow = (hi >= 0) & (b['t'] - h['t'][np.clip(hi, 0, None)] < 0.6)
    frame_s = np.r_[0.0, np.cumsum(np.hypot(np.diff(wps[:, 0]), np.diff(wps[:, 1])))]

    pose_buf, scan_k, scan_pose, mem_k, prev = [], -1, None, -1, None
    R = dict(i=[], plan=[], ok=[], i0=[], start=[], log_ok=[], cmp=[], free_bad=[], curv_bad=[], state=[], nmov=[],
             v=[], s=[], dmax=[], vlim=[], omax=[])
    plans, why = [], []
    win = [float(q) for q in a.window.split(',')] if a.window else None
    dump_t = [float(q) for q in a.dump.rsplit(':', 1)[0].split(',')] if a.dump else []
    dump_j = {int(np.argmin(np.abs(b['t'] - q))) for q in dump_t}
    dumped = []
    alt = None
    if a.pose_npz:
        zf, zb = a.pose_npz.rsplit(':', 1)
        Zp = np.load(zf)
        alt = (Zp['F_t'], Zp['F_rec'], Zp['F_P'][int(np.argmin(np.abs(Zp['blends'] - float(zb))))])
        n_alt, d_alt = 0, []
    for j in range(len(b['t'])):
        if not okrow[j]:
            continue
        if win and not (win[0] <= b['t'][j] <= win[1]):
            continue
        k = hi[j]
        px, py, yaw, v = b['x'][j], b['y'][j], b['yaw'][j], b['v'][j]
        t_pose, dt_trk = h['t'][k], h['dt_trk'][k]
        if alt is not None:
            # the recorded fused pose this step ran on: the one within 0.2 s that is where the log says
            lo_, hi_ = np.searchsorted(alt[0], [t_pose - 0.2, t_pose + 0.2])
            if hi_ > lo_:
                dd = np.hypot(alt[1][lo_:hi_, 0] - px, alt[1][lo_:hi_, 1] - py)
                q = lo_ + int(np.argmin(dd))
                if dd.min() < 0.05 and np.isfinite(alt[2][q]).all():
                    d_alt.append(np.degrees(np.arctan2(np.sin(alt[2][q, 2] - yaw), np.cos(alt[2][q, 2] - yaw))))
                    px, py, yaw = (float(u) for u in alt[2][q])
                    n_alt += 1
        if pose_buf and t_pose - pose_buf[-1][0] > 1.0:
            pose_buf, scan_pose = [], None      # a gap in the log (the node was restarted or stood): start over
        pose_buf.append((t_pose, px, py, yaw))
        pose_buf = pose_buf[-100:]
        # the scan the node had: its stamp is the pose's stamp - dt_trk (clipped to 0 .. 0.3 in the log)
        kk = int(np.argmin(np.abs(st - (t_pose - dt_trk)))) if 0.0 < dt_trk < 0.3 else int(np.searchsorted(st, t_pose) - 1)
        if kk < 0:
            continue
        if kk != scan_k or scan_pose is None:
            scan_k, scan_pose = kk, pose_at(pose_buf, st[kk])
        _, ranges, angles, range_min = scans[kk]
        # mppi_node.MPPI.h2h_step, h2h_scan_motion: the returns where they are, seen from the pose of now
        lx, ly = px + lidar_offset * np.cos(yaw), py + lidar_offset * np.sin(yaw)
        sx, sy, syaw = scan_pose
        good = np.isfinite(ranges) & (ranges > max(range_min, 0.1))
        r0 = np.where(good, ranges, 0.0)
        wx = sx + lidar_offset * np.cos(syaw) + r0 * np.cos(syaw + angles) - lx
        wy = sy + lidar_offset * np.sin(syaw) + r0 * np.sin(syaw + angles) - ly
        rg = np.where(good, np.hypot(wx, wy), ranges)
        a_now = np.arctan2(wy, wx) - yaw
        an = np.where(good, np.arctan2(np.sin(a_now), np.cos(a_now)), angles)
        # odom_callback: memory once per scan, then the grid, then the plan
        if mem_k != kk:
            map_obs.update(rg, an, range_min, px, py, yaw, lidar_offset)
            mem_k = kk
        obs = map_obs.local_grid(rg, an, range_min, px, py, yaw, lidar_offset, cfg, ahead=grid_ahead_at(v))
        opts = dict(lookahead=lookahead_at(v), extra=float(P('bend_extra')), lead_time=float(P('bend_lead_time')),
                    lead_dist=float(P('bend_lead_dist')), hold_blind=bool(P('bend_hold_blind')),
                    curvature=bool(P('bend_curvature')), curv_scale=float(P('bend_curv_scale')),
                    station=float(P('bend_station')), consistency=float(P('bend_consistency')), map_prior=True,
                    ay=float(P('bend_ay')), gentle=bool(P('bend_gentle')),
                    station_auto=bool(P('bend_station_auto')), info={})
        path, o_path, i0, ok = M.detour_offsets(wps, px, py, yaw, v, obs, (rg, an), lidar_offset, cfg, opts, prev)
        o_path = np.asarray(o_path, dtype=float)
        prev = (i0, o_path)

        # ---- what the car logged for this step ----
        logged = np.array([b[f'o{q}'][j] for q in range(1, 9)])
        mine = np.array([o_path[10 * q] if 10 * q < len(o_path) else np.nan for q in range(1, 9)])
        # ---- what must hold ----
        nx, ny = -np.sin(path[0, 2]), np.cos(path[0, 2])
        start = (px - path[0, 0]) * nx + (py - path[0, 1]) * ny
        bx = path[:, 0] - o_path * np.sin(path[:, 2]); by = path[:, 1] + o_path * np.cos(path[:, 2])
        dist, gx, gy = obs
        c = np.floor((bx - float(gx)) / cfg.OBS_RES).astype(int); r = np.floor((by - float(gy)) / cfg.OBS_RES).astype(int)
        inside = (r >= 0) & (r < dist.shape[0]) & (c >= 0) & (c < dist.shape[0])
        clr = np.full(len(bx), np.inf); clr[inside] = np.asarray(dist)[r[inside], c[inside]]
        # (the planner tests the offsets of its 0.05 m grid; the line between two stations is in between)
        free_bad = int(np.sum(clr < need - 0.5 * cfg.OBS_RES - 0.025))
        R['i'].append(j); R['ok'].append(bool(ok)); R['i0'].append(i0); R['start'].append(o_path[0] - np.clip(start, -1.0, 1.0))
        R['log_ok'].append(bool(b['ok'][j])); R['cmp'].append(mine - logged); R['free_bad'].append(free_bad)
        R['state'].append(h['state'][k]); R['nmov'].append(int(h['n_moving'][k])); R['v'].append(v); R['s'].append(frame_s[i0])
        R['dmax'].append(float(np.nanmin(clr)))
        R['vlim'].append(float(np.min(opts['info']['v_lim'])) if 'v_lim' in opts['info'] else np.inf)
        R['omax'].append(float(np.max(np.abs(o_path - o_path[0]))))
        if j in dump_j:
            dumped.append(dict(t=b['t'][j], pose=(px, py, yaw, v), dist=np.asarray(dist), gx=float(gx), gy=float(gy), path=path.copy(),
                               o=o_path.copy(), ok=bool(ok), scan_xy=(lx + rg[good] * np.cos(yaw + an[good]), ly + rg[good] * np.sin(yaw + an[good])),
                               mem=np.argwhere(map_obs.mem >= map_obs.hit_thresh), map=(res, ox, oy), need=need,
                               radius=cfg.OBS_RADIUS, margin=cfg.OBS_MARGIN, state=h['state'][k], logged=logged))
        why.append(why_not_free(M, path, o_path, obs, cfg, opts, px, py, yaw, v, need) if a.why else None)
        plans.append(o_path)

    if alt is not None:
        print(f'poses from {a.pose_npz}: {n_alt} of {len(R["i"])} steps; heading against the logged one: rms '
              f'{np.sqrt(np.mean(np.square(d_alt))) if d_alt else np.nan:.2f} deg, max {np.max(np.abs(d_alt)) if d_alt else np.nan:.1f} deg')
    if a.dump:
        import pickle
        pickle.dump(dumped, open(a.dump.rsplit(':', 1)[1], 'wb'))
        print('wrote', a.dump.rsplit(':', 1)[1], f'({len(dumped)} steps)')
    n = len(R['i'])
    for k in ('ok', 'log_ok', 'start', 'free_bad', 'nmov', 'v', 's', 'i0', 'dmax', 'vlim', 'omax'):
        R[k] = np.array(R[k])
    R['cmp'] = np.array(R['cmp']); R['state'] = np.array(R['state'])
    moving = R['v'] > 0.5
    plain = moving & (R['state'] == 'FREE') & (R['nmov'] == 0)
    print(f'\nreplayed {n} steps; {moving.sum()} with the car moving, {plain.sum()} of them FREE with no moving car in the scan')

    if not tried:
        print('\n1. the replay against what the car computed (FREE, no moving car):')
        d = np.abs(R['cmp'][plain]); fin = np.isfinite(d)
        print(f'   plan free / not free: the same in {100 * np.mean(R["ok"][plain] == R["log_ok"][plain]):.1f} % of the steps '
              f'(car: free in {100 * R["log_ok"][plain].mean():.0f} %, replay: {100 * R["ok"][plain].mean():.0f} %)')
        print(f'   offset of the plan 1..8 m ahead, replay - car: median |diff| {np.median(d[fin]):.3f} m, '
              f'90 % within {np.percentile(d[fin], 90):.2f} m, within 0.1 m in {100 * np.mean(d[fin] <= 0.1001):.0f} % of the points')
        both = plain & (R['ok'] == R['log_ok'])
        d2 = np.abs(R['cmp'][both]); f2 = np.isfinite(d2)
        print(f'   ... in the steps where both agree on free / not free: within 0.1 m in {100 * np.mean(d2[f2] <= 0.1001):.0f} %')
    else:
        print('\n1. (a parameter was changed: no comparison with what the car computed)')

    print('\n2. what must hold for every plan (all steps with the car moving):')
    st_err = np.abs(R['start'][moving])
    print(f'   start     the plan starts at the car: |first offset - the car\'s own| median {np.median(st_err):.3f} m, '
          f'max {st_err.max():.3f} m, more than 0.06 m in {int(np.sum(st_err > 0.06))} of {moving.sum()} steps')
    okm = moving & R['ok']
    print(f'   free      plans called free: {okm.sum()}; with a point closer than {need:.2f} m to a blocked cell: '
          f'{int(np.sum(R["free_bad"][okm] > 0))}')
    bad = moving & ~R['ok']
    print(f'   (plans called NOT free: {bad.sum()} = {100 * bad.sum() / max(moving.sum(), 1):.0f} %; '
          f'{int(np.sum(R["free_bad"][bad] > 0))} of them have points closer than {need:.2f} m, the rest fail on a curve)')

    print('\n3. how much the plan changes from one step to the next (the line 1-5 m ahead of the car):')
    jump = np.full(n, np.nan)
    for q in range(1, n):
        shift = (R['i0'][q] - R['i0'][q - 1]) % N
        o0, o1 = plans[q - 1], plans[q]
        if shift > 30 or R['i'][q] - R['i'][q - 1] != 1:
            continue
        m = min(len(o1), len(o0) - shift)
        seg = slice(10, min(51, m))
        if seg.stop - seg.start < 10:
            continue
        jump[q] = float(np.max(np.abs(o1[seg] - o0[shift + seg.start:shift + seg.stop])))
    okp = np.r_[True, R['ok'][:-1]]
    regions = (('straight s 2-13, above 4.5 m/s', (R['s'] >= 2) & (R['s'] < 13) & (R['v'] > 4.5)),
               ('braking zone s 13-21, above 2.5 m/s', (R['s'] >= 13) & (R['s'] < 21) & (R['v'] > 2.5)),
               ('the whole lap, above 1 m/s', R['v'] > 1.0))
    for name, reg in regions:
        reg = reg & np.isfinite(jump)
        if reg.sum() < 5:
            continue
        print(f'   {name}: {reg.sum()} steps, plan not free in {100 * np.mean(~R["ok"][reg]):.0f} %; '
              f'jump median {np.median(jump[reg]):.2f} m, 90 % below {np.percentile(jump[reg], 90):.2f} m, '
              f'above 0.3 m in {100 * np.mean(jump[reg] > 0.3):.0f} % of the steps')
        if not a.quiet:
            for nm, sel in (('free -> free', R['ok'] & okp), ('free <-> not free', R['ok'] != okp), ('not free -> not free', ~R['ok'] & ~okp)):
                q = reg & sel
                if q.sum() >= 5:
                    print(f'       {nm:22s} {q.sum():4d} steps: median {np.median(jump[q]):.2f} m, above 0.3 m in {100 * np.mean(jump[q] > 0.3):.0f} %')
    print('\n3b. detours on the main straight (s 62-20 m, above 3 m/s, the plan more than 0.35 m to the side of the car):')
    st_ = moving & ((R['s'] < 20) | (R['s'] > 62)) & (R['v'] > 3.0) & (R['omax'] > 0.35)
    if st_.sum() >= 5:
        capd = st_ & (R['vlim'] < R['v'] - 0.2)
        print(f'   {st_.sum()} steps; plan free in {100 * R["ok"][st_].mean():.0f} %; the plan asks for a speed more than 0.2 m/s below the car\'s '
              f'in {100 * capd.sum() / st_.sum():.0f} % of them (the speed asked for there: median {np.median(R["vlim"][capd]) if capd.any() else float("nan"):.2f} m/s, '
              f'the car at {np.median(R["v"][capd]) if capd.any() else float("nan"):.2f}); largest sideways move median {np.median(R["omax"][st_]):.2f} m')
    if a.why:
        print('\n4. the plans that are not free: which rule of the planner they break')
        for name, reg in regions:
            q = [i for i in np.nonzero(reg & moving & ~R['ok'])[0] if why[i] is not None]
            if len(q) < 5:
                continue
            W = [why[i] for i in q]
            blk = np.array([len(w['blocked']) > 0 for w in W])
            c0 = np.array([w['over'][0] > 0 for w in W])                       # the first curve: the one that starts at the car
            cl = np.array([np.any(w['over'][1:] > 0) for w in W])
            grip = np.array([w['grip'] > 0 for w in W])
            tot = np.sum(reg & moving)
            print(f'   {name}: {len(q)} of {tot} plans not free')
            print(f'       a point too close to a blocked cell: {100 * blk.mean():.0f} %;   a curve too sharp: {100 * (c0 | cl).mean():.0f} % '
                  f'(the first curve, from the car\'s own position and heading: {100 * c0.mean():.0f} %; a later one: {100 * cl.mean():.0f} %)')
            print(f'       the grip limit bend_ay / v^2 in force (something stands on the waypoints within the plan): {100 * grip.mean():.0f} % of them')
            g = [w for w in W if w['grip'] > 0]
            if g:
                print(f'           there: allowed curvature {np.median([w["grip"] for w in g]):.2f} 1/m (R {1 / np.median([w["grip"] for w in g]):.1f} m; '
                      f'the steering alone: {np.median([w["k_steer"] for w in g]):.2f} 1/m), stations {np.median([w["station"] for w in g]):.1f} m apart; '
                      f'the waypoints are blocked from {np.median([w["on_line"][0] for w in g]):.1f} m ahead (median), '
                      f'the first too sharp curve {np.median([w["d"][np.nonzero(w["over"] > 0)[0][0]] for w in g if np.any(w["over"] > 0)] or [np.nan]):.1f} m ahead')
            ng = [w for w in W if w['grip'] == 0 and np.any(w['over'] > 0)]
            if ng:
                first = np.array([np.nonzero(w['over'] > 0)[0][0] for w in ng])
                print(f'           without it ({len(ng)} plans with a too sharp curve): the first one is the curve at the car in {100 * np.mean(first == 0):.0f} %; '
                      f'there the car is {np.median([abs(w["start"]) for w in ng]):.2f} m off the waypoints and its heading {np.degrees(np.median([abs(np.arctan(w["slope"])) for w in ng])):.0f} deg off theirs (medians)')
        np.save('/tmp/replay_why.npy', np.array([None if w is None else (w['grip'], w['over'], w['d'], len(w['blocked'])) for w in why], dtype=object), allow_pickle=True)
    if a.out:
        np.savez(a.out, i=np.array(R['i']), ok=R['ok'], i0=R['i0'], s=R['s'], v=R['v'], jump=jump, vlim=R['vlim'], omax=R['omax'],
                 plans=np.array([np.pad(p, (0, max(130 - len(p), 0)), constant_values=np.nan)[:130] for p in plans]))
        print('wrote', a.out)


if __name__ == '__main__':
    main()
