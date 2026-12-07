#!/usr/bin/env python3
"""The car's own controller node in a closed loop with a model of the car, on this computer, in real time.

    source ~/setup_ros2.bash && source ~/jax-env/bin/activate
    python3 scripts/closed_loop_bench.py --laps 3 --out ~/f1tenth_ws/analysis/work/bench_base
    python3 scripts/closed_loop_bench.py --laps 3 --set steer_std=0.1 --out ...       # try a parameter

What is real: mppi_node.MPPI itself, created with the parameters of mppi/launch/h2h_car_launch.py, its
callbacks called as the car's topics would call them (odom_callback, scan_callback, joy_callback,
speed_callback, the map), on the car's computer, so every step takes the time it takes on the car.
What is a model: the car. A single-track model with sideslip and tyre saturation fitted to the car's bags
(~/f1tenth_ws/analysis/work/fit_plant.py -> plant_params.json: yaw rate rms error 10.6 deg/s on a bag not
used for the fit, the controller's own model 19.9), the steering acting `tau` s after the command, the
speed loop as measured (9.7 x the speed error, at most 3.3 m/s^2). The laser is cast against the particle
filter's map (the walls where the map has them, nothing else on the track), the pose is the model's rear
axle without error.

NOTHING reaches the car: ROS_DOMAIN_ID is set to 77 for this process, the node is never spun (no
subscription delivers, no timer fires), its drive topic is /bench/drive and its publisher is replaced by a
function that only records the command.
"""
import os
os.environ['ROS_DOMAIN_ID'] = '77'
import argparse
import ast
import json
import pathlib
import sys
import time

import numpy as np
import yaml

HERE = pathlib.Path(__file__).resolve().parent
MPPI_DIR = HERE.parent / 'mppi'
sys.path.insert(0, str(MPPI_DIR / 'scripts'))
sys.path.insert(0, str(HERE))


class Plant:
    """single track with sideslip (see fit_plant.py); the state is the centre of mass"""
    def __init__(self, p, x, y, yaw):
        self.p = p
        self.L, self.a = p['L'], p['a']
        self.b = self.L - self.a
        self.x, self.y, self.yaw = x + self.b * np.cos(yaw), y + self.b * np.sin(yaw), yaw
        self.vx = self.vy = self.r = 0.0
        self.ax = 0.0

    def rear(self):
        return self.x - self.b * np.cos(self.yaw), self.y - self.b * np.sin(self.yaw)

    def step(self, dt, delta, v_cmd):
        p = self.p
        self.ax = float(np.clip(9.7 * (v_cmd - self.vx), -3.3, 3.3))
        if self.vx < 0.05 and v_cmd < p.get('v_dead', 0.0):
            # (v_dead) the motor does not turn for a small speed command: on the car a standing start moved
            # only once the command was 0.5-0.8 m/s (run_1206_131441)
            self.ax = 0.0
        de = (p['g_left'] if delta > 0 else p['g_right']) * delta
        if self.vx < 0.8:      # crawling: no slip
            self.vy = 0.0
            self.r = self.vx * np.tan(de) / self.L
        else:
            af = de - np.arctan((self.vy + self.a * self.r) / self.vx)
            ar = -np.arctan((self.vy - self.b * self.r) / self.vx)
            fzf = max((9.81 * self.b - self.ax * p['h']) / self.L, 0.5)
            fzr = max((9.81 * self.a + self.ax * p['h']) / self.L, 0.5)
            ff = p['muf'] * fzf * np.tanh(p['cf'] * af / (p['muf'] * fzf))
            fr = p['mur'] * fzr * np.tanh(p['cr'] * ar / (p['mur'] * fzr))
            self.vy += dt * (ff * np.cos(de) + fr - self.vx * self.r)
            self.r += dt * (self.a * ff * np.cos(de) - self.b * fr) / p['k2']
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        self.x += dt * (self.vx * c - self.vy * s)
        self.y += dt * (self.vx * s + self.vy * c)
        self.yaw += dt * self.r
        self.vx = max(self.vx + dt * self.ax, 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--laps', type=float, default=3.0)
    ap.add_argument('--max-time', type=float, default=120.0)
    ap.add_argument('--track', default='final_track_v8')
    ap.add_argument('--v-max', default='5.0')
    ap.add_argument('--a-lat', default='3.7')
    ap.add_argument('--a-lat-zones', default='51.5-61.2:2.8')
    ap.add_argument('--understeer', default='true')
    ap.add_argument('--latency-split', default='true')
    ap.add_argument('--params', default='{"bend_ay": 3.7, "bend_station_auto": true}')
    ap.add_argument('--set', action='append', default=[], metavar='NAME=VALUE', help='a node parameter to try')
    ap.add_argument('--plant', default=os.path.expanduser('~/f1tenth_ws/analysis/work/plant_params.json'))
    ap.add_argument('--plant-set', action='append', default=[], metavar='NAME=VALUE', help='change the model of the car')
    ap.add_argument('--map', default=os.path.expanduser('~/f1tenth_ws/src/particle_filter/maps/final_track_filled.yaml'))
    ap.add_argument('--start-s', type=float, default=44.0, help='[m] station of the standing start')
    ap.add_argument('--out', default=os.path.expanduser('~/f1tenth_ws/analysis/work/bench_run'))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--extra-step', type=float, default=0.022,
                    help='[s] added to every control step, inside it (before the command goes out): on the car a step\n'
                         'takes ~70 ms (laser driver, particle filter, bag and viewer share the computer), here ~35 ms')
    ap.add_argument('--pose-noise', type=float, default=0.0, help='[m] error of the pose given to the node (slowly varying)')
    ap.add_argument('--yaw-noise', type=float, default=0.0, help='[deg] error of its heading (slowly varying)')
    ap.add_argument('--pose-lag', type=float, default=0.0, help='[s] the pose given to the node is this old')
    ap.add_argument('--kick-s', type=float, default=-1.0, help='[m] once per lap at this station (above 4 m/s): a disturbance')
    ap.add_argument('--kick-yaw', type=float, default=0.0, help='[deg/s] added to the yaw rate of the car there')
    ap.add_argument('--kick-vy', type=float, default=0.0, help='[m/s] added to its sideways speed there')
    ap.add_argument('--hold', type=float, default=0.0, help='[s] the deadman is pressed only after this long (a standing start)')
    ap.add_argument('--car', default='', metavar='PACE:GAP[:OFFSET[:BRAKE_T]]',
                    help='another car: it drives PACE x the raceline speeds, starts GAP m ahead of the ego, OFFSET m to the\n'
                         'side of the raceline (+ = left), and brakes to a stop at 3 m/s^2 from BRAKE_T s on. It is a\n'
                         '0.58 x 0.31 m body in the scan; it does not react to the ego')
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import replay_bend as RB
    par = RB.launch_params(dict(track=a.track, v_max=a.v_max, a_lat=a.a_lat, a_lat_zones=a.a_lat_zones,
                                understeer=a.understeer, latency_split=a.latency_split, params=a.params, log='false'))
    tried = {}
    for kv in a.set:
        k, v = kv.split('=', 1)
        tried[k] = ast.literal_eval(v)
    par.update(tried)
    par.update(drive_topic='/bench/drive', h2h_log=str(out / 'h2h.csv'), bend_log=str(out / 'bend.csv'))
    pfile = out / 'params.yaml'
    yaml.safe_dump({'mppi_node': {'ros__parameters': par}}, open(pfile, 'w'))

    plant_p = json.load(open(a.plant))
    for kv in a.plant_set:
        k, v = kv.split('=', 1)
        plant_p[k] = float(v)
    tau = plant_p['tau']

    import rclpy
    from nav_msgs.msg import OccupancyGrid, Odometry
    from sensor_msgs.msg import Joy, LaserScan
    rclpy.init(args=['--ros-args', '--params-file', str(pfile)])
    import mppi_node as M
    node = M.MPPI()
    cmds = []          # (time published, speed, steering)

    def capture(msg):
        if a.extra_step > 0.0:
            time.sleep(a.extra_step)      # inside the step: the node measures its own step time with it
        cmds.append((time.time(), float(msg.drive.speed), float(msg.drive.steering_angle)))
    node.drive_pub.publish = capture
    for name in ('vis_pub', 'h2h_marker_pub', 'h2h_track_pub'):
        if hasattr(node, name):
            getattr(node, name).publish = lambda msg: None

    # ---- the map, as the map server gives it ----
    wall, res, ox, oy = RB.load_map(a.map)      # True = occupied or unknown, row 0 = bottom
    grid = OccupancyGrid()
    grid.header.frame_id = 'map'
    grid.info.resolution, grid.info.width, grid.info.height = float(res), int(wall.shape[1]), int(wall.shape[0])
    grid.info.origin.position.x, grid.info.origin.position.y = float(ox), float(oy)
    grid.info.origin.orientation.w = 1.0
    grid.data = np.where(wall, 100, 0).astype(np.int8).ravel().tolist()
    if getattr(node, 'h2h', False):
        node.h2h_map_callback(grid)
    if node.get_parameter('use_map_prior').value:
        node.map_callback(grid)

    wps = np.asarray(node.waypoints)
    n_wp = len(wps)
    ds = 0.1
    length = n_wp * ds
    i_start = int(a.start_s / ds) % n_wp
    plant = Plant(plant_p, wps[i_start, 0], wps[i_start, 1], wps[i_start, 2])

    car = None
    if a.car:
        q = [float(x) for x in a.car.split(':')]
        car = dict(pace=q[0], s=(a.start_s + q[1]) % length, d=q[2] if len(q) > 2 else 0.0,
                   brake_t=q[3] if len(q) > 3 else 1e9, v=0.0, x=0.0, y=0.0, yaw=0.0)
        car['v'] = car['pace'] * float(wps[int(car['s'] / ds) % n_wp, 3]) if a.hold <= 0.0 else 0.0

    def car_pose():
        i_ = int(car['s'] / ds) % n_wp
        car['yaw'] = float(wps[i_, 2])
        car['x'] = float(wps[i_, 0] - car['d'] * np.sin(car['yaw']))
        car['y'] = float(wps[i_, 1] + car['d'] * np.cos(car['yaw']))

    def car_ranges(lx, ly, ux, uy):
        """range of every beam to the other car's body (inf where it misses)"""
        c_, s_ = np.cos(car['yaw']), np.sin(car['yaw'])
        cor = [(car['x'] + dx * c_ - dy * s_, car['y'] + dx * s_ + dy * c_)
               for dx, dy in ((0.29, 0.155), (0.29, -0.155), (-0.29, -0.155), (-0.29, 0.155))]
        best = np.full(len(ux), np.inf)
        for (x1, y1), (x2, y2) in zip(cor, cor[1:] + cor[:1]):
            ex, ey = x2 - x1, y2 - y1
            den = ux * ey - uy * ex
            den = np.where(np.abs(den) < 1e-9, 1e-9, den)
            t_ = ((x1 - lx) * ey - (y1 - ly) * ex) / den
            w_ = ((x1 - lx) * uy - (y1 - ly) * ux) / den
            ok_ = (t_ > 0.02) & (w_ >= 0.0) & (w_ <= 1.0)
            best = np.where(ok_ & (t_ < best), t_, best)
        return best

    ang = -2.356194496154785 + 0.00581718236207962 * np.arange(811)
    rr = np.arange(0.06, 9.0, 0.05).astype(np.float32)
    cos_a, sin_a = np.cos(ang), np.sin(ang)
    rng = np.random.default_rng(a.seed)

    def scan_msg(now):
        rx, ry = plant.rear()
        lx, ly = rx + 0.27 * np.cos(plant.yaw), ry + 0.27 * np.sin(plant.yaw)
        cy_, sy_ = np.cos(plant.yaw), np.sin(plant.yaw)
        ux, uy = (cy_ * cos_a - sy_ * sin_a).astype(np.float32), (sy_ * cos_a + cy_ * sin_a).astype(np.float32)
        c = ((np.float32(lx - ox) + rr[None, :] * ux[:, None]) * np.float32(1.0 / res)).astype(np.int32)
        r = ((np.float32(ly - oy) + rr[None, :] * uy[:, None]) * np.float32(1.0 / res)).astype(np.int32)
        inside = (r >= 0) & (r < wall.shape[0]) & (c >= 0) & (c < wall.shape[1])
        hit = ~inside | wall[np.clip(r, 0, wall.shape[0] - 1), np.clip(c, 0, wall.shape[1] - 1)]
        first = np.argmax(hit, axis=1)
        rg = np.where(hit.any(axis=1), rr[first], np.inf)
        if car is not None:
            rg = np.minimum(rg, car_ranges(lx, ly, ux.astype(np.float64), uy.astype(np.float64)))
        rg = rg + rng.normal(0.0, 0.01, len(ang))
        m = LaserScan()
        m.header.frame_id = 'laser'
        m.header.stamp.sec, m.header.stamp.nanosec = int(now), int((now % 1.0) * 1e9)
        m.angle_min, m.angle_max, m.angle_increment = float(ang[0]), float(ang[-1]), 0.00581718236207962
        m.range_min, m.range_max = 0.05, 25.0
        m.ranges = rg.astype(np.float32).tolist()
        return m

    joy = Joy()
    joy.buttons = [0] * 16
    joy.buttons[int(node.get_parameter('deadman_button').value)] = 1
    joy.axes = [0.0] * 8

    err = np.zeros(3)          # x, y [m], yaw [rad] error of the pose, slowly varying
    hist = []                  # (time, rear x, rear y, yaw) for the lag

    def odom_msg(now, pose_err=True):
        rx, ry = plant.rear()
        yaw_ = plant.yaw
        if pose_err:
            hist.append((now, rx, ry, plant.yaw))
            del hist[:-200]
            if a.pose_lag > 0.0:
                k_ = max(int(np.searchsorted([h_[0] for h_ in hist], now - a.pose_lag)) - 1, 0)
                _, rx, ry, yaw_ = hist[k_]
            if a.pose_noise > 0.0 or a.yaw_noise > 0.0:
                f_ = 0.1
                err[:2] += f_ * (rng.normal(0.0, a.pose_noise * 3.0, 2) - err[:2])
                err[2] += f_ * (rng.normal(0.0, np.radians(a.yaw_noise) * 3.0) - err[2])
                rx, ry, yaw_ = rx + err[0], ry + err[1], yaw_ + err[2]
        m = Odometry()
        m.header.frame_id = 'map'
        m.header.stamp.sec, m.header.stamp.nanosec = int(now), int((now % 1.0) * 1e9)
        m.pose.pose.position.x, m.pose.pose.position.y = float(rx), float(ry)
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = float(np.sin(yaw_ / 2)), float(np.cos(yaw_ / 2))
        m.twist.twist.linear.x = float(plant.vx)
        return m

    def cmd_at(t):
        """the command in force at time t: speed at once, steering tau later"""
        v_c = d_c = 0.0
        for tc, vc, dc in reversed(cmds[-60:]):
            if tc <= t:
                v_c = vc
                break
        for tc, vc, dc in reversed(cmds[-60:]):
            if tc <= t - tau:
                d_c = dc
                break
        return v_c, d_c

    rec, tim, orec = [], [], []
    b_dead = int(node.get_parameter('deadman_button').value)
    kicks, t_kick = [], 0.0
    crashes = []
    t_sim = t0 = time.time()
    t_scan = 0.0
    s_prev, laps, crashed = a.start_s % length, 0.0, ''
    dt = 0.002
    print(f'bench: {a.track}, plant tau {tau:.2f} s' + (f', TRIED {tried}' if tried else '') + f'; start at s {a.start_s:.1f} m', flush=True)
    while True:
        now = time.time()
        while t_sim < now - 1e-9:                     # the car up to now
            h = min(dt, now - t_sim)
            v_c, d_c = cmd_at(t_sim)
            plant.step(h, d_c, v_c)
            if car is not None and t_sim - t0 >= a.hold:
                v_t = 0.0 if t_sim - t0 >= car['brake_t'] else car['pace'] * float(wps[int(car['s'] / ds) % n_wp, 3])
                car['v'] += float(np.clip(v_t - car['v'], -3.0 * h, 2.5 * h))
                car['s'] = (car['s'] + car['v'] * h) % length
            t_sim += h
        joy.buttons[b_dead] = 1 if now - t0 >= a.hold else 0
        if car is not None:
            car_pose()
        rx, ry = plant.rear()
        i_near = int(np.argmin(np.hypot(wps[:, 0] - rx, wps[:, 1] - ry)))
        s_now = i_near * ds
        d_now = float(-(rx - wps[i_near, 0]) * np.sin(wps[i_near, 2]) + (ry - wps[i_near, 1]) * np.cos(wps[i_near, 2]))
        adv = (s_now - s_prev + 0.5 * length) % length - 0.5 * length
        laps += adv / length
        s_prev = s_now
        c = int((rx - ox) / res); r = int((ry - oy) / res)
        cx = rx + 0.165 * np.cos(plant.yaw); cy = ry + 0.165 * np.sin(plant.yaw)
        if wall[int(np.clip((cy - oy) / res, 0, wall.shape[0] - 1)), int(np.clip((cx - ox) / res, 0, wall.shape[1] - 1))]:
            crashed = f'in the wall at s {s_now:.1f} m'
        v_c, d_c = cmd_at(now)
        if a.kick_s >= 0.0 and plant.vx > 4.0 and (s_now - a.kick_s) % length < 1.0 and now - t_kick > 5.0:
            t_kick = now
            plant.r += np.radians(a.kick_yaw)
            plant.vy += a.kick_vy
            kicks.append(now - t0)
        rec.append((now - t0, s_now, d_now, plant.vx, plant.vy, np.degrees(plant.r), cmds[-1][2] if cmds else 0.0,
                    cmds[-1][1] if cmds else 0.0, rx, ry, plant.yaw, d_c, laps))
        if car is not None:
            # the ego's centre against the other car's, in that car's frame
            ex_, ey_ = cx - car['x'], cy - car['y']
            al_ = ex_ * np.cos(car['yaw']) + ey_ * np.sin(car['yaw'])
            la_ = -ex_ * np.sin(car['yaw']) + ey_ * np.cos(car['yaw'])
            gap_ = (car['s'] - (s_now + 0.165) + 0.5 * length) % length - 0.5 * length
            orec.append((now - t0, car['s'], car['v'], gap_, la_, float(abs(al_) < 0.58 and abs(la_) < 0.31), plant.vx, s_now, d_now))
        if crashed:
            crashes.append((now - t0, s_now))
            print(f'   CRASH at t {now - t0:.1f} s: {crashed}; the car is put back on the line 6 m further on, standing', flush=True)
            i_new = (i_near + 60) % n_wp
            laps_keep = laps
            plant.__init__(plant_p, wps[i_new, 0], wps[i_new, 1], wps[i_new, 2])
            cmds.append((time.time(), 0.0, 0.0))
            s_prev, laps, crashed = i_new * ds, laps_keep + 6.0 / length, ''
            continue
        if laps >= a.laps or now - t0 > a.max_time:
            break
        t_a = time.time()
        node.joy_callback(joy)
        node.speed_callback(odom_msg(now, pose_err=False))
        if now - t_scan >= 1.0 / 15.0:
            t_scan = now
            node.scan_callback(scan_msg(now))
        t_b = time.time()
        node.odom_callback(odom_msg(time.time()))
        tim.append((t_a - now, t_b - t_a, time.time() - t_b))

    rec = np.array(rec)
    np.save(out / 'rec.npy', rec)
    outcomes = []
    if kicks:
        print('   after each disturbance (yaw rate peaks in turn, deg/s; steering peaks, rad):')
        for tk in kicks:
            k_ = (rec[:, 0] >= tk) & (rec[:, 0] < tk + 2.2) & (rec[:, 3] > 3.5)
            tt_ = rec[k_, 0] - tk; r_ = rec[k_, 5]; st_ = rec[k_, 6]
            sg = np.sign(r_); cuts = np.nonzero(np.diff(sg) != 0)[0] + 1
            pk = [float(q[np.argmax(np.abs(q))]) for q in np.split(r_, cuts) if len(q) > 1]
            ps = [float(q[np.argmax(np.abs(q))]) for q in np.split(st_, np.nonzero(np.diff(np.sign(st_)) != 0)[0] + 1) if len(q) > 1]
            print(f'      t {tk:5.1f} s: yaw ' + ' '.join(f'{x:+.0f}' for x in pk[:8]) + '   | steering ' + ' '.join(f'{x:+.2f}' for x in ps[:8]))
            # sustained: the 4th and 5th swing still at 70 % of the first two, or the car crashed within 4 s
            big = [abs(x) for x in pk]
            sus = (len(big) >= 5 and min(big[3:5]) > 0.7 * min(big[:2]) and min(big[3:5]) > 50.0) or any(0.0 <= c[0] - tk < 4.0 for c in crashes)
            outcomes.append(sus)
        print(f'   DISTURBANCES: {len(outcomes)}, of which the oscillation kept going or the car crashed: {int(sum(outcomes))}; crashes in the run: {len(crashes)}')
    np.save(out / 'cmds.npy', np.array(cmds))
    if orec:
        o = np.array(orec)
        np.save(out / 'car.npy', o)
        drv = o[:, 0] >= a.hold
        beh = drv & (o[:, 3] > 0.0)
        t_pass = o[drv & (o[:, 3] < -0.6), 0]
        touch = o[drv & (o[:, 5] > 0), 0]
        near = beh & (o[:, 3] < 4.0) & (np.abs(o[:, 4]) < 0.31)
        print(f'   OTHER CAR ({a.car}): behind it for {np.sum(np.diff(o[:, 0], append=o[-1, 0])[beh]):.1f} s'
              + (f', past it (0.6 m in front) at t {t_pass[0]:.1f} s' if len(t_pass) else ', never past it')
              + (f'; bodies overlap in {len(touch)} steps, first at t {touch[0]:.1f} s (ego {o[o[:, 0] == touch[0], 6][0]:.1f} m/s, car {o[o[:, 0] == touch[0], 2][0]:.1f})' if len(touch) else '; no contact'))
        if near.any():
            print(f'      in line behind it within 4 m: {np.sum(np.diff(o[:, 0], append=o[-1, 0])[near]):.1f} s; gap centre to centre '
                  f'median {np.median(o[near, 3]):.2f} m, smallest {o[near, 3].min():.2f} m (0.58 = bumper to bumper); '
                  f'ego {np.median(o[near, 6]):.2f} m/s, the car {np.median(o[near, 2]):.2f} m/s')
    for name in ('h2h_log', 'bend_log'):
        f = getattr(node, name, None)
        if f is not None:
            f.flush()
    tim = np.array(tim)
    print(f'   loop: the car model {1e3 * np.median(tim[:, 0]):.1f} ms, laser + small messages {1e3 * np.median(tim[:, 1]):.1f} ms (max {1e3 * tim[:, 1].max():.0f}), the control step {1e3 * np.median(tim[:, 2]):.0f} ms')
    print(f'\nbench done: {rec[-1, 0]:.0f} s, {laps:.2f} laps, {len(rec)} control steps ({1e3 * np.median(np.diff(rec[:, 0])):.0f} ms each, median)'
          + f'; crashes {len(crashes)}')
    report(rec, np.array(cmds), length)
    rclpy.shutdown()


def report(rec, cmds, length):
    """the same figures as for the car's bags"""
    t, s, d, vx, vy, r, st = rec[:, 0], rec[:, 1], rec[:, 2], rec[:, 3], rec[:, 4], rec[:, 5], rec[:, 6]
    tt = np.arange(t[0], t[-1], 0.01)
    I = lambda x: np.interp(tt, t, x)
    st_h = st[np.clip(np.searchsorted(t, tt, side='right') - 1, 0, len(t) - 1)]      # the last command, held
    s_, d_, v_, r_, vy_ = s[np.clip(np.searchsorted(t, tt), 0, len(t) - 1)], I(d), I(vx), I(r), I(vy)
    moving = v_ > 0.5
    lap_marks = np.nonzero((s_[1:] < 5) & (s_[:-1] > length - 5))[0]
    if len(lap_marks) >= 2:
        print('   lap times: ' + ', '.join(f'{x:.2f} s' for x in np.diff(tt[lap_marks])))
    k = (s_ > 2) & (s_ < 13) & (v_ > 4.5)
    idx = np.nonzero(k)[0]
    segs = [g for g in np.split(idx, np.nonzero(np.diff(idx) > 50)[0] + 1) if len(g) > 80] if len(idx) else []
    if segs:
        R = np.array([(np.std(st_h[g] - st_h[g].mean()), np.std(r_[g]), np.abs(r_[g]).max(), np.abs(d_[g]).max(),
                       np.degrees(np.abs(np.arctan2(vy_[g], np.maximum(v_[g], 0.5)))).max(), np.mean(np.abs(st_h[g]) > 0.12)) for g in segs])
        print(f'   main straight (s 2-13, above 4.5 m/s), {len(R)} passes: steering rms ' + ', '.join(f'{x:.3f}' for x in R[:, 0])
              + f' rad (median {np.median(R[:, 0]):.3f}; wobbling > 0.12: {int((R[:, 0] > 0.12).sum())} of {len(R)})')
        print(f'      yaw rate rms median {np.median(R[:, 1]):.0f} deg/s, peak median {np.median(R[:, 2]):.0f}; |d_e| max median {np.median(R[:, 3]):.2f} m; '
              f'slip peak median {np.median(R[:, 4]):.0f} deg; |steering| > 0.12 rad in {100 * np.median(R[:, 5]):.0f} % of the time')
    else:
        print('   main straight: no pass above 4.5 m/s')
    print('   section                      speed med   |d_e| med / p90 / max     steer >=0.33    yaw rate p90   slip p90')
    for nm, a, b in (('main straight s 2-13', 2, 13), ('braking + corner 3 s 13-31', 13, 31), ('esses s 31-48', 31, 48),
                     ('tight section s 51.5-61.2', 51.5, 61.2)):
        k = moving & (s_ >= a) & (s_ < b)
        if k.sum() < 20:
            continue
        de = np.abs(d_[k]); sl = np.degrees(np.abs(np.arctan2(vy_[k], np.maximum(v_[k], 0.5))))
        print(f'   {nm:28s} {np.median(v_[k]):.2f} m/s    {np.median(de):.2f} / {np.percentile(de, 90):.2f} / {de.max():.2f} m        '
              f'{100 * np.mean(np.abs(st_h[k]) >= 0.33):3.0f} %          {np.percentile(np.abs(r_[k]), 90):3.0f} deg/s     {np.percentile(sl, 90):3.0f} deg')


if __name__ == '__main__':
    main()
