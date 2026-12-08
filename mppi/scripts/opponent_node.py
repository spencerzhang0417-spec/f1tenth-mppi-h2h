#!/usr/bin/env python3
"""Opponent car for head-to-head testing in the simulator (and later a second real car).

v0: pure pursuit on a raceline csv with a speed scale and a constant sideways offset. No JAX,
so several of them are cheap to run next to the ego MPPI.

    speed_scale     x the csv speed profile (0.6 = a slow car to pass on the straight)
    max_speed       cap [m/s]
    lateral_offset  [m] drive this far left (+) / right (-) of the raceline

The defending behavior is in the line, not in this node: give it the defender's line of a line set
with the speeds of one pace (scripts/defender_line.py writes <line set>_defender_v<speed>.csv).

On a real car (mppi/launch/defender_launch.py; all off by default, the simulator needs none of it):
    deadman_button  joy button to hold while driving (-1 = none). Released, or no /joy for
                    deadman_timeout: speed 0
    pose_timeout    [s] no pose for this long: speed 0 (0 = off)
    speed_topic     the car's speed from another Odometry topic (the VESC's /odom) instead of the
                    pose message's own twist
    pose_lever      [m] the pose is that of a point this far ahead of the rear axle (the particle
                    filter's pose is the laser's: 0.27)
    pose_lag        [s] the pose is this old when it arrives (particle filter: 0.125): the car is
                    taken to have driven on at its speed, turning as the last command says
It follows the line and nothing else: it does not see walls, cars or people.
"""
import os
import time

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import Joy

WB = 0.33  # wheelbase [m]


def load_line(path, ds=0.1):
    """closed raceline csv (x, y[, yaw, v]) -> (N, 4) [x, y, yaw, v], one point every ds"""
    data = np.loadtxt(path, delimiter=',', comments='#', ndmin=2)
    xy = data[:, :2]
    v = data[:, 3] if data.shape[1] >= 4 else np.full(len(xy), 2.0)
    if np.hypot(*(xy[0] - xy[-1])) < 1e-3:
        xy, v = xy[:-1], v[:-1]
    xy_c = np.vstack([xy, xy[:1]])
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy_c, axis=0).T))]
    n = int(s[-1] / ds)
    s_new = np.linspace(0.0, s[-1], n, endpoint=False)
    x = np.interp(s_new, s, xy_c[:, 0])
    y = np.interp(s_new, s, xy_c[:, 1])
    v = np.interp(s_new, s, np.r_[v, v[:1]])
    yaw = np.arctan2(np.roll(y, -1) - np.roll(y, 1), np.roll(x, -1) - np.roll(x, 1))
    return np.c_[x, y, yaw, v]


class Opponent(Node):
    def __init__(self):
        super().__init__('opponent_node')
        self.declare_parameter('odom_topic', '/opp_racecar/odom')
        self.declare_parameter('drive_topic', '/opp_drive')
        self.declare_parameter('waypoint_file', 'race2_raceline.csv')
        self.declare_parameter('speed_scale', 0.6)
        self.declare_parameter('max_speed', 6.0)
        self.declare_parameter('lateral_offset', 0.0)
        self.declare_parameter('lookahead_min', 0.6)    # [m]
        self.declare_parameter('lookahead_time', 0.35)  # [s] lookahead = min + v * time
        self.declare_parameter('max_steer', 0.4189)
        self.declare_parameter('rate', 40.0)            # [Hz] command rate
        # for a real car (see the head of the file); the defaults change nothing
        self.declare_parameter('deadman_button', -1)
        self.declare_parameter('deadman_timeout', 0.3)  # [s]
        self.declare_parameter('joy_topic', '/joy')
        self.declare_parameter('pose_timeout', 0.0)     # [s]
        self.declare_parameter('speed_topic', '')
        self.declare_parameter('pose_lever', 0.0)       # [m]
        self.declare_parameter('pose_lag', 0.0)         # [s]

        path = self.get_parameter('waypoint_file').value
        if not os.path.isabs(path):
            path = os.path.join(get_package_share_directory('mppi'), 'waypoints', path)
        self.wps = load_line(path)
        self.ds = 0.1
        self.pose = None  # (x, y, yaw, v)
        self.pose_time = None     # time.monotonic() of the newest pose
        self.speed = None         # from speed_topic
        self.joy = None           # (time.monotonic() of the newest /joy, deadman button held)
        self.last_steer = 0.0
        self.state = ''           # why the car stands, for the log
        self.deadman = int(self.get_parameter('deadman_button').value)
        qos = QoSProfile(depth=1)
        self.create_subscription(Odometry, self.get_parameter('odom_topic').value, self.odom_cb, qos)
        if self.get_parameter('speed_topic').value:
            self.create_subscription(Odometry, self.get_parameter('speed_topic').value, self.speed_cb, qos)
        if self.deadman >= 0:
            self.create_subscription(Joy, self.get_parameter('joy_topic').value, self.joy_cb, qos)
            self.get_logger().info(f'deadman: hold joy button {self.deadman} to drive')
        self.pub = self.create_publisher(AckermannDriveStamped, self.get_parameter('drive_topic').value, 1)
        self.create_timer(1.0 / float(self.get_parameter('rate').value), self.step)
        self.get_logger().info(
            f'opponent: {len(self.wps)} waypoints from {path}, '
            f'speed x{self.get_parameter("speed_scale").value}, '
            f'offset {self.get_parameter("lateral_offset").value} m')

    def odom_cb(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y ** 2 + q.z ** 2))
        self.pose = (p.x, p.y, yaw, msg.twist.twist.linear.x)
        self.pose_time = time.monotonic()

    def speed_cb(self, msg):
        self.speed = msg.twist.twist.linear.x

    def joy_cb(self, msg):
        self.joy = (time.monotonic(), len(msg.buttons) > self.deadman and bool(msg.buttons[self.deadman]))

    def stand(self, now):
        """'' = drive; else why not"""
        if self.deadman >= 0 and (self.joy is None or not self.joy[1]
                                  or now - self.joy[0] > float(self.get_parameter('deadman_timeout').value)):
            return 'deadman not held'
        timeout = float(self.get_parameter('pose_timeout').value)
        if timeout > 0.0 and now - self.pose_time > timeout:
            return f'no pose for {timeout:.2f} s'
        return ''

    def step(self):
        if self.pose is None:
            return
        x, y, yaw, v = self.pose
        now = time.monotonic()
        if self.speed is not None:
            v = self.speed
        lever, lag = float(self.get_parameter('pose_lever').value), float(self.get_parameter('pose_lag').value)
        if lever:
            x, y = x - lever * np.cos(yaw), y - lever * np.sin(yaw)   # the rear axle
        if lag > 0.0:
            age = lag + min(now - self.pose_time, 0.2)   # as old as it arrived + the time since
            turn = v * np.tan(self.last_steer) / WB * age
            x, y = x + v * age * np.cos(yaw + 0.5 * turn), y + v * age * np.sin(yaw + 0.5 * turn)
            yaw += turn
        wps, n = self.wps, len(self.wps)
        offset = float(self.get_parameter('lateral_offset').value)
        i0 = int(np.argmin(np.hypot(wps[:, 0] - x, wps[:, 1] - y)))
        look = float(self.get_parameter('lookahead_min').value) \
            + max(v, 0.0) * float(self.get_parameter('lookahead_time').value)
        it = (i0 + int(round(look / self.ds))) % n
        # target point, moved sideways along the left normal of the line
        tx = wps[it, 0] - offset * np.sin(wps[it, 2])
        ty = wps[it, 1] + offset * np.cos(wps[it, 2])
        dx, dy = tx - x, ty - y
        y_local = -np.sin(yaw) * dx + np.cos(yaw) * dy
        dist2 = max(dx * dx + dy * dy, 1e-6)
        max_steer = float(self.get_parameter('max_steer').value)
        steer = float(np.clip(np.arctan(2.0 * WB * y_local / dist2), -max_steer, max_steer))
        # speed: the slowest profile value over the next ~0.3 s, so the car brakes before a corner
        ahead = (i0 + np.arange(1 + int(max(v, 1.0) * 0.3 / self.ds))) % n
        speed = float(np.min(wps[ahead, 3])) * float(self.get_parameter('speed_scale').value)
        speed = min(speed, float(self.get_parameter('max_speed').value))
        state = self.stand(now)
        if state != self.state:
            self.get_logger().info(f'standing: {state}' if state else 'driving')
            self.state = state
        if state:
            speed = 0.0
        self.last_steer = steer

        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.drive.steering_angle = steer
        msg.drive.speed = speed
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = Opponent()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
