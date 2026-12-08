#!/usr/bin/env python3
"""truthlog.py <out.csv>: the simulator's own poses of both cars and its collision flags, 25 lines a second.
(The h2h log has the controller's pose and the tracker's car: this is where the cars really were.)"""
import math
import sys

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Bool


def main():
    rclpy.init()
    node = Node('truthlog')
    f = open(sys.argv[1], 'w', buffering=1)
    f.write('t,xe,ye,yawe,ve,xo,yo,yawo,vo,ce,co\n')
    st = {'o': (math.nan,) * 4, 'ce': 0, 'co': 0, 'last': -1e9, 'hit_e': 0, 'hit_o': 0}

    def pose(m):
        q = m.pose.pose.orientation
        return (m.pose.pose.position.x, m.pose.pose.position.y,
                math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y ** 2 + q.z ** 2)), m.twist.twist.linear.x)

    def ego(m):
        now = node.get_clock().now().nanoseconds * 1e-9
        if now - st['last'] < 0.04 - 1e-4 and not (st['hit_e'] or st['hit_o']):
            return
        st['last'] = now
        f.write(f'{now:.3f},' + ','.join(f'{v:.3f}' for v in pose(m) + st['o']) + f",{st['ce'] or st['hit_e']},{st['co'] or st['hit_o']}\n")
        st['hit_e'] = st['hit_o'] = 0

    def flag(m, k):
        if m.data and not st[k]:
            st['hit_' + k[1]] = 1          # a rising edge is written even if the flag is down again by the next line
        st[k] = int(bool(m.data))

    node.create_subscription(Odometry, '/ego_racecar/odom', ego, 20)
    node.create_subscription(Odometry, '/opp_racecar/odom', lambda m: st.__setitem__('o', pose(m)), 20)
    node.create_subscription(Bool, '/ego_racecar/collision', lambda m: flag(m, 'ce'), 20)
    node.create_subscription(Bool, '/opp_racecar/collision', lambda m: flag(m, 'co'), 20)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
