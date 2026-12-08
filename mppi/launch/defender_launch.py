"""The DEFENDER on a real car: the car to be passed in the switchback test. Pure pursuit on one csv.

    ros2 launch mppi defender_launch.py                      # Levine 2nd floor, corner 2, top speed 2.5
    ros2 launch mppi defender_launch.py speed:=2.0           # 2.0 | 2.5 | 3.0 | 3.5 | 4.0
    ros2 launch mppi defender_launch.py dry_run:=true        # nothing reaches the motor
    ros2 launch mppi defender_launch.py deadman_button:=5    # another pad
    ros2 launch mppi defender_launch.py line:=my_line.csv    # any x, y, yaw, v csv in mppi/waypoints

One node, opponent_node.py: pure pursuit on the defender's line (the raceline, with the early-apex
line at the test corner: inside before the corner, slow at the apex, wide on the way out) at the
speeds written in the file. No JAX. The node reads the pose, the speed and the pad, not the laser:
**it does not see walls, cars or people**, the deadman is the only thing that stops it.

Needs: the car stack (VESC with /odom, /drive, /joy, the laser) and the localization of the first
car: the particle filter with its map server (laser + map -> /pf/pose/odom), on the SAME map as the line. DEFENDER.md at the top of the repository is the way from
a fresh car to the first run.

The line of a speed is mppi/waypoints/<track>_defender_v<speed x 10>.csv, written by

    scripts/defender_line.py <track> --corners corner2 --v-max <speed>

(a_lat 2.5 m/s^2, 1.3 x slower through corners than that: 1.3 m/s at the apex of corner 2 for every
top speed). The same script makes the file for another pace; give it with line:=.

The same line with the full controller (MPPI: sees what is in front of it, needs JAX, the map and
the pose fusion) is `h2h_car_launch.py role:=defender`.
"""
import json
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

SPEEDS = ('2.0', '2.5', '3.0', '3.5', '4.0')

# name, default, description
ARGUMENTS = [
    ('speed', '2.5', 'top speed [m/s], one of ' + ' | '.join(SPEEDS) + ': picks <track>_defender_v<speed x 10>.csv'),
    ('track', 'levine_2nd_v4b', 'line set the csv was made from (mppi/waypoints)'),
    ('line', '', "csv in mppi/waypoints (x, y, yaw, v), if not the one of `speed`"),
    ('dry_run', 'false', 'true: commands go to /mppi/drive_dry instead of /drive (the car does not move by itself)'),
    ('deadman_button', '8', 'joy button to hold while driving (8 = left trigger of the 8BitDo pad); -1 = none'),
    ('pose_topic', '/pf/pose/odom', "the particle filter's pose"),
    ('speed_topic', '/odom', "the car's speed (VESC odometry); '' = the twist of the pose message"),
    ('pose_lever', '0.27', "[m] the particle filter's pose is the laser's: this far ahead of the rear axle"),
    ('pose_lag', '0.125', '[s] age of the pose when it arrives'),
    ('max_steer', '0.38', '[rad] steering limit of this car'),
    ('params', '', 'json of opponent_node parameters that replace the ones set here, e.g. {"lookahead_time": 0.3}'),
]


def defender_parameters(d):
    """opponent_node.py parameters for this file's arguments `d` (name -> string)"""
    if d['line']:
        line, top = d['line'], 99.0
    else:
        if d['speed'] not in SPEEDS:
            raise RuntimeError(f"defender_launch.py: speed:={d['speed']}? One of {', '.join(SPEEDS)}. Another pace: "
                               f"scripts/defender_line.py {d['track']} --corners ... --v-max ..., then line:=<csv>")
        line, top = f"{d['track']}_defender_v{round(float(d['speed']) * 10):02d}.csv", float(d['speed'])
    p = {
        'waypoint_file': line,
        'odom_topic': d['pose_topic'],
        'speed_topic': d['speed_topic'],
        'drive_topic': '/mppi/drive_dry' if d['dry_run'].lower() == 'true' else '/drive',
        'speed_scale': 1.0,            # the speeds of the file as they are
        'max_speed': top,
        'lateral_offset': 0.0,
        'max_steer': float(d['max_steer']),
        'pose_lever': float(d['pose_lever']),
        'pose_lag': float(d['pose_lag']),
        'pose_timeout': 0.3,           # [s] (the particle filter's longest gap in a bag of the first car: 0.11 s)
        'deadman_button': int(d['deadman_button']),
        'lookahead_min': 0.6,
        'lookahead_time': 0.35,
    }
    p.update(json.loads(d['params'] or '{}'))
    return p


def _setup(context):
    d = {name: LaunchConfiguration(name).perform(context) for name, _, _ in ARGUMENTS}
    p = defender_parameters(d)
    path = os.path.join(get_package_share_directory('mppi'), 'waypoints', p['waypoint_file'])
    if not os.path.isabs(p['waypoint_file']) and not os.path.exists(path):
        raise RuntimeError(f"defender_launch.py: no {p['waypoint_file']} in mppi/waypoints (after making it: "
                           f"colcon build --packages-select mppi)")
    text = (f"defender: pure pursuit on {p['waypoint_file']}, commands to {p['drive_topic']}"
            f"{' (DRY RUN)' if p['drive_topic'] != '/drive' else ''}. It sees nothing: the deadman "
            f"(joy button {p['deadman_button']}) is the stop")
    return [LogInfo(msg=text), Node(package='mppi', executable='opponent_node.py', name='defender_node',
                                    output='screen', parameters=[p])]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(name, default_value=default, description=text)
                              for name, default, text in ARGUMENTS] + [OpaqueFunction(function=_setup)])
