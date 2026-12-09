"""The switchback test on the car, Levine hall 2nd floor, as set up on 2026-12-08: one command.

    ros2 launch mppi sb_car_launch.py
    ros2 launch mppi sb_car_launch.py role:=attack          # alone on the attacker's line
    ros2 launch mppi sb_car_launch.py h2h:=false            # alone on the raceline
    ros2 launch mppi sb_car_launch.py v_max:=2.5 params:='{"steer_sat_ay": 6.5}'

h2h_car_launch.py with other defaults; every argument of that file can still be given and replaces
the default here (`--show-args` lists them). Two groups:

  DEFAULTS, RACE_PARAMS   the car as it was RACED on 2026-12-06: what `~/setup_ros2.bash h2h` adds
                          to the launch file (the model with understeer and the tyres' limit, the
                          delay in two parts, the cost on steering beyond the tyres, the detour's
                          settings). The controller's code is the race's; without these settings
                          it is not the controller that was raced: the first runs of 2026-12-08
                          were started without them (weaving on the straight, a full swing from
                          wall to wall out of corner 2 in run_1208_201328).
                          A params:= on the command line is merged over RACE_PARAMS (its keys win).
  the test                line set, hallway, corner, pace.

What else the day changed is in h2h_car_launch.py (H2H_CAR) and comes with every start of the car:
h2h_sb_commit (a started switchback is not given up), the timing of the switchback against the
defender's pace as corrected (h2h_sb_slow_fix), aiming 0.10 m behind its tail and 0.25 s of closing
at the crossing (h2h_sb_margin, h2h_sb_cross_time); in line behind the defender the cap of
h2h_brake_decel 2.5.

The map (2026-12-09): the particle filter must load mppi/maps/levine_2nd_0930, not the raw SLAM map; the
node then prints 'map prior: ... 377180 wall/unknown' (DEFENDER.md, step 3). And the default line set here,
levine_2nd_v4f, has its attacker's line 0.29 m from the inside corner at the apex, less than the 0.34 m the
car keeps from walls: the node's own detour planner, run off line on the cleaned map, moves it 0.3 m out.
Not driven on the cleaned map. Until it is: track:=levine_2nd_v4e or levine_2nd_v4b.

The defender (the second car) drives the same defender's line from the line set levine_2nd_v4e:
    ros2 launch mppi defender_launch.py track:=levine_2nd_v4e speed:=2.0
"""
import importlib.util
import json
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction

DEFAULTS = {
    # the test
    'track': 'levine_2nd_v4f',     # the raceline of v4b, the defender's line of v4e (out to the outside wall),
                                   # the attacker's line 0.10-0.20 m inside of the raceline up to the apex
    'hallway': 'true',
    'sb_corners': 'corner2',
    'v_max': '3.0',
    'a_lat': '2.0',                # sb_ego_08: 2.5-2.7 m/s^2 measured in corner 2 with 2.5 planned
    # as raced (~/setup_ros2.bash h2h)
    'understeer': 'true',
    'latency_split': 'true',
    'standing_wall': '0.5',
    'standing_speed': '3.5',
}
# as raced: the params of the `h2h` alias
RACE_PARAMS = {
    'bend_ay': 3.7,
    'bend_station_auto': True,
    'steer_sat_penalty': 1.0,      # bag run_1205_191651: no wobble in 17 passes of the straight
    'steer_sat_ay': 8.0,
    'obs_cells': 200,
    'bend_lookahead_fast': 10.0,
    'bend_look_time': 1.67,
}


def _h2h_car_launch():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'h2h_car_launch.py')
    spec = importlib.util.spec_from_file_location('h2h_car_launch', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def merged_params(given):
    """RACE_PARAMS with the params:= of the command line over them, as json"""
    return json.dumps({**RACE_PARAMS, **json.loads(given or '{}')})


def generate_launch_description():
    base = _h2h_car_launch()
    unknown = set(DEFAULTS) - {name for name, _, _ in base.ARGUMENTS}
    if unknown:
        raise RuntimeError(f'sb_car_launch.py: h2h_car_launch.py has no argument {sorted(unknown)}')

    def setup(context):
        context.launch_configurations['params'] = merged_params(context.launch_configurations.get('params', ''))
        return base._setup(context)

    return LaunchDescription([DeclareLaunchArgument(name, default_value=DEFAULTS.get(name, default), description=text)
                              for name, default, text in base.ARGUMENTS] + [OpaqueFunction(function=setup)])
