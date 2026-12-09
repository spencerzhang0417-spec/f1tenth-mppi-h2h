# The defender: setting up the second car

Branch `defender` = `switchback-test-corners` (the code of the Levine switchback test) + what the
second car needs to be the car that is passed: the defender's line as one file per top speed, a
pure-pursuit node that follows it, one launch file, and this page.

The defender drives the raceline, and at the test corner the **early-apex line**: to the inner wall
before the corner, slow at the apex, wide on the way out (orange in the picture). The controller is
plain pure pursuit on that line. **It does not see walls, cars or people: the deadman is the only
thing that stops it.**

![corner 2: raceline, defender's line, attacker's line](test_plans/levine_switchback_corner2.png)

**Not driven, not even in the simulator:** the launch file starts and the node reads its line; the
pure-pursuit node with the car's options (deadman, pose lag) has not followed this line anywhere.
The lines and their speeds are computed; the two-car numbers are the attacker's, from the simulator.
The first runs below are the test.

## The one command

```bash
ros2 launch mppi defender_launch.py speed:=2.5
```

Levine hall 2nd floor, line set `levine_2nd_v4b`, corner 2 defended, hold the deadman (joy button
8) to drive. `speed` is the top speed on the straights: `2.0`, `2.5`, `3.0`, `3.5` or `4.0`
([Speeds](#speeds)). It starts one node,
[opponent_node.py](mppi/scripts/opponent_node.py), on
`mppi/waypoints/levine_2nd_v4b_defender_v25.csv`
([mppi/launch/defender_launch.py](mppi/launch/defender_launch.py)).

## Setting the car up (once)

**1. What must be on the car.** ROS 2 with the F1TENTH stack (VESC driver with `/odom`, `/drive`,
`/joy`, the laser on `/scan`) and **localization as on the first car**: the particle filter with its
map server, on the map of step 3, publishing `/pf/pose/odom`. The laser and the map are for the
particle filter; the defender's node reads only the pose, the speed and the pad. No SLAM while
driving (the map exists already), no JAX.

**2. The code.**

```bash
cd ~/<workspace>/src && git clone -b defender https://github.com/spencerzhang0417-spec/f1tenth-mppi-h2h.git
```

```bash
cd ~/<workspace> && colcon build --packages-select mppi && source install/setup.bash
```

The package is called `mppi`. If the car already has a package of that name (the class lab 8),
rename or remove that one first.

**3. The map: `levine_2nd_0930`, on both cars.** The line is coordinates in the frame of one map, the
team's SLAM map of Levine hall, 2nd floor, of 2026-09-30. Both cars' particle filters must load the
same file, and it must be the cleaned one:

| In `mppi/maps/` | What |
| --- | --- |
| `levine_2nd_0930.pgm` / `.yaml` | **the map for the cars.** The SLAM map with its 426 single unknown cells inside the hallway set free; nothing else differs. The lines were made and checked on this one |
| `levine_2nd_slam_0930.pgm` / `.yaml` | the SLAM map exactly as it came out. **Not for a car**, kept as a record |

Why: `mppi_node.py` takes unknown cells as walls, in its obstacle grid and in the track width. On the
raw map 11 such cells stand in the middle of the hallway at the exit of corner 2, 0.19-0.34 m inside of
the raceline, and one 0.05 m from the raceline at station 29.4 m. The laser sees nothing there (1832 of
1876 beams aimed at them went through). The attacker drove with the raw map on 2026-12-08: the way out
on the inside was closed in every switchback
([test_results/levine_car_2026-12-08/summary.txt](test_results/levine_car_2026-12-08/summary.txt)).
An earlier version of this page said either file would do. That was wrong.

Copy both files into the folder the particle filter reads its maps from, set its map name to
`levine_2nd_0930`, build that package again if it installs its maps, and start it. (Where that folder
is and how the name is set is the car's own particle filter setup, not part of this repository; on
car 5 the maps were in `~/f1tenth_ws/src/particle_filter/maps/`.) Then check the lines, with the
distance the attacker keeps from walls (`obs_radius` 0.24 + `bend_extra` 0.10 m):

```bash
scripts/check_line_set.py mppi/maps/levine_2nd_0930.yaml levine_2nd_v4b --min 0.34
```

It must say `ok` for the raceline and the attacker's line (needs `numpy`, `scipy`, `PyYAML`). The
defender's line of `levine_2nd_v4e` is 0.32 m from the outside wall and is marked: that line is driven
by pure pursuit, which reads no laser and has no such distance. With a map in another frame the car
drives the line somewhere else in the building, and nothing stops it. Look at the pose on the map
before every start.

On the attacker, the node says at start-up which map it got:

```
map prior: 825 x 515 cells at 0.05 m, 377180 wall/unknown        <- levine_2nd_0930 (raw map: 377606)
head-to-head map: ... track width 1.46-5.04 m                    <- (raw map: 0.72-5.00 m)
```

**4. What differs from car to car.** The launch file's numbers are the first car's (car 5). Each has
an argument:

| | Car 5 | On another car |
| --- | --- | --- |
| Deadman | joy button 8 (left trigger of the 8BitDo pad), read by the node itself | `deadman_button:=<n>` (`ros2 topic echo /joy`, press the button, count from 0). `-1` only if the car's own mux already needs a button for `/drive` |
| Pose | `/pf/pose/odom` is the **laser's** pose, 0.27 m ahead of the rear axle, 0.125 s old when it arrives | `pose_lever:=`, `pose_lag:=`, `pose_topic:=` |
| Speed | `/odom` from the VESC | `speed_topic:=`; drive 5 m by hand along a tape and compare with `/odom` |
| Steering limit | 0.38 rad | `max_steer:=0.34` if the servo has less. The line needs 0.28 rad at the apex |

**5. The rear box.** The attacker's tracker looks for the 12 x 12 x 20 cm box at the back of the
car ahead. The defender must carry it. Without a box the attacker runs `opp_box:=false`.

**6. Two cars, one network.** Both publish `/drive` and `/scan`. Each car gets its own
`ROS_DOMAIN_ID` (in its `~/.bashrc`, and in every terminal and laptop that talks to it).

## First runs, alone

Each step only after the one before is clean. The start mark is on the long straight, 8 m before the
inner corner of corner 1 (the plan's "defender start", station 4 m), the car on the raceline and
pointing along it. Pure pursuit steers at a point of the line 0.6 m + 0.35 s ahead, wherever the car
stands: far from the line it turns hard towards it.

1. **Dry run.** `ros2 launch mppi defender_launch.py dry_run:=true`, deadman held, the car carried
   or driven by hand through corners 1 and 2, with `ros2 topic echo /mppi/drive_dry` open: speed
   about 2.5 on the straight and 1.3 at corner 2, steering positive (left) through the corners and
   near 0 on the straight when the car is on the line. The log says `driving` / `standing: deadman
   not held` as the button is pressed and released.
2. **`speed:=2.0`, from the start mark to the stop line** (11 m after the inner corner of corner 2),
   three times, a hand on the deadman and a person at corner 2. It should move to the inner wall
   after corner 1, pass the door recess without dipping into it, be slow at the apex (1.3 m/s) and
   run wide on the way out.
3. **The speed of the day**, the same three runs. Above 3.0 nothing has been driven on this floor.

**Stop** if the car touches or nearly touches a wall, cuts into the door recess or the inner corner,
or weaves on the straight.

| What it does | What to change |
| --- | --- |
| Cuts the inside of the corner | shorter look-ahead: `params:='{"lookahead_time": 0.25}'` (default 0.35 s x speed + 0.6 m) |
| Weaves on the straight | longer look-ahead: `params:='{"lookahead_time": 0.45}'`, or `lookahead_min` 0.8 |
| Runs wide after the apex, turns in late | the pose is older than it is told: `pose_lag:=0.15` |
| Does not move | the deadman is not held (or is another button); no pose (the particle filter has no start pose: set it in RViz / Foxglove; after 0.3 s without a pose the node sends speed 0) |

## Speeds

`speed` picks the file; the top speed is the only thing that differs between the files. The corners
have the same speed in each, because that is what makes the car a defender: on the inside, slow at
the apex, as fast as it likes on the straight.

What is written in each file (`scripts/defender_line.py`; cornering 2.5 / 1.3^2 = 1.48 m/s^2,
accelerating and braking 2.53 m/s^2):

| `speed` | File | Lap | Station 15.2 to 28.2 m | Slowest (apex of corner 2) |
| --- | --- | --- | --- | --- |
| `2.0` | `levine_2nd_v4b_defender_v20.csv` | 31.1 s | 6.9 s | 1.31 m/s |
| `2.5` | `levine_2nd_v4b_defender_v25.csv` | 26.2 s | 6.0 s | 1.31 m/s |
| `3.0` | `levine_2nd_v4b_defender_v30.csv` | 23.4 s | 5.5 s | 1.31 m/s |
| `3.5` | `levine_2nd_v4b_defender_v35.csv` | 21.7 s | 5.2 s | 1.31 m/s |
| `4.0` | `levine_2nd_v4b_defender_v40.csv` | 20.6 s | 5.1 s | 1.31 m/s |

The other three corners of the loop are on the raceline, at the same lower cornering: 1.7-1.8 m/s.

### Which attacker goes with which defender

Simulator, the attacker with the car's nodes behind the car's delays, `a_lat` 2.5, straight-line
pass off; the defender on the same line at the same speeds, driven by the simulator's own
controller without delays (2026-12-07 and 12-08,
[test_results/defender_2026-12-08/summary.txt](test_results/defender_2026-12-08/summary.txt)).
The switchback started in every pass and nothing was touched in any. "In front" is 10 m after the
two lines are together again (station 38 m, before corner 3).

| Defender `speed` | Attacker `v_max` | In front | The gap there |
| --- | --- | --- | --- |
| `2.0` | 3.0 | **6 of 6** | 1.8-2.7 m in front |
| `2.5` | 3.0 | 1 of 16 | next to the defender or just behind it: 0.5 m behind 8 m after the lines are together |
| `2.5` | 3.5 | **7 of 8** | 0.3-4.8 m in front |
| `3.0` | 3.0 | 0 of 16 | 1.5 m behind |
| `3.0` | 3.5 | 0 of 6 | 0.5-1.6 m behind |
| `3.0` | 4.0 | 0 of 6 | 0.1-1.8 m behind |
| `3.5` | 4.0 | 0 of 6 | 1.7-1.9 m behind |

So for a pass that is finished before corner 3: **defender `2.0` against attacker 3.0, or defender
`2.5` against attacker 3.5.** A defender at 3.0 or more was not passed in the simulator, whatever the
attacker's top speed up to 4.0.

### Another pace

```bash
scripts/defender_line.py levine_2nd_v4b --corners corner2 --v-max 2.5 --a-lat 2.5 --slow 1.3
```

prints the lap time, the slowest speed and the time through the corner, and writes the csv (needs
`numpy`). `--slow` is how many times slower through corners than `--a-lat` gives: `1.0` is 1.7 m/s
at the apex (the hard case: against it the simulated attacker gained nothing), `1.5` is 1.1 m/s.
Then `colcon build --packages-select mppi` and `line:=<the csv>`.

## The defender's line as files

| File (in `mppi/waypoints/`) | Content |
| --- | --- |
| `levine_2nd_v4b_defender_v20.csv` ... `_v40.csv` | **the defender's line with the speeds of one `speed`**: `x_m, y_m, yaw_rad, v_mps`, map frame of `levine_2nd`, one point every 0.1 m, counter-clockwise. Any waypoint follower that reads x, y and a speed can drive it |
| `levine_2nd_v4b_raceline.csv` | the raceline, same columns (speeds for `a_lat` 4.3, `v_max` 4) |
| `levine_2nd_v4b_raceline_apex.json` | the line set: the defender's (`defend`) and attacker's (`attack`) lines as sideways offsets from the raceline, and the stations of corner 2 |
| `levine_2nd_v4b_raceline_apex.png` | the picture of the three lines |

Stations along the raceline [m]: corner 1 apex 12.0, the defender leaves the raceline for the inside
at 13.7, fully inside (0.6-0.7 m from the raceline, 0.42-0.47 m from the inner wall) 17-19,
**apex 20.2**, 0.16 m outside of the raceline at 21, back on the raceline 27.2.

## On the day, with the attacker

The attacker's side, the marks on the floor, the stages and what to record are in
[test_plans/levine_switchback_2026-12-08.md](test_plans/levine_switchback_2026-12-08.md). For the
defender:

- Start mark 2 m ahead of the attacker (8 m before corner 1). Both operators press on one call and
  release at the stop line, whatever happened.
- **The defender does not see the attacker, and will not give way to it or brake for it**, also when
  the attacker is in front of it. Its operator watches the two cars, not the laptop, and releases at
  once when they close in on each other.
- Record `ros2 bag record -o def_<n> /drive /pf/pose/odom /odom /scan /joy /rosout`.

## The same line with the full controller

`h2h_car_launch.py role:=defender` drives this line with the attacker's controller (MPPI): it sees
what is in front of it, slows down and steers around, and needs JAX, the map server and the pose
fusion on the car:

```bash
ros2 launch mppi h2h_car_launch.py track:=levine_2nd_v4b hallway:=true sb_corners:=corner2 role:=defender v_max:=2.5 a_lat:=2.5 defender_slow:=1.3
```

In the simulator, behind the car's delays, it was clean alone at every top speed from 2.0 to 4.0
(two laps each, no contact, 1.3 m/s at the apex, the car's body 0.16-0.22 m from the inner wall 3 m
before the apex; `summary.txt`, A).

## In the simulator

The pure-pursuit defender as the car ahead of the attacker (not run for this page; the simulated
defender has no delays):

```bash
ros2 launch mppi h2h_sim_launch.py map:=levine_2nd_0930 raceline:=levine_2nd_v4b_raceline.csv opp_line:=levine_2nd_v4b_defender_v25.csv opp_speed_scale:=1.0 start_gap:=2 start_s:=2 switchback:=levine_2nd_v4b_raceline_apex.json sb_corners:=corner2 open_foxglove:=true
```
