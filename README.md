# Head-to-head racing for F1TENTH: see the other car, follow it, pass it

A head-to-head layer on top of an MPPI raceline controller for 1/10-scale race cars.
The car finds other cars with its **LiDAR only**, estimates where they are going, and
decides between four behaviours: drive its own line, **follow**, **pass**, or take a
**switchback** through a corner the car ahead is defending.

Nothing the simulator knows about the other cars (their odometry) reaches the controller:
on the real car the laser scan is all there is, so that is all the code uses.

```
 /scan + static map                                   raceline (x, y, yaw, v)
        |                                                      |
        v                                                      v
 OpponentTracker  -- tracks (s, d, vs, vd) -->  Tactician  -->  shifted reference line
 clusters + Kalman filter                       FREE / FOLLOW /   + speed cap
        |                                       PASS / SWITCHBACK       |
        |                                                               v
        +------- predicted opponent poses over the horizon ---------> MPPI --> /drive
```

The MPPI controller itself (dynamics, sampling, static-obstacle avoidance) is the team's
course controller and is not described here. Everything below is in
[mppi/scripts/h2h.py](mppi/scripts/h2h.py), plus the moving-car cost in
[mppi/scripts/mppi_node.py](mppi/scripts/mppi_node.py).

## 1. Seeing the opponent

`OpponentTracker` turns each scan into a list of tracked cars.

1. **What is not the track is a car.** Scan returns are projected into the map frame. A
   return closer than 0.25 m to a wall of the static map is wall; the rest are candidates.
   This is purely geometric, so an opponent driving at exactly the ego's speed is found
   just as well as a slow one.
2. **Clusters.** Consecutive candidates are split where they are more than 0.3 m apart.
   A cluster needs at least 3 returns and may be at most 0.9 m across.
3. **One Kalman filter per car.** State `[x, y, vx, vy]` in the map frame,
   constant-velocity model, position measurements. Detections are matched to tracks by
   nearest neighbour inside a 0.8 m gate. A track counts after 5 hits and coasts for
   0.6 s without a detection.
4. **Frenet coordinates.** Each track is projected onto the raceline: station `s`, sideways
   offset `d`, speed along the line `vs` and across it `vd`. All decisions are made in
   these coordinates, so "ahead", "inside" and "how much room is left to the wall" are
   one-dimensional questions.

Two details matter on the real car:

- **The laser does not see a car, it sees a box.** The scan plane is above most of the
  chassis; what is guaranteed to be there is the 12 x 12 cm box the rules require at the
  back of every car. The tracker is tuned on that box, and the car's centre is placed ahead
  of it along the raceline's direction (the velocity direction from so few returns is too
  noisy to use as a heading).
- **Standing or moving.** A track is "moving" above 0.4 m/s along the line, with
  hysteresis. Moving cars are removed from the scan before the static-obstacle code sees
  it, so they are handled once, as cars.

## 2. Deciding: FREE / FOLLOW / PASS / SWITCHBACK

`Tactician` looks at the nearest moving car ahead and picks a state every control step.

**FOLLOW** is an adaptive-cruise speed cap, the lowest of three:

- a gap law: the opponent's speed plus a gain on the error to the wanted bumper gap
  (`follow_gap + follow_time * v`);
- a braking law: never faster than the ego can still brake down to the opponent's speed in
  the gap it has, after its own reaction time (pose age + control step + actuation);
- never much above the ego's current speed, so the controller does not accelerate at its
  limit into a cap that is about to drop.

The opponent's speed used here is the one it is *about to have*: it will brake for the
corner in front of it, as the raceline's speed profile does, scaled by its current pace.

**PASS** starts where the ego is meaningfully faster and there is a straight stretch with
room to move up *next to* the opponent, on either side. The pass does not have to be
finished before the straight ends:

- The planner predicts where the opponent will be while the ego closes from "first overlap"
  to "side by side", and searches that stretch of the opponent's path for enough width
  between the car and the wall and low enough curvature.
- The opponent's speed is predicted from its **pace** (its speed relative to the raceline's
  profile, averaged over the last seconds), not from its speed at one instant.
- It chooses the side that opens first; if both do, the one that stays open longer, with a
  preference for the inside of the next corner.
- The ego may wait behind the car for the room to open, and may change sides once.
- A pass does not start while the ego is itself in a corner, with a bend just ahead on its
  own path, or right behind the other car's bumper.
- A pass that is not working is given up, and the ego drops back gently beside the car
  instead of braking hard.

**Holding the inside.** Once the ego is beside the opponent, on the inside of the corner
ahead, and faster (or its nose is in front), the corner is the ego's: it keeps its line and
speed, and the opponent is predicted to stay on its offset.

**SWITCHBACK** is for a car that defends the inside before a corner. Following it into the
corner on the raceline is pointless, because the raceline's apex is where the other car is.
The ego instead takes the **late-apex line**: wide on the way in, a later and tighter
turn, then out on the inside while the defender, who turned in early, runs wide.

![Switchback through a left-hand corner: defender on the early-apex line, attacker on the late-apex line](mppi/waypoints/switchback_diagram.png)

*Orange: defender on the early-apex line. Blue: attacker on the late-apex line. Equal
numbers are the same instant. The attacker crosses behind the defender at the apex and is
ahead on the following straight.*

The late-apex and early-apex lines are computed offline per corner with the same lap-time
model as the raceline ([scripts/make_apex_lines.py](scripts/make_apex_lines.py)). They are
stored as sideways offsets from the raceline, one per waypoint, so switching lines is
switching arrays.

![Raceline, early-apex and late-apex lines on the race map](mppi/waypoints/race2_raceline_opt_apex.png)

A switchback starts only when the opponent really is on the inside, the ego is close
enough, and it has the entry speed. It is given up before the turn-in if the opponent goes
to the outside after all.

The late-apex line is defined by where the *defender* is, not by the raceline: 0.6 m outside
of the defender's line on the way in, 0.6 m inside of it on the way out, and otherwise as
fast as possible. In a wide corner, where the raceline comes in from the outside anyway, it
is then nearly the raceline; only as much of a detour as it takes to leave the inside to the
other car.

After the turn-in the ego no longer follows a fixed line. The late-apex line and the
defender's line both end on the raceline, and two cars next to each other cannot:

- **The cut-back lane.** Once the ego is on the inside of the defender, its reference is the
  late-apex line moved further in wherever that car will be next to it (`sb_offsets`).
- **In line, no faster than it can brake.** While the ego crosses the defender's track from
  the outside to the inside it is right behind it, and closes in only as fast as it could
  still brake.
- **Finishing.** Where the lines are together again and the ego is not clear of the car yet,
  the switchback is handed over as a pass on the inside instead of back to following.
- **Timing.** The two lines cross once, around the apex, and next to the defender there is
  the one place the ego must not be. From the line model (both lines' speed profiles from
  where the cars are now) the ego is either at the crossing clearly first, or it scales its
  speed to arrive just behind the defender, still faster than it. The defender is predicted
  along its line (inside wall to outside wall within a second), not on the offset it has now,
  and the ego does not brake behind a car that will have moved out of its way.

Each corner also carries the line model's prediction of what the late-apex line gains on a
car covering the inside there (`gain_m`); corners predicted to gain less than
`h2h_sb_min_gain` (1 m) are not armed.

## 3. Acting: what the controller receives

The tactician never steers. It hands MPPI three things:

- **A shifted reference line.** For a pass, the raceline is moved sideways next to where
  the opponent *will be*, blended back to the raceline before and after. The shift is
  limited to 0.2 m sideways per metre, starts from the car's own position, is kept inside
  the track, and gets its own curvature-based speed profile.
- **A speed cap** for following.
- **Predicted opponent poses** over the horizon, for up to three cars: each keeps its speed
  along the raceline and its sideways offset. MPPI's cost has a hard term for contact and a
  soft margin around each car, evaluated at the matching time step of every rollout. The
  soft margin is smaller for the car being passed, because next to it is where the ego
  wants to be.

## 4. A simulator that behaves like the car

The two-car simulation is built on
[f1tenth_gym_ros](https://github.com/f1tenth/f1tenth_gym_ros) with a few extra nodes, so that
what is tuned in simulation is tuned for the real car:

| Node | What it does |
| --- | --- |
| [scan_box_node.py](mppi/scripts/scan_box_node.py) | Replaces each opponent's full body in the simulated scan with its 12 cm rear box. |
| [latency_node.py](mppi/scripts/latency_node.py) | Adds the delays measured on the car: late pose, slow control rate, actuation lag (about 0.3 s in total). |
| [pose_fusion_node.py](mppi/scripts/pose_fusion_node.py) | Brings the late particle-filter pose up to now with wheel speed and gyro. |
| [opponent_node.py](mppi/scripts/opponent_node.py) | A pure-pursuit opponent with a speed scale and a sideways offset. The opponent can also run the same MPPI as the ego. |

## Running it

Requirements: ROS 2 Jazzy with [f1tenth_gym_ros](https://github.com/f1tenth/f1tenth_gym_ros)
(`dev-jazzy` branch) in the same workspace, and Python with `jax`, `numpy`, `scipy`.

```bash
colcon build --packages-select mppi
source install/setup.bash
```

```bash
ros2 launch mppi h2h_sim_launch.py                       # ego vs one slow opponent (0.6x)
ros2 launch mppi h2h_sim_launch.py opp_speed_scale:=0.9 opp_offset:=-0.3
ros2 launch mppi h2h_sim_launch.py num_agents:=4         # four cars
ros2 launch mppi h2h_sim_launch.py h2h_pass:=false       # follow only
ros2 launch mppi h2h_sim_launch.py h2h:=false            # baseline: no head-to-head logic
ros2 launch mppi h2h_sim_launch.py latency:=false        # ideal simulator, no delays
ros2 launch mppi h2h_sim_launch.py open_foxglove:=true   # with the viewer
```

One local change to the simulator is needed for close racing: f1tenth_gym compiles its
car-to-car contact code the first time two cars' bounding boxes overlap, and the whole
simulation stands still for about 0.3 s just as two cars come side by side.
[patches/f1tenth_gym_pair_contact_warmup.patch](patches/f1tenth_gym_pair_contact_warmup.patch)
compiles it at start-up instead (`git apply` it in `f1tenth_gym_ros/f1tenth_gym`).

Switchback test, two equal cars, the opponent on the early-apex line and the ego 1.5 m
behind it:

```bash
ros2 launch mppi h2h_sim_launch.py latency:=false pace:=race raceline:=race2_raceline_opt.csv \
    opp_controller:=mppi opp_line:=race2_raceline_opt_earlyapex.csv start_gap:=1.5 \
    switchback:=race2_raceline_opt_apex.json
```

### Switchback test tracks

Three generated tracks with nine corners that differ in how far the track turns, how tight the
inside wall is and how wide the track is ([scripts/make_test_track.py](scripts/make_test_track.py)):

| Track | Corner | Turn | Inside radius | Width |
| --- | --- | --- | --- | --- |
| `sbt_a` | `tight_wide` | 90 deg | 0.6 m | 3.0 m |
| `sbt_a` | `tight_mid` | 90 deg | 0.6 m | 2.2 m |
| `sbt_a` | `open_mid` | 90 deg | 1.5 m | 2.2 m |
| `sbt_a` | `tight_narrow` | 90 deg | 0.6 m | 1.6 m |
| `sbt_b` | `hairpin_wide` | 180 deg | 0.6 m | 3.0 m |
| `sbt_b` | `hairpin_mid` | 180 deg | 1.0 m | 2.2 m |
| `sbt_c` | `acute_wide` | 135 deg (acute corner) | 0.6 m | 3.0 m |
| `sbt_c` | `acute_mid` | 135 deg (acute corner) | 0.6 m | 2.2 m |
| `sbt_c` | `square_mid` | 90 deg | 1.0 m | 2.2 m |

![Test track sbt_a](mppi/maps/sbt_a.png)

Every track has a raceline and the defender's / attacker's lines per top speed (4, 5 and
6 m/s; a line set is `<track>_v<speed>`):

```bash
scripts/sb_setup.sh                     # maps, racelines, defender / attacker lines
```

```bash
colcon build --symlink-install --packages-select mppi
```

```bash
scripts/sb_test.py sbt_a                # every corner at 4, 5 and 6 m/s: car ahead defends / does not
```

```bash
scripts/sb_plot.py /tmp/sb_test/sbt_a_v6_tight_wide_defend_1.npy     # what the two cars drove
```

```bash
scripts/sb_replay.py sbt_a tight_wide --speed 6     # watch one corner in Foxglove, over and over
```

`sb_replay.py` starts the simulator once and puts both cars back in front of the corner
every time they are through it (Foxglove on port 8766; switch on `/h2h/markers`).

`sb_test.py` runs one corner at a time and reports, from the simulator's ground truth,
whether the switchback started, the gap before and after the corner, the closest the cars
came and any contact. The two cars run the same controller at the same pace through the
corner and after it; on the straight before it the car ahead drives at 0.85 of its speed
(`--opp-straight`), so that the ego arrives right behind a car it cannot pass on the straight.
The same tracks run as an ordinary race:

```bash
ros2 launch mppi h2h_sim_launch.py map:=sbt_a raceline:=sbt_a_v6_raceline.csv pace:=race latency:=false \
    opp_controller:=mppi opp_line_set:=sbt_a_v6_raceline_apex.json switchback:=sbt_a_v6_raceline_apex.json \
    car_params:='{"v_max": 6.0, "max_speed": 6.5}' start_gap:=3 start_s:=40 sync_start:=10 open_foxglove:=true
```

### Levine hallway

The same in a real building: the Levine hallway loop (1.67 m wide, four right-angle left
corners, 8 m and 23 m straights). Any map in `mppi/maps` gets its raceline and lines with

```bash
scripts/sb_setup_map.sh levine          # line set levine_v4: corners 2 and 4
```

```bash
scripts/sb_test.py levine --speeds 4 --approach 8 --tail 12 --opp-pace 0.8 --opp-straight 1.0
```

```bash
scripts/sb_replay.py levine corner2 --speed 4 --opp-pace 0.8 --opp-straight 1.0 --approach 8 --tail 12
```

With the car's delays, every corner defended (line set `levine_v4all`), the defender as fast as
the ego on the straights and slow in corners; the cars start at corner 4 and reach corner 2
rolling, each loop ends after corner 3:

```bash
scripts/sb_replay.py levine corner2 --speed 4all --all --approach 24 --tail 18 --opp-straight 1.0 --opp-params '{"a_lat": 2.5}' --launch h2h_pass:=true --launch latency:=true
```

The switchback is set up for the second corner of each short side: the car ahead moves to the
inside wall in the 8 m between the two corners, the ego stays outside, turns late and comes out
of the corner on the inside with the 23 m straight ahead of it. `--opp-pace` is the pace of
the car ahead (1 = equal). `mppi/waypoints/levine_v4_raceline_earlyapex.csv` is the defender's
line as a whole lap, for an opponent car that should cover the inside.

The real hallway: `mppi/maps/levine_2nd_0930` is the team's SLAM map of the 2nd floor (2026-09-30) with
its single unknown cells inside the hallway set free. The car's particle filter must load this file, not
the raw map next to it (`levine_2nd_slam_0930`): the node takes unknown cells as walls, and on 2026-12-08
that closed the inside of corner 2's exit (`test_results/levine_car_2026-12-08/summary.txt`); line set `levine_2nd_v4b` is a raceline for it with switchback lines for
corner 2. The same replay on it, with the car's nodes:

```bash
scripts/sb_replay.py levine_2nd corner2 --speed 4b --map levine_2nd_0930 --all --approach 11.5 --tail 10 --opp-straight 1.0 --ego-params '{"v_max": 3.0, "a_lat": 2.5, "max_speed": 3.5, "bend_ay": 2.5}' --opp-params '{"a_lat": 1.5, "v_max": 2.5, "max_speed": 3.0}' --launch latency:=true --launch car_stack:=true --launch car_delays:=true --launch h2h_pass:=false --launch 'car_args:={"hallway":"true"}' --launch 'latency_params:={"steer_scale":"1.7:1.10,2.6:0.92,3.5:0.84,4.5:0.83,6.0:0.85","ay_max":4.7}'
```

`car_delays:=true` puts the delays measured on the car between the simulator and the car's nodes, in two
parts (`h2h_sim_launch.py` `CAR_DELAYS`): localization, the particle filter's pose 0.12 s old at 16 Hz;
response, 13 control steps a second and 0.16 s from the command to the steering + a steering lag of 0.09 s.
`latency_params` adds the car's understeer and grip limit, and overrides either part
(`{"pose_delay": 0.17}`: a slower particle filter than the pose fusion is told about). The switchback in
this hallway has no room for 50 ms more in either part: `test_results/levine_car_2026-12-07/summary.txt`, D.

The plan for the first test of it on the car:
[test_plans/levine_switchback_2026-12-08.md](test_plans/levine_switchback_2026-12-08.md).

One measured run (lap times, overtakes, collisions, closest distance):

```bash
scripts/run_h2h.sh 60 /tmp/run.json opp_speed_scale:=0.6
```

The head-to-head parameters are the `h2h_*` parameters of `mppi_node.py`; the full list of
launch arguments is at the top of
[mppi/launch/h2h_sim_launch.py](mppi/launch/h2h_sim_launch.py).

## On the car

Not run on the car yet. What exists is the launch file, its rehearsal in the simulator and what
a bag from the car says about it
([test_results/car_rehearsal_2026-11-30](test_results/car_rehearsal_2026-11-30/summary.txt)).

```bash
ros2 launch mppi h2h_car_launch.py track:=<line set>                  # hold the deadman to drive
```

[h2h_car_launch.py](mppi/launch/h2h_car_launch.py) starts `pose_fusion_node.py` and
`mppi_node.py` with the parameters of `car_launch.py` (race 2) plus what the head-to-head layer
was developed with. Needs the car stack (VESC, `ackermann_mux`, laser, `/joy`) and the particle
filter with its map server (`/pf/pose/odom`, `/map`) running, `jax` and `scipy` in the Python
that runs the node.

Three things are for the car only:

| | |
| --- | --- |
| Deadman | The car drives only while joy button 8 is held (`deadman_button:=`, -1 = none). The car's `ackermann_mux` passes `/drive` without a button. |
| Pose watchdog | No pose for 0.25 s: speed 0 is sent until poses come back. The pose fusion stops 0.3 s after the last particle-filter pose. |
| Raceline check | More than 1.5 m from the raceline: the car stands and says so (raceline of another map, particle filter without a start pose). |

One thing is different from race 2: the controller gets the **rear axle's** pose. The particle
filter's pose is the laser's, and `car_launch.py` adds another 0.27 m to it for the laser
(`lidar_offset`), so everything the scan saw was drawn 0.27 m too far ahead.

**A line set for the track.** The raceline and the switchback lines have to be in the frame of
the map the particle filter runs on:

```bash
cp <map>.yaml <map>.pgm mppi/maps/                       # the map from the car
python3 scripts/lap_from_bag.py <bag of one lap> mppi/maps/<map>_centerline.csv
LIST=1 scripts/sb_setup_map.sh <map>                     # the corners it finds: name, station, side
SUFFIX=all ONLY=corner1,corner2 scripts/sb_setup_map.sh <map>          # -> <map>_v4all
scripts/check_line_set.py <the particle filter's map>.yaml <map>_v4all --min 0.34  # every line clear of its walls? (unknown cells count as walls, for the node too)
colcon build --packages-select mppi                      # on the car, after copying mppi/waypoints
```

The corner names count every stretch of the raceline that bends, a kink on a straight included, so
look at `LIST=1` first; `ONLY=s20` picks the corner whose apex is at station 20 m, whatever it is
called. Two corners whose lines would overlap are refused (their offsets would add up).

`lap_from_bag.py` takes one lap of `/pf/pose/odom` driven by hand; `sb_setup_map.sh` prints the
corners it finds (`ONLY` picks the ones that get switchback lines, the head of the script has the
other knobs) and writes a picture of the lines next to them. Look at it before driving.

**Step by step**, each one only after the one before is clean:

1. `dry_run:=true`, alone, one lap by hand. The log line every 2 s must show a `control step`
   well under 50 ms and `cars 0/0`. Record a bag and run `scripts/check_tracker_bag.py` on it:
   whatever it lists stands on the track and is not on the map. Map it or move it.
2. `dry_run:=true` behind the other car, both driven by hand. The log must show
   `h2h FOLLOW`, `cars 1/1`; `/h2h/opp_track` is the tracked car, `/h2h/markers` the picture.
3. `h2h:=false`, alone, deadman held: clean laps at the default pace (`v_max` 3, `a_lat` 3.7).
4. `h2h_pass:=false` behind the other car: follows without touching.
5. `switchback:=false`, then the full launch.

The second car, set up from scratch as the car to be passed (pure pursuit on the defender's line, no
JAX): [DEFENDER.md](DEFENDER.md), branch `defender`.

The car to be passed can run the same package: `role:=defender` drives the early-apex line of
the line set, 1.3 times slower through corners (`defender_slow:=`), without head-to-head logic.
`role:=attack` is one car alone on the late-apex line, to see that line on the floor first;
`sb_corners:=` picks the corners for both. `hallway:=true` is for a building's hallway (real walls,
1.7-2 m apart; `HALLWAY` in the launch file says what it changes and why). After a run,
`scripts/sb_report.py <line set> <corner>` reads the car's own log (`~/h2h_logs`) and prints, pass by
pass, where the switchback started, the gap through the corner, the closest approach and the speeds.
Two cars on one network need different `ROS_DOMAIN_ID`s: they both use `/drive` and `/scan`.

`ros2 launch mppi h2h_sim_launch.py car_stack:=true car_delays:=true ...` is the rehearsal: the same
nodes and parameters with the car's topics remapped to the simulated car behind the car's delays
(localization and response, as measured in the bags: `CAR_DELAYS` in that launch file).

## Where things are

| Path | Content |
| --- | --- |
| `mppi/scripts/h2h.py` | `TrackFrame` (Frenet frame + free width from the map), `OpponentTracker`, `Tactician`, opponent prediction |
| `mppi/scripts/mppi_node.py` | MPPI controller, the moving-car cost, and the glue (`h2h_step`) |
| `mppi/scripts/lines.py` | Alternative racing lines as offsets from the raceline, and their speed profiles |
| `mppi/launch/h2h_sim_launch.py` | Two-car (up to four-car) simulation |
| `mppi/launch/h2h_car_launch.py` | The real car: pose fusion + controller, deadman, watchdog |
| `scripts/lap_from_bag.py`, `scripts/sb_setup_map.sh` | A new map: one driven lap -> raceline and switchback lines |
| `scripts/check_tracker_bag.py` | The opponent tracker replayed on a bag from the car |
| `scripts/check_line_set.py` | A line set against the map the car localizes on: every line clear of the walls? |
| `scripts/sb_report.py` | One switchback corner, pass by pass, from the car's log |
| `test_plans/` | Step-by-step plans for tests on the car |
| `scripts/optimize_raceline.py` | Minimum-lap-time raceline for a map |
| `scripts/make_apex_lines.py` | Early-apex and late-apex lines per corner |
| `scripts/make_test_track.py`, `scripts/sb_setup.sh` | Switchback test tracks: corners of different inside radius and width |
| `scripts/sb_test.py`, `scripts/sb_plot.py` | Switchback test corner by corner, and a picture of a run |
| `scripts/sb_replay.py` | One corner replayed in the simulator for the viewer |
| `scripts/h2h_monitor.py`, `scripts/run_h2h.sh` | Measure a run: overtakes, collisions, gaps |
| `scripts/draw_switchback.py` | The switchback picture above |
| `patches/` | The start-up fix for the simulator's first-contact freeze |
| `test_results/` | Results and pictures of the switchback tests |

## Status

Work in progress, tested in simulation only; the head-to-head layer has not run on the
real car yet (the launch file for it and its rehearsal: [On the car](#on-the-car)).

- At the last measured checkpoint the ego followed without contact in four 50 s runs
  (three behind a 0.92x defender, one behind an equal car), but did not complete an
  overtake against either.
- The pass logic has been reworked since then (get beside the car instead of clear ahead;
  pace-based prediction) and has not been re-measured in the same way.
- Switchback on the test tracks (`scripts/sb_test.py`; no delays, a_lat 4.3 m/s^2, a_lon
  2.5 m/s^2; results and a picture of every run in `test_results/switchback_2026-11-23/`).
  54 runs, every corner at 4, 5 and 6 m/s top speed, once with the car ahead covering the
  inside and once with it on the raceline: the switchback started in 27 of 27 defended runs
  and in 0 of 27 others; no contact in any run. Gap to the car ahead [m] at the decision ->
  8 m after the corner (+ = the ego is behind; **bold** = overtaken):

  | Corner | 4 m/s | 5 m/s | 6 m/s |
  | --- | --- | --- | --- |
  | `tight_wide` (90 deg, wide) | +1.3 -> +1.3 | **+1.6 -> -2.2** | **+2.1 -> -2.9** |
  | `square_mid` (90 deg, inside radius 1.0 m) | **+1.2 -> -0.6** | +1.4 -> +0.1 | **+1.6 -> -2.2** |
  | `acute_wide` (135 deg, wide) | +1.3 -> +1.3 | +1.7 -> +1.3 | +1.7 -> +1.0 |
  | `tight_mid` (90 deg) | +1.3 -> +1.3 | +1.6 -> +1.3 | +1.8 -> +1.6 |
  | `open_mid` (90 deg, inside radius 1.5 m) | +1.3 -> +1.3 | +1.5 -> +1.2 | +1.8 -> +2.6 |
  | `acute_mid` (135 deg) | +1.3 -> +1.3 | +1.7 -> +1.4 | +2.0 -> +2.4 |
  | `tight_narrow` (90 deg, 1.6 m wide) | +1.3 -> +1.3 | +1.6 -> +1.4 | +1.5 -> +2.7 |
  | `hairpin_wide` (180 deg) | +1.3 -> +1.3 | +1.8 -> +2.1 | +2.1 -> +3.3 |
  | `hairpin_mid` (180 deg) | +1.3 -> +1.4 | +1.4 -> +2.6 | +2.0 -> +3.7 |

  Repeats of the three best corners: `tight_wide` 4 of 4 overtakes at 5 m/s and 4 of 4 at
  6 m/s; `square_mid` 0 of 3 at 5 m/s (twice level with the other car) and 3 of 3 at 6 m/s;
  `acute_wide` 0 of 3 at 5 m/s and 1 of 3 at 6 m/s. With the switchback switched off against
  the same defender (4 runs) the ego stayed behind and lost 0.2-1.2 m through the corner.
  What it shows: the switchback needs a corner the defender has to brake for and room to cut
  back. At 4 m/s these corners are nearly flat out on any line; in the hairpins and the narrow
  corners the inside line costs the defender nothing, and going wide loses ground. The line
  model's `gain_m` does not predict this well (it promises 1.5-2 m in `hairpin_wide`): choose
  the corners from a test like this one (`h2h_sb_corners`) rather than by `h2h_sb_min_gain`.
  One run per cell, on a computer that was also running another simulation.
- Levine hallway in the simulator (top speed 4 m/s, corners 2 and 4, results in
  `test_results/levine_2026-11-26/`): the switchback started in every run in which the car
  ahead covered the inside (14 of 14) and in none in which it stayed on the raceline (4 of 4);
  no contact. Against an equal car it gained nothing (2 runs); against a car at 0.9x, 0.8x
  and 0.7x of the pace it got past in 12 of 12 runs, 10 of them by the switchback (in the two
  0.7x runs at corner 4 the defender nearly stopped at a wall recess on its inside line, and
  the ego passed it before the corner). With the same 0.8x car on the raceline and the pass on
  the straights off, the ego stayed behind. Corner 2 is the clean one for a demo. The map is
  the simulator's; the lines have to be made again on the car's own map.
- Levine, later on 2026-11-26 (`test_results/levine_2026-11-26/corner_slow_defender/`): a
  defender that is as fast as the ego on the straights but has to slow more for the corner
  (`--opp-params '{"a_lat": 2.5}'`, 1.9 m/s at the apex instead of 2.6; 1.7 gives 1.6 m/s). The
  entry timing was the missing piece: the ego now loses the time it is early BEFORE the corner
  and reaches the point where the two lines are a car's width apart at its own line's speed.
  Corner 2: in front 4.6-4.9 m after the apex in 3 of 3 runs (3.3 m against the 1.6 m/s
  defender); the same car on the raceline is only followed. Against a defender with the ego's
  own cornering speed it still does not get past, and corner 4 (wall recess) did not work.
  The test tracks were rerun: `tight_wide` (5, 6 m/s), `square_mid` and `acute_wide` (6 m/s)
  all overtaken, 5-7 m after the apex.
- Straight-line pass ON in Levine (`test_results/levine_2026-11-26/pass_on/`; the switchback
  tests above run with `h2h_pass:=false`). A standing start behind a car that sets off 0.8 s later
  was read as "2.7 m/s slower": the ego pulled out at once and the two went into corner 1 side by
  side, contact in 6 of 8 runs. The pace of a car now counts only while it is not gaining speed
  hard (tracker: `Track.af`, tactician: `pace_accel` 0.8 m/s^2, steady for 0.3 s); until then it
  is taken for a car as fast as the raceline. Same 8 runs after that: no contact; 0.7x and 0.85x
  cars overtaken (on the defending line by the switchback, 3-5 m after the apex), equal cars
  followed. One run each, no delays (`latency:=false`).
- Repeats and the car's delays, Levine corner 2 against a defender that is slow in the corner
  (`test_results/levine_2026-11-26/latency/`). Without delays the overtake is decided by 0.1-0.3 m:
  the corner gains about 1.25 m of the 1.4 m the ego starts behind, then both cars are at top
  speed; in a replay with the viewer open (busy machine) 16 of 32 loops got past. One cause is
  fixed: a straight-line pass that started just before the corner and put the ego on the inside
  (no pass is started from 3 m before a switchback corner's decision stretch on; 5 of 6 after
  that, quiet machine). The other is the margin itself. With the car's delays (`latency:=true`,
  the ego only) 0 of 6: the ego arrives 2.8-3.3 m behind instead of 1.3, gains 1.1-2.3 m in the
  corner and stays behind; on the 6 m/s test tracks it is more than 3 m back and the switchback
  does not start. Triggers correct and no contact in all 14 runs with delays.
- With the car's delays, 2026-11-28 (`test_results/levine_2026-11-28_delays/`; every corner
  defended on the early apex, the defender as fast as the ego on the straights and slow in corners,
  `a_lat` 2.5 against 4.3; the ego with `latency:=true`, straight-line pass on). Before: 177 laps in
  the replay, the ego in front in 5, wall or car contact in 36 (after a switchback that ended
  0.8 m short the ego stayed next to the defender's rear wheel down the straight and was there
  when that car turned in to the next corner; before corner 4 it went around the defender's tail
  into a wall recess on the inside). Now, no contact in any of the short series below. A long
  run does not confirm these numbers: the replay left open overnight (1499 passes of the rolling
  approach, Foxglove bridge on, machine loaded) had the ego in front in 818 (55 %) and 8 contact
  events, 5 of them at s 37 where the place is taken; see `summary.txt`:

  | series (with delays unless noted) | runs | ego in front |
  |---|---|---|
  | rolling approach to corner 2 (`--approach 24 --tail 18`) | 16 | 15 |
  | standing start 10 m before corner 2, one lap | 16 | 8 |
  | three laps on end (`--tail 157`) | 8 | 7 |
  | the same lap without delays | 8 | 8 |
  | defender 0.85x everywhere, rolling | 8 | 8 (at corner 2's exit) |
  | defender equal everywhere, rolling | 8 | 0 |
  | car ahead on the raceline, not defending | 6 | 0, no switchback started |

  How the place is taken: the switchback at corner 2 brings the ego out of the corner on the
  inside, 0.4-0.7 m behind the defender (2 m and more before); the two drive the 23 m straight at
  the same 4 m/s, the ego next to the defender's rear; the defender brakes first for corner 3, the
  ego is next to it then and has the inside. The ego gets in front 19 m after corner 2's apex, in
  the braking zone of corner 3, never between the apex and the end of corner 2's own zone
  (without delays, 2 of 8 laps do). A lap that comes out 0.8 m or more behind drops back before
  corner 3 and tries again.
  What changed in the head-to-head layer: the timing of the turn-in from the defender's own
  corner speeds, learned at the corners it was followed through; a time for the ego that counts
  its delays; a distance behind the defender at the turn-in that grows with the closing speed;
  the defender's inside closed until its apex; no pass towards the side a defender is about to
  cover; next to a car before a corner, one decision: keep the place (close enough, and the car
  is slow in corners) or get behind it in time.
- With the car's delays, 2026-11-29 (`test_results/levine_2026-11-29_delays/`, same cars and
  command): the numbers of the day before did not hold. 40 headless passes of the rolling
  approach on a quiet machine had the ego in front in 22, like the 55 % of the overnight replay.
  Three causes, from the per-step logs of those 40, and after them:

  | series (with delays unless noted) | runs | ego in front | contacts |
  |---|---|---|---|
  | before, rolling approach | 40 | 22 | 0 |
  | rolling approach to corner 2 (`--approach 24 --tail 18`) | 40 | 40 | 0 |
  | standing start 10 m before corner 2, one lap | 16 | 16 | 0 |
  | three laps on end (`--tail 157`) | 8 | 8 | 0 |
  | rolling approach, no delays | 16 | 16 (9 at corner 2's exit) | 0 |
  | standing start, no delays | 8 | 8 (4 at corner 2's exit) | 0 |
  | defender 0.85x everywhere | 8 | 8 (at corner 2's exit) | 0 |
  | defender equal everywhere | 8 | 0 | 0 |
  | car ahead on the raceline, not defending | 6 | 0, no switchback started | 0 |

  1. How slow the defender is in corners (`corner_slow`) came from the slowest speed it was seen
     at, 1.28-1.38 for a car that is 1.31, rounded to 5 %; 0.05 too high is a defender expected
     0.07 s later at the turn-in, an ego that waits for it, 0.3-0.5 m more behind out of the
     corner (r = 0.83 between the estimate and the exit gap). Now from the time the car takes
     through each corner, per corner (`_corner_time`): 1.320-1.328 over 40 passes.
  2. The car ahead is taken out of the scan for the static obstacle code. Its beams got the
     neighbouring beams' ranges, and at the turn-in that left something behind the car that is
     not on the map: 5 switchbacks in 20 braked from 2.5 to 1.9 m/s at the apex. Now those beams
     get the map's wall (`mask_scan`), and a "narrow gap" behind a moving car is not braked for.
  3. The same artefact had been slowing the ego before the turn-in, which it needs: there it
     gets in line behind a car at 1.5 m/s. That speed is now planned (`_sb_timing`): from where
     the defender will be by then, braked for at 2.3 m/s^2, commanded 0.3 s ahead of the car.

  Where the place is taken has not changed: out of corner 2 the ego is on the inside 0.36-0.72 m
  behind (median 0.54), next to the defender down the straight at the same 4 m/s, in front when
  that car brakes for corner 3 (s 36.2-37.0). With equal top speed and acceleration that is what
  this corner gives: on time at the cut-back and at its line's speed, the line model has the ego
  0.2-0.4 m behind where the lines rejoin. Without delays it is 0.1 m closer, and in half of the
  runs the defender lifts when the ego is level with it; those are finished at corner 2's exit.
  One test-track verdict differs, `sbt_a` 5 m/s `tight_wide`: not past in 6 of 6 (2 of 6 past
  with the code before). The ego is the same 0.23-0.33 m behind 4 m after the apex in all 12;
  in the two it got past, the defender lifted there.
  Watching it live costs CPU the cars need: with the Foxglove viewer free on a 4-core machine
  the ego was in front in 4 of 7 passes (its controller stalled 0.1-0.4 s at a time); with the
  viewer on one CPU and the simulation on the other three, which `sb_replay.py` now does, 16 of
  17. No long run (hundreds of passes) of the final code yet.
- Race map with the car's delays, 2026-11-29 (`test_results/race2_2026-11-29_delays/`; the same
  defender, 8 runs of 3.6 laps): not past in any run, no contact; without delays in front in 5
  of 8, at corner 2's exit. The switchback starts at corner 2 on every lap and gains 1.4 m, with
  or without delays; with delays the ego begins it 2.5 m behind instead of 1.4 m (it follows that
  much further back out of corner 1, and the two corners are 4 m apart) and is 1.1 m behind at
  its best. The Levine changes of the same day change nothing here.
  Following closer does not change it either: with `h2h_follow_decel` 2.0 instead of 1.0 the ego
  is 0.3-0.4 m closer everywhere and still not past (2 of 8 with `h2h_follow_time` 0.1 as well),
  and behind a car as fast as itself in Levine it then gets within 0.06-0.23 m of that car's rear
  corner at corner 4, so the default stays. What is missing is in the corner: with delays the
  ego turns in 0.2-0.3 s late on a line that is at the steering limit, and does not come out
  next to the defender.
- Judging corners by the speed actually driven there (`h2h_grip_use`) is off by default:
  it enabled a pass on the inside into a hairpin, but also caused a crash in testing.

## Credits

Built on the team's MPPI controller from ESE 6150 (University of Pennsylvania) and on the
F1TENTH gym simulator. See [LICENSE](LICENSE).
