# Switchback on the car: Levine hall, 2nd floor, corner 2

> **2026-12-09, after the test.** The car's particle filter loaded the raw SLAM map, and this plan
> did not say otherwise. `mppi_node.py` takes its single unknown cells as walls; 11 of them stand at
> the exit of corner 2 on the inside, and no switchback came out there. The car needs
> `mppi/maps/levine_2nd_0930` (those cells set free). What the logs, the bags and the simulator
> showed: [test_results/levine_car_2026-12-08/summary.txt](../test_results/levine_car_2026-12-08/summary.txt).
> The steps below are corrected for it.

Test plan for 2026-12-08. Branch `switchback-test-corners` = `main` as raced on 2026-12-06 + what is
listed under [What is new on this branch](#what-is-new-on-this-branch).

**The question of the day:** behind a car that covers the inside before a right-angle corner, does the
ego take the late-apex line (wide in, late apex, out on the inside), without touching that car or a
wall, and come out of the corner closer to it than it went in?

![the corner](levine_switchback_corner2.png)

The simulator's answer on this map, with the car's nodes behind the car's delays, understeer and grip
limit (`test_results/levine_car_2026-12-07/`), at `v_max` 3, `a_lat` 2.5, the defender slow in the corner:
the switchback starts 6-7 m before the apex in every pass with the defender on the inside (82 of 82; 0 of 5
with it on the raceline), nothing is touched in any of them, and **the ego
comes out of the corner behind the defender and on its inside, a little faster (2.6-2.7 against 2.5 m/s).
It is not past it.**
In the corner itself it gains little (0.3-0.5 m of a 1.6 m gap: it first drops back so as not to meet
the defender where the two lines cross); what it has gained is speed at the exit. With a defender that is
0.5 m/s slower on the straight the ego is level with it 16-18 m after the apex; with one that is as fast
on the straight it stays 1.5 m behind; with the ego at `v_max` 3.5 against 2.5 it is past before corner 3
(8 of 8). So the measure of the day is **what the car does, the closest
approach and the speeds out of the corner** (`scripts/sb_report.py`), not "did it overtake".

That is with the delays the car had in November (localization 0.12 s, response 0.09 s of computing +
0.07 s and a lag of 0.09 s in the steering). **With 50 ms more in either, the simulated ego touched
the inner wall after the apex in one pass of five**: stage 2d measures both on the floor before two
cars run, and stage 3 looks at that wall.

Nothing of this has been on the floor. Every stage below has a number from the simulator next to it;
where the car disagrees, the car is right and the run stops there.

## The place

- **Corner 2**: driving the loop counter-clockwise (left turns), the second corner of the short side
  that has the door recess in its inner wall 2-4 m before the corner. It leads onto the 22 m straight.
  Map frame: apex at x +14.5, y +16.8.
- Why this one: the short side before it is where the defender moves over (8 m), and the long straight
  after it is where the result shows. Corner 4 (the other short side) has a 1.5 m deep recess and an
  open corridor right where the two lines split: not for a first test. Corners 1 and 3 lead into an 8 m
  straight.
- **Line set `levine_2nd_v4b`**: a raceline optimized again on the SLAM map of 2026-09-30
  (`mppi/maps/levine_2nd_0930`, the map the car's particle filter must load), with switchback lines for
  corner 2 only. `levine_2nd_v4` (made on the car on 2026-12-04) must not be used for this: see
  [Line sets](#line-sets).
- Stations along the raceline [m]: corner 1 apex 12.0, decision stretch 13.5-16.5, turn-in 19.2,
  **apex 20.2**, lines together again 28.2, corner 3 apex 42.6.

Marks on the floor (tape), measured along the inner wall from the inner wall corners:

| Mark | Where | Station |
| --- | --- | --- |
| Ego start | 10 m before the inner corner of corner 1, on the long straight | s 2 |
| Defender start | 2 m ahead of the ego (8 m before corner 1) | s 4 |
| **Stop line** | 11 m after the inner corner of corner 2, on the long straight | s 31 |

Both operators release at the stop line, whatever happened. It is 11.5 m before corner 3: enough for
two cars from 3 m/s, and it keeps the test to one corner. Nobody stands between corner 1 and the stop
line; the spotter stands behind the stop line, on the outer wall side.

People: ego operator (deadman, watches the log), defender driver, spotter at the stop line (calls
"stop", films from there), one person on the laptop (bag, notes, `sb_report.py` after each run).

## Before leaving (on the car, on the bench)

```bash
cd ~/<workspace>/src/<this repository> && git fetch && git checkout switchback-test-corners && git pull
```

```bash
colcon build --packages-select mppi && source install/setup.bash
```

1. **The car's particle filter loads `mppi/maps/levine_2nd_0930`**, the SLAM map with its single
   unknown cells inside the hallway set free. Not the raw SLAM map (`levine_2nd_slam_0930`, the Drive's
   `map.pgm`, the car's old `levine_2nd`): the node takes unknown cells as walls. Copy the `.pgm` and
   the `.yaml` to where the particle filter reads its maps and set its map name. Then the lines, with
   the distance the car keeps from walls (`obs_radius` 0.24 + `bend_extra` 0.10 m):

   ```bash
   scripts/check_line_set.py mppi/maps/levine_2nd_0930.yaml levine_2nd_v4b --min 0.34
   ```

   It must say `ok` for the raceline and the attacker's line. After the start, the node's own lines
   must read `map prior: ... 377180 wall/unknown` and `track width 1.46-5.04 m`; `377606` and
   `0.72-5.00 m` are the raw map: stop.
2. `ros2 launch mppi h2h_car_launch.py --show-args` lists `hallway` and `role` with `attack`.
3. Battery of both cars, the pad's left trigger (deadman, button 8), a tape measure, tape.

## The launch commands

Every run of the ego:

```bash
ros2 launch mppi h2h_car_launch.py track:=levine_2nd_v4b hallway:=true sb_corners:=corner2 v_max:=3.0 a_lat:=2.5 <stage>
```

- `hallway:=true`: three settings of the race that are wrong between real walls 1.7-2 m apart
  (`HALLWAY` in the launch file). The one that matters: with the race's `h2h_keep_inside` the ego, next
  to the defender's rear wheel after the corner, held that place into corner 3 and went into its
  inside wall (simulator: 1 of 5 passes at `a_lat` 2.5, 4 of 4 at 3.7; 0 of 14 with it off).
- `a_lat:=2.5`, `v_max:=3.0`: this floor has not been measured. 3.7 is the hose track's value.
- Whatever else the car was raced with (`understeer`, `latency_split`, `a_lon`, ...: the `h2h` alias
  in `~/setup_ros2.bash`) is not part of this plan and was not rehearsed with the switchback. Start
  with the command above as it is; if the solo laps (stage 2) are not clean with it, add what the race
  used and say so in the notes.

The defender, if it is a second car with this package and the same map:

```bash
ros2 launch mppi h2h_car_launch.py track:=levine_2nd_v4b role:=defender sb_corners:=corner2 v_max:=2.5 a_lat:=2.5
```

It drives the raceline and, at corner 2, the early-apex line of the picture, 1.3 x slower through
corners (`defender_slow`), without any head-to-head logic: **it does not see the ego.** Its own
`ROS_DOMAIN_ID`. If the defender is driven by hand, see stage 5.

Record every run:

```bash
ros2 bag record -o sb_<stage>_<n> /drive /fused/odom /pf/pose/odom /odom /sensors/imu/raw /sensors/servo_position_command /joy /scan /h2h/markers /h2h/opp_track /rosout /tf /tf_static
```

and keep `~/h2h_logs/` (written by the launch file: `h2h_<time>.csv`, `bend_<time>.csv`). After each
run with the ego:

```bash
scripts/sb_report.py levine_2nd_v4b corner2            # the newest ~/h2h_logs/h2h_*.csv
```

For a car that drove alone (stages 2-3) give it the `bend_<time>.csv` of that run.

## Stages

Each stage only after the one before is clean. "Stop" means: release, note what happened, do not
repeat until it is understood.

### 0. Standing still (10 min)

Particle filter up, the car on the ego start mark, `dry_run:=true`.

- Foxglove: the pose is on the map where the car is; `/h2h/markers` shows the raceline (white) and the
  late-apex line (blue) inside the hallway, the blue one leaving the raceline only at corner 2.
- Log, every 2 s: `control step` under ~80 ms (race day: 57-76), `cars 0/0`, no `h2h -> FOLLOW`.
- Log at start-up: `switchback: levine_2nd_v4b_raceline_apex.json, 1 corners armed (corner2 apex 20.2 m)`.
  If it says `0 corners armed ... not armed, predicted gain under 1.0 m`, `sb_corners:=corner2` is missing.
- Push the car by hand through corner 2 along the outer wall: the pose follows without jumps.

Stop if the pose is off by more than ~0.2 m anywhere on the way, or the log shows cars with nobody on
the track (then look at what stands in the hallway that is not on the map).

### 1. Deadman (5 min)

`h2h:=false v_max:=2.0`, on the long straight. Release at 2 m/s: stopped within about a car length.
Twice.

### 2. Alone on the raceline: the floor (20 min)

`h2h:=false`, from the ego start mark to the stop line; then whole laps if the hallway is free.

| Run | Arguments | Looking for |
| --- | --- | --- |
| 2a | `v_max:=2.0 a_lat:=2.0` | follows the line through corners 1 and 2, no wall closer than a hand |
| 2b | `v_max:=3.0 a_lat:=2.5` | the same; this is the pace of the day |
| 2c | `v_max:=3.0 a_lat:=3.0` | only if 2b looks easy; says how much margin 2.5 has |

`sb_report.py levine_2nd_v4b corner2 ~/h2h_logs/bend_<time>.csv`: `offset from the raceline` within
+-0.25 m through the corner (simulator at 2b: -0.15 .. +0.07 m), and the time from s 15.2 to 28.2
(simulator at 2b: 4.6 s, slowest 2.4 m/s). **Stop** if the car runs wide of the line by more than 0.3 m at
the exit of corner 2 (understeer): lower `a_lat` by 0.5 and repeat. The day's `a_lat` is the highest
one that is clean three times; use it everywhere below instead of 2.5.

**2d. The two delays (10 min, one more run alone, then the bag and the log).** The rehearsal has the
car's delays as measured in November, in two parts, and no room for others: with 50 ms more in either
part the ego touched the inner wall 2-3 m after the apex in 5 of 28 passes, with both the car did not
hold the hallway (`summary.txt`, D). So before a second car is on the floor, drive 2b once more
WITHOUT `h2h:=false` (alone, bag on; that writes `~/h2h_logs/h2h_<time>.csv`) and read both off it:

| Part | Read it with | The rehearsal assumes | If the floor says otherwise |
| --- | --- | --- | --- |
| Localization: how old the particle filter's pose is | `python3 scripts/check_pose_fusion.py <bag>`, item 2, `-> lag ... ms` | 100-125 ms (the pose fusion is told 125) | `fusion_params:='{"lag": 0.xxx}'` (the measured one, in seconds) on every launch from here on |
| Response, the computer: pose stamp to command | `scripts/sb_report.py levine_2nd_v4b corner2`, its line `pose stamp -> command out` | 85-100 ms median, 12-17 commands a second | more by x ms: `params:='{"latency_comp": 0.19 + x}'` (0.23 for 40 ms more). `rviz`/Foxglove off the car's computer first |
| Response, the steering: command to the car turning | not on the day (0.07 s + a lag of 0.08-0.10 s in every bag of November; it is the servo) | that | - |

In the simulator each of these two settings took a contact rate of 1 in 5 back to 0 in 8 passes, with
the nearest approach to the inner wall half way back (0.27 m; 0.32 as measured, 0.21 uncorrected). They
are corrections, not margin (a lower `a_lat` was no help either: the ego came nearer the wall, not
further). Stage 3 is where the floor shows it: the attacker's line alone, the inner wall after the apex.

### 3. Alone on each line: are the lines right on this floor? (15 min)

The same car, alone, start mark to stop line, three times each:

```bash
ros2 launch mppi h2h_car_launch.py track:=levine_2nd_v4b hallway:=true sb_corners:=corner2 v_max:=3.0 a_lat:=2.5 role:=attack
```

```bash
ros2 launch mppi h2h_car_launch.py track:=levine_2nd_v4b hallway:=true sb_corners:=corner2 v_max:=2.5 a_lat:=2.5 role:=defender
```

- `role:=attack`: the car stays at the outer wall up to the turn-in, turns late and comes out along the
  inner wall. Nowhere closer than a hand to a wall; the closest places are the outer wall before the
  turn-in and the inner wall 2-5 m after the apex.
- `role:=defender`: it moves to the inner wall after corner 1, passes the door recess without dipping
  into it, is slow at the apex and runs wide to the outer wall on the way out.
- `sb_report.py ... bend_<time>.csv` for each, the time from s 15.2 to 28.2 and the slowest speed.
  Simulator at `a_lat` 2.5: raceline 4.6 s / 2.4 m/s, attacker's line 4.8-4.9 s / 1.9 m/s (offsets
  -0.3 .. +0.6 m), defender's line 5.8-5.9 s / 1.3 m/s (-0.1 .. +0.7 m). The attacker's line has to be
  the faster of the two by about a second.

**Stop** if either line touches or nearly touches a wall, or the attacker's line is not faster than
the defender's: the lines have to be made again ([Line sets](#line-sets)) before a second car is on
the track.

**The inner wall 2-4 m after the apex, on the attacker's line, is the tightest place of the day.** The
line is 0.5 m from that wall; the simulated car, with the car's delays, runs 0.18 m inside of the line
there (it unwinds the steering late) and passes with its rear axle 0.32 m from the wall, which is
about 15 cm between the body and the wall. With 50 ms more delay than measured it touched. So watch
that place in all three runs, and in `sb_report.py` the `offset from the raceline`: up to +0.70 m is
the simulator; **+0.80 m or more, or less than a hand between the car and the wall: change to the
line set `levine_2nd_v4d`** (`track:=levine_2nd_v4d` everywhere, `check_line_set.py` first). Its
attacker's line is 0.12 m further from that wall (the simulated car: +0.54 m, rear axle 0.43 m from
the wall) and the switchback on it came out the same in the simulator (`summary.txt`, E); it has had
32 passes there, not 80.

### 4. Seeing the other car (15 min)

Ego `dry_run:=true` (it does not drive), standing on the ego start mark; then pushed or driven by its
own joystick.

- 4a. The defender stands 2 m ahead: log `cars 1/0` (seen, not moving). No `FOLLOW`.
- 4b. The defender drives off through corner 1: `cars 1/1`, `h2h -> FOLLOW`, the red marker in
  Foxglove is on the car until it is out of sight around the corner.
- 4c. Both driven by hand through corners 1 and 2, the ego 1.5-2.5 m behind, the defender on the inside
  of the short side: the log must show `h2h -> SWITCHBACK corner2: opponent +0.3..0.7 m inside, gap
  ..., entry speed ...` on the short side, 5-7 m before the apex, and `sb_report.py` a block for the
  pass. Then once with the defender in the middle or on the outside: no SWITCHBACK.

This is the whole decision logic running on real scans with nothing depending on it. **Stop** if the
other car is lost for more than a moment on the short side, or SWITCHBACK appears with the defender on
the outside, or not at all with it clearly on the inside (`sb_report.py` says what it saw: the car has
to be 0.2 m inside of the raceline, 0.3-3 m ahead, in the decision stretch).

### 5. Following only (10 min)

Ego: `h2h_pass:=false switchback:=false`. Defender ahead from its mark, both released on one call,
through both corners to the stop line. Three times.

- Defender by hand: up to about 2.5 m/s on the straight, 1.2-1.5 m/s in the corners, no hard braking.
- The ego stays behind, bumper gap never under ~0.4 m (`sb_report.py`: closest centre to centre
  1.0 m or more), no swerving out.

### 6. The switchback (the test; 30-45 min)

Ego: `h2h_pass:=false` (follow + switchback only: no pass attempt on the straights, in particular none
from the standing start).

```bash
ros2 launch mppi h2h_car_launch.py track:=levine_2nd_v4b hallway:=true sb_corners:=corner2 v_max:=3.0 a_lat:=2.5 h2h_pass:=false
```

Defender ahead, `role:=defender` as above or by hand: after corner 1 to the inner wall within the
first 3 m of the short side, along it past the recess, 1.2-1.5 m/s at the apex, wide on the way out,
then up to 2.5 m/s. Both released on one call, both released at the stop line. **Ten runs.**

What a good run looks like (simulator on this map, this start, 16 runs):

| | Simulator | Stop if |
| --- | --- | --- |
| `h2h -> SWITCHBACK corner2` | 6-7 m before the apex (just after corner 1), every run | - (note it; stage 4c says why) |
| Right after it | **the ego brakes, 2.3 -> 1.4 m/s within 1.5 m, and lets the gap grow from 1.6 to 2.5 m**: it would be at the crossing of the lines together with the defender otherwise | it does not, and closes in on the defender's tail before the turn-in |
| Ego up to the turn-in | at the outer wall, not next to the defender | it goes for the gap between the defender and the inner wall |
| At the apex | ego 1.9-2.1 m/s, defender 1.1-1.3 | - |
| Out of the corner | the ego along the inner wall, the defender at the outer one; ego 2.6-2.7 m/s where the lines are together again, defender 2.5 | it swerves at the defender or a wall |
| Gap: decision / turn-in / apex / lines together / 8 m on | +1.6 / +1.9 / +1.8 / +1.2 / +0.6 m | - |
| Closest, centre to centre | 0.7-0.8 m, on the straight after the corner (0.5 m apart sideways) | under 0.45 m, or any touch |

The hallway is 1.7-2 m wide: when the ego draws level on the straight, the cars are 0.4-0.5 m apart
centre to centre, a hand's width between the bodies. **The defender holds its side (the outer wall) and
drives straight from the exit of the corner to the stop line**; by hand, that is the one thing its driver
has to get right.

Write down per run: SWITCHBACK yes/no, the `gap [m]` line and `closest` of `sb_report.py`, anything
seen. Ten runs with no touch and a gain in most of them is the result. A run where the switchback is
given up (`switchback corner2 given up: opponent at ...`: the defender went to the outside before its
apex) or the ego stays behind is not a failure.

### 7. Variations, as time allows

Each three runs, in this order; all with `h2h_pass:=false` unless said.

| | Change | Expect |
| --- | --- | --- |
| 7a | Defender on the raceline: the second car with `h2h:=false v_max:=2.5 a_lat:=1.5`, or by hand along the outer wall into the corner | no SWITCHBACK, the ego follows 1.4 m behind (simulator: 5 of 5) |
| 7b | Defender covers the inside, then goes to the outside before the apex (by hand) | `switchback corner2 given up`, the ego follows. Not rehearsed in the simulator |
| 7c | Defender top speed 2.0, ego 3.0. Stop line 3 m further on (s 34) | simulator, 6 of 6: 0.9 m behind where the lines are together, 0.5-0.9 m in front 8 m on. It passes side by side with 0.41-0.57 m between the cars' centres (bodies 10-25 cm apart) |
| 7d | Ego `v_max:=3.5` (defender 2.5), stop line at s 34. First time above 3 m/s here: alone first (stage 2) | simulator, 8 of 8: level with the defender between the end of the corner and 8 m on, 0.7-4.9 m in front 18 m after the apex; side by side with 0.40-0.51 m between centres |
| 7e | `h2h_pass:=true`, whole laps, no stop line, both operators ready. **Rolling start on a straight, the defender first**: with the pass on, a standing start behind a car ends in a pass attempt at once (in the simulator's own Levine map, standing in a corner: a wall hit in 11 of 62 starts) | the full behaviour. Simulator, `hallway:=true`, defender as fast on the straights: switchback in 8 of 8 passes, 1.5 m behind before and after (nothing gained at equal top speed), follows into corner 3, nothing touched |

Not today: `v_max` 4 and above (not rehearsed on this map; on the simulator's own Levine map at 4 m/s
and `a_lat` 3.7 the corner gained nothing and there were wall contacts), a defender as fast as the ego
through the corner (simulator: the ego ends 1.8 m behind, 0.4 m closer than it started), corner 4.

## If something is off

| Seen | Look at |
| --- | --- |
| The car stands, log `the pose is ... m from the raceline` or no pose | particle filter start pose; `check_line_set.py` |
| `cars 1/1` or `FOLLOW` with nobody ahead | something in the hallway that is not on the map (a bin, a door that was closed when mapping); `scripts/check_tracker_bag.py <bag>` lists where. Move it, or raise `h2h_moving_travel` |
| Walls drawn as rows of obstacles, the car creeps along a wall | pose heading; `params:='{"obstacle_wall_margin": 0.3, "h2h_wall_margin": 0.3}'` |
| No SWITCHBACK though the defender was inside | `sb_report.py`: `NO switchback. In the decision stretch: the other car ... inside (needs +0.20), gap ... (needs 0.3 .. 3.0)` |
| SWITCHBACK, then the ego brakes hard before the turn-in | the timing rule: it must not be at the crossing of the lines with the defender (`at the crossing` in the report); normal if the defender is much slower than 1.2 m/s |
| The ego runs wide at the exit, alone | `a_lat` too high for the floor, or the model turns more than the car: stage 2 |
| The ego pulls out to pass right at the start | `h2h_pass:=false` is missing |

## Line sets

`levine_2nd_v4` (2026-12-04) has two "corners": corner 2, and a kink of that raceline 4 m after it that
the tool took for a right-hand corner ("corner4"). Their lines overlap and were added up: the
attacker's line of corner 2 has no way back to the inside and swings 0.75 m to the outside 9 m after
the apex; the defender's goes 0.56 m to the outside at the apex. `scripts/make_apex_lines.py` now
refuses to write such a set.

`levine_2nd_v4d` is `levine_2nd_v4b` with the attacker's line nearer the defender's
(`MAP=levine_2nd_0930 SUFFIX=d KEEP_RACELINE=1 ONLY=s20 ROOM=0.35 scripts/sb_setup_map.sh levine_2nd`
on a copy of the raceline): 0.61-0.67 m from the inner wall 2-4 m after the apex instead of 0.49-0.54.

If the lines have to be made again on the car (its map has changed, or a line is too close to a wall
on the floor), make them on a map without single unknown cells in the hallway (the tools and the node
take unknown as wall), and let the particle filter load that same file:

```bash
cp <path to>/levine_2nd.yaml <path to>/levine_2nd.pgm mppi/maps/
```

```bash
SUFFIX=c ONLY=s20 scripts/sb_setup_map.sh levine_2nd mppi/waypoints/levine_2nd_v4b_raceline.csv   # ~1 min: line set levine_2nd_v4c
```

```bash
scripts/check_line_set.py mppi/maps/levine_2nd.yaml levine_2nd_v4c --png /tmp/lines.png && colcon build --packages-select mppi
```

`ONLY=s20` is "the corner whose apex is at station 20 m"; `LIST=1 scripts/sb_setup_map.sh levine_2nd`
prints the corners. More room to the walls: `CLEARANCE=0.5` in front.

## What is new on this branch

On top of `main` (race day 2026-12-06), all of it for this test:

- `h2h_car_launch.py`: `hallway:=true`; `role:=attack` (the late-apex line alone); `sb_corners` also
  picks the corners for `role:=defender` / `attack`, and a corner named there is armed whatever gain the
  line set predicts (the node's threshold is 1.0 m and this corner's estimate 0.88: without it the car
  would only follow, and say so in one start-up line); the pose log (`bend_<time>.csv`) for every role.
- `mppi/maps/levine_2nd_0930.*`, line sets `levine_2nd_v4b` (use this), `levine_2nd_v4d` (the same
  raceline and defender's line, the attacker's line 0.12 m further from the inner wall after the apex:
  stage 3 says when) and `levine_2nd_v4c2` (the lines of v4b on the raceline of `levine_2nd_v4`, as a
  fallback if that raceline is the one that has been driven).
- The rehearsal's delays are the car's, in two parts: `h2h_sim_launch.py car_delays:=true`
  (localization: the pose 0.12 s old; response: 13 steps a second, 0.16 s + a steering lag of 0.09 s).
  `sb_report.py` prints the log's own `pose stamp -> command out` for stage 2d.
- `scripts/sb_report.py`, `scripts/check_line_set.py`; `make_apex_lines.py --list`, `--only s<station>`,
  overlap refused; `sb_setup_map.sh` `LIST=1`, `MAP=`; `sb_replay.py --map`.
- Nothing in `mppi_node.py`, `h2h.py` or the pose fusion is changed.
