# Head-to-head racing for F1TENTH: see the other car, follow it, pass it

A head-to-head layer on top of an MPPI raceline controller for 1/10-scale race cars (ESE 6150,
University of Pennsylvania). The car finds other cars with its **LiDAR only**, estimates where
they are going, and picks one of four behaviours: drive its own line, **follow**, **pass**, or
take a **switchback** through a corner the car ahead is defending.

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

## How it works

- **Seeing the opponent.** Scan returns that are not on the static map are clustered and tracked
  with one Kalman filter per car, then projected onto the raceline as station, sideways offset and
  speeds (`s, d, vs, vd`). The tracker is tuned on the 12 cm box at the back of every car.
- **Deciding.** The `Tactician` follows with an adaptive-cruise speed cap, passes on a straight
  where there is room next to the other car, and takes a switchback when the car ahead covers the
  inside of a corner.
- **Switchback.** Instead of following the defender into the corner, the ego goes wide, turns in
  late and comes out on the inside while the defender, who turned in early, runs wide. The
  early-apex and late-apex lines are computed offline per corner
  ([scripts/make_apex_lines.py](scripts/make_apex_lines.py)) and defined relative to the defender.
- **Acting.** The tactician never steers. It gives MPPI a shifted reference line, a speed cap and
  the predicted poses of up to three cars, which enter MPPI's cost.

![Switchback through a left-hand corner: defender on the early-apex line, attacker on the late-apex line](mppi/waypoints/switchback_diagram.png)

*Orange: defender on the early-apex line. Blue: attacker on the late-apex line. Equal numbers are
the same instant.*

## Results

**The switchback starts only against a real defense** (simulator, 9 corners on 3 test tracks at 4,
5 and 6 m/s; [test_results/switchback_2026-11-23](test_results/switchback_2026-11-23)): it started
in 27 of 27 runs where the car ahead covered the inside and in 0 of 27 where it stayed on the
raceline, with no contact in any run.

**Switchback on vs. off** (simulator, test tracks A and C, 4 runs per case and arm; [results on the
`defender` branch](https://github.com/spencerzhang0417-spec/f1tenth-mppi-h2h/tree/defender/test_results/switchback_vs_pass_2026-12-09)).
Same controller in both arms with the straight-line pass on; only the switchback differs. From the
decision point on, both cars have the same top speed, braking and lateral grip; the defender is
slower in the corner only because its early-apex line is tighter.

| | switchback on | switchback off |
| --- | --- | --- |
| in front 8 m after the corner, no contact | **7 / 16** | 0 / 16 |
| switchbacks started | 16 / 16 | 0 / 16 |
| runs with contact | 0 | 0 |
| gap closed through the corner, median per case | **+0.9 to +3.6 m** more than the baseline | |

**It needs a defender that loses speed in the corner** (Levine hallway in the simulator, with the
real car's delays; [test_results/levine_2026-11-29_delays](test_results/levine_2026-11-29_delays)):

| defender | runs | ego in front | contacts |
| --- | --- | --- | --- |
| slower only in corners, rolling approach | 40 | 40 | 0 |
| 0.85x everywhere | 8 | 8 | 0 |
| as fast as the ego everywhere | 8 | 0 | 0 |
| on the raceline, not defending | 6 | 0 (no switchback started) | 0 |

**On the real car** (Levine hall 2nd floor, corner 2, 2026-12-09; [summary on the `defender`
branch](https://github.com/spencerzhang0417-spec/f1tenth-mppi-h2h/blob/defender/test_results/levine_car_2026-12-09/summary.txt)):
8 of 8 switchbacks started, 4 of 8 ended side by side with the defender and 2 of 8 with the
attacker's nose in front. Each switchback started with the attacker's nose 0.8-1.8 m behind the
defender's rear.

**What limited it:**

- **Race conditions.** The gain comes from the defender's lost corner speed. Neither our tests nor
  the car reached a defender at full effort on the early apex, so the switchback worked only
  against a defender that was slowed down.
- **Latency.** The car's pose is 0.12 s old and commands reach the wheels about 0.25 s later. In
  the Levine hallway 50 ms more in either part put the car into the inner wall in 5 of 28 passes.
- **Opponent estimation.** A 5 % error in the defender's corner speed cost 0.3-0.5 m at the exit.
  Estimating it from corner times and removing the car's scan shadow took the ego from 22 of 40 to
  40 of 40 in front.

## Running it

Requirements: ROS 2 Jazzy with [f1tenth_gym_ros](https://github.com/f1tenth/f1tenth_gym_ros)
(`dev-jazzy` branch) in the same workspace, and Python with `jax`, `numpy`, `scipy`. Apply
[patches/f1tenth_gym_pair_contact_warmup.patch](patches/f1tenth_gym_pair_contact_warmup.patch) in
`f1tenth_gym_ros/f1tenth_gym` (it removes a 0.3 s freeze at the first car-to-car contact check).

```bash
colcon build --packages-select mppi && source install/setup.bash
ros2 launch mppi h2h_sim_launch.py                       # ego vs one slow opponent
ros2 launch mppi h2h_sim_launch.py h2h:=false            # baseline: no head-to-head logic
scripts/sb_setup.sh && scripts/sb_test.py sbt_a          # switchback test on test track A
ros2 launch mppi h2h_car_launch.py track:=<line set>     # the real car (hold the deadman)
```

| Path | Content |
| --- | --- |
| `mppi/scripts/h2h.py` | Opponent tracker, tactician, opponent prediction |
| `mppi/scripts/mppi_node.py` | MPPI controller and the moving-car cost |
| `mppi/launch/` | Two-car simulation and the real car |
| `scripts/` | Racelines, apex lines, test tracks, switchback tests and replays |
| `test_results/` | Results of the switchback tests |

## Credits

Built on the team's MPPI controller from ESE 6150 (University of Pennsylvania) and on the
F1TENTH gym simulator. See [LICENSE](LICENSE).
