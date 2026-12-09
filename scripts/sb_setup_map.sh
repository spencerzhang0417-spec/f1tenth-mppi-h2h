#!/usr/bin/env bash
# Raceline and switchback lines for a REAL map (not one of the generated test tracks).
#
#   scripts/sb_setup_map.sh levine                                # Levine hallway, 4 m/s, corners 2 and 4
#   SPEEDS="3 4" ONLY=corner2,corner4 scripts/sb_setup_map.sh levine
#   scripts/sb_setup_map.sh <map> <start line csv>               # any map in mppi/maps
#   LIST=1 scripts/sb_setup_map.sh levine_2nd                     # the corners of the raceline, nothing written
#   KEEP_RACELINE=1 ONLY=s50 scripts/sb_setup_map.sh levine_2nd   # lines for the corner at station 50 m only
#   MAP=levine_2nd_0930 SUFFIX=c2 KEEP_RACELINE=1 ONLY=s20 scripts/sb_setup_map.sh levine_2nd
#                                 # line set levine_2nd_v4c2: the raceline of levine_2nd_v4, lines for the corner at s 20 m
#   SUFFIX=all ONLY=corner1,corner2,corner3,corner4 BEFORE=3.8 AFTER=3.8 EXIT_TAPER=2 RAMP_FROM=3.5 RAMP_TO=2.2 \
#     EARLY_BEFORE=3.8 EARLY_FROM=3.6 EARLY_FULL=2 EARLY_AFTER=3.8 EARLY_WIDE_FROM=1.2 EARLY_WIDE_TO=2.4 EARLY_WIDE_MAX=0.6 \
#     scripts/sb_setup_map.sh levine                              # line set levine_v4all: all four corners
#
# <map>.yaml has to be in mppi/maps; the start line is any closed line inside the track
# (default mppi/maps/<map>_centerline.csv). Writes the line set <map>_v<speed> to mppi/waypoints,
# like sb_setup.sh. Corners are found from the raceline's curvature and named corner1, corner2, ...
# in driving order; ONLY picks the ones that get a defender's and an attacker's line. The names count
# every stretch of the raceline that bends more than CORNER_KAPPA, a kink on a straight included, so
# on any map but `levine` ONLY has to be given: by name, or by station ('s50' = the corner whose apex
# is nearest to s = 50 m). LIST=1 prints the corners. Two corners whose lines overlap are refused.
#
# A hallway is narrow and its corners are close together, so the lines are shorter than on the
# test tracks: the defender moves to the inside from 6 to 3 m before the apex (EARLY_FROM,
# EARLY_FULL) and is back on the raceline 7 m after it (EARLY_AFTER); the attacker keeps ROOM m
# (0.5) from the defender's line and rejoins the raceline 8 m after the apex (AFTER).
# The defender is a car that DIVES to the inside: it holds the inside wall up to the apex
# (EARLY_RELEASE 0) and is then carried across to the outside wall (EARLY_WIDE 1 = all the way),
# where it has to finish turning before it can accelerate. "The outside wall" is CLEARANCE from it,
# like every line; EARLY_CLEARANCE=0.3 lets the defender alone run out closer to the wall than that.
# APEX_INSIDE=0.2 holds the attacker's line that far inside of the raceline at the apex (it does not
# swing out there), LATE_CLEARANCE=0.3 lets it cut that close to the inside corner. That outward momentum is what a
# switchback uses: the attacker turns late and comes out underneath it.
#
# Levine: the default corners are 2 and 4, the second corner of each short side. The switchback
# brings the ego out of a corner next to the other car, on its inside and faster: it needs a
# straight after the corner to get past. Out of corners 1 and 3 there are 8 m to the next corner,
# and on the inside line of that one the ego has to brake again; out of 2 and 4 there are 23 m.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd); M=$HERE/../mppi
t=${1:?map name}; start=${2:-$M/maps/${t}_centerline.csv}
# MAP=<name>: the map file mppi/maps/<name>.yaml, if it is not called like the line set (<map>)
map=${MAP:-$t}
for v in ${SPEEDS:-4}; do
  set_=${t}_v$v${SUFFIX:-}
  # SUFFIX: a second line set on the same raceline (e.g. SUFFIX=all: every corner defended)
  if [ -n "${SUFFIX:-}" ] && [ ! -f "$M/waypoints/${set_}_raceline.csv" ] && [ -f "$M/waypoints/${t}_v${v}_raceline.csv" ]; then
    cp "$M/waypoints/${t}_v${v}_raceline.csv" "$M/waypoints/${set_}_raceline.csv"
  fi
  pace="--v-max $v --a-lat ${A_LAT:-4.3} --a-lon ${A_LON:-2.5} --clearance ${CLEARANCE:-0.45}"
  # (LIST=1 only looks: a raceline that is there is not made again)
  if [ -z "${KEEP_RACELINE:-}${LIST:-}" ] || [ ! -f "$M/waypoints/${set_}_raceline.csv" ]; then
    python3 "$HERE/optimize_raceline.py" --map "$M/maps/$map.yaml" --start "$start" \
        --out "$M/waypoints/${set_}_raceline.csv" $pace | tail -n 5 | head -n 3
  fi
  if [ -n "${LIST:-}" ] || { [ -z "${ONLY:-}" ] && [ "$t" != levine ]; }; then
    python3 "$HERE/make_apex_lines.py" --map "$M/maps/$map.yaml" --raceline "$M/waypoints/${set_}_raceline.csv" \
        $pace --corner-kappa ${CORNER_KAPPA:-0.35} --list
    [ -n "${LIST:-}" ] || echo "no switchback lines written: give ONLY=<corner>, e.g. ONLY=s50 (the corner at station 50 m)"
    continue
  fi
  python3 "$HERE/make_apex_lines.py" --map "$M/maps/$map.yaml" --raceline "$M/waypoints/${set_}_raceline.csv" \
      $pace --corner-kappa ${CORNER_KAPPA:-0.35} --only "${ONLY:-corner2,corner4}" --apex-room ${ROOM:-0.5} --entry-inside 5 \
      --early-before ${EARLY_BEFORE:-6.5} --early-from ${EARLY_FROM:-6} --early-full ${EARLY_FULL:-3} \
      --early-after ${EARLY_AFTER:-7} --after ${AFTER:-8} --exit-taper ${EXIT_TAPER:-4} \
      --before ${BEFORE:-5} --ramp-from ${RAMP_FROM:-4} --ramp-to ${RAMP_TO:-2.5} \
      --early-wide-from ${EARLY_WIDE_FROM:-1.5} --early-wide-to ${EARLY_WIDE_TO:-2.8} --early-wide-max ${EARLY_WIDE_MAX:-9} \
      --early-release=${EARLY_RELEASE:-0.0} --early-wide ${EARLY_WIDE:-1.0} --early-clearance ${EARLY_CLEARANCE:-0} \
      --apex-inside ${APEX_INSIDE:-0} --late-clearance ${LATE_CLEARANCE:-0} \
      --exit-inside 0 --gap 1.5 | grep -v "hugs the inside\|^wrote\|^$"
done
