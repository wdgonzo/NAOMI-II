#!/bin/bash
# The step puzzles on one rented T4: does the walker go on to more steps than it learned, and is it better than others? About an hour and three quarters, 2 hours at most.
#   python scripts/steps.py --pack PACK && bash colab/walker_run.sh PACK OUT       (the owner signs in first, and says yes to every machine)
D=$(cd "$(dirname "$0")" && pwd)
NAME=naomi-walk LONGEST=${LONGEST:-7200} SCRIPT=scripts/train_walker.py LEAST='["1 to 3 steps", "both", 0.5]' exec bash "$D/thinker_run.sh" "$1" "$2" '[
 ["shown", 16, "--mind", "walker", "--shown", "--every", "4"],
 ["answers", 16, "--mind", "walker", "--every", "4"],
 ["transformer", 12, "--mind", "transformer", "--layers", "6"],
 ["looped", 12, "--mind", "transformer", "--layers", "2", "--loops", "4"],
 ["scrambled", 16, "--mind", "walker", "--scramble", "--every", "4"],
 ["thinker", 12, "--mind", "thinker"]]'
