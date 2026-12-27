#!/bin/bash
# The mind that builds a draft, on the step puzzles, beside the walker and two transformers. One rented GPU, about an hour and a half, 2 hours at most.
#   python scripts/steps.py --pack PACK && bash colab/builder_run.sh PACK OUT       (the owner says yes to every machine)
D=$(cd "$(dirname "$0")" && pwd)
NAME=naomi-build GPU=${GPU:-L4 T4} LONGEST=${LONGEST:-7200} SCRIPT=scripts/train_builder.py exec bash "$D/thinker_run.sh" "$1" "$2" '[
 ["builder", 20, "--every", "3"],
 ["unshown", 15, "--every", "3", "--unshown", "by kind,which one"],
 ["walker", 20, "scripts/train_walker.py", "--mind", "walker", "--shown", "--every", "5"],
 ["transformer", 10, "scripts/train_walker.py", "--mind", "transformer", "--layers", "4", "--links"],
 ["looped", 10, "scripts/train_walker.py", "--mind", "transformer", "--layers", "2", "--loops", "4", "--links"]]'
