#!/bin/bash
# The mind that writes meanings of its own, on practice conversations with whole replies and on the puzzles. One rented GPU, about two and a half hours, under 3 whatever happens.
#   python scripts/replies.py --pack PACK --pairs 40000 --tests 700 --plain SPACE --beside PUZZLES && bash colab/maker_run.sh PACK OUT       (the owner says yes to every machine)
# The second has twice the working state. If the first cannot do one pair in five, it is not run.
D=$(cd "$(dirname "$0")" && pwd)
NAME=naomi-maker GPU=${GPU:-L4 T4} LONGEST=${LONGEST:-9900} LEAST=${LEAST:-'["without help", "new words", "both", 0.2]'} SCRIPT=scripts/train_maker.py exec bash "$D/thinker_run.sh" "$1" "$2" '[
 ["w128", 55, "--every", "9", "--limit", "120"],
 ["w256", 55, "--every", "9", "--limit", "120", "--width", "256", "--inner", "384"]]'
