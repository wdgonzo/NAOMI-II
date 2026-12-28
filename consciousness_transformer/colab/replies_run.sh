#!/bin/bash
# The crawler on practice conversations, saying whole replies; a quarter of its practice is the puzzles it could do before. One rented GPU, about two and a half hours, under 3 whatever happens.
#   python scripts/replies.py --pack PACK --pairs 40000 --tests 700 --plain SPACE --beside PUZZLES && bash colab/replies_run.sh PACK OUT       (the owner says yes to every machine)
# The new meanings; the old ones, as many weights; the new ones with twice the working state. If the first cannot do one pair in five, the others are not run.
D=$(cd "$(dirname "$0")" && pwd)
NAME=naomi-replies GPU=${GPU:-L4 T4} LONGEST=${LONGEST:-9900} LEAST=${LEAST:-'["without help", "new words", "both", 0.2]'} SCRIPT=scripts/train_builder.py exec bash "$D/thinker_run.sh" "$1" "$2" '[
 ["new", 35, "--every", "8", "--plain", "--alone", "0.4", "--longest", "1.5", "--limit", "120"],
 ["old", 35, "--every", "8", "--width", "146", "--alone", "0.4", "--longest", "1.5", "--limit", "120"],
 ["new_wide", 35, "--every", "8", "--plain", "--width", "256", "--inner", "384", "--alone", "0.4", "--longest", "1.5", "--limit", "120"]]'
