#!/bin/bash
# The crawler that is given the meanings number by number, against the same crawler on the old meanings, as many weights in each. One rented GPU, about an hour and a half, 2 hours at most.
#   python scripts/steps.py --pack PACK --pairs 42000 --tests 1400 --plain SPACE && bash colab/direct_run.sh PACK OUT       (the owner says yes to every machine)
D=$(cd "$(dirname "$0")" && pwd)
NAME=naomi-direct GPU=${GPU:-L4 T4} LONGEST=${LONGEST:-7200} SCRIPT=scripts/train_builder.py exec bash "$D/thinker_run.sh" "$1" "$2" '[
 ["direct_128", 15, "--every", "3", "--plain"],
 ["old", 15, "--every", "3", "--width", "146"],
 ["direct_256", 15, "--every", "3", "--plain", "--width", "256"],
 ["one_to_one_slim", 20, "--every", "4", "--plain", "--width", "0", "--inner", "256"],
 ["one_to_one_full", 25, "--every", "5", "--plain", "--width", "0"]]'
