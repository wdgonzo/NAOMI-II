#!/bin/bash
# The eyes that land on a statement (src/naomi/eyes.py), by themselves. One rented GPU, under an hour whatever happens.
#   bash colab/eyes_run.sh PACK OUT       PACK: maker2.gz (the owner says yes to every machine). The branch must be pushed first: the machine takes the code from there.
D=$(cd "$(dirname "$0")" && pwd)
NAME=naomi-eyes GPU=${GPU:-T4 L4} LONGEST=${LONGEST:-3600} SCRIPT=scripts/train_eyes.py exec bash "$D/thinker_run.sh" "$1" "$2" '[["eyes", '"${MINUTES:-20}"', "--every","4","--batch","128"]]'
