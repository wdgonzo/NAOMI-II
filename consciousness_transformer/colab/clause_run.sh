#!/bin/bash
# PACK: best one that was made ready here (train_clause.py --prepare), so that the machine trains at once.
# The net that resolves one clause at a time (src/naomi/clause.py), with the right statements given. One rented GPU, under an hour whatever happens.
#   BEGIN=runs/clause_2026-12-29/clause_best.pt MINUTES=60 goes on from a net that is in the branch.
#   bash colab/clause_run.sh PACK OUT       PACK: maker2.gz (the owner says yes to every machine). The branch must be pushed first: the machine takes the code from there.
D=$(cd "$(dirname "$0")" && pwd)
NAME=naomi-clause GPU=${GPU:-L4 T4} LONGEST=${LONGEST:-3600} SCRIPT=scripts/train_clause.py exec bash "$D/thinker_run.sh" "$1" "$2" '[["clause", '"${MINUTES:-20}"', "--batch","'"${BATCH:-384}"'","--every","'"${EVERY:-3}"'"'"${BEGIN:+,\"--begin\",\"$BEGIN\"}"']]'
