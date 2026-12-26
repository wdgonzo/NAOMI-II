#!/bin/bash
# One rented T4, from this machine: rent, send, train, bring back, give back. The machine is given back however this ends.
#   bash colab/thinker_run.sh PACK OUT        (sign in first: the owner does that)
set -u; PACK=$1; OUT=$2; S=naomi-think; mkdir -p "$OUT"
trap 'colab stop -s $S; colab sessions' EXIT
colab new -s $S --gpu T4 || exit 1
colab upload -s $S "$PACK" /content/talks.gz || exit 1
timeout 4200 colab exec -s $S -f "$(dirname "$0")/thinker_job.py" --timeout 600 2>&1 | tee "$OUT/run.log"
for f in w128/best.pt w128/score.json w128.log w256/best.pt w256/score.json w256.log; do colab download -s $S /content/out/$f "$OUT/$(echo $f | tr / _)"; done
