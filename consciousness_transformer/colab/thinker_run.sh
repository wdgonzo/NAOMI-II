#!/bin/bash
# One rented T4, from this machine: rent, send, train, bring back, give back. The machine is given back however this ends.
#   bash colab/thinker_run.sh PACK OUT 'RUNS'      RUNS: [["w128", 20, "--width", "128"], ...]     (the owner signs in first)
set -u; PACK=$1; OUT=$2; export RUNS=$3; S=${NAME:-naomi-think}; mkdir -p "$OUT"
trap 'colab stop -s $S; colab sessions' EXIT
trap 'exit 1' TERM INT
colab new -s $S --gpu ${GPU:-T4} || exit 1
colab upload -s $S "$PACK" /content/talks.gz || exit 1
timeout ${LONGEST:-9000} colab exec -s $S -f "$(dirname "$0")/thinker_job.py" --timeout 900 --env "RUNS=$RUNS" 2>&1 | tee "$OUT/run.log" &
wait $!
for n in $(python3 -c 'import json,os; print(*[r[0] for r in json.loads(os.environ["RUNS"])])'); do for f in best.pt score.json; do colab download -s $S /content/out/$n/$f "$OUT/${n}_$f"; done; colab download -s $S /content/out/$n.log "$OUT/$n.log"; done
