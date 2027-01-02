#!/bin/bash
# One rented T4, from this machine: rent, send, train, bring back, give back. The machine is given back however this ends.
#   bash colab/thinker_run.sh PACK OUT 'RUNS'      RUNS: [["w128", 20, "--width", "128"], ...]     (the owner signs in first)
#   SCRIPT: what trains (scripts/train_thinker.py). LEAST: '["1 to 3 steps", "both", 0.5]', what the first run must score for the rest to be run
# The training runs by itself over there and is only looked at from here: a connection that breaks costs nothing.
set -u; PACK=$1; OUT=$2; export RUNS=$3; S=${NAME:-naomi-think}; D=$(cd "$(dirname "$0")" && pwd); mkdir -p "$OUT"
# one run at a time: stopping a session goes by its name, so a second run must never share one
HELD=$(colab sessions 2>/dev/null) || { echo "CANNOT TELL WHAT IS RUNNING"; exit 1; }
exec 9> /tmp/naomi-run.lock
if ! flock -n 9 || { [ -z "${ADOPT:-}" ] && ! grep -q "No active sessions" <<< "$HELD"; }; then echo "ANOTHER RUN IS NOT DONE YET: nothing was started"; exit 1; fi
trap 'colab stop -s $S; [ -n "${GOT:-}" ] || sleep 60; colab sessions | tee /dev/stderr | grep -q "^\[?\]" && echo "A MACHINE WITHOUT A NAME IS RUNNING: look whose it is"' EXIT
trap 'exit 1' TERM INT
look() { echo "$1" | timeout 90 colab exec -s $S --timeout 60 2>/dev/null; }
GOT=
# ADOPT=number: takes over the machine of an earlier request (rent.py)
for g in ${GPU:-T4}; do timeout 960 python3 "$D/rent.py" $S $g ${ADOPT:-} && GOT=$g && break; colab stop -s $S; done        # GPU="L4 T4": the first that can be had
[ -n "$GOT" ] || exit 1; echo "RENTED $GOT"
PARTS=$(mktemp -d); split -b 24M -d "$PACK" "$PARTS/part"          # a big file goes in pieces: one that breaks off is sent again, not all of it
for f in "$PARTS"/part*; do for try in 1 2 3; do colab upload -s $S "$f" /content/$(basename $f) && break; sleep 3; done || exit 1; done
SUM=$(sha256sum "$PACK" | cut -d" " -f1); rm -r "$PARTS"
look 'import subprocess; print(subprocess.run("cat /content/part* > /content/talks.gz && rm /content/part* && sha256sum /content/talks.gz", shell=True, capture_output=True, text=True).stdout)' | grep -q "$SUM" || { echo "THE PACK DID NOT ARRIVE WHOLE"; exit 1; }
colab upload -s $S "$D/thinker_job.py" /content/job.py || exit 1
python3 -c 'import json,os; json.dump({"script": os.environ.get("SCRIPT") or "scripts/train_thinker.py", "runs": json.loads(os.environ["RUNS"]), "least": json.loads(os.environ.get("LEAST") or "null")}, open("/tmp/'$S'.json","w"))'; colab upload -s $S /tmp/$S.json /content/runs.json || exit 1
look 'import subprocess; subprocess.Popen("nohup python3 -u /content/job.py > /content/job.log 2>&1", shell=True, start_new_session=True)'
END=$((SECONDS + ${LONGEST:-9900}))                # under 3 hours, whatever happens
while [ $SECONDS -lt $END ]; do
  sleep 60 & wait $!
  look 'print(open("/content/job.log").read()[-6000:])' > "$OUT/now" && [ -s "$OUT/now" ] && mv "$OUT/now" "$OUT/run.log"
  grep -q "^ALL DONE\|DID NOT TRAIN" "$OUT/run.log" 2>/dev/null && break  # what it has learned so far is brought here every ten minutes: whatever happens over there, no more than that is lost
  LOOKS=$((${LOOKS:-0} + 1)); NOW=$(grep "^## " "$OUT/run.log" 2>/dev/null | tail -1 | cut -c4-)
  [ $((LOOKS % 10)) = 0 ] && [ -n "$NOW" ] && [ "$NOW" != trial ] && timeout 120 colab download -s $S "/content/out/$NOW/last.pt" "$OUT/${NOW}_sofar.pt.new" > /dev/null 2>&1 && mv "$OUT/${NOW}_sofar.pt.new" "$OUT/${NOW}_sofar.pt"
done
# only what was begun is there to fetch: the machine costs while it is asked for what is not
for n in $(look 'print(*[x[3:] for x in open("/content/job.log").read().split("\n") if x.startswith("## ") and x != "## trial"], sep="\n")' | grep -E "^[A-Za-z0-9_-]+$"); do for f in $n/best.pt $n/last.pt $n/score.json $n.log; do for try in 1 2 3; do colab download -s $S /content/out/$f "$OUT/$(echo $f | tr / _)" && break; sleep 5; done; done; done
