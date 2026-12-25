#!/bin/bash
# The mind, trained on what the encoder hands on now (every meaning, part of speech, place and relation): one run from nothing, and its control.
cd "$(dirname "$0")/.."; export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=${DATA:-/content/mixed_r12.pkl}; O=/content/out/${ROUND:-r10}; mkdir -p $O; M=${MINUTES:-40}
[ -f /content/marked_train.pkl ] && MARKED="--marked /content/marked_train.pkl"        # text in which people marked how each word is to be read, that no encoder saw
[ -f $DATA ] || python -u scripts/train_mind.py --data $DATA --pool 40000 --warm 25000 --stories /content/stories.pkl --each 6 $MARKED --helpers $(nproc) 2>$O/data.err || { tail -5 $O/data.err; exit 1; }
run() { name=$1; shift; python -u scripts/train_mind.py --data $DATA --out $O/$name --share 0.5 --honest --written-only --once --thoughts 4 --steps 8 --batch 96 --lr 1e-3 "$@" > $O/$name.log 2>$O/$name.err; }
[ -n "$INIT" ] || { run trial --minutes 4 --back 2 --dials --test-size 50; grep -q "^step" $O/trial.log || { echo "THE TRIAL DID NOT TRAIN"; tail -5 $O/trial.err; exit 1; }; }        # INIT=FILE.pt goes on from a model: no trial then
[ -n "$INIT" ] || grep "^step" $O/trial.log | tail -n 1 | cut -c1-200; echo TRIAL FINE
run back --minutes $M --back 2 --dials ${INIT:+--init $INIT}      # it is told how careful to be and how long it may think; may go back and choose again
for d in "0 0.5" "0.5 0.5" "1 0.5" "0.5 0"; do echo "## how careful, how much time: $d"; python -u scripts/check_stories.py $O/back/best.pt $DATA --n 700 --dials $d 2>/dev/null; done > $O/stories.txt
python -u scripts/check_pairs.py $O/back/best.pt -v > $O/pairs.txt 2>/dev/null; python -u scripts/check_cheats.py $O/back/best.pt > $O/cheats.txt 2>/dev/null
[ -f /content/marked_test.pkl ] && python -u scripts/marked.py --check $O/back/best.pt /content/marked_test.pkl > $O/choosing.txt 2>/dev/null
for f in $O/*.err; do grep -vi warn $f | tail -n 3; done
echo ALL DONE
