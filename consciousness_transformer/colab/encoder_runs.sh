#!/bin/bash
# The two nets of the encoder on a small GPU, side by side, from a training set made once (scripts/train_trees.py --cache) and brought along:
#   form    sees the form of a sentence only, 40 languages: does it offer every way to read a sentence, does it follow a grammar it never met?
#   words   knows words, English and Spanish: goes on from the encoder in use, now that a word may be all the wordnet knows it as
cd "$(dirname "$0")/.."; export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
O=/content/out/form; S=/content/encset3; mkdir -p $O; M=${MINUTES:-25}
run() { name=$1; shift; python -u scripts/train_trees.py --epochs 80 --out $O/$name "$@" > $O/$name.log 2>$O/$name.err; }
form="--plain --init $O/start_form.pt --batch 10000 --lr 2e-3"
words="--init $O/start_words.pt --batch 4000 --lr 1e-3"
fine() { grep -q "^epoch" $O/$1.log || { echo "THE TRIAL $1 DID NOT TRAIN"; tail -5 $O/$1.err; exit 1; }; }
ln -sf $S/words.dev $S/form.dev          # *.parts: a set in parts, or the two nets do not fit into the memory of the machine
python scripts/join_encoder.py --apart runs/trees_2026-12-24b/best.pt $O/start_words.pt $O/start_form.pt 2>/dev/null
python - <<PY                        # a little of all, for the trials
import pickle
with open("$S/form.parts", "rb") as f: pickle.dump(pickle.load(f)[::4], open("$S/little.train", "wb"), protocol=4)
pickle.dump(pickle.load(open("$S/words.dev", "rb"))[::10], open("$S/little.dev", "wb"), protocol=4)
PY
run trial_form --cache $S/little $form --minutes 0.3 --measure 0; fine trial_form
run trial_words --cache $S/little $words --minutes 0.3 --measure 0; fine trial_words
echo TRIALS FINE
run words --cache $S/words $words --minutes $M --measure 6 &
for i in $(seq 100); do grep -q "ready in" $O/words.log && break; sleep 5; done        # one after the other: loading takes most of the memory
run form --cache $S/form $form --minutes $M --measure 6 &
wait
for g in "" "--grammar x-english"; do echo "## form $g"; python scripts/train_trees.py --cache $S/apart --device cpu --score $O/form/best.pt $g 2>/dev/null; done > $O/apart.txt
echo ALL DONE
