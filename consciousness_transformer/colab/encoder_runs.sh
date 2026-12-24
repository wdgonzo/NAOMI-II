#!/bin/bash
# The two nets of the encoder on a small GPU, side by side, from a training set made once (scripts/train_trees.py --cache) and brought along:
#   form    sees the form of a sentence only, 40 languages: does it offer every way to read a sentence, does it follow a grammar it never met?
#   words   knows words, English and Spanish: goes on from the encoder in use, now that a word may be all the wordnet knows it as
cd "$(dirname "$0")/.."; export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
O=/content/out/form; S=/content/encset2; mkdir -p $O; M=${MINUTES:-25}
run() { name=$1; shift; python -u scripts/train_trees.py --epochs 80 --out $O/$name "$@" > $O/$name.log 2>$O/$name.err; }
form="--plain --hidden 256 --batch 10000 --lr 3e-3"
words="--init runs/trees_2026-12-23b/best.pt --batch 3000 --lr 6e-4"
fine() { grep -q "^epoch" $O/$1.log || { echo "THE TRIAL $1 DID NOT TRAIN"; tail -5 $O/$1.err; exit 1; }; }
ln -sf $S/set.dev $S/form.dev          # form.parts: the whole set in parts, or the two nets do not fit into the memory of the machine
python - <<P                        # what the net that knows words learns from, and a little of all for the trials
import pickle
r, d = (pickle.load(open("$S/set." + x, "rb")) for x in ("train", "dev"))
for name, a, b in (("words", [x for x in r if x[0] in ("en", "es")], d), ("little", r[::80], d[::10])):
    pickle.dump(a, open(f"$S/{name}.train", "wb"), protocol=4), pickle.dump(b, open(f"$S/{name}.dev", "wb"), protocol=4)
P
run trial_form --cache $S/little $form --minutes 0.4 --measure 0; fine trial_form
run trial_words --cache $S/little --languages en es $words --minutes 0.4 --measure 0; fine trial_words
echo TRIALS FINE
run form --cache $S/form $form --minutes $M --measure 5 &
for i in $(seq 60); do grep -q "ready in" $O/form.log && break; sleep 5; done        # one after the other: loading takes most of the memory
run words --cache $S/words $words --minutes $((M - 2)) --measure 5 &
wait
for g in "" "--grammar x-english"; do echo "## form $g"; python scripts/train_trees.py --cache $S/apart --device cpu --score $O/form/best.pt $g 2>/dev/null; done > $O/apart.txt
echo ALL DONE
