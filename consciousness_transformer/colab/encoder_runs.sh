#!/bin/bash
# The encoder on the GPU. Two halves first, each trained without every second English document, so that it can read those as it would
# read any text (scripts/marked.py: the loop learns to choose among readings from that). Then the encoder itself, larger, on everything.
cd "$(dirname "$0")/.."; export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
O=/content/out/enc; C=/content/ud; mkdir -p $O
EN="en:$C/en_ewt-ud-train.conllu en:$C/en_gum-ud-train.conllu"; ES="es:$C/es_ancora-ud-train.conllu es:$C/es_gsd-ud-train.conllu"
DEV="--dev en:$C/en_gum-ud-dev.conllu es:$C/es_ancora-ud-dev.conllu --dev-limit 700"
run() { name=$1; shift; python -u scripts/train_trees.py $DEV --teach en:$C/q_train.txt --batch 4000 --lr 3e-3 --epochs 60 --out $O/$name "$@" > $O/$name.log 2>$O/$name.err; }
run half0 --train $EN --short 2500 --part 0/2 --minutes 12 &
run half1 --train $EN --short 2500 --part 1/2 --minutes 12 &
wait
run full --train $EN $ES --short 3500 --hidden 400 --layers 3 --minutes 30
for f in $O/*.err; do grep -vi "warn\|nltk" $f | tail -n 3; done
echo ALL DONE
