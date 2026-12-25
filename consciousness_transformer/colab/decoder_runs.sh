#!/bin/bash
# The decoder's net (scripts/train_decoder.py) on a small GPU, one job of 25 minutes, two nets side by side from the same data:
#   counts   is given the grammar table and how usual each order is (data/treebank/counted_orders.json.gz)
#   table    is given the grammar table only, the one that the encoder has: what are the counts worth?
# Turkish, Welsh and Tamil are kept out of training; they are read off with their own tables and with the English ones.
# DATA: $S/dec.train and $S/dec.dev, made on a machine with the treebanks by   UD=/tmp/udmany S=DIR bash colab/decoder_runs.sh build
# (from their training and dev files; licensed text is in them: bring it along, never commit it). Pass marks: dev/reports/swarm_decoder.md
cd "$(dirname "$0")/.."; export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
S=${S:-/content/decset}; O=${O:-/content/out/decoder}; M=${MINUTES:-25}; APART="turkish welsh tamil"
if [ "$1" = build ]; then
  mkdir -p $S; U=${UD:-/tmp/udmany}; T=""; W=""; D=""
  for d in English-EWT English-GUM Spanish-AnCora Spanish-GSD German-GSD French-GSD Italian-ISDT Japanese-GSD Korean-GSD Hindi-HDTB Finnish-TDT Arabic-PADT Chinese-GSDSimp Russian-GSD Indonesian-CSUI \
           Irish-IDT Hebrew-HTB Basque-BDT Polish-PDB Czech-CAC Dutch-Alpino Swedish-Talbanken Portuguese-Bosque Romanian-RRT Greek-GDT Persian-PerDT Urdu-UDTB Vietnamese-VTB Estonian-EDT Latvian-LVTB \
           Bulgarian-BTB Armenian-ArmTDP Naija-NSC Latin-ITTB Wolof-WTB Galician-TreeGal Croatian-SET Danish-DDT Afrikaans-AfriBooms Scottish_Gaelic-ARCOSG Maltese-MUDT Uyghur-UDT; do
    n=$(echo ${d%%-*} | tr A-Z a-z); T="$T ${n#scottish_}=$(ls $U/$d/*-ud-train.conllu)"; done
  for d in Turkish-IMST Welsh-CCG Tamil-TTB; do n=$(echo ${d%%-*} | tr A-Z a-z); W="$W $n=$(ls $U/$d/*-ud-train.conllu)"; done
  for d in English-EWT Spanish-AnCora German-GSD Turkish-IMST Welsh-CCG Tamil-TTB; do n=$(echo ${d%%-*} | tr A-Z a-z); D="$D $n=$(ls $U/$d/*-ud-dev.conllu)"; done
  python scripts/train_decoder.py --train $T --words $W --dev $D --limit ${LIMIT:-2000} --cache $S/dec --build; exit
fi
mkdir -p $O
run() { name=$1; shift; python -u scripts/train_decoder.py --cache $S/dec --out $O/$name "$@" > $O/$name.log 2> $O/$name.err; }
run trial --minutes 1; grep "^pass" $O/trial.log | tail -1 | grep -q "step [1-9]" || { echo "THE TRIAL DID NOT TRAIN"; tail -5 $O/trial.err; exit 1; }
echo TRIAL FINE; cut -c1-120 $O/trial.log | grep "^pass"
run counts --minutes $M & run table --minutes $M --no-counts & wait
for n in counts table; do for g in "" "--grammar english"; do echo "## $n $g"; python scripts/train_decoder.py --cache $S/dec --device cpu --score $O/$n/best.pt $g; done; done | tee $O/scores.txt
echo ALL DONE
