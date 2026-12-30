#!/bin/bash
# The mind that rewrites its workspace (dev/design/MODEL_DEFINITION_V2.md), on talks and puzzles together. One rented GPU, under 3 hours whatever happens.
#   bash colab/rethink_run.sh PACK OUT       PACK: maker2.gz, as scripts/replies.py made it (the owner says yes to every machine). The branch must be pushed first: the machine takes the code from there.
D=$(cd "$(dirname "$0")" && pwd)
NAME=naomi-rethink GPU=${GPU:-L4 T4} LONGEST=${LONGEST:-9900} SCRIPT=scripts/train_rethink.py exec bash "$D/thinker_run.sh" "$1" "$2" '[["w160", '"${MINUTES:-100}"', "--every","8","--limit","60","--eyes","runs/eyes_2026-12-29/best.pt"]]'
