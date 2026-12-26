"""Talk to NAOMI.

  python scripts/chat.py                          the newest mind
  python scripts/chat.py runs/OTHER/best.pt --why

Every line that you type is heard and kept until the conversation ends. An empty line gives NAOMI the turn: it replies to the last thing that you said.
"new" on a line of its own starts another conversation, "bye" ends it. ``--why`` also shows how many thoughts it took and what each part of the reply rests on."""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")
NEWEST = "runs/thinker_2026-12-26/best.pt"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mind", nargs="?", default=str(ROOT / NEWEST)), ap.add_argument("--why", action="store_true")
    a = ap.parse_args()
    print("Loading ...", flush=True)
    from train_thinker import Conversation
    c = Conversation(a.mind)
    print('Tell it things, one line at a time. An empty line lets it reply. "new" starts over, "bye" ends.')
    while True:
        try:
            line = input("you    > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if line == "bye":
            break
        if line == "new":
            c.trees = []
            print("(a new conversation)")
        elif line:
            c.hear(line)
        elif c.trees:
            text, steps, rests = c.answer()
            print("NAOMI  >", "(time was up)" if text is None else text)
            if a.why:
                print(f"         {steps} thoughts; rests on:", ", ".join(dict.fromkeys(w for r in rests for w in r)) or "nothing that was said")


if __name__ == "__main__":
    main()
