"""Talks as somebody types them who plays with the chat (data/talks/play_en.json), for looking at: what it says, whether it doubts it, and how many are right word for word.

    python scripts/play.py [NET] [HOW OFTEN]        HOW OFTEN: each with other points for who is spoken of, and how often of these it was right"""
import json
import sys

import torch

from check_typed_talks import words
from talk import NET, ROOT, Talk


def main():
    t, often, all_ = Talk(sys.argv[1] if len(sys.argv) > 1 else NET), int(sys.argv[2]) if len(sys.argv) > 2 else 3, [0, 0]
    for kind, talks in json.loads((ROOT / "data" / "talks" / "play_en.json").read_text(encoding="utf-8")).items():
        if kind.startswith("_"):
            continue
        n = 0
        for told, asked, right in talks:
            got = []
            for k in range(often):
                t.mix = torch.randperm(64, generator=torch.Generator().manual_seed(k))
                t.new()
                for line in filter(None, (told, asked)):
                    t.hear(line)
                try:
                    got.append((t.reply(), t.last["thoughts"], t.last["content"]))
                except Exception as e:
                    got.append((f"({type(e).__name__}: {e})", [], True))
            ok = sum(any(words(y) == words(r) for r in right) for y, _t, _c in got)
            n += ok
            y, thoughts, content = got[0]
            print(f"{ok}/{often} | {told} | {asked} -> {y}" + (f"   (thought: {' '.join(thoughts)})" if thoughts else "") + ("" if content else "   (doubts it)") + ("" if ok == often else f"   [right: {right[0]}]"), flush=True)
        print(f"## {kind}: {n} of {often * len(talks)}")
        all_ = [all_[0] + n, all_[1] + often * len(talks)]
    print(f"{all_[0]} of {all_[1]}")


if __name__ == "__main__":
    main()
