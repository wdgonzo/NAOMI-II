"""Which word the practice says for a meaning ("tell" and "say" are one), by what hangs on it: from the replies that the practice has (data/talks). Goes beside a net as said.json, for the chat.

    python scripts/words_said.py OUT.json"""
import json
import random
import sys
from collections import Counter, defaultdict

from replies import read
from worlds import Worlds, text_of

from naomi.tree import walk


def key(n) -> str:
    return " ".join(sorted({c.rel for c in n.children if c.implied is None and c.pos != "INTJ"}))


def main():
    w, r, count = Worlds("train", wide=True), random.Random(0), defaultdict(Counter)
    w.groups += [w.plainly, w.reasons, w.owned, w.crowded]
    replies = {}
    for _ in range(4000):                                       # one of each way of replying is enough
        for t in w.pair(r):
            replies.setdefault(t.reply.frame, text_of(t.reply))
    fills = {str(getattr(v, "word", v)) for k in ("verb", "doing") for v in w.w[k] for v in v}
    for text in replies.values():
        for t in read(text):
            for n, _d, _p in walk(t.root):
                if n.senses and n.pos == "VERB" and not n.senses[0].startswith("fn.") and n.token not in fills:
                    count[n.senses[0] + "|" + key(n)][n.lemma] += 1
                    count[n.senses[0]][n.lemma] += 1
    json.dump({k: c.most_common(1)[0][0] for k, c in sorted(count.items())}, open(sys.argv[1], "w"), indent=0)


if __name__ == "__main__":
    main()
