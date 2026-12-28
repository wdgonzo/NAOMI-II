"""How a thing is tied to the other words of a sentence, as the project's own reader sees it.   python scripts/read_links.py OUT K/N FILE.tsv     each line: row <tab> thing <tab> sentence
-> OUT, one line a sentence: {"row", "thing", "ties": [[relation, "up" or "down", the other word's base form, its tag]], "words": [...]}. Ties are read off the tree by its relations alone."""
import json, sys, time
import numpy as np, torch
from read_said import read, Reader, SIZE
if __name__ == "__main__":
    out, part, *files = sys.argv[1:]
    k, n = map(int, part.split("/")); torch.set_num_threads(1)
    rows = [l.rstrip("\n").split("\t", 2) for f in files for l in open(f)][k::n]
    rows.sort(key=lambda r: len(r[2]))
    enc, t, done = Reader("en", use_parser=False)._get_encoder(), time.time(), 0
    with open(out, "w") as f:
        for c, b in enumerate(np.random.default_rng(0).permutation((len(rows) + SIZE - 1) // SIZE)):
            for (row, thing), words, tag, lemma, head in read(enc, [((r[0], r[1]), r[2]) for r in rows[b * SIZE:(b + 1) * SIZE]]):
                done += 1
                at = {i for i in range(len(words)) if lemma[i].lower() == thing or words[i].lower() == thing}
                ties = [[r, "up", lemma[h] if h >= 0 else "", tag[h] if h >= 0 else ""] for i, (h, r, _p) in head.items() if i in at]
                ties += [[r, "down", lemma[i], tag[i]] for i, (h, r, _p) in head.items() if h in at and i not in at]
                # two steps: what hangs beside it on the same word ("poodles are ACTIVE"), and what hangs on what hangs on it
                kids = {}
                for i, (h, r, _p) in head.items():
                    kids.setdefault(h, []).append((i, r))
                two = []
                for i in at:
                    h, r, _p = head.get(i, (-1, "", 0))
                    if h >= 0:
                        two += [[r + ">" + rr, "beside", lemma[j], tag[j]] for j, rr in kids.get(h, ()) if j not in at]
                    for j, rr in kids.get(i, ()):
                        two += [[rr + ">" + r3, "below", lemma[m], tag[m]] for m, r3 in kids.get(j, ()) if m not in at]
                f.write(json.dumps({"row": int(row), "thing": thing, "ties": ties, "two": two, "words": [w.lower() for i, w in enumerate(words) if i not in at]}) + "\n")
            if c % 100 == 0:
                f.flush(); print(f"{done}/{len(rows)} {done / (time.time() - t):.0f} a second", flush=True)
    print("end", done, round(time.time() - t))
