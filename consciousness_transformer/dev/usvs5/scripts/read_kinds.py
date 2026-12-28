"""How each word of a definition hangs on the word for its kind, as the project's own reader sees it.   python scripts/read_kinds.py OUT K/N
-> OUT, a line a noun: {"x": meaning, "kind": the word, "on": [[word, base form, tag, road from the kind to it]]}. A road is the relations on the way, "up" or "down"; what it is worth is measured later, not said here."""
import json, sys, time, pickle
from pathlib import Path
import numpy as np, torch
from read_said import read, Reader, SIZE
sys.path[:0] = [str(Path(__file__).resolve().parent)]
from build_usvs3 import definitions
from read_glosses3 import wordnet_as_named
if __name__ == "__main__":
    out, part = sys.argv[1:]; k, n = map(int, part.split("/")); torch.set_num_threads(1)
    wn, N = wordnet_as_named(); S = sorted(N); at = {s: i for i, s in enumerate(S)}; D = definitions(at)
    rows = []
    for x in D:
        if N[S[x]].pos() != "n": continue
        up, todo = {x}, [S[x]]
        for y in todo:
            for h in N[y].hypernyms() + N[y].instance_hypernyms():
                if at[h.name()] not in up: up.add(at[h.name()]); todo.append(h.name())
        w = [i for t, _c, _w, i, _n in D[x][1] if t in up]
        if w: rows.append((S[x], D[x][0][min(w)].lower(), N[S[x]].definition().split(";")[0]))
    rows = rows[k::n]; rows.sort(key=lambda r: len(r[2])); print(len(rows), rows[1000:1003], flush=True)
    enc, t, done = Reader("en", use_parser=False)._get_encoder(), time.time(), 0
    with open(out, "w") as f:
        for a in range(0, len(rows), SIZE):
            for (x, kind), words, tag, lemma, head in read(enc, [((r[0], r[1]), r[2]) for r in rows[a:a + SIZE]]):
                done += 1
                c = [i for i in range(len(words)) if words[i].lower() == kind or lemma[i].lower() == kind]
                if not c: continue
                kids = {}
                for i, (h, r, _p) in head.items(): kids.setdefault(h, []).append((i, r))
                road, todo = {c[0]: ()}, [c[0]]
                for i in todo:
                    if len(road[i]) >= 4: continue
                    h, r, _p = head.get(i, (-1, "", 0))
                    for j, rr in [(j, rr + "/down") for j, rr in kids.get(i, ())] + ([(h, r + "/up")] if h >= 0 else []):
                        if j not in road: road[j] = road[i] + (rr,); todo.append(j)
                f.write(json.dumps({"x": x, "kind": kind, "on": [[words[i].lower(), lemma[i].lower(), tag[i], " ".join(p)] for i, p in road.items() if p]}) + "\n")
            if a % 4800 == 0: f.flush(); print(done, round(done / (time.time() - t)), "a second", flush=True)
    print("end", done)
