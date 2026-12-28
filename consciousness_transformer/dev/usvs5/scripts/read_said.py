"""Which quality is said of which thing in a text, as the project's own reader sees the sentence.   -> OUT, one row a finding

  python scripts/read_said.py OUT K/N FILE.tsv ...        each line: where it is from <tab> the sentence

Taken from the tree, by its relations alone: an adjective that hangs on a noun as its DESCRIPTION, and an adjective that is what its
subject is said to be (COMPLEMENT beside a SUBJECT). Only the likeliest tree is taken, with how sure the reader is of the link; every word that hangs on the
quality or on its clause is written down beside it, so that a "not" can be found by its point later and is not looked for here.
Many sentences are read at once; the links are the very ones of ``TreeEncoder``, without the other readings (those cost ten times as much)."""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from naomi import trees as T  # noqa: E402
from naomi.reader import Reader  # noqa: E402

SIZE = 48


@torch.no_grad()
def read(enc, rows):
    """[(where, words, [tag], [lemma], head by number (-1 top), relation, share)]"""
    words = [T.words_of(s, "en") for _w, s in rows]
    keep = [i for i, w in enumerate(words) if any(x.is_node for x in w)]
    words, rows = [words[i] for i in keep], [rows[i] for i in keep]
    if not rows:
        return
    x = [T.numbers(w, enc.points, enc.sub_id) for w in words]
    n = len(x)
    bt = T.Batch(x, enc.points, len(enc.sub_id), ["en"] * n)
    each = enc.net.tags(bt.inputs(), bt.lens, bt.kinds())
    pick = []
    for b, y in enumerate(x):
        e = each[b, :, :y.n]
        lp = e.logsumexp(0).numpy()
        y.part = e.numpy()[y.of, y.word, y.tag] - lp[y.word, y.tag]
        pick.append(enc._choices(y, lp, 1)[0][1])
    allowed = bt.allowed(pick)
    H, arc = enc.net.arcs(bt.inputs(pick), bt.lens, bt.node, allowed)
    B, D, HH, back = [], [], [], []
    for b, y in enumerate(x):
        heads = enc._k_best(arc[b, :y.n, :y.n + 1].numpy(), np.flatnonzero(y.node), 1)[0]
        for i in sorted(heads):
            B.append(b), D.append(i), HH.append(int(heads[i]))
    r = enc.net.rels(H, allowed, *(torch.tensor(q) for q in (B, D, HH)))
    best, at = r.max(-1)
    p = (arc[B, D, HH] + best).exp().numpy()
    head = [dict() for _ in x]
    for b, i, h, a, q in zip(B, D, HH, at.tolist(), p):
        head[b][i] = h - 1, T.RELATIONS[a], round(float(q), 3)
    for b, y in enumerate(x):
        o = enc._read_as(words[b], pick[b])
        yield rows[b][0], [w.token for w in words[b]], [q.tag for q in o], [q.lemma for q in o], head[b]


def said(where, words, tag, lemma, head):
    kids = {}
    for i, (h, r, p) in head.items():
        kids.setdefault(h, []).append((i, r, p))
    for i, (h, r, p) in head.items():
        if tag[i] != "ADJ":
            continue
        beside = [words[j] for j, _r, _p in kids.get(i, ())]
        if h >= 0 and r == "DESCRIPTION" and tag[h] == "NOUN":
            yield lemma[h], lemma[i], "before" if i < h else "after", p, beside, where, h, i
        for top, near in ((h, kids.get(h, ())), (i, kids.get(i, ()))):              # the verb between them is on top, or the quality itself is
            if top >= 0 and (r == "COMPLEMENT" or top == i):
                for j, rr, q in near:
                    if rr == "SUBJECT" and j != i and tag[j] == "NOUN":
                        yield lemma[j], lemma[i], "is", min(p, q), sorted({*beside, *(words[k] for k, _r, _p in near)} - {words[i], words[j]}), where, j, i


if __name__ == "__main__":
    out, part, *files = sys.argv[1:]
    k, n = map(int, part.split("/"))
    torch.set_num_threads(1)
    rows = [l.rstrip("\n").split("\t", 1) for f in files for l in open(f)][k::n]
    rows.sort(key=lambda r: len(r[1]))
    enc, t, done, tokens = Reader("en", use_parser=False)._get_encoder(), time.time(), 0, 0
    with open(out, "w") as f:
        order = np.random.default_rng(0).permutation((len(rows) + SIZE - 1) // SIZE)          # so that what is done, if it is stopped, is a fair part
        for c, b in enumerate(order):
            for got in read(enc, rows[b * SIZE:(b + 1) * SIZE]):
                done += 1
                tokens += len(got[1])
                for q in said(*got):
                    f.write(json.dumps(q) + "\n")
            if c % 40 == 0:
                f.flush()
                print(f"{done}/{len(rows)} sentences, {tokens} words, {done / (time.time() - t):.0f} a second", flush=True)
    print("end", done, tokens, round(time.time() - t))
