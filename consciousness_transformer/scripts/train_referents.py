"""Learn how much each kind of evidence counts for who a pronoun means -> data/referents/weights.json.

Data: UD English GUM, where people marked every mention of the same person or thing (Entity=...-coref). Not committed;
the weights are. python scripts/train_referents.py TRAIN.conllu DEV.conllu [TEST.conllu]
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from naomi import referents as R  # noqa: E402
from naomi.reader import _sense_space, make_node  # noqa: E402
from naomi.statements import AX_MINE, PERSON, Operators, sense_of  # noqa: E402

STORIES = [g for g in os.environ.get("STORIES", "").split(",") if g]
PLACE = {"nsubj": "SUBJECT", "nsubj:pass": "SUBJECT", "obj": "OBJECT", "iobj": "INDIRECT_OBJECT"}
WITH = {"nsubj", "obj", "iobj", "obl", "ccomp", "xcomp", "csubj", "advcl", "advmod", "cop"}


def documents(path):
    """Every document; stories first asked for with STORIES=1 (the reader is for stories, most of GUM is not one)."""
    doc, sent, keep = [], [], True
    for line in open(path, encoding="utf-8"):
        if line.startswith("# newdoc") and doc:
            if keep:
                yield doc
            doc = []
        if line.startswith("# newdoc"):
            keep = not STORIES or any(g in line for g in STORIES)
        if line.strip() and not line.startswith("#"):
            f = line.rstrip("\n").split("\t")
            if f[0].isdigit():
                sent.append(f)
        elif not line.strip() and sent:
            doc.append(sent)
            sent = []
    if doc and keep:
        yield doc


def entities_at_heads(sent, stack):
    """token position -> entity id, for the token that heads each marked span (spans inside one sentence)."""
    out, spans = {}, []
    for i, f in enumerate(sent):
        m = re.search(r"Entity=([^|]*)", f[9])
        if not m:
            continue
        for part in re.findall(r"\(\d+(?:\[\d+/\d+\])?-[^()]*|\d+\)|\)", m[1]):
            if part.startswith("("):
                stack.append((int(re.match(r"\((\d+)", part)[1]), i))
                if part.endswith(")"):
                    spans.append((*stack.pop(), i))
            elif stack:
                spans.append((*stack.pop(), i))
        # one-token spans are written "(3-person-...)": the closing bracket follows at once
    for ent, a, b in spans:
        ids = {int(sent[k][0]) for k in range(a, b + 1)}
        heads = [k for k in range(a, b + 1) if int(sent[k][6]) not in ids]
        if len(heads) == 1:
            out.setdefault(heads[0], ent)
    return out


def examples(path, ops):
    """[(feature matrix, which rows are right)]"""
    out = []
    for doc in documents(path):
        stack, seen, by_id = [], [], {}
        for si, sent in enumerate(doc):
            marked = entities_at_heads(sent, stack)
            stack.clear()
            for i, f in enumerate(sent):
                pos, head = f[3], int(f[6])
                if pos not in ("NOUN", "PROPN", "PRON", "DET"):
                    continue
                n = make_node("X", f[1], i, pos, None, [], "en")
                asks = R.asks_for(n, ops) if pos in ("PRON", "DET") else ()
                if pos in ("PRON", "DET") and not asks:
                    continue
                if pos == "PROPN" and f[7].split(":")[0] in ("flat", "compound"):
                    continue
                rel = PLACE.get(f[7], "OTHER")
                sense = sense_of(n)
                m = R.Mention(n.lemma, rel, si, i, (si, head), name=pos == "PROPN", person=ops.is_a(sense, PERSON) if sense and pos == "NOUN" else None,
                              solid=bool(sense) and pos == "NOUN" and ops.is_a(sense, R.SOLID),
                              alone=not any(int(g[6]) == head and g is not f and g[7].split(":")[0] in WITH for g in sent),
                              many="Number=Plur" in f[5], asks=asks, own=bool(asks) and ops.has(n, AX_MINE), self_=bool(asks) and ops.has(n, R.AX_SAME),
                              inside=f[7].split(":")[0] in ("nmod", "appos", "conj"))
                ent = marked.get(i)
                if asks:
                    c = R.candidates(m, seen)
                    right = [e for e in c if ent is not None and getattr(e, "gold", None) == ent]
                    x = np.stack([R.features(m, e, k) for k, e in enumerate(c)] + [R.features(m, None, 0, crowd=len(c))])
                    y = np.array([e in right for e in c] + [not right])
                    out.append((x, y, bool(right)))
                # the entity as the reader would know it: by its marked chain if a pronoun, by its word otherwise
                e = by_id.get(ent) if ent is not None else None
                if e is None:
                    e = R.Entity(m, m)
                    e.gold = ent
                    seen.append(e)
                    if ent is not None:
                        by_id[ent] = e
                else:
                    e.last, e.times = m, e.times + 1
                    if e.first.asks and not asks:
                        e.first = m
                if asks:
                    e.asks.append(asks)
    return out


def measure(data, w):
    hit = n = said = ok_said = quiet = none = 0
    for x, y, has in data:
        p = np.exp(x @ w - (x @ w).max())
        p /= p.sum()
        b = int(np.argmax(p[:-1])) if len(p) > 1 else -1
        speak = R.chosen(p)
        if has:
            n += 1
            hit += bool(y[b])
        else:
            none += 1
            quiet += not speak
        if speak:
            said += 1
            ok_said += bool(y[b])
    near = np.mean([bool(y[0]) for x, y, has in data if has])
    return dict(pronouns=n, best_is_right=round(hit / n, 3), resolved=round(said / len(data), 3), right_when_resolved=round(ok_said / said, 3),
                left_open_when_none=round(quiet / max(1, none), 3), nearest_mention_baseline=round(float(near), 3))


def main():
    ops = Operators(_sense_space())
    train, *rest = [examples(p, ops) for p in sys.argv[1:]]
    print("examples", len(train), [len(r) for r in rest])
    w = torch.zeros(len(R.FEATURES), dtype=torch.float64, requires_grad=True)
    sizes = [len(x) for x, _y, _h in train]
    X = torch.tensor(np.concatenate([x for x, _y, _h in train]))
    Y = torch.tensor(np.concatenate([y for _x, y, _h in train]))
    grp = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
    opt = torch.optim.LBFGS([w], max_iter=300, line_search_fn="strong_wolfe")

    def lse(v, idx):
        m = torch.full((len(sizes),), -1e9, dtype=v.dtype).scatter_reduce(0, idx, v, "amax")
        return m + torch.log(torch.zeros(len(sizes), dtype=v.dtype).scatter_add(0, idx, torch.exp(v - m[idx])) + 1e-300)

    def closure():
        opt.zero_grad()
        s = X @ w
        loss = -(lse(s[Y], grp[Y]) - lse(s, grp)).mean() + 3e-4 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    v = w.detach().numpy()
    result = {name: measure(d, v) for name, d in zip(("train", "dev", "test"), [train, *rest])}
    print(json.dumps(result, indent=1))
    print({k: round(float(x), 2) for k, x in zip(R.FEATURES, v)})
    R.WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    R.WEIGHTS.write_text(json.dumps({"data": "UD English GUM (train)", "result": result,
                                     "weights": {k: round(float(x), 4) for k, x in zip(R.FEATURES, v)}}, indent=1) + "\n")


if __name__ == "__main__":
    main()
