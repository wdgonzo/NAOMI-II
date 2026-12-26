"""Train the decoder (naomi.decoder): order, form, and what is left unsaid, on trees made by people in many languages.

  python scripts/train_decoder.py --train english=en_ewt-ud-train.conllu turkish=... --dev english=en_ewt-ud-dev.conllu --out runs/decoder_X --minutes 25
  python scripts/train_decoder.py --score runs/decoder_X/best.pt --dev turkish=tr_imst-ud-dev.conllu [--grammar english]
  python scripts/train_decoder.py --score "" --dev ...          an untrained network: what the counts say

The names are those of data/treebank/counted_grammars.json.gz. The base form, the part of speech and the relation of every word are given, as
people marked them; its place and its form are asked. In half of the sentences the language is one that does not exist: kinds of dependents
change sides, and what is near and what far changes places, and the tables say so (as ``train_trees.OtherOrder`` does for the encoder).
A language's words and their forms are those of its own training file, each counted once less where it is asked for itself."""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import random
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")

from naomi import treebank as TB  # noqa: E402
from naomi.decoder import (DEGREES, FORM_DIMS, MEANT, MOST, SAID, SAYS, SAYS_ID, Batch, Forms, Paradigms, SayNet, Sentence, _pick, meant_alike, paradigms_of, put_in_order, said_by,  # noqa: E402
                           tables_of)
from naomi.trees import COUNTED, FORCES, RELATIONS, TAG_ID  # noqa: E402

_TABLE = TB.load_table()
SUBJECT, OBJECT, INDIRECT = (RELATIONS.index(r) for r in ("SUBJECT", "OBJECT", "INDIRECT_OBJECT"))
NOT_MOVED = [RELATIONS.index(r) for r in ("ROOT", "COORDINATION", "APPOSITION")]
SOMEBODY = {"I": "1Sing", "WE": "1Plur", "YOU": "2", "ONE": "3Sing", "HE": "3SingMasc", "SHE": "3SingFem", "THEY": "3Plur"}      # in the treebanks' terms


def somebody(kind):
    says = np.zeros((1, len(SAYS)), dtype=np.float32)
    for name, k in SAYS_ID.items():
        if name.split("=")[0] in ("Person", "Number", "Gender") and name.split("=")[1] in SOMEBODY[kind]:
            says[0, k] = 1
    return says


def asked(p, tag, lemma, f, says):
    """The forms that the network looks at; the same object for the same word, so that a big training set stays small."""
    key = (tag, lemma, tuple(says[MEANT] >= 0.5) if tag == "PRON" else None)
    if key not in p.asked:
        at = meant_alike(f.says, says) if tag == "PRON" else np.arange(len(f.words))
        p.asked[key] = _pick(f, np.sort(at[np.argsort(-f.count[at], kind="stable")][:MOST]))
    return p.asked[key]


def sentence_of(s, lang, p: Paradigms, seen: bool):
    """A treebank sentence -> ``Sentence`` with where every word stood and which form it had; None if it is no whole tree. ``seen``: its words are
    among those counted."""
    conv = TB.convert(s, _TABLE)
    tags = [TB.tag_of(t, _TABLE) for t in s.toks]
    if not conv.well_formed or any(t not in TAG_ID for t in tags):
        return None
    links = TB.project_links(conv, [[t.id] for t in s.toks], [t != "PUNCT" for t in tags])
    if len(links) < 2 or any(k.head >= 0 and k.head not in links for k in links.values()) or sum(k.head < 0 for k in links.values()) != 1:
        return None
    ids = sorted(links)
    row, n = {i: r for r, i in enumerate(ids)}, len(ids)
    rel = [RELATIONS.index(links[i].label) if links[i].label in RELATIONS else RELATIONS.index("MODIFICATION") for i in ids]
    up, tag = [row.get(links[i].head, -1) for i in ids], [TAG_ID[tags[i]] for i in ids]
    force, passive, agent = TB.how_it_is_said(s)
    of = {s.toks[i].id: r for r, i in enumerate(ids)}
    for v in (of[i] for i, yes in passive.items() if yes and i in of):         # "the bread was eaten by a dog": as the encoder hands it on, a dog is the subject
        kids = [r for r in range(n) if up[r] == v]
        taken = any(rel[r] == OBJECT for r in kids)
        for r in kids:
            below = [k for k in range(n) if up[k] == r]
            if rel[r] == SUBJECT:
                rel[r] = INDIRECT if taken else OBJECT
            elif tag[r] == TAG_ID["ADP"] and len(below) == 1 and agent.get(s.toks[ids[r]].id):
                up[below[0]], rel[below[0]], up[r], rel[r] = v, SUBJECT, below[0], RELATIONS.index("MODIFICATION")
    said, forms, gold = np.zeros((n, SAID), dtype=np.float32), [], []
    for r, i in enumerate(ids):
        t = s.toks[i]
        w, f = t.form.lower(), None if tags[i] in ("PROPN", "NUM", "SYM", "X") else p.forms(tags[i], t.lemma.lower())
        g = -1
        if f is not None and w in f.words:
            says = f.says[f.words.index(w)]
            f = asked(p, tags[i], t.lemma.lower(), f, says)
            g = f.words.index(w) if w in f.words else -1
            said[r, :len(FORM_DIMS)] = said_by(says, tag[r])
            said[r, len(FORM_DIMS):len(FORM_DIMS) + len(DEGREES)] = says[DEGREES]
            g = g if len(f.words) > 1 else -1
        forms.append(f)
        gold.append(g)
    for i, r in of.items():
        said[r, len(FORM_DIMS) + len(DEGREES) + (FORCES.index(force[i]) if i in force else 0)] = 1.0
    pos, unsaid = list(range(n)), [float(tags[i] == "PRON" and rel[r] == SUBJECT) for r, i in enumerate(ids)]
    for i, kind in TB.implied_subjects(s).items():               # somebody whom nobody named: one more node, that was not said
        if kind and i in of:
            up.append(of[i]), tag.append(TAG_ID["PRON"]), rel.append(SUBJECT), pos.append(-1), gold.append(-1), unsaid.append(1.0)
            forms.append(Forms([""], np.ones(1, dtype=np.float32), somebody(kind)))
            said = np.concatenate([said, np.eye(SAID, dtype=np.float32)[[len(FORM_DIMS) + len(DEGREES)]]])
    return Sentence(np.array(tag), np.array(rel), np.array(up), said, np.isin(tag, [TAG_ID[t] for t in ("PROPN", "NUM")]).astype(np.float32), forms, COUNTED + lang,
                    np.array(unsaid, dtype=np.float32), np.array(pos), np.array(gold), seen)


def load(specs, limit, words, more=(), most=0, seed=0):
    """[Sentence]. ``words``: language -> the files that its words are counted from. ``limit`` sentences of a language, ``most`` of those in ``more``."""
    out, of = [], {}
    for sp in specs:
        lang, path = sp.split("=", 1)
        if lang not in of:
            of = {lang: Paradigms(paradigms_of(TB.read_conllu(p) for p in words[lang]))}
        sents = [s for s in TB.read_conllu(path) if 2 <= len(s.toks) <= 60]
        random.Random(seed).shuffle(sents)
        got = [x for x in (sentence_of(s, lang, of[lang], path in words[lang]) for s in sents[:(most if lang in more else limit) or None]) if x is not None]
        print(f"{lang}: {len(got)} of {len(sents)}", flush=True)
        out += got
    return out


def other_order(s: Sentence, rng) -> Sentence:
    """The same sentence in a language that does not exist (see above): new tables, and new places."""
    g, o, named = tables_of(s.lang)
    shape = (g.shape[1], g.shape[3])
    flip = np.where(rng.random(shape) < 0.7, rng.random(shape[1]) < 0.5, rng.random(shape) < 0.5)
    flip[:, NOT_MOVED] = False
    back = rng.random() < 0.3                   # what is near is far
    g = np.where(flip[None, :, None, :], g[:, :, ::-1, :], g)
    o = np.where(flip[None, :, :, None], o[..., [0, 2, 1]] * np.array([-1, 1, 1], dtype=np.float32), o)
    if back:
        o = o * np.array([1, -1, -1], dtype=np.float32)
    spoken = s.pos >= 0
    has = (s.up >= 0) & spoken
    apart = np.where(has, s.pos - s.pos[np.maximum(s.up, 0)], 0)
    after = (apart > 0) ^ (flip[s.tag, s.rel] & has)
    order = [i for i in put_in_order(s.up, after, np.repeat((np.abs(apart) if back else -np.abs(apart))[:, None], 2, 1)) if spoken[i]]
    pos = np.full(len(s.pos), -1)
    pos[order] = np.arange(len(order))
    return Sentence(s.tag, s.rel, s.up, s.said, s.name, s.forms, (g, o, named), s.unsaid, pos, s.gold, s.seen)


def targets(b: Batch):
    """(node, its side), (one, one no nearer than it, by which side) for nearness, (word, form it had), (somebody, said or not)"""
    side, one, far, by, gold, said = [], [], [], [], [], []
    for s, off in zip(b.sents, b.off):
        groups = defaultdict(list)
        for i, (h, p) in enumerate(zip(s.up.tolist(), s.pos.tolist())):
            if h >= 0 and p >= 0:
                a = p > s.pos[h]
                side.append((off + i, a))
                groups[h, a].append((abs(p - s.pos[h]), off + i))
            if s.unsaid[i]:
                said.append((off + i, p >= 0))
        for (_h, a), ks in groups.items():
            ks = [i for _d, i in sorted(ks)]
            for x in range(len(ks) - 1):
                one += [ks[x]] * (len(ks) - 1 - x)
                far += ks[x + 1:]
                by += [int(a)] * (len(ks) - 1 - x)
        gold += [(off + i, b.start[off + i] + g) for i, g in enumerate(s.gold.tolist()) if g >= 0]
    pair = (lambda v, *t: [torch.tensor(x, dtype=d) for x, d in zip(zip(*v) if v else [()] * len(t), t)])
    L, R = torch.long, torch.float32
    return pair(side, L, R), pair(list(zip(one, far, by)), L, L, L), pair(gold, L, L), pair(said, L, R)


def ready(sents):
    """A batch as nothing but numbers, all worked out: what is learned from it costs the GPU no waiting."""
    b = Batch(sents)
    return {**{k: getattr(b, k) for k in PARTS}, **dict(zip(ASKED, [t for ts in targets(b) for t in ts]))}


PARTS, ASKED = ("up", "x", "odds", "of", "says", "prior", "off_by"), ("si", "sy", "one", "far", "by", "gi", "gy", "ui", "uy")


def loss_of(net, sents, dev="cpu"):
    from types import SimpleNamespace
    b = SimpleNamespace(**{k: v.to(dev, non_blocking=True) for k, v in (sents if isinstance(sents, dict) else ready(sents)).items()})
    b.x, b.says = b.x.float(), b.says.float()
    place, form, spoken = net(b)
    loss = F.binary_cross_entropy_with_logits(place[b.si, 0], b.sy)
    if len(b.one):                              # the nearest first, among all that are left: a probability for every order
        s = 15 * torch.tanh(place[:, 1:] / 15)
        rest = torch.zeros(len(place), device=dev).index_add_(0, b.one, torch.exp(s[b.far, b.by] - s[b.one, b.by]))
        loss = loss + torch.log1p(rest[b.one.unique()]).mean()
    if len(b.gi):
        top = torch.zeros(len(place), device=dev).index_reduce_(0, b.of, form.detach(), "amax", include_self=False)
        total = torch.zeros(len(place), device=dev).index_add_(0, b.of, torch.exp(form - top[b.of]))
        loss = loss + (torch.log(total[b.gi]) + top[b.gi] - form[b.gy]).mean()
    if len(b.ui):
        loss = loss + 0.5 * F.binary_cross_entropy_with_logits(spoken[b.ui], b.uy)
    return loss


def pack(train, words_each, other_orders, times, seed=0):
    """All batches of ``times`` passes over the sentences, each time with other made-up orders. Made before a GPU is rented."""
    rng, toss, out = random.Random(seed), np.random.default_rng(seed), []
    for _ in range(times):
        ids, n, its = rng.sample(range(len(train)), len(train)), 0, []
        for k, i in enumerate(ids):
            s = train[i]
            its.append(other_order(s, toss) if toss.random() < other_orders else s)
            n += len(s.tag)
            if n >= words_each or k == len(ids) - 1:
                r = ready(its)
                r["x"], r["says"] = r["x"].half(), r["says"].half()
                out.append(r)
                n, its = 0, []
    return out


@torch.no_grad()
def score(net, sents, grammar=None, batch=64):
    """By language: sentences whose order is that of the text throughout; words that stand beside the right next word; links on the right side;
    forms that are the ones of the text (of words that have several); somebodies said or not as in the text."""
    net.eval()
    toss = np.random.default_rng(0)             # what comes out even must not fall back on the order of the rows, which is that of the text
    t = defaultdict(lambda: np.zeros(12))
    for k in range(0, len(sents), batch):
        its = sents[k:k + batch]
        if grammar:
            its = [Sentence(**{**s.__dict__, "lang": COUNTED + grammar}) for s in its]
        b = Batch(its)
        place, form, spoken = (v.numpy() for v in net(b))
        of, place = b.of.numpy(), place + toss.uniform(-1e-3, 1e-3, place.shape)
        first = {}
        for j, i in enumerate(of.tolist()):
            if i not in first or form[j] > form[first[i]]:
                first[i] = j
        for s, off, src in zip(its, b.off, sents[k:]):
            v = t[src.lang if isinstance(src.lang, str) else "made up"]
            after, near = place[off:off + len(s.tag), 0] > 0, place[off:off + len(s.tag), 1:]
            got = [i for i in put_in_order(s.up, after, near) if s.pos[i] >= 0]
            want = np.argsort(np.where(s.pos >= 0, s.pos, 10 ** 6), kind="stable")[:len(got)].tolist()
            has = (s.up >= 0) & (s.pos >= 0)
            next_to = set(zip(want, want[1:]))
            forms = [(i, g) for i, g in enumerate(s.gold.tolist()) if g >= 0]
            ok = sum(first[off + i] == b.start[off + i] + g for i, g in forms)
            v += [1, got == want, len(next_to), sum(x in next_to for x in zip(got, got[1:])), has.sum(), (after == (s.pos > s.pos[np.maximum(s.up, 0)]))[has].sum(), len(forms), ok,
                  s.unsaid.sum(), ((spoken[off:off + len(s.tag)] >= 0) == (s.pos >= 0))[s.unsaid > 0].sum(), got == want and ok == len(forms), 0]
    net.train()
    return {k: {"n": int(v[0]), "order_right": round(v[1] / v[0], 3), "neighbours": round(v[3] / max(v[2], 1), 3), "side": round(v[5] / max(v[4], 1), 3),
                "form": round(v[7] / max(v[6], 1), 3), "said_or_not": round(v[9] / max(v[8], 1), 3), "order_and_forms": round(v[10] / v[0], 3)} for k, v in t.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--dev", nargs="*", default=[])
    ap.add_argument("--words", nargs="*", default=[], help="NAME=TRAIN.conllu: where the words of the dev languages come from")
    ap.add_argument("--limit", type=int, default=3000, help="at most this many sentences of each language")
    ap.add_argument("--more", nargs="*", default=["english", "spanish"], help="languages of which --most sentences a file are taken")
    ap.add_argument("--most", type=int, default=8000)
    ap.add_argument("--build", action="store_true", help="only make the --cache files")
    ap.add_argument("--dev-limit", type=int, default=300)
    ap.add_argument("--cache", default="", help="FILE.train and FILE.dev: what was read, kept for the next time")
    ap.add_argument("--out", default="runs/decoder")
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--steps", type=int, default=0, help="stop after so many")
    ap.add_argument("--batch", type=int, default=6000, help="words")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--other-orders", type=float, default=0.5)
    ap.add_argument("--pack", default="", help="FILE: all batches ready made. If it is not there it is made, and nothing is trained")
    ap.add_argument("--times", type=int, default=2, help="how often the sentences are packed, each time with other made-up orders")
    ap.add_argument("--patience", type=int, default=3, help="stop when so many readings in a row were no better")
    ap.add_argument("--init", default="", help="go on from this net")
    ap.add_argument("--no-counts", action="store_true", help="only the grammar table, not how usual each order is")
    ap.add_argument("--score", default=None)
    ap.add_argument("--grammar", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.manual_seed(0)

    def cached(name, make):
        path = Path(f"{a.cache}.{name}")
        if a.cache and path.exists():
            with gzip.open(path, "rb") as f:
                return pickle.load(f)
        got = make()
        if a.cache:
            with gzip.open(path, "wb", compresslevel=3) as f:
                pickle.dump(got, f, protocol=4)
        return got
    words = defaultdict(list)
    for x in (*a.train, *a.words):
        words[x.split("=", 1)[0]].append(x.split("=", 1)[1])
    dev = cached("dev", lambda: load(a.dev, a.dev_limit, words))
    config = {"counts": not a.no_counts}
    net = SayNet(**config)
    if a.score is not None:
        if a.score:
            ck = torch.load(a.score, map_location="cpu", weights_only=False)
            net = SayNet(**ck["config"])
            net.load_state_dict(ck["state"])
        for k, v in score(net, dev, a.grammar).items():
            print(k, json.dumps(v))
        return
    if a.build or not a.pack or not Path(a.pack).exists():
        train = cached("train", lambda: load(a.train, a.limit, words, a.more, a.most))
        t0, met = time.time(), sorted({s.lang for s in train})
        print(f"{len(train)} sentences, {sum(len(s.tag) for s in train)} words", flush=True)
        batches = pack(train, a.batch, a.other_orders, a.times)
        print(f"{len(batches)} batches made in {time.time() - t0:.0f}s", flush=True)
        if a.pack:
            with gzip.open(a.pack, "wb", compresslevel=1) as f:         # mostly noughts: a small part of the size
                pickle.dump({"met": met, "n": len(batches)}, f, protocol=5)
                for b in batches:
                    pickle.dump({k: v.numpy() for k, v in b.items()}, f, protocol=4)
            return
    else:
        with gzip.open(a.pack, "rb") as f:
            head = pickle.load(f)
            met, batches = head["met"], [{k: torch.from_numpy(v).to(a.device) for k, v in pickle.load(f).items()} for _ in range(head["n"])]
        print(f"{len(batches)} batches", flush=True)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["state"])
    net.to(a.device).train()
    batches = [{k: v.to(a.device) for k, v in b.items()} for b in batches]          # all of it fits on the GPU: nothing is carried back and forth
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, betas=(0.9, 0.95))
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    rng, t0, step, best, worse, waited = random.Random(0), time.time(), 0, 0.0, 0, 0.0

    def measure(ep, loss):
        """Whether it is the best so far."""
        nonlocal best, waited
        t = time.time()
        cpu = SayNet(**config)
        cpu.load_state_dict({k: v.cpu() for k, v in net.state_dict().items()})
        got = score(cpu, dev)
        mean = float(np.mean([v["neighbours"] + v["form"] for k, v in got.items() if k in met])) / 2       # languages kept apart do not choose the net
        waited += time.time() - t
        print(f"pass {ep} step {step} {(time.time() - t0) / 60:.1f} min loss {loss:.3f} mean {mean:.4f} " + json.dumps(got), flush=True)
        if mean <= best:
            return False
        best = mean
        torch.save({"config": config, "state": cpu.state_dict()}, out / "best.pt")
        return True
    measure(0, 0.0)
    for ep in range(1, 10 ** 6):
        tot = torch.zeros((), device=a.device)
        for k in rng.sample(range(len(batches)), len(batches)):
            step += 1
            done = max((time.time() - t0) / 60 / a.minutes, step / a.steps if a.steps else 0)
            opt.param_groups[0]["lr"] = a.lr * min(1.0, step / 200) * max(1 - done, 0.02)
            loss = loss_of(net, batches[k], a.device)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += loss.detach()                # (asking for the number at every step would make the GPU wait)
            if done >= 1:
                break
        worse = 0 if measure(ep, float(tot) / len(batches)) else worse + 1
        if done >= 1 or worse >= a.patience:
            print(f"stopped: {'time is up' if done >= 1 else 'no better any more'}; {waited:.0f}s went into reading off", flush=True)
            return


if __name__ == "__main__":
    main()
