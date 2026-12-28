"""Train the mind that writes meanings of its own (naomi.maker) on conversations with whole replies, and on the puzzles that lie beside them in the pack (scripts/replies.py).

  python scripts/train_maker.py --pack FILE --out runs/X --minutes 40
  python scripts/train_maker.py --pack FILE --watch runs/X/best.pt      conversations, what it did deed by deed, and what the decoder says

It tries by itself, going on from its own points. What came out right it learns from as it did it; where it did not, a right way is shown, deed by deed, with the points that it should write. So the help goes away by itself, for each kind of question
when it can do it (and comes back if it forgets). How often it tries at all goes by how often that ends well. Every score is without any help. What is right is told by the decoder's
words: every piece is said by the nearest of all 90,000 words, and the whole reply has to come out."""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_thinker import ROOT, batch
from naomi.builder import DOWN, JUMP
from naomi.maker import ADD, NOBODY, NOTHING, WRITE, Desk, Maker, Meanings, Memory, act, begin, tree, wider
from naomi.mind import RELATIONS

SHOWN = ("WORK", "SAY", "UP", "DOWN", "JUMP", "TAKE", "WRITE", "DONE", "FAIL", "", "ADD", "DROP", "NAME")
SHARP, OTHERS = 40.0, 4096          # how sharply a point has to be nearer to its word than to others; and so many others, drawn anew each time, beside all that the practice says


def heard(d, ids):
    """The talks as a batch, no wider than the longest of them."""
    n = max(1, int((d["turn"][ids] >= 0).sum(1).max()))
    return batch({k: v[:, :n] for k, v in d.items() if k not in ("deed", "to")}, ids)


def shown(m: Memory, s: Meanings, deed, to, blur: float = 0.0) -> tuple:
    """The desk before every deed of the way that is shown -> ([Desk], the desk at the end). ``blur``: how far off the points are that it is given to go on from, as its own will be."""
    d, out = begin(m), []
    for t in range(deed.shape[1]):
        if (deed[:, t] < 0).all():
            break
        out.append(d)
        made = s.at[to[:, t].clamp(min=0)]
        if blur:
            e = torch.randn_like(made)
            made = made + e / e.norm(dim=-1, keepdim=True) * blur * torch.rand(len(made), 1, device=made.device)
        d = act(m, d, torch.where(deed[:, t] < 0, NOTHING, deed[:, t]), to[:, t], made)
    return out, d


def join(desks, which) -> Desk:
    """Some of the desks as one batch; ``which``: (number of the desk, which row of it)."""
    n = max(d.how.shape[1] for d in desks)
    desks, (t, i) = [wider(d, n - d.how.shape[1]) for d in desks], which
    return Desk(**{f: torch.stack([getattr(d, f) for d in desks])[t, i] for f in Desk.__dataclass_fields__})


def pick(m: Memory, i) -> Memory:
    return Memory(**{f: getattr(m, f)[i] for f in Memory.__dataclass_fields__})


def goal_of(m, s, d, ids) -> torch.Tensor:
    return tree(shown(m, s, d["deed"][ids].long(), d["to"][ids].long())[1], s.near)


def written(made, aim, s: Meanings, said) -> torch.Tensor:
    """[n] how far the points it made are from being nearest to the right word: among all that the practice says, and others in the same form."""
    K, big = s.basic, s.near.big
    some = big[torch.randint(len(big), (OTHERS,), device=made.device)].float()
    far = (lambda a, b: (a ** 2).sum(1)[:, None] + (b ** 2).sum(1) - 2 * a @ b.T)
    right = ((made - aim) ** 2).sum(1)
    words, others = far(made, said), far(made[:, K:], some) + ((made[:, :K] - aim[:, :K]) ** 2).sum(1, keepdim=True)
    words = words.masked_fill(far(aim, said) < 1e-3, 1e4)                                     # the same point under another number
    others = others.masked_fill(far(aim[:, K:], some) < 1e-3, 1e4)
    return F.cross_entropy(-SHARP * torch.cat([right[:, None], words, others], 1), torch.zeros(len(made), dtype=torch.long, device=made.device), reduction="none") + right


def meanings(plain: dict, dev) -> Meanings:
    w = plain["words"]
    return Meanings.of(plain["place"], plain["basic"], plain["kinds"], w["big"], w["forms"], w["small"], dev)


class Course:
    """What is practised, on the GPU, with its meanings."""

    def __init__(self, pack: dict, dev, near=None):
        to = (lambda d: {k: torch.from_numpy(v).to(dev) for k, v in d.items()})
        self.pack, self.kinds, self.space = pack, pack["kinds"], meanings(pack["plain"], dev)
        if near is not None:
            self.space.near = near
        self.order = torch.from_numpy(np.argsort((pack["train"]["turn"] >= 0).sum(1), kind="stable")).to(dev)
        self.train, self.tests, self.said = to(pack["train"]), {k: (to(v["numbers"]), v["talks"]) for k, v in pack["tests"].items() if len(v["talks"])}, self.space.at[torch.from_numpy(pack["said"]).to(dev)]

    def some(self, n: int) -> torch.Tensor:
        """Talks at random, of about the same length: nothing is worked out for empty places."""
        N = len(self.order)
        wide = min(N, 16 * n)
        lo = int(torch.randint(N - wide + 1, ())) if N > wide else 0
        return self.order[lo + torch.randint(wide, (n,), device=self.order.device)]

    def exchanged(self, dev) -> Meanings:
        """The meanings of the words that fill the sentences, exchanged at random among words of the same sort: every word is still the same word wherever it stands, but means something else."""
        rng, at = np.random.default_rng(0), self.space.at.clone()
        for pairs in self.pack["filled"].values():
            a = np.array(sorted({m: r for m, r in pairs}.items()))
            p = rng.permutation(len(a))
            for k in (1, 0):
                at[torch.from_numpy(a[:, k]).to(dev)] = self.space.at[torch.from_numpy(a[p, k]).to(dev)]
        return Meanings(at, self.space.basic, self.space.kinds, self.space.near)


@torch.no_grad()
def score(net, d, talks, s, size=256, limit=120, most=0):
    """By itself, doing what seems best -> ({share right, both of a pair right, by kind}, right, deeds done)"""
    net.eval()
    if most and most < len(talks):
        d, talks = {k: v[:most] for k, v in d.items()}, talks[:most]
    rights, deeds = [], []
    for lo in range(0, len(d["row"]), size):
        ids = slice(lo, lo + size)
        m = net.remember(heard(d, ids), s)
        end, n, _s = net.go(m, limit, s.kinds)
        rights.append((tree(end, s.near) == goal_of(m, s, d, ids)).all(1) & end.said & (d["deed"][ids][:, 0] >= 0)), deeds.append(torch.where(end.said, n, -1))
    net.train()
    r, t = torch.cat(rights).cpu().numpy(), torch.cat(deeds).cpu().numpy()
    both, by = r[::2] & r[1::2], defaultdict(list)
    for x, i in zip(both, range(0, len(r), 2)):
        by[talks[i][0]].append(x)
    return {"right": round(float(r.mean()), 3), "both": round(float(both.mean()), 3), "never says": round(float((t < 0).mean()), 3), **({k: round(float(np.mean(v)), 2) for k, v in sorted(by.items())} if len(by) > 1 else {})}, r, t


def load(path) -> Maker:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = Maker(**ck["config"])
    net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True), ap.add_argument("--out", default="runs/maker"), ap.add_argument("--minutes", type=float, default=40), ap.add_argument("--updates", type=int, default=0, help="stop after so many")
    ap.add_argument("--width", type=int, default=128), ap.add_argument("--inner", type=int, default=0, help="how wide the layers are inside; twice the width if not said"), ap.add_argument("--batch", type=int, default=64), ap.add_argument("--deeds", type=int, default=512, help="deeds at once")
    ap.add_argument("--least", type=float, default=0.05, help="so often it tries by itself at least"), ap.add_argument("--share", type=float, default=0.25, help="how much of the practice is puzzles"), ap.add_argument("--blur", type=float, default=0.5), ap.add_argument("--again", type=int, default=3, help="so often it learns from the same ways, each time at other places"), ap.add_argument("--points", type=float, default=0.5, help="how much it counts to write the right point, beside doing the right deed")
    ap.add_argument("--lr", type=float, default=1e-3), ap.add_argument("--every", type=float, default=6.0), ap.add_argument("--seed", type=int, default=0), ap.add_argument("--limit", type=int, default=120, help="deeds after which whoever scores it gives up on it")
    ap.add_argument("--longest", type=float, default=0.8, help="without help it may take so many times as many deeds as the longest way that is shown"), ap.add_argument("--exam", type=int, default=280), ap.add_argument("--patience", type=int, default=5, help="so many exams without a better one, and it stops")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"), ap.add_argument("--watch", default="")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev, t0 = a.device, time.time()
    with gzip.open(a.pack, "rb") as f:
        pack = pickle.load(f)
    courses = [Course(pack, dev)]
    if a.watch:
        return watch(load(a.watch).to(dev), courses[0], dev)
    if a.share and "beside" in pack:
        courses.append(Course(pack.pop("beside"), dev, courses[0].space.near))
    net = Maker(len(pack["plain"]["dims"]), pack["plain"]["basic"], a.width, a.inner).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"maker: {sum(p.numel() for p in net.parameters())} weights; {[len(c.train['row']) for c in courses]} talks and puzzles; {len(courses[0].space.near.big)} words to say things by; ready after {time.time() - t0:.0f}s", flush=True)
    live = [p.data for p in net.parameters()]
    calm = [p.clone() for p in live]                        # the average over the last thousand updates or so is what is scored and kept

    def swap():
        for p, q in zip(live, calm):
            was = p.clone()
            p.copy_(q), q.copy_(was)
    t0, last, n, since, tot, best, worse = time.time(), time.time(), 0, 0, defaultdict(float), -1.0, 0
    chance, draw = torch.Generator().manual_seed(a.seed), torch.Generator(dev).manual_seed(a.seed)
    able = [0.0] * len(courses)                             # how often what it tries ends well, lately
    exam = (lambda most: {k: score(net, d, talks, c.space, limit=a.limit, most=most)[0] for c in courses for k, (d, talks) in c.tests.items()})
    while True:
        done = max((time.time() - t0) / 60 / a.minutes, n / a.updates if a.updates else 0)
        for x in opt.param_groups:
            x["lr"] = a.lr * min(1.0, (n + 1) / 300) * max(0.03, 1 - done)
        k = int(n > 0 and len(courses) > 1 and float(torch.rand((), generator=chance)) < a.share)
        c = courses[k]
        s, d, ids = c.space, c.train, c.some(a.batch)
        b = heard(d, ids)
        m = net.remember(b, s)
        deed, where = d["deed"][ids].long(), d["to"][ids].long()
        desks, _end = shown(m, s, deed, where, a.blur)
        deed, where = deed[:, :len(desks)], where[:, :len(desks)]
        real, own = deed >= 0, 0
        if float(torch.rand((), generator=chance)) < max(a.least, able[k]):
            with torch.no_grad():
                got, took, story = net.go(m, int(a.longest * d["deed"].shape[1]), s.kinds, draw, keep=True)
                good = (tree(got, s.near) == goal_of(m, s, d, ids)).all(1) & got.said
            able[k] += 0.1 * (float(good.float().mean()) - able[k])
            own = len(story)                                # its own ways where they were right, and the shown ones where not
            mine = good[:, None] & (torch.arange(own, device=dev)[None] < took[:, None])
            desks, points_made = [x[0] for x in story] + desks, torch.stack([x[3] for x in story], 1)
            deed, where = torch.cat([torch.stack([x[1] for x in story], 1), deed], 1), torch.cat([torch.stack([x[2] for x in story], 1), where], 1)
            real = torch.cat([mine, real & ~good[:, None]], 1)
        at = torch.nonzero(real)
        big = torch.stack([(x.how >= 0).sum(1) for x in desks], 1)
        for again in range(a.again):                        # to go the ways takes long: each is learned from more than once, at other places
            if again:
                m = net.remember(b, s)
            i, t = at[torch.randint(len(at), (a.deeds,), device=dev)].T
            few = big[i, t].argsort()                       # small drafts and large ones apart, so that nothing is worked out for empty pieces
            i, t, whole, parts = i[few], t[few], int((deed[i, t] == WRITE).sum()), []
            for j in torch.arange(a.deeds, device=dev).chunk(3):
                i_, t_ = i[j], t[j]
                o = net.look(pick(m, i_), join(desks, (t_, i_)), s.kinds)
                one = -net.of_deed(o, deed[i_, t_], where[i_, t_]).sum() / a.deeds
                tot["deeds"] += one.detach() / a.again
                w = torch.nonzero(deed[i_, t_] == WRITE)[:, 0]
                if len(w):                                  # towards the word that was right; in its own ways: the one that its own point was said by
                    x, y = i_[w], t_[w]
                    aim = s.at[where[x, y].clamp(min=0)]
                    if own:
                        z = y < own
                        aim[z] = s.near(points_made[x[z], y[z]])[2]
                    more = written(o.made[w].float(), aim, s, c.said).sum() / whole
                    tot["points"] += more.detach() / a.again
                    one = one + a.points * more
                parts.append(one)
            opt.zero_grad(set_to_none=True)
            sum(parts).backward()
            if torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)):
                opt.step()
            else:
                tot["left out"] += 1
            torch._foreach_lerp_(calm, live, max(1e-3, 1 / (n + 2)))
            n += 1
        since += 1
        if done >= 1 or (time.time() - last) / 60 >= a.every:
            swap()
            before = time.time()
            got = exam(a.exam)
            t0 += time.time() - before                      # an exam is no practice
            mem = f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB " if dev != "cpu" else ""
            print(f"update {n} {(time.time() - t0) / 60:.1f} min {mem}ends well {[round(x, 2) for x in able]} " + " ".join(f"{k} {float(v) / max(1, since):.3f}" for k, v in tot.items()) + " " + json.dumps(got), flush=True)
            tot, since, last, first = defaultdict(float), 0, time.time(), got["new words"]["both"]         # kept by this; nothing else chooses
            worse = 0 if first > best else worse + (first > 0)      # as long as it can do nothing at all it has only begun
            if first >= best:
                best = first
                torch.save({"config": net.config, "state": {k: v.half().cpu() for k, v in net.state_dict().items()}, "args": vars(a), "score": got}, out / "best.pt")
            swap()
            if done >= 1 or worse >= a.patience:
                break
    end = {}
    net = load(out / "best.pt").to(dev)
    end["without help"] = exam(0)
    few, c = slice(0, 1400), courses[0]                     # does it know by heart what it practised, or can it do it?
    end["on talks it practised"] = score(net, {k: v[few] for k, v in c.train.items()}, [(c.kinds[k], 0) for k in pack["train kinds"][few]], c.space, limit=a.limit)[0]
    other = c.exchanged(dev)
    end["without help, words meaning something else"] = {k: score(net, d, talks, other, limit=a.limit)[0] for k, (d, talks) in c.tests.items()}
    print("end", json.dumps(end), flush=True)
    (out / "score.json").write_text(json.dumps(end, indent=1))


@torch.no_grad()
def watch(net, c: Course, dev, each: int = 2):
    from naomi.maker import says
    s, words = c.space, c.pack["plain"]["words"]
    from naomi.blend import sayable
    called = sayable("en").called

    def word(k, names):
        F_, V = len(s.near.forms), len(s.near.big)
        if k >= NOBODY:
            return names.get(k - NOBODY, "somebody")
        sense = words["senses"][k // F_] if k < V * F_ else words["small senses"][k - V * F_]
        return max(called.get(sense) or [("?", "", 0)], key=lambda x: x[2])[0] if k >= 0 else "___"
    for name, t in c.pack["tests"].items():
        met, d = defaultdict(int), {k: torch.from_numpy(v).to(dev) for k, v in t["numbers"].items()}
        for i, talk in enumerate(t["talks"]):
            if met[talk[0]] >= each:
                continue
            met[talk[0]] += 1
            b = heard(d, slice(i, i + 1))
            m, view = net.remember(b, s), t["words"][i] if "words" in t else [str(k) for k in range(b.row.shape[1])]
            names = {int(w): view[k] for k, w in enumerate(b.who[0].tolist()) if w >= 0}
            end, _n, story = net.go(m, 120, s.kinds, keep=True)

            def drawn(x):
                say, up, how = says(x, s.near)[0].tolist(), x.up[0].tolist(), x.how[0].tolist()
                one = (lambda j: word(say[j], names) + (lambda k: f"({' '.join(map(one, k))})" if k else "")([k for k in range(len(up)) if up[k] == j and how[k] >= 0]))
                return " ".join(one(j) for j in range(len(up)) if up[j] < 0 and how[j] >= 0)
            ok = bool((tree(end, s.near) == goal_of(m, s, d, slice(i, i + 1))).all(1) & end.said)
            print(f"[{name}, {talk[0]}] {talk[2]}\n  {talk[3]} -> {drawn(end) if bool(end.said) else '(never said anything)'}   ({'right' if ok else 'should be ' + talk[4]})")
            line = []
            for x, deed, where, made in story:
                k, y = int(deed), int(where)
                line.append(SHOWN[k].lower() + (f" {view[y]}" if k in (DOWN, JUMP) else f" as {RELATIONS[y - 1].lower()}" if k == ADD and y else f" {word(int(s.near(made)[0]), names)}" if k == WRITE else ""))
                if int(act(m, x, deed, where, made).hand) < 0:
                    print("   ", " > ".join(line))
                    line = []


if __name__ == "__main__":
    main()
