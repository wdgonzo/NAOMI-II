"""Train a mind on the step puzzles (scripts/steps.py): the walker (naomi.walker), or what it has to be better than, on the same puzzles and for the same time.

  python scripts/train_walker.py --pack FILE --out runs/X --minutes 12 --mind walker --shown      the right way is shown at first, and no more for the last part (--alone)
  python scripts/train_walker.py --pack FILE --out runs/X --minutes 12 --mind walker              it is told the answer and nothing else
  ... --mind walker --scramble        control: which word hangs on which is drawn at random
  ... --mind transformer --layers 6   an ordinary transformer;  --mind transformer --layers 2 --loops 4   the same layers over and over
  ... --mind thinker                  the mind of 2026-12-26 without translation tables
  python scripts/train_walker.py --pack FILE --watch runs/X/best.pt       puzzles and the way that it took through each

It learns from questions of 1 to 3 steps. What counts is how it does on 4 to 6, with words never met."""
from __future__ import annotations

import argparse
import gzip
import json
import math
import pickle
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_thinker import ROOT, batch, kinds_of
from naomi.mind import RELATIONS
from naomi.thinker import Space, Thinker
from naomi.trees import TAGS
from naomi.walker import WAYS, Walker


class Transformer(nn.Module):
    """An ordinary transformer, given the same: every node as a token with what it means, what it is to what it hangs on, where it was said, and where that is on which it hangs. Things and people never met
    can be told apart by a mark drawn anew for every story. It says which node is the answer."""

    def __init__(self, rows, wide, kinds, width=128, layers=6, loops=1, heads=8, links=False):
        super().__init__()
        self.config, W = dict(rows=rows, wide=wide, kinds=kinds, width=width, layers=layers, loops=loops, heads=heads, links=links), width
        self.register_buffer("stands", torch.tensor(rows), persistent=False)
        self.point, self.loops = nn.Parameter(torch.randn(max(rows) + 1, W) * 0.05), loops
        self.rel, self.source, self.somebody, self.ask = nn.Embedding(len(RELATIONS) + 1, W), nn.Embedding(5, W), nn.Parameter(torch.randn(W) * 0.05), nn.Parameter(torch.randn(W) * 0.05)
        self.mark, self.place = nn.Linear(W, W), nn.Linear(3 * 32, W)
        self.layers = nn.ModuleList(nn.TransformerEncoderLayer(W, heads, 4 * W, 0.0, "gelu", batch_first=True, norm_first=True) for _ in range(layers))
        self.heads, self.strict = heads, nn.Parameter(torch.tensor(3.0))
        self.link = nn.Parameter(torch.zeros(heads, WAYS)) if links else None               # how much every head cares for each kind of link that the walker goes along
        self.norm, self.q, self.k = nn.LayerNorm(W), nn.Linear(W, W), nn.Linear(W, W)

    def forward(self, b, s, loops=None):
        B, N = b.row.shape
        dev, here = b.row.device, b.turn >= 0
        used = torch.zeros(len(s.size), dtype=torch.bool, device=dev)
        used[b.mix.flatten()] = True
        e = torch.nonzero(used[s.row])[:, 0]
        points = torch.zeros(len(s.size), self.point.shape[1], device=dev).index_add(0, s.row[e], self.point[self.stands[s.at[e]]] * s.value[e, None])
        who = torch.where(b.who >= 0, b.who, 200 + b.row.unique(return_inverse=True)[1])
        marks = torch.randn(B, int(who.max()) + 1, self.point.shape[1], device=dev)
        marks = marks.gather(1, who[..., None].expand(-1, -1, marks.shape[-1]))
        def wave(x):
            f = torch.exp(-math.log(200.0) * torch.arange(16, device=dev) / 16)
            return torch.cat([(x[..., None] * f).sin(), (x[..., None] * f).cos()], -1)
        n = torch.arange(N, device=dev).expand(B, N).float()
        x = points[b.mix] * (b.mix > 0)[..., None] + self.rel(b.rel) + self.source(b.source) + self.somebody * (b.who >= 0)[..., None] + self.mark(marks) + self.place(torch.cat([wave(n), wave(b.up.float()), wave(b.turn.clamp(max=40).float())], -1))
        x = torch.cat([self.ask.expand(B, 1, -1), x], 1)
        gone = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=dev), ~here], 1)
        how = dict(src_key_padding_mask=gone)
        if self.link is not None:
            to = F.pad(torch.einsum("hl,blxy->bhxy", self.link, Walker.links(b, s, self.strict)[0]), (1, 0, 1, 0))
            how = dict(src_mask=to.masked_fill(gone[:, None, None], -1e9).reshape(B * self.heads, N + 1, N + 1))
        for _ in range(loops or self.loops):
            for f in self.layers:
                x = f(x, **how)
        x = self.norm(x)
        return ((self.q(x[:, :1]) @ self.k(x[:, 1:]).transpose(1, 2))[:, 0] / x.shape[-1] ** 0.5).float().masked_fill(~here, -1e9).log_softmax(-1)

    def learn(self, b, s, loops=None):
        loss = -torch.logsumexp(self(b, s, loops).masked_fill(~Walker.rightly(b), -1e4), -1).mean()
        return loss, {"answer": loss.detach()}

    @torch.no_grad()
    def answers(self, b, s, loops=None):
        p = self(b, s, loops).exp()
        some = b.who >= 0
        same = torch.where(some[:, :, None] | some[:, None], (b.who[:, :, None] == b.who[:, None]) & some[:, :, None], b.row[:, :, None] == b.row[:, None])
        says = (p[:, None] @ same.float())[:, 0].argmax(-1)
        return Walker.rightly(b).gather(1, says[:, None])[:, 0], torch.zeros(len(p), dtype=torch.long, device=p.device), None, says


def scrambled(d: dict, seed: int = 0) -> dict:
    """What hangs on what drawn at random within every sentence; the words, their order and all else as they were."""
    rng, up, turn = np.random.default_rng(seed), d["up"].copy(), d["turn"]
    for u, t in zip(up, turn):
        for k in np.unique(t[t >= 0]):
            at = rng.permutation(np.flatnonzero(t == k))
            u[at[0]] = -1
            for i in range(1, len(at)):
                u[at[i]] = at[rng.integers(i)]
    return {**d, "up": up}


FIELDS, OTHERS = ("way", "side"), ("deed", "to", "slot")


def heard(d, ids):
    """The puzzles as a batch, no wider than the longest of them, and the way through each."""
    n = int((d["turn"][ids] >= 0).sum(1).max())
    return batch({k: v if k.startswith("say_") else v[:, :n] for k, v in d.items() if k not in FIELDS + OTHERS}, ids), torch.stack([d[f][ids].long() for f in FIELDS], 1)


@torch.no_grad()
def score(net, d, talks, space, size=200, **kw):
    """-> {share of puzzles right, both of a pair right, by kind and by steps}, right, steps taken"""
    net.eval()
    rights, steps = [], []
    for lo in range(0, len(d["row"]), size):
        b, _w = heard(d, slice(lo, lo + size))
        if isinstance(net, Thinker):
            _l, r, _m = net.learn(b, space, **{"steps": 6, **kw})
            t = torch.zeros_like(b.row[:, 0])
        else:
            r, t, _way, _says = net.answers(b, space, **kw)
        rights.append(r), steps.append(t)
    net.train()
    r, t = torch.cat(rights).cpu().numpy(), torch.cat(steps).cpu().numpy()
    both, by, long = r[::2] & r[1::2], defaultdict(list), defaultdict(list)
    for x, i in zip(both, range(0, len(r), 2)):
        by[talks[i][0]].append(x), by[f"{talks[i][1]} steps"].append(x), long[f"{talks[i][1]} steps"].extend(t[i:i + 2].tolist())
    return {"right": round(float(r.mean()), 3), "both": round(float(both.mean()), 3), "never stops": round(float((t < 0).mean()), 3), **{k: round(float(np.mean(v)), 2) for k, v in sorted(by.items())},
            "goes": {k: round(float(np.mean(v)), 1) for k, v in sorted(long.items())}}, r, t


def make_net(a, kind, rows, wide):
    if a.mind == "walker":
        return Walker(rows, wide, int(kind.max()) + 1, a.width, a.hands)
    if a.mind == "transformer":
        return Transformer(rows, wide, int(kind.max()) + 1, a.width, a.layers, a.loops, links=a.links)
    return Thinker(len(rows), len(TAGS), a.width, hands=4, rows=rows, kinds=int(kind.max()) + 1, wide=wide)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True), ap.add_argument("--out", default="runs/walker"), ap.add_argument("--minutes", type=float, default=12), ap.add_argument("--updates", type=int, default=0, help="stop after so many")
    ap.add_argument("--mind", choices=("walker", "transformer", "thinker"), default="walker"), ap.add_argument("--width", type=int, default=128), ap.add_argument("--hands", type=int, default=2)
    ap.add_argument("--layers", type=int, default=6), ap.add_argument("--loops", type=int, default=1), ap.add_argument("--links", action="store_true", help="the transformer is told of the same links as the walker")
    ap.add_argument("--shown", action="store_true", help="the right way is shown for the first part of the training"), ap.add_argument("--alone", type=float, default=0.3, help="the last part of the time, without any help"), ap.add_argument("--scramble", action="store_true")
    ap.add_argument("--batch", type=int, default=128), ap.add_argument("--lr", type=float, default=1e-3), ap.add_argument("--every", type=float, default=2.0), ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"), ap.add_argument("--watch", default="")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev, t0 = a.device, time.time()
    with gzip.open(a.pack, "rb") as f:
        pack = pickle.load(f)
    kind, rows, wide = kinds_of(pack["axes"])
    space = Space.of(pack["points"], pack["usual"], pack["meant"], dev, None, kind)
    if a.watch:
        return watch(a.watch, pack, space, dev)
    change = scrambled if a.scramble else (lambda d: d)
    to = (lambda d: {k: torch.from_numpy(v).to(dev) for k, v in change(d).items()})
    if a.shown:                                                                # where only the meaning leads on there is no way that could be shown
        ways = pack["train"]["way"][:, 1] >= 0
        pack["train"] = {k: v[ways] for k, v in pack["train"].items()}
    train, tests = to(pack["train"]), {k: (to(v["numbers"]), v["talks"]) for k, v in pack["tests"].items()}
    if a.shown and (a.scramble or a.mind != "walker"):
        raise SystemExit("the way is known only for the walker, through trees as they are")
    net = make_net(a, kind, rows, wide).to(dev)
    if dev != "cpu" and torch.cuda.is_bf16_supported(including_emulation=False):
        net.half = torch.bfloat16
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"{a.mind}: {sum(p.numel() for p in net.parameters())} weights; {len(train['row'])} puzzles; ready after {time.time() - t0:.0f}s", flush=True)
    long, wide_ = ((train[f] >= 0).sum(-1).cpu().numpy() for f in ("way", "turn"))
    long -= 1                                                                  # puzzles whose way is as long go together, and among them those of about as many words
    order, rng = np.lexsort((wide_, long)), random.Random(a.seed)
    live = [p.data for p in net.parameters()]
    calm = [p.clone() for p in live]                                           # the average over the last thousand updates or so is what is scored and kept

    def swap():
        for p, q in zip(live, calm):
            was = p.clone()
            p.copy_(q), q.copy_(was)
    size, t0, last, n, since, tot, odd, best = a.batch, time.time(), time.time(), 0, 0, defaultdict(float), 0, -1.0
    if a.mind == "thinker":
        size = max(8, a.batch // 4)
    while True:
        done = max((time.time() - t0) / 60 / a.minutes, n / a.updates if a.updates else 0)
        for x in opt.param_groups:
            x["lr"] = a.lr * min(1.0, (n + 1) / 300) * max(0.03, 1 - done)
        lo = rng.randrange(len(order) - size + 1)
        ids = torch.from_numpy(order[lo:lo + size].copy()).to(dev)
        b, way = heard(train, ids)
        if a.mind == "walker":
            shown = max(0.0, min(1.0, (1 - a.alone - done) / 0.1)) if a.shown else 0.0
            most = int(long[order[lo + size - 1]]) if a.shown else int(long.max())                  # told the answers only, it is not told either how long the way is
            loss, more = net.learn(b, space, most + rng.randint(1, 6), way, shown)
            more = dict(zip(("answer", "way"), more))
        elif a.mind == "transformer":
            loss, more = net.learn(b, space, rng.randint(1, 2 * a.loops) if a.loops > 1 else None)
        else:
            loss, _r, _m = net.learn(b, space, rng.randint(0, 8), on=rng.randint(1, 3))
            more = {"answer": loss.detach()}
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)):
            opt.step()
        else:
            odd += 1
        torch._foreach_lerp_(calm, live, max(1e-3, 1 / (n + 2)))
        n, since = n + 1, since + 1
        for k, v in more.items():
            tot[k] += v
        if done >= 1 or (time.time() - last) / 60 >= a.every:
            swap()
            s = {k: score(net, d, talks, space)[0] for k, (d, talks) in tests.items()}
            print(f"update {n} {(time.time() - t0) / 60:.1f} min left out {odd} " + " ".join(f"{k} {float(v) / since:.3f}" for k, v in tot.items()) + " " + json.dumps({k: {x: v[x] for x in ("right", "both", "goes")} for k, v in s.items()}), flush=True)
            tot, since, last, first = defaultdict(float), 0, time.time(), s["1 to 3 steps"]["both"]             # kept by how it does on what it learns; the long ones choose nothing
            if first >= best or done >= 1 and first >= best - 0.01:
                best = max(best, first)
                torch.save({"mind": a.mind, "config": net.config, "state": {k: v.half().cpu() for k, v in net.state_dict().items()}, "args": vars(a), "score": s}, out / "best.pt")
            swap()
            if done >= 1:
                break
    net = load(out / "best.pt").to(dev)
    end = {k: score(net, d, talks, space)[0] for k, (d, talks) in tests.items()}
    if a.mind == "transformer" and a.loops > 1:
        end["by loops"] = {t: {k: score(net, d, talks, space, loops=t)[0]["both"] for k, (d, talks) in tests.items()} for t in (1, 2, 4, 8, 16)}
    if a.mind == "thinker":
        end["by steps"] = {t: {k: score(net, d, talks, space, steps=t)[0]["both"] for k, (d, talks) in tests.items()} for t in (1, 3, 6, 12, 24)}
    print("end", json.dumps(end), flush=True)
    (out / "score.json").write_text(json.dumps(end, indent=1))


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = ck["config"]
    net = Walker(**c) if ck["mind"] == "walker" else Transformer(**c) if ck["mind"] == "transformer" else Thinker(len(c["rows"]), **c)
    missing = net.load_state_dict({k: v.float() for k, v in ck["state"].items()}, strict=False)
    assert not missing.unexpected_keys and set(missing.missing_keys) <= {"stands"}, missing
    return net.eval()


def words_of(talk) -> list:
    """The words of every node, in the order of the numbers: read again as they were made."""
    from naomi.tree import walk
    from train_thinker import read
    return [n.token for t in read(f"{talk[2]} {talk[3]}") for n, _d, _p in walk(t.root)] + ["(yes)", "(no)", "(I don't know)"]


def watch(path, pack, space, dev, each: int = 1):
    net, shown = load(path).to(dev), defaultdict(int)
    for name, t in pack["tests"].items():
        d = {k: torch.from_numpy(v).to(dev) for k, v in t["numbers"].items()}
        for i, talk in enumerate(t["talks"]):
            if shown[name, talk[0]] >= each:
                continue
            shown[name, talk[0]] += 1
            b, _w = heard(d, slice(i, i + 1))
            right, took, way, says = net.answers(b, space)
            w = words_of(talk)
            assert len(w) == int((b.turn >= 0).sum())
            print(f"[{talk[0]}, {talk[1]} steps] {talk[2]}\n  {talk[3]} -> {w[int(says)] if int(took) >= 0 else '(never stopped)'}   ({'right' if bool(right) else 'should be ' + talk[4]}; {int(took)} moves)"
                  + ("" if way is None else "\n  went: " + " > ".join(w[int(x[0, 0])] for x in way)))


if __name__ == "__main__":
    main()
