"""Do the eyes land on the right statements (src/naomi/eyes.py)? Only that is practised here, before the reply is made from what they find.

    python scripts/train_eyes.py --pack maker2.gz --out runs/eyes --minutes 20

Taught by which statements the right reply rests on (``repair.needed``): any that is still missing and that a link leads to is right, and when none is missing, that it is enough."""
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

import repair
from naomi.eyes import Eyes
from naomi.rethink import begin
from train_maker import heard
from train_rethink import Lessons


class Statements(Lessons):
    def goals_of(self, d, on_dev) -> dict:
        d, word = {k: np.asarray(v) for k, v in d.items()}, self.word.cpu().numpy()
        g = repair.goals(d, word)
        top, need, alike = repair.needed(d, word, g)
        dev = self.word.device
        return {"fine": g["fine"], "need": torch.from_numpy(need).to(dev), "alike": torch.from_numpy(alike).to(dev)}


def right(need, alike, found, can):
    """[B, G + 1] all that is right to do next, last that it is enough; [B] whether that can be said. ``need``, ``alike`` [B, G]: ``repair.needed``"""
    a = alike.clamp(min=0)
    there = torch.zeros_like(need, dtype=torch.long).scatter_reduce(1, a, (found & (alike >= 0)).long(), "amax") > 0      # whoever says the same will do
    miss = need & ~there
    good = can & (alike >= 0) & miss.gather(1, a)
    over = ~miss.any(1)
    return torch.cat([good, over[:, None]], 1), good.any(1) | over


def fitted(x, G, fill):
    return x[:, :G] if x.shape[1] >= G else F.pad(x, (0, G - x.shape[1]), value=fill)


@torch.no_grad()
def score(net, c, d, talks, most=0, size=128) -> tuple:
    """By themselves -> ({exactly: just what is needed was found; all there: and maybe more; first: the first one was right, where any was needed; ...}, [n] exactly)"""
    net.eval()
    if most and most < len(talks):
        d, talks = {k: v[:most] for k, v in d.items()}, talks[:most]
    goals, got = c.goals_of({k: v.cpu().numpy() for k, v in d.items()}, d), []
    for lo in range(0, len(talks), size):
        ids = torch.arange(lo, min(lo + size, len(talks)), device=c.word.device)
        g = begin(heard(d, ids), c.space, 1)
        G = g.up.shape[1]
        need, alike = fitted(goals["need"][ids], G, False), fitted(goals["alike"][ids], G, -1)
        found, story = net.go(net.scene(g, c.space.kinds))
        said = torch.zeros_like(need, dtype=torch.long).scatter_reduce(1, alike.clamp(min=0), (found & (alike >= 0)).long(), "amax") > 0
        first = story[0] if story else torch.full((len(ids),), -1, device=ids.device)
        hit = (first >= 0) & need.gather(1, alike.gather(1, first.clamp(min=0)[:, None]).clamp(min=0))[:, 0]
        got.append(torch.stack([(said == need).all(1), (said | ~need).all(1), hit, need.any(1), found.sum(1)], 1).float())
    net.train()
    x, fine = torch.cat(got).cpu().numpy(), goals["fine"]
    by = defaultdict(list)
    for k, t in enumerate(talks):
        if fine[k]:
            by[t[0]].append(x[k, 0])
    x = x[fine]
    out = {"exactly": x[:, 0].mean(), "all there": x[:, 1].mean(), "first": x[x[:, 3] > 0, 2].mean() if (x[:, 3] > 0).any() else 0.0, "statements": x[:, 4].mean()}
    return {**{k: round(float(v), 3) for k, v in out.items()}, "by kind": {k: round(float(np.mean(v)), 2) for k, v in sorted(by.items())}}, x[:, 0]


def load(path, dev="cpu") -> Eyes:
    d = torch.load(path, map_location=dev, weights_only=True)
    net = Eyes(**d["config"]).to(dev)
    net.load_state_dict(d["state"])
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack"), ap.add_argument("--out", default="runs/eyes"), ap.add_argument("--minutes", type=float, default=20), ap.add_argument("--updates", type=int, default=0)
    ap.add_argument("--width", type=int, default=160), ap.add_argument("--batch", type=int, default=64), ap.add_argument("--lr", type=float, default=1e-3), ap.add_argument("--few", type=int, default=0)
    ap.add_argument("--share", type=float, default=0.35, help="puzzles among the talks"), ap.add_argument("--slip", type=float, default=0.15, help="how often they are led to a statement that is not needed, to learn to go on from there")
    ap.add_argument("--every", type=float, default=4), ap.add_argument("--exam", type=int, default=280), ap.add_argument("--patience", type=int, default=3, help="stops after so many exams that are no better"), ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    out, dev, t0 = Path(a.out), torch.device(a.device), time.time()
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    pack = pickle.load(gzip.open(a.pack, "rb"))
    beside = pack.pop("beside", None)
    courses = [Statements(pack, dev, None, a.few)]
    if beside:
        courses.append(Statements(beside, dev, courses[0].space.near, a.few))
    net = Eyes(courses[0].space.at.shape[1], a.width).to(dev)
    print(f"eyes: {sum(p.numel() for p in net.parameters())} weights; {[len(c.order) for c in courses]} talks and puzzles; ready after {time.time() - t0:.0f}s", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    live = [p.detach() for p in net.parameters()]
    calm = [p.clone() for p in live]                            # the weights, averaged over the last while
    chance = torch.Generator().manual_seed(0)
    n = since = worse = 0
    best, total, last, t0, done = -1.0, torch.zeros((), device=dev), time.time(), time.time(), 0.0

    def exam(most):
        return {k: score(net, c, d, talks, most)[0] for c in courses for k, (d, talks) in c.tests.items()}
    while done < 1:
        done = max((time.time() - t0) / 60 / a.minutes, n / a.updates if a.updates else 0)
        c = courses[int(len(courses) > 1 and float(torch.rand((), generator=chance)) < a.share)]
        ids = c.some(a.batch)
        g = begin(heard(c.train, ids), c.space, 1)
        G = g.up.shape[1]
        need, alike = fitted(c.goals["need"][ids], G, False), fitted(c.goals["alike"][ids], G, -1)
        s = net.scene(g, c.space.kinds)
        found, loss, parts = torch.zeros(len(ids), G, dtype=torch.bool, device=dev), 0.0, 0
        on = torch.ones(len(ids), dtype=torch.bool, device=dev)
        for _ in range(8):                                      # one after the other, as they would go by themselves
            lp, can = net(s, found), net.can(s, found)
            good, known = right(need, alike, found, can)
            use = known & on
            if use.any():
                loss, parts = loss - (lp.masked_fill(~good, -1e4).logsumexp(1) * use).sum() / use.sum(), parts + 1
            with torch.no_grad():
                led = (good[:, :-1] * torch.rand(good[:, :-1].shape, device=dev)).argmax(1)
                wild = (can * torch.rand(can.shape, device=dev)).argmax(1)
                off = (torch.rand(len(ids), device=dev) < a.slip) & can.any(1)
                on = on & (good[:, :-1].any(1) | off)           # who has enough is done
                to = torch.where(off, wild, led)
                found = found | F.one_hot(to, G).bool() & on[:, None]
            if not on.any():
                break
        for x in opt.param_groups:
            x["lr"] = a.lr * min(1.0, (n + 1) / 200) * max(0.03, 1 - done)
        opt.zero_grad(set_to_none=True)
        (loss / max(parts, 1)).backward()
        if torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)):
            opt.step()
        torch._foreach_lerp_(calm, live, max(2e-3, 1 / (n + 2)))
        total, since, n = total + loss.detach() / max(parts, 1), since + 1, n + 1
        if done >= 1 or (time.time() - last) / 60 >= a.every:
            keep = [p.clone() for p in live]
            torch._foreach_copy_(live, calm)
            got = exam(a.exam)
            first = float(np.mean([v["exactly"] for v in got.values()]))
            better = first > best + 0.002
            if first >= best:
                best = first
                torch.save({"config": net.config, "state": net.state_dict(), "score": got}, out / "best.pt")
            print(f"update {n} {(time.time() - t0) / 60:.1f} min {torch.cuda.max_memory_allocated() / 1e9 if dev.type == 'cuda' else 0:.1f} GB loss {float(total) / since:.3f} {json.dumps(got)}", flush=True)
            torch._foreach_copy_(live, keep)
            total, since, last, worse = torch.zeros((), device=dev), 0, time.time(), 0 if better else worse + 1
            if worse >= a.patience:
                print("no better any more", flush=True)
                break
    net = load(out / "best.pt", dev)
    end = {"by themselves": exam(0)}
    shown = {}
    for c in courses:                                           # is it the meanings that lead them? the same talks, all words meaning something else
        s, c.space = c.space, c.exchanged(dev)
        shown.update({k: score(net, c, d, talks, 0)[0]["exactly"] for k, (d, talks) in c.tests.items()})
        c.space = s
    end["words meaning something else, exactly"] = shown
    json.dump(end, open(out / "score.json", "w"), indent=1)
    print(json.dumps(end), flush=True)


if __name__ == "__main__":
    main()
