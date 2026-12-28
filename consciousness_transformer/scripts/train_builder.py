"""Train the mind that builds a draft (naomi.builder) on the step puzzles (scripts/steps.py), or on conversations where it has to say the whole reply (scripts/replies.py); the pack says which.

  python scripts/train_builder.py --pack FILE --out runs/X --minutes 20
  ... --unshown "by kind,which one"     these kinds are never shown: it has to find out by itself how to do them, from the answers alone
  ... --share 0.25                      so much of the practice is what it could do before (scripts/replies.py --beside), so that it is not lost
  python scripts/train_builder.py --pack FILE --watch runs/X/best.pt      puzzles and what it did, deed by deed

First the right deeds are shown. Then they are not: it does the puzzles by itself, trying things out, and learns from its own ways that ended in the right answer. What counts is how it does without help on 4 to 6 steps, with words never met.
Every deed depends only on what can be read at that moment, so they are learned one by one, in any order."""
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

from steps import KINDS, MEANING
from train_thinker import ROOT, batch, kinds_of
from train_walker import words_of
from naomi.builder import ADD, DEEDS, DOWN, FILL, JUMP, OPEN, WORK, Builder, Desk, Memory, act, begin, reply, tree
from naomi.direct import Direct, direct_space
from naomi.mind import RELATIONS
from naomi.thinker import NAMED, Space

NOT_HEARD = ("way", "side", "deed", "to", "slot")
SHOWN = ("WORK", "SAY", "UP", "DOWN", "JUMP", "TAKE", "FILL", "DONE", "FAIL", "", "ADD", "DROP")


def heard(d, ids):
    """The puzzles as a batch, no wider than the longest of them."""
    n = int((d["turn"][ids] >= 0).sum(1).max())
    return batch({k: v if k.startswith("say_") else v[:, :n] for k, v in d.items() if k not in NOT_HEARD}, ids)


def shown(m: Memory, deed, to) -> tuple:
    """The desk before every deed of the way that is shown, for all puzzles at once -> ([Desk], the desk at the end)"""
    d, out = begin(m), []
    for t in range(deed.shape[1]):
        if (deed[:, t] < 0).all():
            break
        out.append(d)
        d = act(m, d, deed[:, t].clamp(min=0), to[:, t])
    return out, d


def join(desks, which) -> Desk:
    """Some of the desks as one batch; ``which``: (number of the desk, which row of it)."""
    n = max(d.of.shape[1] for d in desks)
    wide = [Desk(*(F.pad(x, (0, n - x.shape[1]), value=-1) for x in (d.of, d.up, d.rel, d.how)), d.hand, d.at, d.last, d.been, d.said) for d in desks]
    t, i = which
    return Desk(**{f: torch.stack([getattr(d, f) for d in wide])[t, i] for f in Desk.__dataclass_fields__})


def pick(m: Memory, i) -> Memory:
    return Memory(**{f: getattr(m, f)[i] for f in Memory.__dataclass_fields__})


def rightly(m: Memory, d: Desk, b, slot) -> tuple:
    """``slot`` [B]: which piece of the draft the answer belongs in, where the question asks who, or its top for yes, no and I don't know. (The question is taken over node by node, in its order.)
    -> (the answer is in its place and nothing hangs below it [B], the draft was said)"""
    says, i = reply(m, d), torch.arange(len(slot), device=slot.device)
    want = torch.where(b.say_kind[:, 0] == NAMED, b.say_who[:, 0], 10 ** 6 + b.say_row[:, 0])
    under = ((d.up == slot[:, None]) & (d.how >= 0)).any(1)
    return (says[i, slot] == want) & ~under & d.said, d.said


def ended_well(m: Memory, end: Desk, b, d, ids) -> tuple:
    """-> (right [B], said [B]). A puzzle: the answer is in its place. A conversation: the whole reply is there, every word hanging on the right one as the right thing, and nothing else."""
    if "slot" in d:
        return rightly(m, end, b, d["slot"][ids].long())
    deed, to = d["deed"][ids].long(), d["to"][ids].long()
    _desks, goal = shown(m, deed, to)                       # the way that is shown ends in the right reply; how the mind came to it is all the same
    return (tree(m, end) == tree(m, goal)).all(1) & end.said & (deed[:, 0] >= 0), end.said


@torch.no_grad()
def score(net, d, talks, space, size=256, limit=300, most=0):
    """By itself, doing what seems best -> ({share right, both of a pair right, by kind and by steps}, right, deeds done)"""
    net.eval()
    if most and most < len(talks):                          # a short exam: some of each kind (they lie in turns, a pair at a time)
        d, talks = {k: v[:most] for k, v in d.items()}, talks[:most]
    rights, deeds = [], []
    for lo in range(0, len(d["row"]), size):
        b = heard(d, slice(lo, lo + size))
        m = net.remember(b, space)
        end, n, _s = net.go(m, limit)
        r, said = ended_well(m, end, b, d, slice(lo, lo + size))
        rights.append(r), deeds.append(torch.where(said, n, -1))
    net.train()
    r, t = torch.cat(rights).cpu().numpy(), torch.cat(deeds).cpu().numpy()
    both, by = r[::2] & r[1::2], defaultdict(list)
    old = []
    for x, i in zip(both, range(0, len(r), 2)):
        by[talks[i][0]].append(x)
        if talks[i][1]:
            by[f"{talks[i][1]} steps"].append(x)
        if talks[i][0] not in MEANING:
            old.append(x)
    return {"right": round(float(r.mean()), 3), "both": round(float(both.mean()), 3), **({"both, first four kinds": round(float(np.mean(old)), 3)} if "slot" in d else {}), "never says": round(float((t < 0).mean()), 3),
            **{k: round(float(np.mean(v)), 2) for k, v in sorted(by.items())}}, r, t


def space_of(pack, plain: bool, dev, other: bool = False) -> Space:
    """The meanings as the mind gets them; ``other``: those of the words that the puzzles are filled with exchanged at random."""
    kind, _rows, _wide = kinds_of(pack["axes"])
    s = Space.of(exchanged(pack) if other else pack["points"], pack["usual"], pack["meant"], dev, None, kind)
    if not plain:
        return s
    p, i = pack["plain"], np.arange(len(pack["points"]))
    if other:
        rng = np.random.default_rng(0)
        for rows in pack["filled"].values():
            i[rows] = rng.permutation(rows)
    return direct_space(s, *(torch.from_numpy(x.astype(np.float32)) for x in (p["place"][i], p["near"][i], p["within"][np.ix_(i, i)])))


def exchanged(pack, seed=0) -> list:
    """The points of the words that the puzzles are filled with, exchanged at random among words of the same sort: every word is still the same word wherever it stands, but it means something else."""
    rng, out = np.random.default_rng(seed), list(pack["points"])
    for rows in pack["filled"].values():
        for a, b in zip(rows, rng.permutation(rows)):
            out[a] = pack["points"][b]
    return out


class Course:
    """What is practised: a pack on the GPU, with its meanings."""

    def __init__(self, pack, plain: bool, dev, unshown: str = ""):
        """``pack``: a file, or what was in it"""
        if not isinstance(pack, dict):
            with gzip.open(pack, "rb") as f:
                pack = pickle.load(f)
        self.pack = pack
        to = (lambda d: {k: torch.from_numpy(v).to(dev) for k, v in d.items()})
        self.kinds, self.space = pack.get("kinds", KINDS), space_of(pack, plain, dev)
        self.train, self.tests = to(pack["train"]), {k: (to(v["numbers"]), v["talks"]) for k, v in pack["tests"].items()}
        never, which = {self.kinds.index(k) for k in unshown.split(",") if k}, torch.from_numpy(np.asarray(pack["train kinds"])).to(dev)
        self.helped = torch.nonzero(~torch.isin(which, torch.tensor(sorted(never), device=dev, dtype=which.dtype)))[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True), ap.add_argument("--out", default="runs/builder"), ap.add_argument("--minutes", type=float, default=20), ap.add_argument("--updates", type=int, default=0, help="stop after so many")
    ap.add_argument("--width", type=int, default=128, help="0 with --plain: as wide as a meaning"), ap.add_argument("--inner", type=int, default=0, help="how wide the layers are inside; twice the width if not said"), ap.add_argument("--batch", type=int, default=64, help="puzzles at once"), ap.add_argument("--deeds", type=int, default=512, help="deeds at once")
    ap.add_argument("--alone", type=float, default=0.5, help="the last part of the time, without any help"), ap.add_argument("--unshown", default="", help="kinds that are never shown, with commas between")
    ap.add_argument("--lr", type=float, default=1e-3), ap.add_argument("--every", type=float, default=2.0), ap.add_argument("--seed", type=int, default=0), ap.add_argument("--limit", type=int, default=300, help="deeds after which whoever scores it gives up on it"), ap.add_argument("--exam", type=int, default=280, help="so many puzzles of each test while it practises; all of them at the end")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"), ap.add_argument("--watch", default="")
    ap.add_argument("--share", type=float, default=0.25, help="how much of the practice is the pack that lies beside in the pack, if there is one"), ap.add_argument("--longest", type=float, default=3, help="without help it may take so many times as many deeds as the longest way that is shown")
    ap.add_argument("--plain", action="store_true", help="give it the meanings number by number (naomi.direct)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev, t0 = a.device, time.time()
    if a.watch:
        net = load(a.watch).to(dev)
        c = Course(a.pack, isinstance(net, Direct), dev)
        return watch(net, c.pack, c.space, dev)
    courses = [Course(a.pack, a.plain, dev, a.unshown)]
    if a.share and "beside" in courses[0].pack:
        courses.append(Course(courses[0].pack.pop("beside"), a.plain, dev))
    pack, space, train, tests = courses[0].pack, courses[0].space, courses[0].train, courses[0].tests
    kind, rows, wide = kinds_of(pack["axes"])
    net = (Direct(len(pack["plain"]["dims"]), a.width or len(pack["plain"]["dims"]), a.inner) if a.plain else Builder(rows, wide, int(kind.max()) + 1, a.width, a.inner)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"builder: {sum(p.numel() for p in net.parameters())} weights; {[(len(c.train['row']), len(c.helped)) for c in courses]} puzzles or talks, and how many of them are shown; ready after {time.time() - t0:.0f}s", flush=True)
    live = [p.data for p in net.parameters()]
    calm = [p.clone() for p in live]                        # the average over the last thousand updates or so is what is scored and kept

    def swap():
        for p, q in zip(live, calm):
            was = p.clone()
            p.copy_(q), q.copy_(was)
    t0, last, n, since, tot, best, stage = time.time(), time.time(), 0, 0, defaultdict(float), -1.0, "shown"
    chance = torch.Generator().manual_seed(a.seed)
    draw = torch.Generator(dev).manual_seed(a.seed)
    while True:
        done = max((time.time() - t0) / 60 / a.minutes, n / a.updates if a.updates else 0)
        for x in opt.param_groups:
            x["lr"] = a.lr * min(1.0, (n + 1) / 300) * max(0.03, 1 - done)
        alone = done >= 1 - a.alone
        turn = alone and stage == "shown"                   # how it stands at the end of the help; what is scored from then on starts anew
        now = courses[n > 0 and len(courses) > 1 and float(torch.rand((), generator=chance)) < a.share]
        train, space, helped = now.train, now.space, now.helped
        if alone:
            ids = torch.randint(len(train["row"]), (a.batch,), device=dev)
        else:
            ids = helped[torch.randint(len(helped), (a.batch,), device=dev)]
        b = heard(train, ids)
        m = net.remember(b, space)
        if alone:                                           # it tries by itself; what ended well is what it learns from
            longest = int(a.longest * train["deed"].shape[1])
            with torch.no_grad():
                end, took, story = net.go(m, longest, draw, keep=True)
                good, _said = ended_well(m, end, b, train, ids)
            tot["tried and right"] += good.float().mean()
            desks = [d for d, _x, _y in story]
            deed, where = torch.stack([x for _d, x, _y in story], 1), torch.stack([y for _d, _x, y in story], 1)
            real = good[:, None] & (torch.arange(deed.shape[1], device=dev)[None] < took[:, None])
        else:
            desks, _end = shown(m, train["deed"][ids].long(), train["to"][ids].long())
            deed, where = train["deed"][ids].long()[:, :len(desks)], train["to"][ids].long()[:, :len(desks)]
            real = deed >= 0
        at = torch.nonzero(real)
        if len(at):
            at = at[torch.randint(len(at), (a.deeds,), device=dev)]
            i, t = at[:, 0], at[:, 1]
            lp = net.of_deed(net.look(pick(m, i), join(desks, (t, i))), deed[i, t], where[i, t])
            loss = -lp.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)):
                opt.step()
            else:
                tot["left out"] += 1
            tot["loss"] += loss.detach()
        torch._foreach_lerp_(calm, live, max(1e-3, 1 / (n + 2)))
        n, since = n + 1, since + 1
        if turn or done >= 1 or (time.time() - last) / 60 >= a.every:
            swap()
            before = time.time()
            s = {k: score(net, d, talks, c.space, limit=a.limit, most=a.exam)[0] for c in courses for k, (d, talks) in c.tests.items()}
            t0 += time.time() - before                      # an exam is no practice
            print(f"update {n} {(time.time() - t0) / 60:.1f} min {stage} " + " ".join(f"{k} {float(v) / max(1, since):.3f}" for k, v in tot.items()) + " " + json.dumps(s), flush=True)
            tot, since, last, first = defaultdict(float), 0, time.time(), s[next(iter(tests))]["both"]         # kept by how it does on what it learns; the long ones choose nothing
            if turn or first >= best:
                best = first
                torch.save({"config": net.config, "state": {k: v.half().cpu() for k, v in net.state_dict().items()}, "args": vars(a), "score": s, "stage": stage}, out / ("best.pt" if stage == "alone" else "shown.pt"))
            swap()
            if turn:
                stage, best = "alone", -1.0
            if done >= 1:
                break
    end = {}
    for name in ("shown", "best"):
        if (out / f"{name}.pt").exists():
            net = load(out / f"{name}.pt").to(dev)
            end["with help" if name == "shown" else "without help"] = {k: score(net, d, talks, c.space, limit=a.limit, most=a.exam if name == "shown" else 0)[0] for c in courses for k, (d, talks) in c.tests.items()}
    train, space, few = courses[0].train, courses[0].space, slice(0, 1400)                                    # does it know by heart what it practised, or can it do it?
    end["on puzzles it practised"] = score(net, {k: v[few] for k, v in train.items()}, [(courses[0].kinds[k], 0) for k in pack["train kinds"][few]], space, limit=a.limit)[0]
    other = space_of(pack, a.plain, dev, other=True)
    end["without help, words meaning something else"] = {k: score(net, d, talks, other, limit=a.limit)[0] for k, (d, talks) in tests.items()}
    print("end", json.dumps(end), flush=True)
    if a.plain:                                             # by which numbers it has learned to compare
        w = F.softplus(net.count.detach().float()).cpu()
        w = w / w.mean(1, keepdim=True)
        for k in w:
            print("compares by", [f"{pack['plain']['dims'][i]} {float(k[i]):.1f}" for i in k.argsort(descending=True)[:10].tolist()], flush=True)
    (out / "score.json").write_text(json.dumps(end, indent=1))


def load(path) -> Builder:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net, state = (Direct if "dims" in ck["config"] else Builder)(**ck["config"]), {k: v.float() for k, v in ck["state"].items()}
    if len(state["deed.bias"]) < DEEDS:                     # from before it could put in and take away: it does not do so
        W = net.deed.in_features
        state["last.weight"], state["deed.weight"] = (torch.cat([state[k], torch.zeros(DEEDS - len(state[k]), W)]) for k in ("last.weight", "deed.weight"))
        state["deed.bias"] = F.pad(state["deed.bias"], (0, DEEDS - len(state["deed.bias"])), value=-1e4)
        state.update({k: torch.zeros_like(v) for k, v in net.state_dict().items() if k.startswith(("as_.", "new."))})
    gone = net.load_state_dict(state, strict=False)
    assert not gone.unexpected_keys and set(gone.missing_keys) <= {"stands"}, gone
    return net.eval()


def drawn(m, d, words) -> str:
    """The draft in one line."""
    of, up, how = (x[0].tolist() for x in (d.of, d.up, d.how))
    def one(i):
        below = [one(j) for j in range(len(up)) if up[j] == i and how[j] >= 0]
        return ("___" if of[i] < 0 else words[of[i]]) + ("?" if how[i] == 3 else "") + (f"({' '.join(below)})" if below else "")
    return " ".join(one(i) for i in range(len(up)) if up[i] < 0 and how[i] >= 0)


@torch.no_grad()
def watch(net, pack, space, dev, each: int = 1):
    met = defaultdict(int)
    for name, t in pack["tests"].items():
        d = {k: torch.from_numpy(v).to(dev) for k, v in t["numbers"].items()}
        for i, talk in enumerate(t["talks"]):
            if met[name, talk[0]] >= each:
                continue
            met[name, talk[0]] += 1
            b = heard(d, slice(i, i + 1))
            m, w = net.remember(b, space), t["words"][i] if "words" in t else words_of(talk)
            end, _n, story = net.go(m, 300, keep=True)
            ok = bool(ended_well(m, end, b, d, slice(i, i + 1))[0])
            print(f"[{talk[0]}{f', {talk[1]} steps' if talk[1] else ''}] {talk[2]}\n  {talk[3]} -> {drawn(m, end, w) if bool(end.said) else '(never said anything)'}   ({'right' if ok else 'should be ' + talk[4]})")
            line = []
            for x, deed, where in story:
                k, y = int(deed), int(where)
                line.append(SHOWN[k].lower() + (f" {w[y]}" if k in (DOWN, JUMP) else f" as {RELATIONS[y - 1].lower()}" if k == ADD and y else ""))
                if k == WORK:
                    line[-1] += " on " + ("the open piece" if int(x.how[0, y]) == OPEN else w[int(x.of[0, y])])
                after = act(m, x, deed, where)
                if int(after.hand) < 0 or bool(after.said):
                    print("   ", " > ".join(line), "  =>  ", drawn(m, after, w))
                    line = []


if __name__ == "__main__":
    main()
