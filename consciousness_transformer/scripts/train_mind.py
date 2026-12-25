"""Train the mind (naomi.mind) on puzzle worlds (scripts/puzzles.py), by right answers only.

  python scripts/train_mind.py --out runs/loop_X --minutes 60
  python scripts/train_mind.py --score runs/loop_X/best.pt

Tests kept apart from training: words it never met, longer stories and chains than in training, the story taken away or exchanged
for another, one step instead of many, a dimension scrambled, and the same puzzles in Spanish words' points.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import pickle
import random
import sys
import time
import warnings
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")

from naomi.mind import Batch, Grapher, Mind, Out, answers_of, function_axes, worth_of  # noqa: E402
from naomi.reader import _sense_space  # noqa: E402
import puzzles as P  # noqa: E402
from puzzles import MAYBE, NO, SHOWN, UNKNOWN, YES, Puzzle  # noqa: E402

EASY = dict(size=(1, 1), worlds=(1, 1))
USUAL = dict(size=(1, 4), worlds=(1, 3), deep=0.4, untold=0.06)
LONG = dict(size=(5, 7), worlds=(2, 4), deep=0.5)
DEEP = [dict(size=(n, n), worlds=(1, 2), only=w, deep=1.0) for n in (2, 4, 6, 8) for w in ("order", "rules", "deeds")]          # chains of a set length; 6 and 8 longer than any in training

SIZES = dict(EASY=EASY, USUAL=USUAL, LONG=LONG, DEEP=DEEP)


def use(module: str) -> None:
    """The worlds of another file (scripts/sums.py): how it makes, reads and grades them."""
    global P, EASY, USUAL, LONG, DEEP
    P = importlib.import_module(module)
    EASY, USUAL, LONG, DEEP = (getattr(P, k, v) for k, v in SIZES.items())


class Maker:
    def __init__(self, usvs, lang="en"):
        self.read, self.graph, self.words = P.ReadPuzzles(lang), Grapher(usvs, answers_of(lang)), {p: P.Words(p, lang) for p in ("train", "new")}

    def graph_of(self, p: Puzzle, story=None):
        g = self.graph([self.read(s) for s in (p.story if story is None else story)], self.read(p.question))
        g.how = p.how
        if p.what:
            want = {w.lower() for w in p.what}
            g.what = np.array([w in want and not q for w, q in zip(g.words, g.asked)])
            if not g.what.any():
                g.what = None
        return g

    def many(self, n, seed, part="train", **kw):
        """Every answer to a form of question about as often as the others: else the form alone would tell what to bet on."""
        rng, out = random.Random(seed), []
        had, met = defaultdict(Counter), defaultdict(set)
        while len(out) < n:
            p = P.make(rng, self.words[part], **kw)
            form = getattr(p.question, "frame", p.kind)
            met[form].add(p.how)
            if had[form][p.how] > min(had[form][h] for h in met[form]):
                continue
            try:
                g = self.graph_of(p)
            except KeyError:
                continue
            if self.read.closed and len(self.graph.points.idx) > self.known:
                continue                    # a copy may not add points: the others would not know them
            if p.what and g.what is None or len(g.words) > 260:         # the encoder lost the word asked for, or too long to batch
                continue
            had[form][p.how] += 1
            out.append((p, g))
        return out


def told(path, graph, each, seed=0):
    """Questions about real stories (scripts/stories.py --read): ({panel: [(what kind, graph)]} from the stories kept apart, [graph] to train on)."""
    from types import SimpleNamespace
    from stories import Stories
    got = pickle.load(open(path, "rb"))
    test, train, pick = {}, [], []
    for part, stories in got.items():
        s, rng = Stories(stories, graph, YES, UNKNOWN), random.Random(seed + 7)
        for k, st in enumerate(s.stories):  # story by story, so that a part of the questions is a part of the stories
            for kind in ("people", "hidden", "whole"):
                got_ = s.people(rng, st) if kind == "people" else s.whole(st) if kind == "whole" else s.hidden(rng, st, each if part == "train" else 2)
                for g, _q, w in got_:
                    item = SimpleNamespace(kind=kind, how=g.how, what=tuple(w) if g.what is not None else ()), g
                    if part != "train":
                        test.setdefault(kind if part == "dev" else f"{kind} {part}", []).append(item)
                    elif k % 20 == 0:           # one story in twenty is only for choosing which model to keep
                        pick.append(item)
                    else:
                        train.append(g)
    test["pick stories"] = pick
    return test, train


def marked(path, graph):
    """Paragraphs in which people marked how each word is to be read (scripts/marked.py --read train): to learn choosing from, nothing is asked."""
    from marked import graphs
    out = [g for docs in pickle.load(open(path, "rb"))["train"].values() for _d, g, _c in graphs(docs, graph)]
    for g in out:
        g.how = -1
    return out


MAKER = None


def fresh(job):
    """One helper's share of new puzzles."""
    n, seed, kw, no_story = job
    items = MAKER.many(n, seed, **kw)
    return [MAKER.graph_of(p, []) if no_story else g for p, g in items]


def right(m, o, b):
    """Per puzzle: (both parts of the answer right, by what it holds to be so; the word right wherever one is right and whatever it says of it, steps)"""
    how, _p, what, stop = m.answers(o, believed=True)
    word = what.argmax(-1)
    asks, hit = b.what.any(-1), b.what[torch.arange(len(word), device=word.device), word]
    return ((how == b.how) & (~asks | hit)).cpu(), hit[asks].cpu(), stop.cpu()


@torch.no_grad()
def score(m, items, points, steps, answers, write=True, size=32, device="cpu"):
    m.eval()
    got, words, stops, by = [], [], [], defaultdict(list)
    for lo in range(0, len(items), size):
        part = items[lo:lo + size]
        b = Batch([g for _p, g in part], points, device)
        r, hit, st = right(m, m(b, steps, answers, write), b)
        got += r.tolist()
        words += hit.tolist()
        stops += st.tolist()
        for (p, _g), x in zip(part, r.tolist()):
            by[p.kind].append(x)
            by[SHOWN[p.how] + ("+word" if p.what else "")].append(x)
    return {"right": round(float(np.mean(got)), 3), "word": round(float(np.mean(words or [0])), 3), "steps": round(float(np.mean(stops)) + 1, 1), **{k: round(float(np.mean(v)), 2) for k, v in sorted(by.items())}}


def chosen(s):
    """What decides which model is kept: puzzles and stories that are neither trained on nor reported. In stories it is the word it points at:
    one that has learned how rarely it is right says that it does not know, and by ``right`` would do best by always saying so."""
    got = [s[k][by] for k, by in (("pick", "right"), ("pick stories", "word")) if k in s]
    return sum(got) / len(got)


ROOM = 3.5e6                    # pairs of words in one batch: what a T4 holds


def batches(items, rng, size):
    """Stories of about the same length together, long ones fewer at once: every word looks at every other."""
    out = [[]]
    for i in sorted(range(len(items)), key=lambda i: (len(items[i].words) // 4, rng.random())):
        if len(out[-1]) >= size or (len(out[-1]) + 1) * len(items[i].words) ** 2 > ROOM:
            out.append([])
        out[-1].append(i)
    rng.shuffle(out)
    return out


def panels(mk, n):
    return {"pick": mk.many(n, 100, **USUAL), "usual": mk.many(n, 101, **USUAL), "new words": mk.many(n, 102, "new", **USUAL), "long": mk.many(n, 103, **LONG),
            **{f"chain {k['size'][0]}": [x for j, w in enumerate(DEEP) if w["size"] == k["size"] for x in mk.many(n // 3, 110 + j, **w)] for k in DEEP[::3]}}


def main():
    global MAKER
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/mind")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--puzzles", default="puzzles", help="whose worlds: puzzles, or sums (formulas)")
    ap.add_argument("--among", nargs="*", default=[], help="only these worlds")
    ap.add_argument("--pool", type=int, default=20000)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--no-writes", action="store_true", help="control: looks as often, writes nothing")
    ap.add_argument("--one-step", action="store_true", help="control: looks once")
    ap.add_argument("--no-story", action="store_true", help="control: sees only the question")
    ap.add_argument("--thoughts", type=int, default=1, help="written per step")
    ap.add_argument("--written-only", action="store_true", help="only what is written lasts to the next step")
    ap.add_argument("--helpers", type=int, default=2)
    ap.add_argument("--data", default="", help="a file of puzzles shared by several runs: made if it is not there, then used")
    ap.add_argument("--warm", type=int, default=20000)
    ap.add_argument("--keep-pool", action="store_true", help="no new puzzles while training")
    ap.add_argument("--stories", default="", help="real stories, read (scripts/stories.py --read): questions about them are mixed in")
    ap.add_argument("--marked", default="", help="paragraphs with their readings marked (scripts/marked.py --read train), mixed in with the stories")
    ap.add_argument("--each", type=int, default=6, help="statements of a story part with something hidden")
    ap.add_argument("--of-stories", type=float, default=1.0, help="use only this part of the story questions: does more text help?")
    ap.add_argument("--share", type=float, default=0.4, help="how much of what it trains on is about real stories")
    ap.add_argument("--once", action="store_true", help="read the memory once; steps work out only new thoughts")
    ap.add_argument("--back", type=int, default=0, help="after so many steps it may go back and choose again among the readings (with --once)")
    ap.add_argument("--honest", action="store_true", help="learn how likely its word is right, where one is asked for")
    ap.add_argument("--dials", action="store_true", help="how careful and how long: drawn anew for every example, told to the mind, and what they say is what counts (with --once --honest)")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--thrift", type=float, default=0.01)
    ap.add_argument("--init", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-size", type=int, default=300)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    assert not (a.no_story and a.data), "a data file has its stories in it: make one with --no-story instead"
    torch.manual_seed(a.seed)
    use(a.puzzles)
    if a.among:                             # a short trial of one ability
        for kw in (USUAL, EASY, LONG):
            kw["among"] = tuple(a.among)
        DEEP.clear()
    usvs = _sense_space()
    mk = Maker(usvs) if not (a.data and Path(a.data).exists()) else None
    answers = len(answers_of("en"))
    points = mk.graph.points if mk else None
    t0 = time.time()
    helpers, more, oldest = None, None, 0
    if a.data and Path(a.data).exists():
        test, easy, pool, tales, points = pickle.load(open(a.data, "rb"))
        met = len(pool)
        a.keep_pool = True
    else:
        test = panels(mk, a.test_size)
        mine, tales = told(a.stories, mk.graph, a.each) if a.stories else ({}, [])
        tales += marked(a.marked, mk.graph) if a.marked else []
        aside = Path(a.data + ".stories") if a.data else None
        if aside:                                       # out of the way: each helper would get a copy of all that is in memory
            pickle.dump((mine, tales), open(aside, "wb"), protocol=5)
            mine, tales = None, None
        for k in range(0, a.warm, 1000):                # every frame read once, every point known, before the helpers are copied
            mk.many(min(1000, a.warm - k), 999 + k, **USUAL)
        if a.no_story:
            test = {k: [(p, mk.graph_of(p, [])) for p, _g in v] for k, v in test.items()}
        if not aside:
            test.update(mine)
        gc.collect(), gc.freeze()
        mk.read.closed, mk.known = True, len(points.idx)
        MAKER = mk
        helpers = Pool(a.helpers)                       # before the GPU is touched
        chunk = 500

        def jobs(kw, seed):
            while True:
                seed += 1
                yield chunk, 10 ** 6 * (a.seed + 1) + seed, kw, a.no_story
        easy = [g for part in helpers.map(fresh, [x for x, _i in zip(jobs(EASY, 0), range(max(1, a.pool // 5 // chunk)))]) for g in part]
        pool = [g for part in helpers.map(fresh, [x for x, _i in zip(jobs(USUAL, 10 ** 5), range(max(1, a.pool // chunk)))]) for g in part]
        more, met = jobs(USUAL, 5 * 10 ** 5), len(pool)
        if a.data:
            helpers.terminate()
            mine, tales = pickle.load(open(aside, "rb"))
            test.update(mine), aside.unlink()
            points.usvs = None
            pickle.dump((test, easy, pool, tales, points), open(a.data, "wb"), protocol=5)
            print(f"{len(pool)} puzzles made in {time.time() - t0:.0f}s", flush=True)
            return
    tales = tales[:int(len(tales) * a.of_stories)]          # whole stories, in the order they were read
    coming = []
    print(f"{len(tales)} questions about real stories", flush=True)
    print(f"{len(pool)} puzzles, {sum(len(g.words) for g in pool) / len(pool):.0f} words each, {len(points.idx)} points; {time.time() - t0:.0f}s", flush=True)
    m = Mind(len(usvs.axes), function_axes(usvs), width=a.width, layers=a.layers, thoughts=a.thoughts, carry=not a.written_only, once=a.once, back=a.back, dials=a.dials).to(a.device)
    if a.init:
        m.load_state_dict(Mind.load(a.init, usvs)[0].state_dict())
        if a.dials:
            torch.nn.init.zeros_(m.dare[2].weight), torch.nn.init.zeros_(m.dare[2].bias)      # what to say is learned anew
    print("parameters without unused axes:", sum(p.numel() for n, p in m.named_parameters() if n != "point.weight") + len(np.unique(np.concatenate(points.idx))) * a.width, flush=True)
    with torch.no_grad():               # axes never met say nothing
        off = torch.ones(len(usvs.axes), dtype=torch.bool)
        off[np.unique(np.concatenate(points.idx))] = False
        off[m.own.cpu()] = False
        m.point.weight[off.to(a.device)] = 0.0
    half = a.device != "cpu" and torch.cuda.is_bf16_supported(including_emulation=False)       # not on a T4
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    fp16 = torch.amp.GradScaler("cuda", enabled=a.device != "cpu" and not half)         # half the numbers' size on a T4 as well
    worth = torch.stack([worth_of("bold"), worth_of("careful")]).to(a.device)
    steps, write = 1 if a.one_step else a.steps, not a.no_writes
    rng, best, step, tot, seen, t0 = random.Random(a.seed), 0.0, 0, 0.0, 0, time.time()
    shown, done, taken = 0.0, False, []
    while not done:
        used = (time.time() - t0) / 60 / a.minutes
        src = easy if used < 0.08 else pool
        if tales and src is pool:
            n = int(min(len(pool), 20000) * a.share / (1 - a.share))
            src = rng.sample(pool, min(len(pool), 20000)) + rng.sample(tales * (1 + n // len(tales)), n)        # always the same share, however few there are
        for ids in batches(src, rng, a.batch):
            used = (time.time() - t0) / 60 / a.minutes
            if used >= 1:
                done = True
                break
            if src is easy and used >= 0.08:
                break
            step += 1
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1.0, step / 300) * max(0.03, 1 - used)
            coming = [c for c in coming if not c.ready() or taken.append(c)]
            while len(coming) < a.helpers and not a.keep_pool:
                coming.append(helpers.apply_async(fresh, (next(more),)))
            for c in taken:                         # new puzzles take the place of the oldest
                got = c.get()
                for g in got:
                    pool[oldest] = g
                    oldest = (oldest + 1) % len(pool)
                met += len(got)
            taken.clear()
            m.train()
            gs = [src[i] for i in ids]
            for g in gs:
                g.guess = g.how == UNKNOWN or g.how == YES and g.what is not None
            b = Batch(gs, points, a.device, torch.rand(len(gs), 2) if a.dials else None)
            with torch.autocast(a.device, dtype=torch.bfloat16 if half else torch.float16, enabled=a.device != "cpu"):
                o = m(b, steps, answers, write)
            loss, _each = m.loss(Out(*(x.float() for x in (o.how, o.what, o.stop, o.parts, o.tone)), ways=o.ways, means=o.means, redone=o.redone, says=o.says), b, a.thrift, honest=(YES, UNKNOWN) if a.honest else None, worth=worth, dialled=min(1.0, max(0.0, (used - 0.5) / 0.3)))        # first it learns to think, then what thinking costs
            opt.zero_grad()
            fp16.scale(loss).backward()
            fp16.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), a.clip)
            fp16.step(opt)
            fp16.update()
            tot, seen = tot + loss.detach(), seen + 1
            if used - shown > 0.1:
                shown = used
                s = {k: score(m, v[:200], points, steps, answers, write, device=a.device) for k, v in test.items()}
                print(f"step {step} {(time.time() - t0) / 60:.1f} min puzzles {step * a.batch // 1000}k ({met // 1000}k different) loss {tot / seen:.3f} " + json.dumps({k: v['right'] for k, v in s.items()}) + " " + json.dumps(s["usual"]), flush=True)
                tot, seen = 0.0, 0
                if chosen(s) >= best:
                    best = chosen(s)
                    m.save(out / "best.pt", usvs, {"args": vars(a), "score": s, "step": step})
    s = {k: score(m, v, points, steps, answers, write, device=a.device) for k, v in test.items()}
    if chosen(s) >= best - 0.01:
        m.save(out / "best.pt", usvs, {"args": vars(a), "score": s, "step": step})
    print("end", json.dumps(s), flush=True)
    if helpers:
        helpers.terminate()
    (out / "score.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
