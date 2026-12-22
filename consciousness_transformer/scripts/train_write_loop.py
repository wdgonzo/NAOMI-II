"""Train and test the WRITE loop on generated problems (THOUGHT_LOOP_DESIGN.md E0-E5).

  python scripts/train_write_loop.py --smoke                 # a few minutes on CPU, checks the machinery only
  python scripts/train_write_loop.py --device cuda           # real run
  python scripts/train_write_loop.py --no-writes --layers 12 # baseline: same data, must answer in one look
  python scripts/train_write_loop.py --vectors random        # E0: concepts keep identity, lose meaning
  python scripts/train_write_loop.py --vectors random_operators
  python scripts/train_write_loop.py --eval-only --resume runs/write_loop/best.pt

Training problems need 0 to 3 written statements; depths 4 to 6 are only ever tested. Validation picks the
checkpoint; the test panels use their own seeds and are scored once at the end.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from derive_problems import BREAKS, NO_RULES, Generator, answer_nodes, next_moves, value_of  # noqa: E402
from naomi.reader import _sense_space  # noqa: E402
from naomi.statements import STATUS_VERIFIED, sense_of  # noqa: E402
from naomi.write_loop import (ABSTAIN, VEC_NO_OPERATORS, VEC_RANDOM, VEC_REAL, Featurizer, SenseTable, Target, WriteLoop,  # noqa: E402
                              answer_target, collate, think, write_target)

RELATIONS = ["ROOT", "SUBJECT", "OBJECT", "COMPLEMENT", "INDIRECT_OBJECT", "MODIFICATION", "DESCRIPTION", "SUBORDINATION",
             "COORDINATION", "PREPOSITION", "SPECIFICATION", "UNATTACHED"]
TRAIN_DEPTHS = (0, 1, 2, 3)


def examples(p, fz, rng, no_writes: bool):
    """One problem -> its (web, right move) pairs along one correct line of thought."""
    if no_writes:
        a = fz(p.web, p.question)
        if p.answer is None:
            return [(a, Target(ABSTAIN))]
        right = np.array([n is not None and value_of(n) == p.answer and a.stmt[i] < len(a.sids) for i, n in enumerate(a.nodes)])
        t = answer_target(a, [])
        t.answer = right
        return [(a, t)]
    out = []
    while True:
        a = fz(p.web, p.question)
        move = rng.choice(next_moves(p))
        if move.kind == "ANSWER":
            return out + [(a, answer_target(a, answer_nodes(p.web, p.question)))]
        if move.kind == "ABSTAIN":
            return out + [(a, Target(ABSTAIN))]
        out.append((a, write_target(a, move.tree, move.premises, fz)))
        st = p.web.write(move.tree, move.premises)
        assert st.status == STATUS_VERIFIED, "generator produced a step its own check rejects"


class Stream(torch.utils.data.IterableDataset):
    """Endless fresh problems. Workers build plain arrays; no vectors cross process boundaries."""

    def __init__(self, usvs, table, args, start: int = 0):
        self.usvs, self.table, self.a, self.start = usvs, table, args, start

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        gc.collect()
        gc.freeze()         # the sense space is millions of permanent objects; rescanning them costs more than the problems do
        gen = Generator(self.usvs, seed=self.a.seed * 1000 + (info.id if info else 0) + 1 + 10_000_000 * self.start, typed=self.a.typed)   # fresh problems after a resume
        fz, r, buf = Featurizer(self.table, RELATIONS), gen.rng, []
        while True:
            while len(buf) < self.a.batch_size * 16:
                kind = r.choice((*BREAKS, NO_RULES)) if r.random() < 0.35 else "answerable"
                d = r.choice(TRAIN_DEPTHS)
                crowd = r.randint(6, 15) if r.random() < 0.1 else None      # some large webs, or size alone becomes a reason to abstain
                buf += examples(gen.problem(max(1, d) if kind in ("missing_rule", "wrong_category", NO_RULES) else d, kind, crowd), fz, r, self.a.no_writes)
            # Webs of similar size share a batch: attention cost grows with the square of the longest one.
            r.shuffle(buf)
            buf.sort(key=lambda x: len(x[0].vec))
            groups = [buf[i:i + self.a.batch_size] for i in range(0, self.a.batch_size * 16, self.a.batch_size)]
            buf = buf[self.a.batch_size * 16:]
            r.shuffle(groups)
            for now in groups:
                yield collate([x for x, _ in now], [t for _, t in now], anywhere=self.a.no_writes)


def pool_table(usvs, mode, seed):
    """Every pool concept gets its row up front, so all workers agree on the numbering."""
    from naomi.types import Node
    t = SenseTable(usvs, mode, seed)
    p = Generator(usvs).p
    for s in sorted({*p["categories"], *(m for v in p["categories"].values() for m in v),
                     *(x for k in ("event_verbs", "state_verbs", "states") for v in p[k].values() for x in v)}):
        t.row(Node("ROOT", s, 0, s, "NOUN", senses=[s]))
    return t


def score(model, fz, problems, no_writes: bool, batch_size: int, retries: int = 0):
    webs = [p.web for p in problems]
    res = think(model, webs, [p.question for p in problems], fz, anywhere=no_writes, batch_size=batch_size,
                max_steps=1 if no_writes else 12, allow_guess=no_writes, retries=0 if no_writes else retries)
    # Getting stuck also ends without an answer, but it is not a decision to abstain, so it never counts as correct.
    ok = [not (r.stalled and not no_writes) and (value_of(r.answer) if r.answer is not None else None) == p.answer for r, p in zip(res, problems)]
    wrote = [webs[i].items[s] for i, r in enumerate(res) for s in r.written]
    out = {"n": len(ok), "accuracy": round(float(np.mean(ok)), 4),
           "answered": round(float(np.mean([r.answer is not None for r in res])), 4),
           "wrong_answers": round(float(np.mean([r.answer is not None and not k for r, k in zip(res, ok)])), 4)}
    if not no_writes:
        out.update(steps=round(float(np.mean([r.steps for r in res])), 2), stalled=round(float(np.mean([r.stalled for r in res])), 4),
                   writes_verified=round(float(np.mean([w.status == STATUS_VERIFIED for w in wrote])), 4) if wrote else None,
                   abstained_itself=round(float(np.mean([r.answer is None and not r.guess and not r.stalled for r in res])), 4),
                   withheld_by_check=round(float(np.mean([r.guess for r in res])), 4))
    return out


def panels(usvs, n: int, seed: int):
    """Test panels. All use their own seeds; "new concepts" means verbs, things and states never trained on."""
    def gen(k, **kw):
        return Generator(usvs, seed=seed + k, **kw)
    out = {}
    for d in TRAIN_DEPTHS:
        out[f"E1 depth {d}, trained concepts"] = lambda d=d: [g.problem(d) for g in [gen(10 + d)] for _ in range(n)]
        out[f"E1 depth {d}, new concepts"] = lambda d=d: [g.problem(d) for g in [gen(20 + d, concepts="test")] for _ in range(n)]
    for d in (4, 5, 6, 8):
        out[f"E2 depth {d} (longer than trained)"] = lambda d=d: [g.problem(d) for g in [gen(30 + d)] for _ in range(n)]
    out["E3 general statements removed (must abstain)"] = lambda: [without_rules(g.problem(2)) for g in [gen(40)] for _ in range(n)]
    out["E3 outcome of a general statement changed"] = lambda: [changed_rule(g) for g in [gen(41)] for _ in range(n)]
    out["E4 anyone / everyone / somebody"] = lambda: [g.problem(2) for g in [gen(50, variables="test")] for _ in range(n)]
    for i, k in enumerate(BREAKS):
        out[f"E5 {k} (must abstain)"] = lambda i=i, k=k: [g.problem(2, k) for g in [gen(60 + i)] for _ in range(n)]
    for i, k in enumerate(("missing_rule", "wrong_category")):
        out[f"E5 depth 5 {k} (must abstain)"] = lambda i=i, k=k: [g.problem(5, k) for g in [gen(80 + i)] for _ in range(n)]
    for d in (0, 1, 2, 3, 5):
        out[f"E6 depth {d}, typed look"] = lambda d=d: [g.problem(d) for g in [gen(90 + d, typed=1.0)] for _ in range(n)]
    out["crowded: 30 extra distractors"] = lambda: [g.problem(2, distractors=30) for g in [gen(70)] for _ in range(n)]
    return out


def without_rules(p):
    for s in p.web.live():
        if s.parts(p.web.ops) is not None:
            p.web.retract(s.sid)
    p.answer, p.kind = None, "no_rules"
    return p


def changed_rule(g):
    """Same facts and question, one general statement now ends differently: the answer must follow the statement."""
    while True:
        p = g.problem(2)
        rel = p.question.root.children[-1].rel
        rule = [s for s in p.web.live() if s.parts(g.ops) is not None
                and sense_of(s.tree.root) == sense_of(p.question.root) and sense_of(s.tree.root.children[-1]) == p.answer]
        pool = g.p["states"]["train"] if rel == "COMPLEMENT" else [m for v in g.members.values() for m in v]
        new = g.rng.choice([x for x in pool if x != p.answer])
        if len(rule) == 1:
            leaf = rule[0].tree.root.children[-1]
            leaf.senses, leaf.token, leaf.lemma = [new], new.split(".")[0], new.split(".")[0]
            rule[0].changed()
            p.answer = new
            return p


def report(model, fz, usvs, a, n):
    out = {}
    for name, make in panels(usvs, n, 900_000 + a.seed).items():
        out[name] = score(model, fz, make(), a.no_writes, a.batch_size, a.retries)
        print(f"  {name:<48} {out[name]}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--attn-drop", type=float, default=0.1, help="0 is much faster on CPU")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vectors", choices=[VEC_REAL, VEC_RANDOM, VEC_NO_OPERATORS], default=VEC_REAL)
    ap.add_argument("--no-writes", action="store_true")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--panel", type=int, default=400, help="problems per test panel")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "write_loop")
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--start-from", type=Path, help="begin with these weights but a new schedule (further training on harder problems)")
    ap.add_argument("--typed", type=float, default=0.0, help="share of training problems that look like typed sentences with many general statements (Generator)")
    ap.add_argument("--retries", type=int, default=0, help="test panels only: redraw a thought that fails the check up to this often")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="small and short: checks the machinery, not the idea")
    a = ap.parse_args()
    if a.smoke:
        a.steps, a.batch_size, a.width, a.layers, a.heads, a.eval_every, a.panel, a.lr = min(a.steps, 1200), 64, 96, 3, 8, 300, 100, 1e-3
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    print("loading USVS...", flush=True)
    usvs = _sense_space()
    start, best, blob = 0, -1.0, {}
    if a.resume:
        model, blob = WriteLoop.load(a.resume, usvs, a.device)
        saved = blob.get("ARGS", {})
        a.vectors, a.no_writes, a.seed = saved.get("vectors", a.vectors), saved.get("no_writes", a.no_writes), saved.get("seed", a.seed)
        start, best = blob.get("STEP", 0), blob.get("BEST", -1.0)
    elif a.start_from:
        model, _ = WriteLoop.load(a.start_from, usvs, a.device)
    else:
        n_ops = len([x for x in usvs.axes if ":" not in x])
        model = WriteLoop(len(usvs.axes), n_ops, RELATIONS, a.width, a.layers, a.heads, attn_drop=a.attn_drop).to(a.device)
    table = pool_table(usvs, a.vectors, 7)
    fz = Featurizer(table, RELATIONS)
    print(f"device={a.device} parameters={sum(p.numel() for p in model.parameters()):,} vectors={a.vectors} writes={not a.no_writes}", flush=True)
    if a.eval_only:
        rep = report(model, fz, usvs, a, a.panel)
        (a.out / "eval.json").write_text(json.dumps(rep, indent=2))
        return

    # Unseen problems, trained concepts, depths 1-3 plus broken ones. Used only to pick the checkpoint.
    def validation():
        g = Generator(usvs, seed=500_000 + a.seed)
        k = max(20, a.panel // 4)
        t = Generator(usvs, seed=510_000 + a.seed, typed=1.0)
        return [t.problem(d) for d in (0, 1, 2, 3) for _ in range(k)] * (a.typed > 0) + [g.problem(d) for d in (1, 2, 3) for _ in range(k)] + [g.problem(2, b) for b in BREAKS for _ in range(k // 2)]

    decay = [p for p in model.parameters() if p.ndim > 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.98), fused=True)
    if "OPT" in blob:
        opt.load_state_dict(blob["OPT"])
    warm = min(500, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + start + 1) / max(1, warm)) * (
        0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (i + start) / a.steps)))))
    use_amp = str(a.device).startswith("cuda") and torch.cuda.is_bf16_supported(including_emulation=False)
    data = iter(torch.utils.data.DataLoader(Stream(usvs, table, a, start), batch_size=None, num_workers=a.workers,
                                            prefetch_factor=4 if a.workers else None, pin_memory=str(a.device).startswith("cuda")))
    t0, seen, run = time.time(), [], []
    model.train()
    for step in range(start + 1, a.steps + 1):
        b = next(data).to(a.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss, _ = model.loss(b, table)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run.append(loss.detach())
        if step in (1, 10) or step % 100 == 0:
            print(f"step {step}/{a.steps} loss {torch.stack(run[-100:]).mean():.4f}  {(time.time() - t0) / (step - start):.3f}s/step", flush=True)
            run = run[-100:]
        if step % a.eval_every == 0 or step == a.steps:
            v = score(model, fz, validation(), a.no_writes, a.batch_size)
            seen.append({"step": step, **v})
            print(f"  validation {v}", flush=True)
            args = {k: str(x) if isinstance(x, Path) else x for k, x in vars(a).items()}
            state = dict(ARGS=args, STEP=step, BEST=max(best, v["accuracy"]), VALID=v)
            if v["accuracy"] >= best:
                best = v["accuracy"]
                model.save(a.out / "best.pt", usvs, **state)
            model.save(a.out / "last.pt", usvs, OPT=opt.state_dict(), **state)
            (a.out / "progress.json").write_text(json.dumps(seen, indent=2))
            model.train()
    print("test panels, best checkpoint:", flush=True)
    model, _ = WriteLoop.load(a.out / "best.pt", usvs, a.device)
    rep = report(model, fz, usvs, a, a.panel)
    (a.out / "eval.json").write_text(json.dumps({"args": {k: str(x) for k, x in vars(a).items()}, "panels": rep}, indent=2))


if __name__ == "__main__":
    main()
