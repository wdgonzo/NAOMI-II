"""Does answering survive a large memory? Generated problems (correct trees) inside memories full of other statements.

  python scripts/check_memory.py [--n 20] [--retries 0] [--limit 32]

Each row adds one kind of clutter: facts about other people, facts about the very person asked about, general statements
over the same verbs and things, or all three. Clutter can make further answers true, so an answer counts as right if it
follows from the whole memory (computed exhaustively for that person), and as wrong if it does not.
"""
from __future__ import annotations

import argparse
import random
import resource
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT)]
warnings.filterwarnings("ignore")

import torch  # noqa: E402

import train_write_loop as T  # noqa: E402
from derive_problems import Event, Generator, to_tree  # noqa: E402
from naomi.memory import Memory  # noqa: E402
from naomi.statements import Statement, clause_of, concept_key, derivations, sense_of  # noqa: E402
from naomi.write_loop import Featurizer, SenseTable, WriteLoop, answer_from_memory  # noqa: E402


def event(g, r):
    if r.random() < 0.2:
        return Event(r.choice(g.p["state_verbs"]["train"]), r.choice(g.p["states"]["train"]), "state")
    return Event(r.choice(g.p["event_verbs"]["train"]), r.choice(g.members[r.choice(sorted(g.members))]), "thing")


def true_answers(trees, who, question, ops, until=None):
    """Everything about ``who`` that answers the question, by exhausting the general statements (stops once ``until`` is found)."""
    by_head, facts, todo = defaultdict(list), [], []
    for i, t in enumerate(trees):
        s = Statement(i, t)
        parts = s.parts(ops)
        if parts is None:
            if any(a.lemma == who for _r, a in s.clause(ops).args):
                todo.append(s)
        else:
            for c in parts[0]:
                by_head[concept_key(c.head, ops)].append(s)
    seen = {s.key(ops) for s in todo}
    n = len(trees)
    q = clause_of(question.root, ops)
    rel = next(r for r, a in q.args if ops.is_hole(a))

    def says(s):
        c = s.clause(ops)
        same = concept_key(c.head, ops) == concept_key(q.head, ops) and not c.negated and rel in dict(c.args)
        return {sense_of(dict(c.args)[rel])} if same else set()

    out = set()
    while todo:
        f = todo.pop(0)                 # short derivations first
        facts.append(f)
        out |= says(f)
        if until and until & out:
            return out
        for g in by_head.get(concept_key(f.tree.root, ops), ()):
            heads = {concept_key(c.head, ops) for c in g.parts(ops)[0]}
            # each new fact is tried with the older ones, so a pair is not derived again and again
            old = [x for x in facts if x is not f and concept_key(x.tree.root, ops) in heads] if len(g.parts(ops)[0]) > 1 else []
            for clause, used, _n in derivations(g, [f, *old], ops):
                if f.sid not in used:
                    continue
                n += 1
                s = Statement(n, to_tree(clause))
                if s.key(ops) not in seen:
                    seen.add(s.key(ops))
                    todo.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--retries", type=int, default=0)
    ap.add_argument("--limit", type=int, default=32)
    ap.add_argument("--ckpt", default=str(ROOT / "runs" / "write_loop_2026-12-22" / "main_seed0.pt"))
    ap.add_argument("--rows", default="0,0,0;20000,0,0;0,1000,0;0,0,1000;5000,300,300;5000,1000,1000")
    a = ap.parse_args()
    torch.set_num_threads(2)
    usvs = T._sense_space()
    fz = Featurizer(SenseTable(usvs, "real", 7), T.RELATIONS)
    model, _ = WriteLoop.load(a.ckpt, usvs, "cpu")
    for depth in (2, 5):
        for row in a.rows.split(";"):
            others, same, rules = map(int, row.split(","))
            good = bad = found = 0
            store = think = read = 0.0
            n = a.n if others < 10000 else max(4, a.n // 4)
            for i in range(n):
                g, r = Generator(usvs, seed=6_000_000 + i), random.Random(i)
                p = g.problem(depth)
                trees = [s.tree for s in p.web.live()]
                trees += [g.fact(f"person{k // 3}", event(g, r)) for k in range(others)]
                trees += [g.fact(p.who, event(g, r)) for _ in range(same)]
                trees += [g.rule([g._condition(event(g, r)) for _ in range(1 + (r.random() < 0.2))], event(g, r)) for _ in range(rules)]
                r.shuffle(trees)
                mem = Memory(usvs)
                t0 = time.time()
                for t in trees:
                    mem.store(t)
                mem.index.refresh()
                t1 = time.time()
                t2 = time.time()
                ans = answer_from_memory(model, mem, p.question, fz, retries=a.retries, limit=a.limit)
                think += time.time() - t2
                store += t1 - t0
                read += len(ans.looked_up)
                got = None if ans.text is None else {sense_of(k) for _r, k in clause_of(ans.support.root, g.ops).args if k.token == ans.text}
                truth = true_answers(trees, p.who, p.question, g.ops, until=got) if got else set()
                good += got is not None and bool(got & truth)
                bad += got is not None and not got & truth
            print(f"depth {depth} | others {others} same person {same} general {rules} | right {good}/{n} wrong {bad} | read {read / n:.0f} | "
                  f"store {store / n:.1f}s answer {think / n:.2f}s | peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
