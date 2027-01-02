"""The practice of naomi.follow: from the words of a question along the links of what is known (scripts/build_facts.py) to what the right reply needs, or nowhere where it needs nothing from there."""
from __future__ import annotations

import numpy as np
import torch

from build_facts import KINDS
from naomi.clause import SO, UNKNOWN
from naomi.facts import Facts
from naomi.mind import REL_ID
from naomi.thinker import STORED

LONGEST = 4
UNKNOWN_WAY = -2                # what it needs from there cannot be told: nothing is practised with it
UP, OPPOSITE = (KINDS.index(x) + 1 for x in ("is a kind of", "is the opposite of"))


def joins(basic: int) -> np.ndarray:
    """[basic + meaning] the point of the word that says that one thing is another, as the chat has it: from the language file, and never looked for among the sentences"""
    from naomi.reader import _sense_space
    u = _sense_space()
    first = {i: n for n, i in enumerate(i for i, a in enumerate(u.axes) if ":" not in a)}
    out = np.zeros(basic, np.float32)
    for a, x in zip(*u.sparse("fn.en.is.1")):
        out[first[int(a)]] = x
    return out


def statements(near, basic, senses, is_) -> dict:
    """How each kind of link is told (naomi.follow.told): "the one is the other", "the opposite of the one is the other", and of the rest that they go together"""
    one, other = REL_ID["SUBJECT"], REL_ID["OBJECT"]
    names = {OPPOSITE: "antonym.n.01", KINDS.index("is a part of") + 1: "part.n.01", KINDS.index("is a member of") + 1: "member.n.01", KINDS.index("is made of") + 1: "material.n.01",
             KINDS.index("brings about") + 1: "cause.n.01", KINDS.index("cannot be without") + 1: "requirement.n.01", KINDS.index("is like") + 1: "similarity.n.01"}
    at = {s: i for i, s in enumerate(senses)}
    return {k + 1: (is_, one, other, at.get(names.get(k + 1, ""), -1), REL_ID["PREPOSITION"]) for k in range(len(KINDS))}


def word_of(D, at_once=2048) -> np.ndarray:
    """[points] which meaning each is, -1 for none or a blend"""
    c, out = D.c, []
    big, size = c.space.near.big.float(), (c.space.near.big.float() ** 2).sum(1)
    for v in c.lies[:, c.space.basic:].float().split(at_once):
        n = (v ** 2).sum(1)
        far, i = (n[:, None] + size - 2 * v @ big.T).min(1)
        out.append(torch.where((far < 0.05) & (n > 0.1), i, -1))
    return torch.cat(out).cpu().numpy()


def ways(D, facts: Facts, tag, plain, word=None):
    """-> (stand [talks, P] the meanings of the question, way [talks, LONGEST, 3]). ``tag`` [talks] the right one, ``plain``: meanings that a reply has without anybody's needing to know them"""
    F, V = len(D.c.space.near.forms), len(D.c.space.near.big)
    word, rows, at = word_of(D) if word is None else word, [r.cpu().numpy() for r in D.rows[:3]], [a.cpu().numpy() for a in D.at[:3]]
    fine, tag = D.fine.cpu().numpy(), tag.cpu().numpy()
    stand, way = [], np.full((len(fine), LONGEST, 3), -1, np.int64)
    for t in range(len(fine)):
        q, told, r = (rows[p][at[p][t]:at[p][t + 1]] for p in range(3))
        asked = list(dict.fromkeys(int(word[x[4]]) for x in q if x[5] < 0 and word[x[4]] >= 0))
        stand.append(asked)
        if not fine[t]:
            way[t] = UNKNOWN_WAY
            continue
        needed = told[(told[:, 7] == 1) & (told[:, 8] == STORED)]
        heard = {int(word[x[4]]) for x in told[(told[:, 7] == 1) & (told[:, 8] != STORED)] if x[5] < 0}
        new = [m for m in dict.fromkeys(int(x[8]) // F for x in r if x[5] < 0 and 0 <= x[8] < V * F) if m not in plain and m not in asked and m not in heard]
        found = None
        if new and tag[t] != UNKNOWN:
            found = facts.way(asked, new[0], 1, {OPPOSITE}) or (facts.way(asked, new[0], LONGEST, {UP}) if len(needed) else None)
        elif len(needed):
            there = {int(word[x[4]]) for x in needed if x[2] != 0}
            both = [m for m in asked if m in there]
            if len(both) > 1 and tag[t] == SO:
                found = min(filter(None, (facts.way([a], b, LONGEST, {UP}) for a in both for b in both if a != b)), key=lambda x: len(x[0]), default=None)
        if found is not None:
            for j, x in enumerate(found[0]):
                way[t, j] = x
        elif len(needed):
            way[t] = UNKNOWN_WAY
    P = max(1, max(map(len, stand)))
    return torch.from_numpy(np.array([s + [-1] * (P - len(s)) for s in stand], np.int64)), torch.from_numpy(way)
