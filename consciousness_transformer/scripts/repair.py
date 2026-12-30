"""What is right to do next, from any workspace at all: the teacher of naomi.rethink.

The pack (scripts/replies.py) shows one way to each reply. From that way only this is taken: the right reply, piece by piece, and for every piece the places where its meaning is found, link after link (``goals``).
``teach`` then takes a workspace as it is, damaged or made by the mind itself, lays it beside the right reply, and says for every piece all that would bring it closer. Two things it never says: to write what is not in sight
(the piece is told to look on instead), and where to look when only somebody who knows the reply could tell (``peeks``)."""
from __future__ import annotations

import numpy as np
from numba import njit

from naomi.builder import DONE, DOWN, FAIL as FAIL_, FILL as WRITE_, JUMP, TAKE as TAKE_, UP, WORK
from naomi.maker import ADD as ADD_, DROP as DROP_, NAME as NAME_, NOBODY
from naomi.mind import REL_ID
from naomi.rethink import ADD, DEEDS, DROP, LOOK, NAME, NOTHING, OPEN, TAKE, WRITE
from naomi.thinker import ASKED, SAID as DRAFT

TOP, HOLE = REL_ID["ROOT"], NOBODY // 2          # HOLE: a piece that stays blank, because what belongs there was looked for and is not to be found


@njit(cache=True)
def _goals(row, who, rel, up, turn, source, deed, to, say, somebody, most, longest):
    """One talk after the other: does what is shown, and keeps for each piece where it has been when it got its meaning."""
    T, N = row.shape
    gsay, gup, grel = np.full((T, most), -1, np.int64), np.full((T, most), -1, np.int16), np.zeros((T, most), np.int16)
    gfree, gway, glen, first = np.zeros((T, most), np.bool_), np.full((T, most, longest), -1, np.int16), np.zeros((T, most), np.int16), np.zeros(T, np.bool_)
    fine = np.ones(T, np.bool_)
    S = most * 3
    for t in range(T):
        s_, u_, r_, f_, l_, w_ = np.full(S, -1, np.int64), np.full(S, -1, np.int64), np.zeros(S, np.int64), np.zeros(S, np.bool_), np.zeros(S, np.int64), np.full((S, longest), -1, np.int64)
        here = np.zeros(S, np.bool_)
        here[0], r_[0] = True, TOP
        start = 0
        for i in range(N):
            if turn[t, i] >= 0 and source[t, i] == ASKED and up[t, i] < 0:
                start = i
                break
        hand, at, way, n = -1, start, np.full(256, -1, np.int64), 0
        kids = np.zeros(S, np.bool_)
        for k in range(deed.shape[1]):
            d, x = deed[t, k], to[t, k]
            if d < 0:
                break
            if d == WORK or d == ADD_:
                if d == ADD_:
                    new = -1
                    for i in range(S):
                        if not here[i]:
                            new = i
                            break
                    if new < 0:
                        fine[t] = False
                        break
                    here[new], u_[new], r_[new], s_[new], l_[new], f_[new] = True, hand, x, -1, 0, False
                    fresh = hand < 0
                    hand = new
                    if fresh:                                   # else it goes on from where the one that made it stood, and by the way that led there
                        at, n = start, 0
                else:
                    hand, at, n = x, start, 0
            elif d == JUMP or d == DOWN or d == UP:
                at = up[t, at] if d == UP else x
                if n < 256:
                    way[n] = at
                    n += 1
            elif d == DONE:
                hand = -1
            elif d == FAIL_:
                got = min(n, longest)
                w_[hand] = -1
                w_[hand, :got] = way[:got]
                s_[hand], f_[hand], l_[hand], hand = HOLE, False, got, -1
            elif d == TAKE_ or d == WRITE_ or d == NAME_ or d == DROP_:
                kids[:] = False                                 # to take a tree over, or the piece away, leaves nothing of what hung there; to write does
                kids[hand] = True
                more = d == TAKE_ or d == DROP_
                while more:
                    more = False
                    for i in range(S):
                        if here[i] and not kids[i] and u_[i] >= 0 and kids[u_[i]]:
                            kids[i] = more = True
                for i in range(S):
                    if kids[i] and (i != hand or d == DROP_):
                        here[i] = False
                if d == DROP_:
                    hand = -1
                    continue
                got = min(n, longest)
                if n > longest:
                    fine[t] = False
                w_[hand] = -1
                w_[hand, :got] = way[:got]
                if n == 0:
                    w_[hand, 0], got = at, 1
                l_[hand] = got
                f_[hand] = d == WRITE_ and say[x] != say[row[t, at]]
                s_[hand] = say[x] if d == WRITE_ else somebody + who[t, at] if who[t, at] >= 0 else say[row[t, at]]
                if d == TAKE_:
                    if k <= 1:
                        first[t] = True
                    place = np.full(N, -1, np.int64)
                    place[at] = hand
                    more = True
                    while more:
                        more = False
                        for i in range(N):
                            if turn[t, i] >= 0 and place[i] < 0 and up[t, i] >= 0 and place[up[t, i]] >= 0:
                                place[i] = 10 ** 6
                                more = True
                    for i in range(N):                          # in the order in which the maker puts them there
                        if place[i] == 10 ** 6:
                            new = -1
                            for j in range(S):
                                if not here[j]:
                                    new = j
                                    break
                            if new < 0:
                                fine[t] = False
                                break
                            here[new] = True
                            place[i] = new
                    if not fine[t]:
                        break
                    for i in range(N):
                        j = place[i]
                        if j >= 0 and i != at:
                            u_[j], r_[j], f_[j], l_[j] = place[up[t, i]], rel[t, i], False, 1
                            s_[j] = somebody + who[t, i] if who[t, i] >= 0 else say[row[t, i]]
                            w_[j] = -1
                            w_[j, 0] = i
        m, new_ = 0, np.full(S, -1, np.int64)
        for i in range(S):
            if here[i]:
                if m >= most or s_[i] < 0:
                    fine[t] = False
                    break
                new_[i] = m
                m += 1
        if not fine[t]:
            continue
        for i in range(S):
            if here[i]:
                j = new_[i]
                gsay[t, j], gup[t, j], grel[t, j], gfree[t, j], glen[t, j] = s_[i], new_[u_[i]] if u_[i] >= 0 else -1, r_[i], f_[i], l_[i]
                gway[t, j] = w_[i]
    return gsay, gup, grel, gfree, gway, glen, first, fine


@njit(cache=True)
def _told(row, who, up, turn, source, say, somebody, gsay, gfree, gway, glen):
    """Pieces that come from the mind itself are said with a statement before its eyes. Would the same one be looked at by who knows the question alone?"""
    T, N = row.shape
    out = np.zeros(gsay.shape, np.bool_)
    for t in range(T):
        if not gfree[t].any():
            continue
        key = np.array([somebody + who[t, i] if who[t, i] >= 0 else say[row[t, i]] for i in range(N)])
        top = np.arange(N)
        for i in range(N):
            while turn[t, i] >= 0 and up[t, top[i]] >= 0:
                top[i] = up[t, top[i]]
        worth, best, pick = np.zeros(N), 0.0, -1
        for i in range(N):
            if turn[t, i] < 0 or source[t, i] == ASKED:
                continue
            times, asked, again = 0, False, False
            for j in range(N):
                if turn[t, j] >= 0 and key[j] == key[i]:
                    times += 1
                    asked |= source[t, j] == ASKED
                    again |= j < i and top[j] == top[i]
            if asked and not again:
                worth[top[i]] += 1.0 / times ** 2
        for i in range(N):
            if turn[t, i] >= 0 and up[t, i] < 0 and worth[i] > 0 and (worth[i] > best + 1e-6 or abs(worth[i] - best) <= 1e-6 and turn[t, i] > turn[t, pick]):
                best, pick = worth[i], i
        for g in range(gsay.shape[1]):
            if gfree[t, g] and glen[t, g] == 1:                 # who goes there link after link has found it, and does not need to be told
                out[t, g] = gway[t, g, glen[t, g] - 1] != pick and source[t, gway[t, g, glen[t, g] - 1]] != ASKED
    return out


def goals(d: dict, say: np.ndarray, most: int = 24, longest: int = 64) -> dict:
    """``d``: the talks as numbers; ``say`` [P]: the decoder's word for each point -> the right reply of each and the way to every piece of it, and which talks it could be made out for (``fine``)"""
    a = {k: v.astype(np.int64) for k, v in d.items()}
    g = dict(zip(("say", "up", "rel", "free", "way", "long", "copies", "fine"), _goals(a["row"], a["who"], a["rel"], a["up"], a["turn"], a["source"], a["deed"], a["to"], say.astype(np.int64), NOBODY, most, longest)))
    g["peeks"] = _told(a["row"], a["who"], a["up"], a["turn"], a["source"], say.astype(np.int64), NOBODY, g["say"], g["free"], g["way"], g["long"])
    return g


BLEND = 10 ** 7                 # numbers from here up to HOLE: objects of more than one meaning


def number(parts, form, near) -> "torch.Tensor":
    """The number that a thing goes by, from what the decoder took out of it (naomi.objects.apart): the word's own if it is one, else one for the whole"""
    from naomi.objects import named
    F, V = len(near.forms), len(near.big)
    one = parts[..., 0] * F + form
    out = one.where(parts[..., 0] >= 0, V * F - 1 - form)
    return out.where(parts[..., 1] < 0, BLEND + named(parts, form) % (4 * 10 ** 8))


def fold(g: dict, d: dict, F: int, V: int, bare: int, describes, longest: int, name) -> dict:
    """The right replies with one piece for each thing: what only describes it goes into its vector. ``F``, ``V``: forms and meanings of the decoder, ``bare``: the form that says nothing; ``name(lists of meanings, forms)`` -> their numbers. -> {number: (meanings, form)} of all that came to be. Changes ``g``."""
    say, up, rel, way, long_ = g["say"], g["up"], g["rel"], g["way"], g["long"]
    means = (say >= 0) & (say < V * F)
    T, D = say.shape
    head = np.maximum(up, 0).astype(np.int64)
    bears = np.zeros((T, D), bool)
    t, y = np.nonzero((say >= 0) & (up >= 0))
    bears[t, up[t, y]] = True
    into = means & (say % F == bare) & np.isin(rel, describes) & (up >= 0) & ~bears & np.take_along_axis(means, head, 1)
    heads = {}
    for t, y in zip(*np.nonzero(into)):
        heads.setdefault((t, int(up[t, y])), []).append(int(y))
    keys = list(heads)
    parts = [sorted([int(say[k]) // F, *(int(say[k[0], y]) // F for y in heads[k])], reverse=True) for k in keys]
    forms = [int(say[k]) % F for k in keys]
    for k, n in zip(keys, name(parts, forms) if keys else ()):
        t, x = k
        for y in heads[k]:
            end, mine = way[t, x, long_[t, x] - 1], way[t, y, :long_[t, y]].copy()
            if long_[t, y] and d["up"][t, mine[-1]] != end and mine[-1] != end:      # it was found elsewhere: there first, and then where the thing is
                both = np.concatenate([mine, way[t, x, :long_[t, x]]])
                if len(both) > longest:
                    g["fine"][t] = False
                else:
                    way[t, x, :len(both)], long_[t, x] = both, len(both)
            g["peeks"][t, x] |= g["peeks"][t, y]
            say[t, y], up[t, y], long_[t, y], way[t, y] = -1, -1, 0, -1
        say[t, x] = n
    out = {int(say[k]): (p, f) for k, p, f in zip(keys, parts, forms)}
    for t in {k[0] for k in keys}:                              # no empty places between the pieces that are left
        left = np.nonzero(say[t] >= 0)[0]
        new = np.full(D + 1, -1)
        new[left] = np.arange(len(left))
        order = np.concatenate([left, np.nonzero(say[t] < 0)[0]])
        up[t] = new[up[t]]
        for x in (say, up, rel, way, long_, g["free"], g["peeks"]):
            x[t] = x[t][order]
    return out


@njit(cache=True)
def _next(far, barred, a, z):
    """The first step from ``a`` on the shortest way to ``z`` along links, not through what is ``barred``; -1 if there is none"""
    if far[a, z] > 0:
        return z
    G, big = len(far), 10 ** 6
    left, done = np.full(G, big), np.zeros(G, np.bool_)
    left[z] = 0
    while True:
        y = -1
        for q in range(G):
            if not done[q] and left[q] < big and (y < 0 or left[q] < left[y]):
                y = q
        if y < 0:
            return -1
        done[y] = True
        if y == a:
            break
        for q in range(G):
            if far[q, y] > 0 and not done[q] and (q == a or not barred[q]) and far[q, y] + left[y] < left[q]:
                left[q] = far[q, y] + left[y]
    best = -1
    for q in range(G):
        if far[a, q] > 0 and not barred[q] and far[a, q] + left[q] == left[a]:
            best = q                                            # of two as near, what was said later
    return best


@njit(cache=True)
def _along(way, long_, say, far, fine):
    """Each way step by step along links: what lay between two places that nothing joins is filled in"""
    longest, none = way.shape[2], np.zeros(far.shape[1], np.bool_)
    for t in range(len(way)):
        for y in range(way.shape[1]):
            if say[t, y] < 0 or long_[t, y] < 2 or not fine[t]:
                continue
            old, n = way[t, y, :long_[t, y]].copy(), 1
            for z in old[1:]:
                at = way[t, y, n - 1]
                while at != z and fine[t]:
                    at = _next(far[t], none, at, z)
                    if at < 0 or n >= longest:
                        fine[t] = False
                    else:
                        way[t, y, n] = at
                        n += 1
            long_[t, y] = n


def along(g: dict, far, lo: int):
    """``g``: the goals; ``far`` [T, N, N]: how far each two of what was heard are apart (naomi.rethink.linked), for the talks from ``lo`` on"""
    k = slice(lo, lo + len(far))
    _along(g["way"][k], g["long"][k], g["say"][k], far, g["fine"][k])


@njit(cache=True)
def _rest(t, y, say, layer, at, of, back, gsay, gup, gfree, gway, glen):
    """What the mind says of the whole (``y``) is written when the rest is right: is it?"""
    for z in range(gsay.shape[1]):
        if gsay[t, z] >= 0 and z != y and not gfree[t, z]:
            x = back[t, z]
            if x < 0 or say[t, x] != gsay[t, z] or gsay[t, z] == HOLE and glen[t, z] > 0 and at[t, x] != gway[t, z, glen[t, z] - 1]:
                q = z                                           # what hangs below it cannot be there yet
                while q >= 0 and q != y:
                    q = gup[t, q]
                if q != y:
                    return False
    for k in range(say.shape[1]):
        if layer[t, k] == DRAFT and of[t, k] < 0:
            return False
    return True


@njit(cache=True)
def _teach(b, i, say, up, rel, layer, at, how, far, things, into, gsay, gup, grel, gfree, gway, glen, gcopies, gpeeks):
    """See ``teach``"""
    n, (B, G), D = len(b), say.shape, gsay.shape[1]
    good, look, news, point, known = np.zeros((n, DEEDS), np.bool_), np.full(n, -1, np.int64), np.zeros((n, 32), np.bool_), np.full(n, -1, np.int64), np.ones(n, np.bool_)
    ready = np.zeros(B, np.bool_)
    of, back = np.full((B, G), -1, np.int64), np.full((B, D), -1, np.int64)      # which piece of the right reply each stands for, and the other way
    for t in range(B):
        todo = [(-1, -1)]
        while len(todo):
            p, g = todo.pop()
            mine = [x for x in range(G) if layer[t, x] == DRAFT and up[t, x] == p]
            want = [y for y in range(D) if gsay[t, y] >= 0 and gup[t, y] == g]
            for sharp in (0, 1):
                for y in want:
                    if back[t, y] >= 0:
                        continue
                    best, most = -1, -1
                    for x in mine:
                        if of[t, x] < 0 and rel[t, x] == grel[t, y] and (sharp or say[t, x] == gsay[t, y]):
                            kids = 1                            # of two that would do, the one with more on it that is right
                            for k in range(G):
                                if layer[t, k] == DRAFT and up[t, k] == x:
                                    for z in range(D):
                                        if gsay[t, z] >= 0 and gup[t, z] == y and gsay[t, z] == say[t, k] and grel[t, z] == rel[t, k]:
                                            kids += 1
                                            break
                            # what says something else is only made over where it can tell so itself: the top, what stands at what this rests on, or what already bears something right. Else it goes, and what is missing is added
                            if not sharp or p < 0 or how[t, x] == 0 or kids > 1 or glen[t, y] > 0 and at[t, x] == gway[t, y, glen[t, y] - 1]:
                                if kids > most:
                                    best, most = x, kids
                    if best >= 0:
                        of[t, best], back[t, y] = y, best
                        todo.append((best, y))
        ready[t] = True
        for x in range(G):
            if layer[t, x] == DRAFT and (of[t, x] < 0 or say[t, x] != gsay[t, of[t, x]]):
                ready[t] = False
        for y in range(D):
            if gsay[t, y] >= 0 and back[t, y] < 0:
                ready[t] = False
    for m in range(n):
        t, x = b[m], i[m]
        y = of[t, x]
        if y < 0:
            over = up[t, x]
            if over >= 0 and of[t, over] < 0:
                known[m] = False                                # it goes when what it hangs on goes
            else:
                good[m, DROP] = True
            continue
        right = say[t, x] == gsay[t, y] and (gsay[t, y] != HOLE or glen[t, y] == 0 or at[t, x] == gway[t, y, glen[t, y] - 1])
        kids = False
        for k in range(G):
            kids |= layer[t, k] == DRAFT and up[t, k] == x
        if right:
            for z in range(D):
                if gsay[t, z] >= 0 and back[t, z] < 0 and gup[t, z] == y:
                    good[m, ADD] = news[m, grel[t, z]] = True
            if gup[t, y] < 0:                                   # another tree beside this one: the first of them makes it
                one = True
                for z in range(y):
                    one &= not (gsay[t, z] >= 0 and gup[t, z] < 0 and back[t, z] >= 0)
                for z in range(D):
                    if one and gsay[t, z] >= 0 and gup[t, z] < 0 and back[t, z] < 0:
                        good[m, ADD] = news[m, TOP] = True
            if not good[m, ADD]:
                good[m, NOTHING] = True
            continue
        spot, way, long_ = at[t, x], gway[t, y], glen[t, y]
        if gcopies[t] and gup[t, y] < 0 and how[t, x] == 0 and not kids and y == 0:       # a first draft is made from the question
            start = -1
            for k in range(G):
                if layer[t, k] == ASKED and up[t, k] < 0:
                    start = k
                    break
            if spot == start:
                good[m, TAKE] = True
            else:
                good[m, LOOK], look[m] = True, start
            continue
        if gfree[t, y] and gup[t, y] >= 0 and at[t, x] == gway[t, y, max(glen[t, y] - 1, 0)] and not _rest(t, y, say, layer, at, of, back, gsay, gup, gfree, gway, glen):      # whether the rest is right it cannot see: practice waits, and that is not taught
            known[m], good[m, NOTHING] = False, True
            continue
        k = long_ - 1
        while k >= 0 and way[k] != spot:
            k -= 1
        if k == long_ - 1 and long_ > 0:
            if gsay[t, y] == HOLE:
                good[m, OPEN] = True
                continue
            if gsay[t, y] >= NOBODY or say[t, spot] == gsay[t, y] and layer[t, spot] >= 0:       # the same as what it looks at: nothing has to be made up
                good[m, NAME] = True
            else:
                good[m, WRITE], point[m] = True, gsay[t, y]
            if not kids and not gfree[t, y]:                    # and all that hangs there, if just that is right
                stack, hung, whole = [(spot, y)], 0, True
                while len(stack) and whole:
                    a, z = stack.pop()
                    whole &= things[t, a] == gsay[t, z]         # things, each with what describes it
                    ka = [q for q in range(G) if layer[t, q] >= 0 and up[t, q] == a and not into[t, q]]
                    kz = [q for q in range(D) if gsay[t, q] >= 0 and gup[t, q] == z]
                    whole &= len(ka) == len(kz)
                    if whole:
                        for q in kz:
                            hit = -1
                            for r in ka:
                                if things[t, r] == gsay[t, q] and rel[t, r] == grel[t, q]:
                                    hit = r
                            whole &= hit >= 0
                            hung += 1
                            if hit >= 0:
                                stack.append((hit, q))
                if whole and (hung or things[t, spot] != say[t, spot]):
                    good[m, TAKE] = True
        else:
            step = _next(far[t], layer[t] == DRAFT, spot, way[k + 1])
            if step < 0:
                known[m], good[m, NOTHING] = False, True
                continue
            known[m] = not gpeeks[t, y]                         # practice goes there, but that it should have looked there is not taught
            good[m, LOOK], look[m] = True, step          # not to be blank first: the top would then take the question over again, and so on without end, each step of it right
    return good, look, news, point, known, ready


def teach(b, i, say, g: dict, up, rel, layer, at, how, far, things, into):
    """For every piece (``b``: of which talk, ``i``: which node): ``good`` [n, DEEDS] all that brings it closer; ``look``: where to, if it looks on; ``news`` [n, relations]: as what a new piece is missing below it (as TOP: beside it); ``point``: the word it should write;
    ``known``: whether it may be learned from. And [B] ``ready``: the draft is right. ``say`` [B, G]: what each node is called by the decoder, HOLE for a blank piece; ``far`` [B, G, G]: naomi.rethink.linked; ``things`` [B, G]: what each is called with all that describes it, and ``into``: that it is in the vector of what it hangs on."""
    return _teach(*(np.ascontiguousarray(x).astype(np.int64) for x in (b, i, say, up, rel, layer, at, how, far, things, into)), *(g[k].astype(np.int64) for k in ("say", "up", "rel")), g["free"], g["way"].astype(np.int64), g["long"].astype(np.int64), g["copies"], g["peeks"])


@njit(cache=True)
def _needed(row, who, rel, up, turn, source, say, somebody, gsay, gfree, gway, glen, gpeeks):
    """See ``needed``"""
    T, N = row.shape
    top, need, alike = np.full((T, N), -1, np.int64), np.zeros((T, N), np.bool_), np.full((T, N), -1, np.int64)
    for t in range(T):
        mark = np.zeros(N, np.int64)
        for i in range(N):
            if turn[t, i] < 0:
                continue
            x = i
            while up[t, x] >= 0:
                x = up[t, x]
            top[t, i] = x
            key = (lambda q: somebody + who[t, q] if who[t, q] >= 0 else say[row[t, q]])
            h = key(i) * 1000003 + rel[t, i] * 7919 + (key(up[t, i]) * 611953 if up[t, i] >= 0 else 17)
            mark[x] += (h * 2654435761) % 1000000007          # what is said, in whatever order it is written down
        for i in range(N):
            if top[t, i] == i and source[t, i] != ASKED:
                alike[t, i] = i
                for j in range(i):
                    if top[t, j] == j and source[t, j] != ASKED and mark[j] == mark[i]:
                        alike[t, i] = j
                        break
        for y in range(gsay.shape[1]):
            if gsay[t, y] >= 0 and not gpeeks[t, y]:
                for k in range(glen[t, y]):
                    x = top[t, gway[t, y, k]]
                    if x >= 0 and source[t, x] != ASKED:
                        need[t, alike[t, x]] = True
    return top, need, alike


def needed(d: dict, say: np.ndarray, g: dict):
    """Which statements the reply rests on, by the ways as they were written down (``goals``, before ``along``). -> ``top`` [T, N] the statement that each node belongs to; ``need`` [T, N] at the tops: it is needed; ``alike`` [T, N] at the tops: the first statement that says just the same, and stands for all of them. What only somebody who knows the reply could look at (``peeks``) is not asked for."""
    a = {k: np.asarray(v).astype(np.int64) for k, v in d.items() if k in ("row", "who", "rel", "up", "turn", "source")}
    return _needed(a["row"], a["who"], a["rel"], a["up"], a["turn"], a["source"], say.astype(np.int64), NOBODY, g["say"], g["free"], g["way"].astype(np.int64), g["long"].astype(np.int64), g["peeks"])
