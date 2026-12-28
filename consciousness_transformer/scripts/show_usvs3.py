"""Adding to USVS 3, checked: a made-up word and a new fact go in without a new build; what changed, and that nothing else did.

  python scripts/show_usvs3.py

(1) and (2) are checked against a whole new build from the same links: the points must be the same. (3) every value is the sum of the ways that ``why`` prints."""
import numpy as np
from scipy import sparse

from build_usvs3 import Space3, wordnet


def table(sp):
    m = {k: getattr(sp, k).tocsr().copy() for k in ("points", "lies", "kinds")}
    return m


def differ(before, after):
    """(rows of old meanings that changed, largest change of any other old value)"""
    out = set()
    for k in before:
        a, b = before[k], after[k]
        d = abs(b[:a.shape[0], :a.shape[1]] - a)
        d.data[d.data < 1e-12] = 0
        d.eliminate_zeros()
        out |= set(np.flatnonzero(np.diff(d.tocsr().indptr)))
        new = b[:a.shape[0], a.shape[1]:].tocsr()
        out |= set(np.flatnonzero(np.diff(new.indptr)))
    return out


def main():
    S, E, _held, met = wordnet()
    sp = Space3(S, E, met)
    print("\n1. A MADE-UP WORD: a 'florp' is a kind of dog, small, not dangerous, used for hunting")
    was = table(sp)
    got = sp.add([("florp.n.01", "hyp", "dog.n.01", 1, "told"), ("florp.n.01", "gloss", "small.a.01", .6, "told"), ("florp.n.01", "gloss", "dangerous.a.01", -.6, "told"),
                  ("florp.n.01", "gloss", "hunt.v.01", .4, "told")], new=["florp.n.01"])
    print("   meanings that changed:", list(got), "| old points that changed:", len(differ(was, table(sp))))
    p = got["florp.n.01"]
    print("   its point:", {k: round(v, 2) for k, v in sorted(p.items(), key=lambda x: -abs(x[1]))[:14]}, f"... {len(p)} values")
    print("   why about:canine.n.02?", sp.why("florp.n.01", "about:canine.n.02"))

    print("\n2. A NEW FACT about an old meaning: puppies chew (sure: .5)")
    was = table(sp)
    got = sp.add([("puppy.n.01", "gloss", "chew.v.01", .5, "told")])
    odd = differ(was, table(sp))
    print("   meanings that changed:", {k: {d: round(x, 3) for d, x in v.items()} for k, v in got.items()}, "| the same ones by comparing all points:", {sp.S[i] for i in odd} == set(got))
    got = sp.add([("dog.n.01", "gloss", "loyal.a.01", .5, "told")])
    print(f"   'dogs are loyal' changes {len(got)} meanings: dog and what is a kind of it:", list(got)[:6], "florp too:", "florp.n.01" in got, "| in florp:", {k: round(v, 3) for k, v in got["florp.n.01"].items() if abs(v) > .05})
    was = table(sp)
    got = sp.add([("glimmy.a.01", "ant", "loud.a.01", 1, "told")], new=["glimmy.a.01"])
    print("   'glimmy' is the opposite of loud:", {k: {d: round(x, 2) for d, x in v.items()} for k, v in got.items()}, "| old points changed:", len(differ(was, table(sp))))

    print("\n3. The same by a whole new build, from all links at once")
    mine = table(sp)
    again = object.__new__(Space3)
    again.__dict__.update(sp.__dict__)
    again._make(lambda *_a: None)
    old = len(S) + 1                                    # with the florp; the opposite added last is not among the links
    gap = max(abs((mine[k][:old] - getattr(again, k)[:old]).data).max(initial=0) if k != "points" else abs((mine[k][:old, :old] - getattr(again, k)[:old, :old]).data).max(initial=0) for k in ("points", "lies"))
    print("   largest difference in any value:", gap)

    rng = np.random.default_rng(1)
    worst, ways = 0.0, []
    P, L = sp.points.tocsr(), sp.lies.tocsr()
    for i in rng.integers(len(S), size=300):
        for m, name, size in ((P, lambda j: f"about:{sp.S[j]}", 1.0), (L, lambda j: sp.scales[j][0], sp.W["scale"])):
            js = m.indices[m.indptr[i]:m.indptr[i + 1]]
            if len(js):
                j = int(rng.choice(js))
                way = sp.why(sp.S[i], name(j))
                worst = max(worst, abs(sum(v for v, _p in way) - m[i, j] * size))
                ways.append(len(way))
    print(f"\n4. WHY: {len(ways)} values drawn at random; the ways printed add up to the value, largest gap {worst:.4f} (rounding); ways to a value: mean {np.mean(ways):.1f}, most {max(ways)}")
    for s, d in (("own.v.01", "about:have.v.01"), ("have.v.01", "about:own.v.01"), ("puppy.n.01", "about:young.a.01"), ("lukewarm.s.01", "scale:warm.a.01/cool.a.01"), ("vegetation.n.01", "about:animal.n.01"), ("hot.a.01", "about:cold.a.01")):
        print("  ", s, d, [(v, w) for v, w in sp.why(s, d)[:3]])


if __name__ == "__main__":
    main()
