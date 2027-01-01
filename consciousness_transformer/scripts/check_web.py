"""How one comes to what a question needs in the web (naomi.web), and how much one has to look at on the way; with other sentences beside it or not.

    python scripts/check_web.py [PACK [HOW MANY TALKS]]       PACK: made ready to train on (scripts/train_clause.py --prepare); its talks are what lies there beside

Nothing is learned or chosen here: it tells what the web makes possible."""
import sys
import time

import torch

from naomi.tree import walk
from naomi.types import KIND_NAME
from naomi.web import FACTS, TALKS, Web
from talk import ROOT, Talk

NEEDS = [("Who is Marcus Vale?", ["Marcus Vale is a baker."]), ("Where does Marcus Vale live?", ["Marcus Vale lives in the old mill."]), ("What does Elena Voss have?", ["Elena Voss has a red bicycle."]),
         ("What color is Elena Voss's bicycle?", ["Elena Voss has a red bicycle."]), ("Does Tobias Renn like dogs?", ["Tobias Renn does not like dogs."]), ("What does Elena Voss like?", ["Elena Voss likes cats."]),
         ("Who broke the bridge?", ["A storm broke the bridge."]), ("Who broke the window?", ["Oskar Hahn broke the window."]), ("Is the bridge broken?", ["The bridge is broken."]), ("Where is the library?", ["The library is in the castle."]),
         ("Who painted the school?", ["Ada Brook painted the school."]), ("Is Tobias Renn tired?", ["Tobias Renn is a farmer.", "Every farmer is tired."]), ("Is Tobias Renn quiet?", ["Tobias Renn is a farmer.", "Every farmer is tired.", "Everybody who is tired is quiet."]),
         ("Is Hugo Lind taller than Elena Voss?", ["Hugo Lind is taller than Marcus Vale.", "Marcus Vale is taller than Elena Voss."]), ("Where is the lamp?", ["The lamp is in the kitchen."]), ("What did Oskar Hahn buy?", ["Oskar Hahn bought a lamp."]),
         ("How many horses does Tobias Renn have?", ["Tobias Renn has three horses."]), ("Is Elena Voss a doctor?", ["Elena Voss is a doctor."])]


def beside(web, pack, many):
    """Other talks, each a conversation that is over"""
    import gzip
    import pickle

    from clauses import CODES
    from train_clause import ready
    with gzip.open(pack, "rb") as f:
        c = ready(pickle.load(f), "cpu")[0]
    D, gen = c.train, torch.Generator().manual_seed(0)
    for lo in range(0, many, 50):
        ids, mix = c.order[torch.randint(len(c.order), (50,), generator=gen)], torch.randperm(CODES)
        o = D.objects(1, ids, mix, lambda x, b: torch.ones_like(b, dtype=torch.bool))
        at, top = o.at[:, 0].clone(), torch.arange(len(o))
        new = torch.randn(50 * 64, at.shape[1], generator=gen)
        new[:, :web.basic] = 0
        new = new / new.norm(dim=1, keepdim=True)
        k = torch.nonzero(o.who >= 0)[:, 0]                     # whoever is spoken of there is somebody else
        at[k] += new[o.of[k] * 64 + o.who[k] % 64] - D.code[mix[o.who[k] % CODES]]
        while bool((o.up[top] >= 0).any()):
            top = torch.where(o.up[top] >= 0, o.up[top], top)
        for t in range(50):
            mine = o.of == t
            for w in o.when[mine].unique().tolist():
                i = torch.nonzero(top == top[mine & (o.when == w)].max())[:, 0]
                back = torch.full((len(o) + 1,), -1, dtype=torch.long).index_put((i,), torch.arange(len(i)))
                web.add(at[i], back[o.up[i]], o.rel[i], TALKS)
            web.talk += 1


@torch.no_grad()
def main():
    t = Talk()
    web = Web(t.basic + t.near.big.shape[1], t.basic)
    if len(sys.argv) > 1:
        a = time.time()
        beside(web, sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
        print(f"{len(web)} other sentences beside it, {len(web.places)} knots; {(time.time() - a) / max(1, len(web)) * 1000:.1f} ms each")
    a, text = time.time(), t.read((ROOT / "data" / "talks" / "village_en.txt").read_text(encoding="utf-8").replace("\n", " "))
    at = {s.sentence.strip(): web.add(*x, FACTS) for s, x in zip(text, t.woven(text))}
    print(f"the village: {len(at)} sentences; {len(web)} trees and {len(web.places)} knots in all; {time.time() - a:.1f} s")
    t.names = {n.lemma for x in text for n, _d, _p in walk(x.root) if n.kind == KIND_NAME}
    all_, looked, far = 0, [], []
    for q, needs in NEEDS:
        t.new(), t.hear(q)
        x = t.woven(t.trees)[-1]
        start = [k for k in web.knots_of(x[0]) if k >= 0]
        steps, seen, now = [], set(), set(start)
        for s in needs:                                         # from what is asked about, and from what was found on the way
            way = web.way(sorted(now), at[s])
            steps.append(len(way) if way else None)
            if way:
                k = min((k for k in now if any(p[0] == at[s] for p in web.places[k])), key=lambda k: len(web.places[k]), default=None)
                seen |= {p[0] for p in web.places[k]} if k is not None else set()
                now |= set(web.leads(at[s]))
        ok = all(n is not None for n in steps)
        all_ += ok
        looked.append(len(seen)), far.extend(n for n in steps if n)
        print("reached" if ok else "NOT REACHED", "|", q, "| steps", steps, "| sentences at the knots that it goes through:", len(seen), "of", len(web))
    print(f"{all_} of {len(NEEDS)} reached; steps at most {max(far)}; looked at {sum(looked) / len(looked):.1f} sentences on average, and the list has {len(web)}")


if __name__ == "__main__":
    main()
