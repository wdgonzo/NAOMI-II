"""A few hundred broad kinds as readable dimensions: how much of a person, an animal, a dish a meaning is. Graded: half what the wordnet files it under, half what its facts say it is like (closed-form regression, a sum over named facts).
Kinds are taken from the broadest down as long as they tell something that those before do not.   -> tmp/kinds.npz"""
from bench import *
from settle2 import learn
def kinds(U, least=40):
    par = [[U.at[h.name()] for h in U.N[s].hypernyms() + U.N[s].instance_hypernyms()] for s in U.S]; up = {}
    def above(x):
        if x not in up:
            o = {x}
            for h in par[x]: o |= above(h)
            up[x] = o
        return up[x]
    cnt = defaultdict(list)
    for x in range(len(U.S)):
        if U.pos[x] in "nv":
            for h in above(x): cnt[h].append(x)
    met = {p: int((U.met & (U.pos == p)).sum()) for p in "nv"}; c = []
    for h, xs in cnt.items():
        m = [x for x in xs if U.met[x]]; p = len(m) / met[U.pos[h]]
        if len(m) >= least and p < .6: c.append((-(p * np.log(p) + (1 - p) * np.log(1 - p)) * met[U.pos[h]], h, xs))
    c.sort(key=lambda t: -t[0]); return c
if __name__ == "__main__":
    U = USVS5(); F = np.hstack([U.B["facts"], U.B["web"]]).astype(np.float32); n = len(U.S); rng = np.random.default_rng(0); idx = {p: np.flatnonzero(U.met & (U.pos == p)) for p in "nv"}; keep, cols, hard, names = [], [], [], []
    for e, h, xs in kinds(U):
        y = np.zeros(n, np.float32); y[xs] = 1; i = idx[U.pos[h]]; v = y[i] - y[i].mean(); v /= np.linalg.norm(v)
        if any(U.pos[k] == U.pos[h] and abs(float(v @ w)) > .8 for k, w in keep): continue
        keep.append((h, v)); tr = i if len(i) < 9000 else rng.choice(i, 9000, False); mu, b, _e, _a = learn(F[tr], y[tr], np.ones(len(tr)), (3, 10, 30)); cols.append(np.clip(F @ b + mu, -.5, 1.5)); hard.append(y); names.append(U.S[h])
        if len(keep) >= 260: break
    np.savez(TMP / "kinds.npz", soft=np.array(cols, np.float32).T, hard=np.array(hard, np.float32).T, names=np.array(names)); print(len(names), names[:60])
