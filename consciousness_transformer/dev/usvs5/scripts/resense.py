"""Guessed senses of definitions chosen anew by what each sense is said of (place.py: said_of).   python scripts/resense.py   sides_v1.pkl -> sides.pkl"""
from place import *
from build_usvs3 import definitions
A = Axes(); P = Senses(A); S = A.S; sides, _f = pickle.load(open(TMP / "sides_v1.pkl", "rb")); D = definitions(A.at); ch = n = 0; out = {}
for x, q in sides.items():
    out[x] = []
    for t, who, r, w in q:
        if who == "usual" and S[t].rsplit(".", 2)[1] in "as":
            k = P.pick(x, w); n += 1; ch += k is not None and k != t; t = k if k is not None else t
        out[x].append((t, who, r, w))
fit = {}
for x in D:
    if S[x].rsplit(".", 2)[1] == "n":
        for t, c, who, i, _n in D[x][1]:
            if who == "usual" and S[t].rsplit(".", 2)[1] in "as":
                k = P.pick(x, D[x][0][i].lower())
                if k is not None: fit[x, t] = k
pickle.dump((out, fit), open(TMP / "sides.pkl", "wb")); print("chosen anew", ch, "of", n)
