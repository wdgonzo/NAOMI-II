import torch,pickle,gzip
import train_clause as X; from naomi.clause import *; from clauses import CODES
R=pickle.load(gzip.open("/tmp/ready4.gz","rb")); C=X.ready(R,"cpu"); near=C[0].c.space.near; know=X.Known(R["facts"],near,C[0].c.space.basic,"cpu"); net=X.load("runs/clause_2026-12-30d/clause_best.pt")
for T in C:
    for D in (T.train,*(d for d,_ in T.tests.values())): D.says=near.big[R["says"]].float()
A=C[0]
for name in ("opposites nobody said","new words","new wording"):
    D,talks=A.tests[name]; r=X.score(net,D,talks,know=know)[0]; print("##",name,"finding itself",{k:r[k] for k in ("right","both","fact found","stays where nothing is needed","tag")},r.get("by kind",{}).get("known"),flush=True)
