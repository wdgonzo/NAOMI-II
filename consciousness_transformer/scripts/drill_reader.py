"""Sentences for the reader (scripts/train_trees.py) of the kinds that the treebanks lack, marked as they are, from data/reading/drills_<lang>.json.

    python scripts/drill_reader.py OUT.conllu [--many 3000] [--seed 0] [--lang en]

Only words of the practice go in, none that the exams keep back (worlds.py)."""
import argparse
import json
import random
import re
from pathlib import Path

from worlds import Worlds, data, many

ROOT = Path(__file__).resolve().parents[1]


def sentences(n, seed=0, lang="en", part="train"):
    d = json.loads((ROOT / "data" / "reading" / f"drills_{lang}.json").read_text(encoding="utf-8"))
    w, r, a = Worlds(part, lang).w, random.Random(seed), data(lang)["spelling"]
    lists = {**{k: v for k, v in w.items() if isinstance(v, list) and all(isinstance(x, str) for x in v)}, **d["lists"]}
    never = set(data(lang)["never_many"])
    for _ in range(n):
        out = []
        for word in r.choices([x[1] for x in d["drills"]], [x[0] for x in d["drills"]])[0].split():
            form, pos, head, rel = word.rsplit("/", 3)
            m = re.fullmatch(r"\{(\w+)(\.s)?\}", form)
            if m:
                form = r.choice([x for x in lists[m[1]] if not (m[2] and x in never)])
                form = many(form, lang) if m[2] else form
            out.append([form, pos, head, rel])
        for x, y in zip(out, out[1:]):
            if x[0] == "a?":
                x[0] = a["a"][y[0][0].lower() in a["an"]]
        out[0][0] = out[0][0][0].upper() + out[0][0][1:]
        yield out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"), ap.add_argument("--many", type=int, default=3000), ap.add_argument("--seed", type=int, default=0), ap.add_argument("--lang", default="en"), ap.add_argument("--part", default="train")
    a = ap.parse_args()
    with open(a.out, "w", encoding="utf-8") as f:
        for i, s in enumerate(sentences(a.many, a.seed, a.lang, a.part)):
            joined = [k + 1 < len(s) and s[k + 1][1] in ("PUNCT",) or k + 1 < len(s) and s[k + 1][0].startswith("'") for k in range(len(s))]
            f.write(f"# sent_id = drill-{a.seed}-{i}\n# text = {''.join(x[0] + ('' if j or k + 1 == len(s) else ' ') for k, (x, j) in enumerate(zip(s, joined)))}\n")
            f.writelines(f"{k}\t{x[0]}\t{x[0].lower()}\t{x[1]}\t_\t_\t{x[2]}\t{x[3]}\t_\t{'SpaceAfter=No' if j else '_'}\n" for k, (x, j) in enumerate(zip(s, joined), 1))
            f.write("\n")


if __name__ == "__main__":
    main()
