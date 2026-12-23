"""What each pronoun says, as one soft point on the named USVS dimensions, counted from text in which people marked who or what
every pronoun stands for (UD GUM and UD AnCora). Nothing is set by hand: "him" comes out sharp, "lo" and "su" soft.

  python quantum_parser/scripts/build_soft_points.py en FILE.conllu ...      writes "readings" of pronouns in lexicons/en.json
  add --show to print only

SOMEONE, PEOPLE, SOMETHING: how often it stands for one person, several, or none; where nobody marked it, WordNet says how
person-like the noun is that it stands for; where nothing says, the use is not counted (animals count as someone if spoken of as he or
she). MALE, FEMALE: from the other mentions of the same person, against how often men and women are spoken of at all: a text about
men does not make "su" male. I, YOU: the person the annotation gives. KNOWN: personal pronouns point at what is known already.
MINE: possessives. THE_SAME: how often it is marked reflexive. Unspoken subjects are counted the same way where they are marked.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

LEX = Path(__file__).resolve().parents[1] / "lexicons"
FEW = 5                                     # fewer marked uses than this: the point of its commonest sister form is taken


def feats(s):
    return dict(x.split("=", 1) for x in s.split("|") if "=" in x)


def documents(files):
    for f in files:
        doc = []
        for line in open(f, encoding="utf-8"):
            if line.startswith("# newdoc") and doc:
                yield doc
                doc = []
            c = line.rstrip("\n").split("\t")
            if len(c) == 10 and "-" not in c[0]:
                doc.append((c[0], c[1].lower(), c[2], c[3], feats(c[5]), feats(c[9]).get("Entity", ""), c[7], c[8]))
        yield doc


def mentions(doc, order):
    """(entity, its type, index of its head token), for every marked mention; ``order``: the fields of a mark in this file."""
    open_, out = [], []
    for i, tok in enumerate(doc):
        for m in re.finditer(r"\(([^()]*)|\)|([^()]+)\)", tok[5]):
            if m[0].startswith("("):
                p = m[1].split("-")
                open_.append((p[order["id"]], p[order["type"]], p[order["head"]].split(",")[0], i))
                continue
            if m[2] and m[2].split("-")[0] and any(o[0] == m[2].split("-")[0] for o in open_):
                j = max(k for k, o in enumerate(open_) if o[0] == m[2].split("-")[0])
            elif open_:
                j = len(open_) - 1
            else:
                continue
            e, t, h, start = open_.pop(j)
            span = [k for k in range(start, i + 1)]
            out.append((e, t, span[min(len(span), int(h) if h.isdigit() else 1) - 1], len(span)))
    return out


@lru_cache(maxsize=None)
def person_like(lemma, wn_lang):
    """How much of a noun's use is of a person, by its WordNet meanings (the first ones are the usual ones); None: not in it."""
    from nltk.corpus import wordnet as wn
    got = [(1.0 / (i + 1), any(h.name() == "person.n.01" for h in s.closure(lambda x: x.hypernyms() + x.instance_hypernyms())) or s.name() == "person.n.01")
           for i, s in enumerate(wn.synsets(lemma, "n", lang=wn_lang))]
    return sum(w for w, p in got if p) / sum(w for w, _p in got) if got else None


def aliveness(doc, ms, kinds, many=False):
    """How likely what a chain is about is a person: the people who marked it say so; else its nouns do. None: nothing says."""
    kinds = {k: v for k, v in kinds.items() if k not in ("other", "number", "")}       # these marks leave it open
    if kinds:                                   # a team or a government spoken of as "they" is its people
        return (kinds.get("person", 0) + (kinds.get("organization", 0) if many else 0)) / sum(kinds.values())
    said = [x for x in (person_like(doc[h][2], WN[0]) for _t, h, _n in ms if doc[h][3] == "NOUN") if x is not None]
    if said:
        return sum(said) / len(said)
    return 0.0 if any(doc[h][3] in ("VERB", "ADJ") for _t, h, _n in ms) else None       # what was said, not anybody


WN = ["eng"]


def count(files, order):
    use, sex_all, sexes, kind_all = defaultdict(Counter), Counter(), defaultdict(Counter), {True: Counter(), False: Counter()}
    for doc in documents(files):
        chains = defaultdict(list)
        for e, t, h, n in mentions(doc, order):
            chains[e].append((t, h, n))
        for e, ms in chains.items():
            loose = e.startswith("NOCOREF")                         # one mark for all that is not followed up: no chain
            kinds = Counter(t for t, _h, _n in ms if t)
            seen = Counter(doc[h][4]["Gender"] for t, h, _n in ms if doc[h][3] in ("NOUN", "PRON", "DET") and doc[h][4].get("Gender") in ("Masc", "Fem"))
            many = Counter(doc[h][4]["Number"] for t, h, _n in ms if doc[h][3] in ("NOUN", "PRON") and "Number" in doc[h][4])
            crowd = many.get("Plur", 0) > many.get("Sing", 0)
            of = aliveness(doc, ms, kinds, crowd) if not loose else None
            if of is not None and len(ms) > 1:                      # what is spoken of again: only that can a pronoun stand for
                kind_all[crowd]["alive"] += of
                kind_all[crowd]["thing"] += 1 - of
            if not loose and (aliveness(doc, ms, kinds) or 0) > 0.5 and seen and many.get("Sing", 0) >= many.get("Plur", 0):
                sex_all[seen.most_common(1)[0][0]] += 1
            for t, h, n in ms:
                w, f = doc[h][1], doc[h][4]
                gap = "." in doc[h][0]
                if not gap and (f.get("PronType") != "Prs" or n > 1):
                    continue
                if gap:
                    v = next((x for x in doc[h + 1:h + 60] if x[0] == re.split(r"[:|]", doc[h][7])[0]), None) or next((x for x in doc[h + 1:h + 60] if x[0] == re.split(r"[:|]", doc[h][6])[0]), None)
                    if v is None or v[3] not in ("VERB", "AUX"):
                        continue
                    if v[4].get("Person", "3") != "3":
                        continue
                    f, w = v[4], "(many)" if v[4].get("Number") == "Plur" else "(one)"
                rest = Counter(many)
                if f.get("Number") in rest and not gap:
                    rest[f["Number"]] -= 1
                plural = f.get("Number") == "Plur" if "Number" in f and f.get("Poss") != "Yes" else rest.get("Plur", 0) > rest.get("Sing", 0)
                if f.get("Poss") == "Yes" and f.get("Number[psor]"):
                    plural = f["Number[psor]"] == "Plur"
                alive = 1.0 if f.get("Person") in ("1", "2") else aliveness(doc, ms if not loose else [(t, h, n)], Counter([t]) if t else kinds if not loose else Counter(), plural)
                if alive is None or (loose and t in ("", "other", "number") and alive < 1.0):
                    continue                                        # nothing says who or what
                w = (w, f.get("Poss") == "Yes")
                u = use[w]
                u["n"] += 1
                u["person " + f.get("Person", "3")] += 1
                u["mine"] += f.get("Poss") == "Yes"
                u["same"] += f.get("Reflex") == "Yes"
                own = Counter(seen)
                if f.get("Gender") in own and not gap:
                    own[f["Gender"]] -= 1                           # the others say who it is, not the word itself
                if t == "animal" and +own:
                    alive = 1.0
                u["people" if plural else "someone"] += alive
                u["something"] += 1 - alive
                if alive > 0.5 and not plural and +own and not loose:
                    sexes[w][own.most_common(1)[0][0]] += 1
        for tok in doc:                                             # reflexives are often not marked as anybody
            if tok[4].get("PronType") == "Prs" and tok[4].get("Reflex") == "Yes" and not tok[5]:
                use[(tok[1], tok[4].get("Poss") == "Yes")]["same unmarked"] += 1
    return use, sexes, sex_all, kind_all


def points(use, sexes, sex_all, kind_all):
    out = {}
    for w, u in use.items():
        n = u["n"]
        if n < FEW:
            continue
        first, second = u["person 1"] / n, u["person 2"] / n
        p = {"KNOWN": 1.0}
        if first + second > 0.5:
            p = {"I": first, "YOU": second, "PEOPLE": u["people"] / n}
        else:
            crowd = u["people"] > u["someone"]
            live, dead = (u["someone"] + u["people"]) / kind_all[crowd]["alive"], u["something"] / kind_all[crowd]["thing"]
            live = live / (live + dead)                             # against how often people and things are spoken of at all
            of_live = u["someone"] / max(1e-9, u["someone"] + u["people"])
            p.update(SOMEONE=live * of_live, PEOPLE=live * (1 - of_live), SOMETHING=1 - live)
            m, f = (sexes[w][g] / max(1, sex_all[g]) + FEW / max(1, sum(sex_all.values())) for g in ("Masc", "Fem"))
            if u["someone"] > 0:                                    # with little to go on it leans to neither
                p.update(MALE=p["SOMEONE"] * m / (m + f), FEMALE=p["SOMEONE"] * f / (m + f))
        p["MINE"] = u["mine"] / n
        p["THE_SAME"] = (u["same"] + u["same unmarked"]) / (n + u["same unmarked"])
        out[w] = {k: round(v, 2) for k, v in p.items() if v >= 0.05}
    return out


def pooled(use, sexes):
    """An unspoken somebody where the language's texts do not mark any: all that is spoken of in the third person, together."""
    for name, live in (("(one)", "someone"), ("(many)", "people")):
        if (name, False) not in use:
            for w in [w for w in use if use[w]["person 3"] and use[w][live] >= use[w]["people" if live == "someone" else "someone"]
                      and not use[w]["mine"] and not use[w]["same"]]:
                if (live == "people") == (use[w]["people"] > use[w]["someone"]):
                    use[(name, False)].update({k: v for k, v in use[w].items()})
                    sexes[(name, False)].update(sexes[w])


def write(lang, use, pts):
    """The counted points take the place of the pronouns' readings; what a word is besides (Spanish "la" the article) stays."""
    path = LEX / f"{lang}.json"
    text = path.read_text(encoding="utf-8")
    entries, new = json.loads(text)["entries"], defaultdict(list)
    for (w, whose), dims in sorted(pts.items(), key=lambda x: -use[x[0]]["n"]):
        if re.fullmatch(r"[^\W\d_]+|\(\w+\)", w) and w != "one":            # "one" is a number as well: its uses here are few
            new[w].append({"pos": ["DET", "PRON"] if whose else ["PRON"], "dims": dims, "counted": use[(w, whose)]["n"]})
    fresh = []
    for w, rs in new.items():
        old = entries.get(w, {"tag": "PRON"})
        gone = {"PRON"} | ({"DET"} if any("DET" in x["pos"] for x in rs) else set())
        keep = [x for x in old.get("readings", []) if not set(x.get("pos", ())) & gone or "PRON" not in x["pos"] and not any("DET" in y["pos"] for y in rs)]
        line = f'"{w}": ' + json.dumps({**old, "readings": keep + rs}, ensure_ascii=False)
        if w in entries:
            text, n = re.subn(r'^"' + re.escape(w) + r'": \{.*\}(,?)$', lambda m: line + m[1], text, flags=re.M)
            assert n == 1, (w, n)
        else:
            fresh.append(line + ",")
    text = text.replace('"entries": {\n', '"entries": {\n' + "".join(x + "\n" for x in fresh), 1)
    json.loads(text)
    path.write_text(text, encoding="utf-8")
    print(f"{lang}: {len(new)} words written, {len(fresh)} of them new")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lang")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    WN[0] = {"en": "eng", "es": "spa"}[a.lang]
    for line in open(a.files[0], encoding="utf-8"):
        if line.startswith("# global.Entity"):
            names = line.split("=", 1)[1].strip().split("-")
            break
    order = {"id": 0, "type": names.index("etype"), "head": names.index("head") if "head" in names else names.index("minspan")}
    got = count(a.files, order)
    use, sexes, sex_all, kind_all = got
    pooled(use, sexes)
    pts = points(*got)
    print("spoken of:", dict(sex_all), "one:", dict(kind_all[False]), "several:", dict(kind_all[True]))
    for w in sorted(pts, key=lambda w: -use[w]["n"]):
        print(f"{w[0] + (" (whose)" if w[1] else ""):20s}{use[w]['n']:6d}  {pts[w]}   {dict(sexes[w])}")
    if not a.show:
        write(a.lang, use, pts)


if __name__ == "__main__":
    main()
