"""Count what the endings of words usually mean, in human-annotated sentences (Universal Dependencies).

  python quantum_parser/scripts/build_endings.py en en_ewt-ud-train.conllu     ->  quantum_parser/lexicons/en_endings.json.gz
  python quantum_parser/scripts/build_endings.py es es_ancora-ud-train.conllu  ->  quantum_parser/lexicons/es_endings.json.gz

"-a" is usually feminine, "-o" on a Spanish verb usually "I": tendencies with weights, never rules. Each ending (1 to 4
letters, and "^word" for a whole word) has the share of its words that are of each class, person and number, gender, verb
form and degree (taller, tallest). Endings are counted over different words, so that "is" does not decide what "-s" means. Only counts are kept.
Sources: UD_English-EWT (CC BY-SA 4.0), UD_Spanish-AnCora (CC BY 4.0).
"""
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

OPEN = ("NOUN", "VERB", "ADJ", "ADV", "PROPN", "AUX", "NUM")
MIN_WORDS, MIN_TOKENS = 8, 2


def main(lang, paths):
    words, case = defaultdict(lambda: defaultdict(Counter)), defaultdict(Counter)
    lexicon = Path(__file__).resolve().parents[1] / "lexicons" / f"{lang}.json"
    marked = json.loads(lexicon.read_text(encoding="utf-8")).get("case_marked_on", ["PRON"])     # German: "der", "dem" too
    says = {"VERB": defaultdict(Counter), "NOUN": defaultdict(Counter)}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            c = line.rstrip("\n").split("\t")
            if len(c) == 10 and c[3] in marked and ("|" + c[5]).count("|Case="):          # "him", "lo": not who does it but whom it is done to
                ks = dict(kv.split("=", 1) for kv in c[5].split("|") if "=" in kv)["Case"].split(",")
                case[c[1].lower()].update({k: 1 / len(ks) for k in ks})
            if len(c) != 10 or not c[0].isdigit() or c[3] not in OPEN or not c[1].isalpha():
                continue
            f = dict(kv.split("=", 1) for kv in c[5].split("|") if "=" in kv)
            w = words[c[1].lower()]
            w["tag"][c[3]] += 1
            if c[3] in says:            # "walked": before now; "kings": many. A participle or an infinitive says no time by itself.
                value = f.get("Number") if c[3] == "NOUN" else f.get("Tense") if f.get("VerbForm") == "Fin" else None
                says[c[3]][c[1].lower()][value or "-"] += 1
            if c[3] in ("VERB", "AUX"):
                w["form"][f.get("VerbForm", "-")] += 1
                if "Person" in f:
                    w["person"][f["Person"][0] + f.get("Number", "-")[0].lower()] += 1
                if f.get("Mood") == "Imp":
                    w["mood"]["Imp"] += 1
            if c[3] in ("ADJ", "ADV"):
                w["degree"][f.get("Degree", "Pos")] += 1
            if "Gender" in f:
                w["gender"][f["Gender"].split(",")[0]] += 1
    ends, out = defaultdict(lambda: defaultdict(Counter)), {}
    how_many = Counter()
    for w, kinds in words.items():
        n = sum(kinds["tag"].values())
        if n >= MIN_TOKENS:
            out["^" + w] = {k: {v: round(x / n, 3) for v, x in c.items() if x >= 0.03 * n} for k, c in kinds.items() if k != "tag"}
            out["^" + w] = {"n": n, **{k: v for k, v in out["^" + w].items() if v}}
            if out["^" + w].get("degree", {}).get("Pos", 0) >= 0.5 and w[-2:] not in ("er", "or", "st"):      # nothing to say: most words
                out["^" + w].pop("degree")
            if len(out["^" + w]) == 1:
                del out["^" + w]
        for m in range(1, 5):
            if len(w) > m + 1:
                how_many[w[-m:]] += 1
                for k, c in kinds.items():
                    for v, x in c.items():
                        ends[w[-m:]][k][v] += x / n
    for w, c in case.items():
        n = sum(c.values())
        if n >= MIN_TOKENS:
            old = out.get("^" + w, {"n": round(n)})
            out["^" + w] = {**old, "case": {k: round(x / n, 3) for k, x in c.items() if x >= 0.03 * n}}
    for e, kinds in ends.items():
        n = how_many[e]
        if n >= MIN_WORDS:
            of = {k: sum(c.values()) if k == "degree" else n for k, c in kinds.items()}       # taller, not teacher: of the words that have degrees
            out[e] = {"n": n, **{k: {v: round(x / of[k], 3) for v, x in c.items() if x >= 0.03 * of[k]} for k, c in kinds.items() if k != "degree" or set(c) != {"Pos"}}}
    what = {}
    for tag, ws in says.items():
        by, met = defaultdict(Counter), Counter()
        for w, c in ws.items():
            n = sum(c.values())
            if n >= MIN_TOKENS:
                by["^" + w], met["^" + w] = c, n
            for e in (w[-m:] for m in range(1, 5) if len(w) > m + 1):
                met[e] += 1
                by[e].update({v: x / n for v, x in c.items()})
        what[tag] = {e: {"n": met[e], **{v: round(x / met[e], 3) for v, x in c.items() if v != "-" and x >= 0.03 * met[e]}}
                     for e, c in sorted(by.items()) if met[e] >= (MIN_TOKENS if e[0] == "^" else MIN_WORDS)}
    path = Path(__file__).resolve().parents[1] / "lexicons" / f"{lang}_endings.json.gz"
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
        f.write(json.dumps({"endings": dict(sorted(out.items())), "says": what}, ensure_ascii=False, separators=(",", ":")).encode())
    print(path.name, sum(not e.startswith("^") for e in out), "endings,", sum(e.startswith("^") for e in out), "words,", path.stat().st_size, "bytes")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
