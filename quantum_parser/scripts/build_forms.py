"""Count which parts of speech and base forms each written word has in human-annotated sentences (Universal Dependencies).

  python quantum_parser/scripts/build_forms.py es es_ancora-ud-train.conllu   ->  quantum_parser/lexicons/es_forms.json.gz
  python quantum_parser/scripts/build_forms.py en en_ewt-ud-train.conllu      ->  quantum_parser/lexicons/en_forms.json.gz

What the hand-made lexicon does not have ("than", Spanish "que") or has in one reading only ("so"), and for Spanish the base
form ("corre" -> correr). Only counts are kept, never sentences. Sources: UD_Spanish-AnCora (CC BY 4.0), UD_English-EWT
(CC BY-SA 4.0), Universal Dependencies.
"""
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

NOT_WORDS = {"PUNCT", "SYM", "X"}
SAME = {(r["upos"], r["ud"]): r["tag"] for r in json.loads((Path(__file__).resolve().parents[2] / "consciousness_transformer" / "data"
                                                            / "treebank" / "conversion_table.json").read_text())["tags"]}


def main(lang, paths):
    seen = defaultdict(Counter)
    for p in paths:
        for line in open(p, encoding="utf-8"):
            c = line.rstrip("\n").split("\t")
            if len(c) == 10 and c[0].isdigit() and c[3] not in NOT_WORDS and " " not in c[2] and "_" not in c[1]:
                seen[c[1].lower()][(SAME.get((c[3], c[7]), c[3]), c[2].lower())] += 1
    words = {w: [[t, lem, n] for (t, lem), n in k.most_common(6) if n * 50 >= sum(k.values())] for w, k in sorted(seen.items())}
    out = Path(__file__).resolve().parents[1] / "lexicons" / f"{lang}_forms.json.gz"
    with open(out, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
        f.write(json.dumps({"words": words}, ensure_ascii=False, separators=(",", ":")).encode())
    print(out.name, len(words), "words", out.stat().st_size, "bytes")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
