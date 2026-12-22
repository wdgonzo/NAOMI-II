"""Count which pronoun people use after which word -> lexicons/<lang>_pronouns.json.gz.

After a noun or a name, the next third-person pronoun, if no other candidate comes between them, usually means it. Over
much text that says whether a king is a he, a ship an it or a she, and Anna a she, without a list of any of them. The
pronouns and what they mark (MALE, FEMALE, SOMETHING, PEOPLE) come from the lexicon of the language.

  python scripts/build_pronoun_counts.py --lang en --text FILE... --conllu FILE...
"""
import argparse
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
KINDS = ("MALE", "FEMALE", "SOMETHING", "PEOPLE")
TOKEN = re.compile(r"[^\W\d_]+|[.!?;:]|\n\s*\n")
REACH = 14          # words between the noun and the pronoun
LEAST = 3


def pronoun_kinds(lang):
    lex = json.loads((ROOT / "lexicons" / f"{lang}.json").read_text(encoding="utf-8"))["entries"]
    out = {}
    for w, e in lex.items():
        for r in e.get("readings", ()):
            d = r["dims"]
            if d.get("KNOWN") and any(d.get(k) for k in KINDS) and w not in out:
                out[w] = next(i for i, k in enumerate(KINDS) if d.get(k))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en")
    ap.add_argument("--text", nargs="*", default=[])
    ap.add_argument("--conllu", nargs="*", default=[])
    a = ap.parse_args()
    from src.parser.pos_tagger import always_a_name, simple_tag
    kinds = pronoun_kinds(a.lang)
    known = {}

    def is_noun(tok):
        w = tok.lower()
        if w not in known:
            known[w] = len(w) > 1 and (always_a_name(w, a.lang) or simple_tag(w).name in ("NOUN", "PROPN"))
        return known[w]

    texts = [Path(f).read_text(encoding="utf-8", errors="ignore") for f in a.text]
    texts += ["\n\n".join(x[9:] for x in open(f, encoding="utf-8") if x.startswith("# text = ")) for f in a.conllu]
    counts = defaultdict(lambda: [0] * len(KINDS))
    for text in texts:
        last, gap = None, 0
        for tok in TOKEN.findall(text):
            low = tok.lower()
            gap += 1
            if "\n" in tok:
                last = None
            elif low in kinds:
                if last and gap <= REACH:
                    counts[last][kinds[low]] += 1
                last = None                 # later pronouns may follow this one instead
            elif is_noun(tok):
                last, gap = low, 0
    words = {w: c for w, c in sorted(counts.items()) if sum(c) >= LEAST}
    total = [sum(c[i] for c in counts.values()) for i in range(len(KINDS))]
    out = ROOT / "lexicons" / f"{a.lang}_pronouns.json.gz"
    with gzip.GzipFile(out, "wb", mtime=0) as f:
        f.write(json.dumps({"kinds": KINDS, "total": total, "words": words}, separators=(",", ":"), ensure_ascii=False).encode())
    print(out, len(words), "words", total, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
