"""Learn from plain text how often a word is a name when it opens a sentence -> lexicons/<lang>_casing.json.gz.

A capital in the middle of a sentence marks a name; at the start every word has one, so there it says nothing by itself.
For every word this counts: capitalised inside a sentence (m), capitalised at a sentence start (s), not capitalised (l).
Names open sentences at some rate r per inside occurrence (measured on words that are never lower case), other words at some
rate q per lower-case occurrence (measured on words never capitalised inside a sentence). So P(name | the word opens a
sentence) = r*m / (r*m + q*l). No word is listed by hand; the counts are kept, so every decision can be traced.

  python scripts/build_casing.py --lang en --text FILE... --conllu FILE...
"""
import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "lexicons"
TOKEN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?|[.!?:;\"“”‘’()\[\]*—-]|\n\s*\n")
OPENERS = set(".!?:;\"“”‘’()[]*—-")     # after any of these a capital may only mark a start


def count(text, m, s, low):
    start = True
    for tok in TOKEN.findall(text):
        if not tok[0].isalpha():
            start = tok in OPENERS or "\n" in tok
            continue
        w = re.split("['’]", tok)[0]
        if len(w) > 1 and w.isupper():      # a heading or an abbreviation
            start = False
            continue
        if w[0].isupper():
            (s if start else m)[w.lower()] += 1
        else:
            low[w.lower()] += 1
        start = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en")
    ap.add_argument("--text", nargs="*", default=[])
    ap.add_argument("--conllu", nargs="*", default=[])
    a = ap.parse_args()
    m, s, low = Counter(), Counter(), Counter()
    for f in a.text:
        count("\n".join(x for x in Path(f).read_text(encoding="utf-8", errors="ignore").splitlines() if not x.startswith("#")), m, s, low)
    for f in a.conllu:
        for line in open(f, encoding="utf-8"):
            if line.startswith("# text = "):
                count("\n\n" + line[9:], m, s, low)
    pure = [w for w in m if not low[w] and m[w] >= 5]
    rate = sum(s[w] for w in pure) / sum(m[w] for w in pure)
    plain = [w for w in low if not m[w] and low[w] >= 5]
    word_rate = sum(s[w] for w in plain) / sum(low[w] for w in plain)
    words = {w: [m[w], s[w], low[w]] for w in sorted(m) if m[w] >= 2}
    out = OUT / f"{a.lang}_casing.json.gz"
    with gzip.GzipFile(out, "wb", mtime=0) as f:
        f.write(json.dumps({"name_start_rate": round(rate, 4), "word_start_rate": round(word_rate, 4), "words": words}, ensure_ascii=False, separators=(",", ":")).encode())
    print(out, len(words), "words, start rates", round(rate, 3), round(word_rate, 3), out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
