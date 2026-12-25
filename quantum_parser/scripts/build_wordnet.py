"""A wordnet for a language that NLTK's has none for, as a tab file that NLTK can load (Open Multilingual Wordnet format).

  python quantum_parser/scripts/build_wordnet.py de deu deWordNet.xml ili-map-pwn30.tab   ->  quantum_parser/lexicons/de_wordnet.tab.gz

The first file is a wordnet in WN-LMF whose synsets name their place in the Interlingual Index (``ili``), the second says
which Princeton 3.0 synset each such place is (https://github.com/globalwordnet/cili). Kept: single words whose synset has such
a place and is of the word's own part of speech. Source for German: OdeNet (https://github.com/hdaSprachtechnologie/odenet),
M. Siegel and F. Bond 2021, CC BY-SA 4.0; most of its links to Princeton were made automatically. CILI: CC BY 4.0.
"""
import gzip
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


def main(lang, code, lmf, ili_map):
    pwn = dict(line.rstrip("\n").split("\t")[:2] for line in open(ili_map, encoding="utf-8"))
    lexicon = ET.parse(lmf).getroot().find("Lexicon")
    ili = {s.get("id"): s.get("ili") for s in lexicon.findall("Synset")}
    out, seen = set(), Counter()
    for entry in lexicon.findall("LexicalEntry"):
        lemma = entry.find("Lemma")
        word, pos = lemma.get("writtenForm", "").lower(), lemma.get("partOfSpeech")
        if not word or any(c in word for c in " ()[]\t"):
            seen["not a single word"] += 1
            continue
        for sense in entry.findall("Sense"):
            at = pwn.get(ili.get(sense.get("synset")) or "")
            if at is None:
                seen["no Princeton synset"] += 1
            elif at[-1].replace("s", "a") != pos.replace("s", "a"):
                seen["other part of speech"] += 1
            else:
                out.add((at, word))
    path = Path(__file__).resolve().parents[1] / "lexicons" / f"{lang}_wordnet.tab.gz"
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
        f.write(f"# {code}: {lexicon.get('label')} {lexicon.get('version')}, {lexicon.get('license')}\n".encode())
        f.write("".join(f"{at}\t{code}:lemma\t{word}\n" for at, word in sorted(out)).encode())
    print(path.name, len({w for _a, w in out}), "words,", len({a for a, _w in out}), "synsets,", len(out), "pairs; senses left out:", dict(seen))


if __name__ == "__main__":
    main(*sys.argv[1:])
