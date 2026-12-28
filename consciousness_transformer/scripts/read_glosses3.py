"""The definitions of the wordnet as links from meaning to meaning.  -> data/usvs3/gloss_links.json.gz

  python scripts/read_glosses3.py /path/to/glosstag/data/ann

Source: the Princeton WordNet Gloss Corpus (https://github.com/own-pt/glosstag, WordNet licence: may be copied, changed and passed on with its
notice). There the words of each definition were tied to their meaning, two thirds by hand. Each link keeps who said so:
  man   a person chose the meaning
  auto  the project's own program chose it
  one   nobody chose, but the word has one meaning only
  usual nobody chose: the meaning of the word that was met most in SemCor (the counts that WordNet brings along). A guess: its share says how sure
One line of the file: {"of": meaning, "text": definition, "links": [[meaning, share, who, place of the word, word]], "words": [the words]}. Examples are left out."""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "usvs3" / "gloss_links.json.gz"
POS = {"1": "n", "2": "v", "3": "as", "4": "r", "5": "as"}


def wordnet_as_named():
    """The wordnet with the names that data/usvs was built with. NLTK 3.10 counts "able.s.04" as "able.s.03" (satellites by themselves, no longer
    together with the heads): 2,007 meanings would go by another's name or none. The names are set right on the synsets that NLTK keeps."""
    from nltk.corpus import wordnet as wn
    for s in wn.all_synsets():
        lemma, p, _n = s.name().rsplit(".", 2)
        s._name = f"{lemma}.{p}.{wn._lemma_pos_offset_map[lemma]['a' if p == 's' else p].index(s.offset()) + 1:02d}"
    return wn, {s.name(): s for s in wn.all_synsets()}


def main():
    wn, _named = wordnet_as_named()
    at, by_key, meant = {}, {}, {}
    for s in wn.all_synsets():
        at[s.pos(), s.offset()] = s
        for l in s.lemmas():
            by_key[l.key()] = s
            for p, tags in POS.items():
                if s.pos() in tags and p in "1234":
                    meant.setdefault((l.name().lower(), p), {})[s.name()] = l.count()
    who, out, bad = Counter(), {}, 0
    for f in sorted(Path(sys.argv[1]).glob("*.jl")):
        for line in f.open(encoding="utf-8"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:        # one line of the release (1 of 117,659) is broken
                bad += 1
                continue
            s = at[d["type"], int(d["ofs"])]
            toks, inside = [], False
            for t in d["tokens"]:
                if "action" in t:
                    inside = t["action"] == "open" if t["kind"] == ["def"] else inside if t["kind"] != ["ex"] else False
                elif inside:
                    toks.append(t)
            told = {x for t in toks if t["kind"][0] == "glob" and t.get("senses") for x in t["kind"][1:]}
            words, links = [], []
            for t in toks:
                if t["kind"][0] != "glob":
                    words.append(t["form"].lower())
                if t["kind"][0] == "cf" and set(t["kind"][1:]) & told or t.get("tag") == "ignore" and t.get("type") != "num":
                    continue
                here, share = len(words) - (t["kind"][0] != "glob"), {}       # a word of several parts is named before them
                got = {by_key[k].name() for k in t.get("senses", ()) if k in by_key}
                if got:
                    share, by = {g: 1 / len(got) for g in got}, t["tag"]
                elif t["kind"][0] != "glob":
                    for lem in t.get("lemmas", ()) if t.get("type") != "num" else [f"{l}%{p}" for l in t.get("lemmas", ()) for p in "13"]:       # numbers were passed over there
                        w, _, p = lem.partition("%")
                        for g, c in meant.get((w.lower(), p[:1]), {}).items():
                            share[g] = c + 1.0
                    by = "one" if len(share) == 1 else "usual"
                    whole = sum(share.values())
                    share = {g: c / whole for g, c in sorted(share.items(), key=lambda x: (-x[1], x[0]))[:1]}      # the likeliest
                share.pop(s.name(), None)
                if share:
                    who[by] += 1
                    links += [[g, round(c, 3), by, here, t.get("form") or "_".join(x.partition("%")[0] for x in t.get("lemmas", ())[:1])] for g, c in sorted(share.items())]
            out[s.name()] = {"of": s.name(), "text": " ".join(words), "words": words, "links": links}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(OUT, "wb", mtime=0) as f:
        for k in sorted(out):
            f.write((json.dumps(out[k], separators=(",", ":")) + "\n").encode())
    print(len(out), "definitions,", bad, "broken; words by who chose the meaning:", dict(who), "links", sum(len(d["links"]) for d in out.values()))


if __name__ == "__main__":
    main()
