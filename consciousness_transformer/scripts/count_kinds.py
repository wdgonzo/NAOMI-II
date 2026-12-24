"""Everything that a spelling was marked as in the training treebanks, open classes and closed ones: what the counted word lists leave out.

  python scripts/count_kinds.py LANG FILE.conllu ...      -> ../quantum_parser/lexicons/<lang>_kinds.json.gz (spellings and counts, no text)
                                                             ../quantum_parser/lexicons/<lang>_together.json (several words written as one: "gonna")

A part of speech counts if a spelling had it twice, or once in at most twenty. What is written together is given by its parts, each in the
commonest spelling of that word in that form; not if the spelling is oftener one word, or, met fewer than five times, if the wordnet has it as one."""
import gzip, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from naomi import treebank as TB  # noqa: E402
from nsm_ct.corpus_text import _tokenize_words, _wordnet_name, writing  # noqa: E402

HOW_WRITTEN = re.compile(r"\b(Typo|Abbr|Style|ExtPos)=[^|]*\|?")


def plain(w):
    return w.lower().replace("\u2019", "'")


if __name__ == "__main__":
    from nltk.corpus import wordnet
    lang, out = sys.argv[1], ROOT.parent / "quantum_parser" / "lexicons"
    (out / f"{lang}_together.json").write_text("{}")                # so that it is counted what the rest of the files leave together
    writing.cache_clear()
    table, seen, alone, joined, spelled = TB.load_table(), defaultdict(Counter), Counter(), defaultdict(Counter), defaultdict(Counter)
    for path in sys.argv[2:]:
        for s in TB.read_conllu(path):
            word = {t.id: (t.lemma, t.upos, HOW_WRITTEN.sub("", t.feats).strip("|")) for t in s.toks}
            for t in s.toks:
                seen[t.form.lower()][TB.tag_of(t, table)] += 1
                spelled[word[t.id][::2]][plain(t.form)] += 1
            inside = set()
            for a, b, form in s.mwts:
                inside.update(range(a, b + 1))
                joined[plain(form)][tuple(word[i] for i in range(a, b + 1))] += 1
            alone.update(plain(t.form) for t in s.toks if t.id not in inside)
    kinds = {w: {t: n for t, n in c.items() if n >= 2 or n >= 0.05 * sum(c.values())} for w, c in sorted(seen.items())}
    with gzip.GzipFile(out / f"{lang}_kinds.json.gz", "wb", mtime=0) as f:
        f.write(json.dumps(kinds, ensure_ascii=False, separators=(",", ":")).encode())
    together = {}
    for w, c in sorted(joined.items()):
        n = sum(c.values())
        if w.isalpha() and n >= 2 and n > alone[w] and (n >= 5 or not wordnet.synsets(w, lang=_wordnet_name(lang))) and len(_tokenize_words(w, lang=lang)) == 1:
            together[w] = [spelled[x[::2]].most_common(1)[0][0] for x in c.most_common(1)[0][0]]
    (out / f"{lang}_together.json").write_text(json.dumps(together, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    print(lang, len(kinds), "spellings,", round(sum(map(len, kinds.values())) / len(kinds), 2), "parts of speech each;", len(together), "written together:", together)
