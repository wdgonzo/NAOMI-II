"""Fills the words of memory from what the project has about words today: the language files, the counted lists and the wordnet.

  python scripts/build_words.py en es          -> data/words/<lang>.txt.gz    (see naomi/words.py for what an entry holds)"""
from __future__ import annotations
import gzip, json, sys, time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "quantum_parser")]
import numpy as np  # noqa: E402
from nltk.corpus import wordnet as wn  # noqa: E402
from nsm_ct.corpus_text import _wordnet_name  # noqa: E402
from naomi.words import OPEN, OWN, DIR, NAME, PUNCT, Given, Words, bare  # noqa: E402
from src.parser import pos_tagger as T  # noqa: E402
from src.parser.data_structures import Word  # noqa: E402
LEX = ROOT.parent / "quantum_parser" / "lexicons"
WN = dict(zip(OPEN, "nvar"))


def part(lang, what):
    p = LEX / f"{lang}_{what}.json.gz"
    return json.loads(gzip.decompress(p.read_bytes())) if p.exists() else {}


def lemmas(word, pos, lang, code, bases):
    if code != "eng":
        found = [lem for t, lem, _n in T.forms(lang).get(word, ()) if WN.get(t) == pos or t == "AUX" and pos == "v"]
        has = (lambda x: bool(wn.synsets(x, pos=pos, lang=code) or pos == "a" and wn.synsets(x, pos="s", lang=code)))
        if not any(map(has, found)):            # never counted, or as something without a meaning: as words with its ending go
            found += Words({lang: bases})._taken_apart(word, next(t for t, p in WN.items() if p == pos), lang, has)
        return list(dict.fromkeys(found)) or [word]
    return wn._morphy(word, pos) or [word]


def flat(lemma, found):
    out = []
    for s in found:
        n = max((x.count() for x in s.lemmas() if x.name().lower() == lemma), default=0)
        out += [s.name(), n] if n else [s.name()]
    return out


def build(lang):
    file = json.loads((LEX / f"{lang}.json").read_text(encoding="utf-8"))
    ours, code = file["entries"], _wordnet_name(lang)
    english = code == "eng"
    bases = SimpleNamespace(about={"bases": part(lang, "bases")})
    forms, kinds, endings, casing = T.forms(lang), part(lang, "kinds"), part(lang, "endings"), part(lang, "casing")
    listed = T._load_lexicon() if english else T._load_es_lexicon() if lang == "es" else {}
    tags, amb, _subs = T.closed_class(lang)
    own = defaultdict(lambda: defaultdict(list))
    for w, e in ours.items():
        for k, r in enumerate(e.get("readings", ()), 1):
            if r.get("dims"):
                for t in r["pos"]:
                    own[w.lower()][t].append(f"{OWN}{lang}.{w}.{k}")
    said = {k[1:]: v for k, v in endings.get("endings", {}).items() if k[0] == "^"}
    says = defaultdict(dict)
    for t, d in endings.get("says", {}).items():
        for k, v in d.items():
            if k[0] == "^":
                says[k[1:]][t] = v
    accents = defaultdict(list)
    for w in kinds:
        accents[bare(w)].append(w)
    alone = [w for w in wn.all_lemma_names(lang=code) if "_" not in w]
    irregular = {w: p for p in "nvar" for w in wn._exception_map[p] if "_" not in w} if english else {}
    spell = {w for w in [*ours, *forms, *kinds, *listed, *casing.get("words", {}), *said, *says, *accents, *(x.lower() for x in alone), *irregular] if w and not set(w) & set("\t\n ")}
    # base forms first: their meanings are kept with them
    base, more = {}, spell
    while more:                                 # a base form is a spelling too, and may have one of its own
        for w in more:
            base[w] = {t: got for t, p in WN.items() if (got := lemmas(w, p, lang, code, bases)) != [w]}
            for t, own_ in file.get("base_forms", {}).get(w, {}).items():
                base[w]["AUX"] = base[w].get(t, [w])
                base[w][t] = list(dict.fromkeys([*own_, *base[w].get(t, [w])]))
        more = {x for w in more for got in base[w].values() for x in got if x not in base and not set(x) & set("\t\n ")}
    spell = set(base)
    total = {}
    tag_of = {"en": T.tag_sentence, "es": T.tag_spanish_sentence}.get(lang, lambda s: T.tag_by_files(s, lang))
    numbers = {s.name() for s in wn.synset("integer.n.01").closure(lambda x: x.hyponyms())} | {s.name() for s in wn.synset("cardinal.a.01").similar_tos()}
    for w in spell:
        e = {}
        if w == w.lower():
            word = tag_of(w)[0]
            word.maybe_name = False
            if word.pos.name == NAME:                       # in small letters: what the lists have it as
                word.pos = T.Tag.PROPN
            e["u"] = word.pos.name
            e["g"] = [[t.name, [s.name for s in subs if not s.name.startswith("QUOTE_") or s.name == "QUOTE_MARK"]] for t, subs in T.readings_of(word, lang)]
            if english:
                x = T.lexicon_entry(w)
                e["k"] = int(w.isalpha() and not T.is_bare_name_token(w) or bool(x))
                if T._only_a_name_in_wordnet(w):
                    e["o"] = 1
            else:
                x = T.es_lexicon_entry(w) if lang == "es" else None
                e["k"] = int(w in tags or w in forms or bool(x))
            x = [[t.name, [s.name for s in subs]] for t, subs in x or ()]
            if x != e["g"]:
                e["x"] = x
            if w in tags or w in amb:
                e["d"] = 1 if w in tags else 2        # 2: it has several classes and none is its own
            if ours.get(w, {}).get("subtype"):
                e["b"] = ours[w]["subtype"]
        seen = [*(t for t, _l, _n in forms.get(w, ())), *kinds.get(w, {})]
        if seen:
            c = Counter()
            for t, _l, n in forms.get(w, ()):
                c[t] += n
            e["n"] = {t: max(c[t], kinds.get(w, {}).get(t, 0)) for t in dict.fromkeys(seen)}
        if w in kinds:
            e["w"] = sum(kinds[w].values())
        if accents.get(w, [w]) != [w]:
            e["a"] = accents[w]
        if base.get(w):
            e["l"] = base[w]
        if w in own:
            e["f"] = own[w]
        if w in said:
            e["h"] = said[w]
        if w in says:
            e["y"] = says[w]
        if w in casing.get("words", {}):
            e["c"] = casing["words"][w]
        m = {}
        for t, p in WN.items():
            found = [*wn.synsets(w, pos=p, lang=code), *(wn.synsets(w, pos="s", lang=code) if p == "a" else ())]
            if found and (not english or w not in base or w in base[w].get(t, [w])):
                m[t] = flat(w, dict.fromkeys(found))
        if m:
            e["m"] = m
        total[w] = e
    ends = {"*" + k: v for k, v in endings.get("endings", {}).items() if k[0] != "^"}
    ends.update({f"{t}*{k}": v for t, d in endings.get("says", {}).items() for k, v in d.items() if k[0] != "^"})
    rules = {t: [list(r) for r in wn.MORPHOLOGICAL_SUBSTITUTIONS[p]] for t, p in WN.items()} if english else bases.about["bases"]
    about = {"lang": lang, "bases": rules, "joint": "-" if english else None, "unknown": english, "marks": "" if english else T._ES_PUNCT_EXTRA,
             "participle": None if english else "PARTICIPLE", "looks_at": bool(casing),
             **({} if file.get("writing", {}).get("capital_is_name", True) else {"every_noun_has_a_capital": True}),
             "open": classes(lang), "capitals": [casing.get("name_start_rate", 0.0), casing.get("word_start_rate", 1.0)]}
    write(lang, about, ends, total)
    # what does not follow from the entries is written down: a check against the sources, spelling by spelling
    look, fixed = Words({lang: Given(lang)}), 0
    for w, e in total.items():
        want = flat(w, dict.fromkeys(wn.synsets(w, lang=code)))
        if [s for s, _n in look._any(w, lang)] != [s for s in want if isinstance(s, str)]:
            e["*"] = want
            fixed += 1
        if numbers & {s for t in ("NOUN", "ADJ") for s in look.meanings(w, t, lang)[1]}:
            e["q"] = 1
    write(lang, about, ends, total)
    print(lang, len(total), "spellings,", fixed, "with a list of their own of all meanings,", sum("m" in e for e in total.values()), "base forms,", (DIR / f"{lang}.txt.gz").stat().st_size, "bytes")


def classes(lang, least=0.05):
    """Part of speech -> the point that its meanings have in common, those used most counting most: where a word stands of which only that is known."""
    from naomi.reader import _sense_space
    u, out = _sense_space(), {}
    for t, p in WN.items():
        out[t] = [(s.name(), 1 + sum(x.count() for x in s.lemmas())) for s in wn.all_synsets(p)]
    for i, r in ((s, set(ps)) for (lg, _w), rs in u._fn_index.items() if lg == lang for ps, s in rs):
        if "INTJ" in r:
            out.setdefault("INTJ", []).append((i, 1))
    points = {}
    for t, ss in out.items():
        v = np.zeros(len(u.axes))
        for s, n in ss:
            i, x = u.sparse(s) or ((), ())
            v[i] += n * x if len(x) else 0
        v /= sum(n for _s, n in ss)
        points[t] = {u.axes[j]: round(float(v[j]), 3) for j in np.flatnonzero(v >= least)}
    return points


def write(lang, about, ends, total):
    js = (lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":")))
    text = js(about) + "\n\n" + "\n".join(f"{k}\t{js(v)}" for k, v in sorted(ends.items())) + "\n\n" + "\n".join(f"{w}\t{js(e)}" for w, e in sorted(total.items())) + "\n"
    DIR.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(DIR / f"{lang}.txt.gz", "wb", mtime=0) as f:
        f.write(text.encode("utf-8"))


if __name__ == "__main__":
    for lang in sys.argv[1:]:
        t = time.time()
        build(lang)
        print(f"   {time.time() - t:.0f} s")
