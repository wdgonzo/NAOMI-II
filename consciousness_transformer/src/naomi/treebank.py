"""Human-annotated treebank sentences (Universal Dependencies, CoNLL-U) as a second teacher for the encoder.

Three pieces, all language-neutral code (no words of any language; every relation name, part-of-speech
name and structural convention of the foreign scheme lives in ``data/treebank/conversion_table.json``):

1. ``read_conllu`` / ``convert``: translate one annotated sentence into the project's format (head and relation
   label per word), driven by the table. Every converted link carries the names of the table operations and
   the table rule that produced it (``Link.flags``).
2. ``align`` / ``project_links``: the treebank's words and the project's tokens can be split differently; the two
   character streams are aligned, and a token that does not line up with whole words is masked (unknown).
3. ``compose``: the supervision rule. The parser's committed links always win; a converted link is used only for
   a token the parser left as the top of an unconnected piece (or loose); it is dropped if it would make a cycle.
"""
from __future__ import annotations

import json
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

TABLE_PATH = Path(__file__).resolve().parents[2] / "data" / "treebank" / "conversion_table.json"
SRC_PARSER, SRC_TREEBANK, SRC_UNKNOWN = "parser", "treebank", "unknown"


def load_table(path=TABLE_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fetch(dest: Path, table: Optional[dict] = None, splits: Sequence[str] = ("train", "dev", "test")) -> List[Path]:
    """Download the treebank files named in the table (no-op for files already present)."""
    table = table or load_table()
    cfg = table["fetch"]
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for s in splits:
        f = dest / cfg["files"][s]
        if not f.exists():
            urllib.request.urlretrieve(cfg["base_url"] + cfg["files"][s], f)
        out.append(f)
    return out


# ----------------------------------------------------------------------------- CoNLL-U
@dataclass
class Tok:
    id: int
    form: str
    lemma: str
    upos: str
    feats: str
    head: int
    deprel: str
    deps: str = "_"         # the enhanced links: also who is meant where nobody is named


@dataclass
class Sent:
    sent_id: str
    text: str
    toks: List[Tok]
    mwts: List[Tuple[int, int, str]]
    kind: str = ""          # what people called the sentence, where they did (GUM: decl, imp, wh, q, frag, intj, ...)


def parse_conllu(lines) -> List[Sent]:
    out, meta, toks, mwts = [], {}, [], []
    for line in list(lines) + [""]:
        line = line.rstrip("\n")
        if not line:
            if toks:
                out.append(Sent(meta.get("sent_id", ""), meta.get("text", ""), toks, mwts, meta.get("s_type", "")))
            meta, toks, mwts = {}, [], []
        elif line.startswith("#"):
            if "=" in line:
                k, v = line[1:].split("=", 1)
                meta[k.strip()] = v.strip()
        else:
            c = line.split("\t")
            if "." in c[0]:
                continue                                  # empty node
            if "-" in c[0]:
                a, b = c[0].split("-")
                mwts.append((int(a), int(b), c[1]))
                continue
            toks.append(Tok(int(c[0]), c[1], c[2], c[3], c[5], int(c[6]), c[7], c[8]))
    return out


def read_conllu(path) -> List[Sent]:
    with open(path, encoding="utf-8") as f:
        return parse_conllu(f)


def ways(sents: Sequence[Sent]) -> dict:
    """What the language does by these sentences: leaves subjects unsaid, opens a question with a mark of its own."""
    has, not_, opens = 0, 0, 0
    for s in sents:
        subj = {t.head for t in s.toks if base(t.deprel) in ("nsubj", "csubj", "expl")}
        for t in s.toks:
            if t.upos == "VERB" and "Person=" in t.feats and "VerbForm=Fin" in t.feats and "Mood=Imp" not in t.feats and t.deprel in ("root", "ccomp", "advcl"):
                has, not_ = has + (t.id in subj), not_ + (t.id not in subj)
        opens += any(t.form == "¿" for t in s.toks)
    return {"unsaid": not_ > 0.15 * (has + not_), "opens": opens > 0}


_LOOSE = ("conj", "cc", "parataxis", "advcl", "punct", "mark", "discourse", "vocative", "dislocated", "list", "orphan", "reparandum")
_MAY_GO = ("obl", "advmod", "nmod", "acl", "appos", "amod", "nummod")


def shorter(sent: Sent, how: dict, rng) -> Optional[Sent]:
    """One clause of the sentence as a sentence of its own, with fewer of its parts. Treebanks have few short sentences, and what is
    said in five words is all clitics, implied subjects and questions. The annotation stays what people made it."""
    kids: Dict[int, list] = {}
    for t in sent.toks:
        kids.setdefault(t.head, []).append(t)
    tops = [t for t in sent.toks if t.upos == "VERB" and "VerbForm=Fin" in t.feats and "Mood=Imp" not in t.feats and "Mood=Sub" not in t.feats
            and t.deprel not in ("acl:relcl", "acl") and base(t.deprel) in ("root", "ccomp", "conj", "advcl", "parataxis")]
    if not tops:
        return None
    top, keep = rng.choice(tops), []

    def take(t, depth):
        keep.append(t.id)
        for k in kids.get(t.id, ()):
            r = base(k.deprel)
            if depth == 0 and r in _LOOSE or k.upos == "PUNCT":
                continue
            if depth and r in ("conj", "cc", "parataxis") and rng.random() < 0.8:
                continue
            if r in _MAY_GO and "Polarity=Neg" not in k.feats and k.deprel != "obl:arg" and rng.random() < 0.6:
                continue
            if depth == 0 and r == "nsubj" and how["unsaid"] and rng.random() < 0.5:
                continue
            take(k, depth + 1)
    take(top, 0)
    # a joined word is kept whole or not at all; a conjunction is not left without what it joins
    keep = set(keep)
    for t in sent.toks:
        if t.id in keep and base(t.deprel) == "cc" and not any(base(k.deprel) == "conj" and k.id in keep for k in [*kids.get(t.head, ()), t] + [x for x in sent.toks if x.id == t.head]):
            keep.discard(t.id)
    for a, b, _f in sent.mwts:
        part = [i for i in range(a, b + 1) if i in keep]
        if part and len(part) < b + 1 - a:
            return None
    toks = [t for t in sent.toks if t.id in keep]
    if not 2 <= len(toks) <= 14 or any(t.head not in keep for t in toks if t is not top):
        return None
    ask = how["opens"] and rng.random() < 0.15 and not any("PronType=Int" in t.feats for t in toks)
    new = {t.id: i + 1 + ask for i, t in enumerate(toks)}

    def links(d: str) -> str:
        got = [f"{new[int(x.split(':', 1)[0])]}:{x.split(':', 1)[1]}" for x in d.split("|") if x.split(":", 1)[0].isdigit() and int(x.split(":", 1)[0]) in new]
        return "|".join(got) or "_"
    out = [Tok(new[t.id], t.form, t.lemma, t.upos, t.feats, 0 if t is top else new[t.head], "root" if t is top else t.deprel, links(t.deps)) for t in toks]
    first = out[0]
    if not first.form[:1].isupper():
        first.form = first.form[:1].upper() + first.form[1:]
    if ask:
        out.insert(0, Tok(1, "¿", "¿", "PUNCT", "_", new[top.id], "punct"))
    out.append(Tok(len(out) + 1, "?" if ask else ".", "?" if ask else ".", "PUNCT", "_", new[top.id], "punct"))
    mwts = [(new[a], new[b], f if new[a] > 1 + ask else f[:1].upper() + f[1:]) for a, b, f in sent.mwts if a in new]
    joined, words, i = {a: (b, f) for a, b, f in mwts}, [], 0
    while i < len(out):
        if out[i].id in joined:
            b, f = joined[out[i].id]
            words.append(f)
            i += b - out[i].id + 1
        else:
            words.append(out[i].form)
            i += 1
    return Sent(sent.sent_id + "-short", " ".join(words), out, mwts)


def phrase(sent: Sent, rng) -> Optional[Sent]:
    """A piece of the sentence that is no sentence ("the old king", "in the garden", "very tired"), as people write them alone: with or
    without a capital or a full stop. A net that has only met sentences takes "distress" for an order."""
    kids: Dict[int, list] = {}
    for t in sent.toks:
        kids.setdefault(t.head, []).append(t)
    tops = [t for t in sent.toks if t.upos in ("NOUN", "PROPN", "ADJ", "ADV", "PRON", "NUM") and base(t.deprel) not in ("root", "fixed", "flat", "compound", "goeswith")
            and not any(base(k.deprel) in ("cop", "nsubj", "csubj") for k in kids.get(t.id, ()))]
    if not tops:
        return None
    top, keep = rng.choice(tops), set()

    def take(t, depth):
        keep.add(t.id)
        for k in kids.get(t.id, ()):
            if not (depth == 0 and base(k.deprel) in _LOOSE) and k.upos != "PUNCT" and not (depth == 0 and base(k.deprel) == "case" and rng.random() < 0.5):
                take(k, depth + 1)
    take(top, 0)
    toks = [t for t in sent.toks if t.id in keep]
    if len(toks) > 8 or toks[-1].id - toks[0].id + 1 != len(toks) or any(a <= t.id <= b for t in toks for a, b, _f in sent.mwts):
        return None                 # only what stands together, and no part of a joined word
    new = {t.id: i + 1 for i, t in enumerate(toks)}
    out = [Tok(new[t.id], t.form, t.lemma, t.upos, t.feats, 0 if t is top else new[t.head], "root" if t is top else t.deprel) for t in toks]
    f = out[0]
    if rng.random() < 0.5:
        f.form = f.form[:1].upper() + f.form[1:]
    if rng.random() < 0.5:
        out.append(Tok(len(out) + 1, ".", ".", "PUNCT", "_", new[top.id], "punct"))
    return Sent(sent.sent_id + "-phrase", " ".join(t.form for t in out), out, [], "frag")


def tag_of(t: "Tok", table: dict) -> str:
    """The word's part of speech in the project's terms."""
    return next((r["tag"] for r in table["tags"] if t.upos == r["upos"] and t.deprel == r["ud"]), t.upos)


# ----------------------------------------------------------------------------- converter
class _N:
    __slots__ = ("id", "upos", "feats", "ud", "orig", "kids", "par", "label", "ops", "rule")

    def __init__(self, t: Tok):
        self.id, self.upos, self.ud, self.orig = t.id, t.upos, t.deprel, t.deprel
        self.feats = dict(kv.split("=", 1) for kv in t.feats.split("|")) if t.feats not in ("_", "") else {}
        self.kids: List["_N"] = []
        self.par: Optional["_N"] = None
        self.label: Optional[str] = None
        self.ops: List[str] = []
        self.rule = ""


_CUR: List[Optional[str]] = [None]      # name of the structural operation currently re-attaching nodes


def base(r: str) -> str:
    return r.split(":", 1)[0]


def _detach(n: _N):
    n.par.kids.remove(n)
    n.par = None


def _attach(n: _N, p: _N):
    n.par = p
    p.kids.append(n)
    if _CUR[0] and _CUR[0] not in n.ops:
        n.ops.append(_CUR[0])


def _replace(old: _N, new: _N):
    p = old.par
    p.kids[p.kids.index(old)] = new
    new.par, old.par = p, None
    if _CUR[0] and _CUR[0] not in new.ops:
        new.ops.append(_CUR[0])


def _build(sent: Sent, table: dict):
    nodes = {t.id: _N(t) for t in sent.toks}
    root = _N(Tok(0, "", "", "", "_", -1, table["root_rel"]))
    nodes[0] = root
    drop = set(table["ops"]["drop_punct"]["upos"])
    for t in sent.toks:
        if t.head in nodes:
            _attach(nodes[t.id], nodes[t.head])
    for t in sent.toks:
        n = nodes[t.id]
        if n.upos in drop:
            for k in list(n.kids):
                _detach(k)
                _attach(k, n.par)
            _detach(n)
            del nodes[n.id]
    return nodes, root


def _as_marker(nodes, root, cfg):
    for n in nodes.values():
        if n is not root and n.par is not None and base(n.ud) == cfg["ud"] and base(n.par.ud) in cfg["head_ud"] and any(
                n.feats.get(k) == v for k, v in (f.split("=") for f in cfg["dep_feat"])):
            n.ud = cfg["becomes"]


def _copula_swap(nodes, root, cfg):
    for i in sorted(nodes):
        P = nodes.get(i)
        if P is None or P is root:
            continue
        cops = [k for k in P.kids if base(k.ud) == cfg["marker_rel"]]
        if not cops:
            continue
        c = cops[0]
        mv, needs = set(cfg["move_to_copula_rels"]), set(cfg["move_conj_if_conjunct_has_rel"])
        move = [k for k in P.kids if k is not c and (base(k.ud) in mv or (
            base(k.ud) == cfg["conj_rel"] and any(base(g.ud) in needs for g in k.kids)))]
        _detach(c)
        old = P.ud
        _replace(P, c)
        c.ud = old
        for k in move:
            _detach(k)
            _attach(k, c)
        P.ud = cfg["pseudo_rel"]
        _attach(P, c)


def _phrase_head_swap(nodes, root, cfg):
    mrel = cfg["marker_rel"]
    for i in sorted(nodes):
        n0 = nodes.get(i)
        if n0 is None or n0 is root:
            continue
        ms = sorted([k for k in n0.kids if base(k.ud) == mrel and k.upos not in cfg.get("not_upos", ())], key=lambda x: x.id)
        if not ms or cfg.get("not_if") and base(n0.ud) in cfg["not_if"]:
            continue
        for m in ms:
            _detach(m)
        m1 = ms[0]
        for a, b in zip(ms, ms[1:]):
            _attach(b, a)
            b.ud = cfg["pseudo_rel"]
        tail = ms[-1]
        up = [k for k in n0.kids if base(k.ud) in cfg["bring_up_rels"] and k.ud != cfg["preconj_rel"]]
        if cfg.get("bring_up_conj_if_conjunct_has_marker"):
            up += [k for k in n0.kids if base(k.ud) == cfg["conj_rel"] and any(base(g.ud) == mrel for g in k.kids)]
        for k in up:
            _detach(k)
        old = n0.ud
        _replace(n0, m1)
        m1.ud = old
        n0.ud = cfg["pseudo_rel"]
        _attach(n0, tail)
        for k in up:
            _attach(k, m1)


def _coord_lift(nodes, root, cfg):
    cc, pre = cfg["cc_rel"], cfg["preconj_rel"]
    for i in sorted(nodes):
        x = nodes.get(i)
        if x is None:
            continue
        ks = sorted([k for k in x.kids if base(k.ud) == cfg["conj_rel"]], key=lambda y: y.id)
        if not ks:
            continue
        ccs = [g for k in ks for g in k.kids if base(g.ud) == cc and g.ud != pre]
        ccs += [g for g in x.kids if base(g.ud) == cc and g.ud != pre
                and (g.id > x.id or not cfg["coordinator_must_follow_first_conjunct"])]
        ccs = sorted(ccs, key=lambda y: y.id)
        if not ccs:
            for k in ks:
                k.ud = cfg["pseudo_asyndeton"]
            continue
        c = ccs[0]
        _detach(c)
        for k in ks:
            _detach(k)
        for e in ccs[1:]:
            _detach(e)
        pres = [g for g in x.kids if g.ud == pre]
        for g in pres:
            _detach(g)
        old = x.ud
        _replace(x, c)
        c.ud = old
        x.ud = cfg["pseudo_item"]
        _attach(x, c)
        for k in ks:
            k.ud = cfg["pseudo_item"]
            _attach(k, c)
        for e in ccs[1:] + pres:
            _attach(e, c)


def _match(rule: dict, n: _N, head: _N) -> bool:
    u = rule["ud"]
    us = [u] if isinstance(u, str) else u
    if not (n.ud in us or base(n.ud) in us):
        return False
    if "dep_upos" in rule and n.upos not in rule["dep_upos"]:
        return False
    if "head_upos" in rule and head.upos not in rule["head_upos"]:
        return False
    if "dep_feat" in rule:
        k, v = rule["dep_feat"].split("=")
        if n.feats.get(k) != v:
            return False
    return True


@dataclass
class Conv:
    heads: Dict[int, int]            # word id -> head word id (0 = root)
    labels: Dict[int, str]
    orig: Dict[int, str]
    upos: Dict[int, str]
    flags: Dict[int, str]            # operations that moved the word + the table rule that labelled it
    well_formed: bool


def convert(sent: Sent, table: dict) -> Conv:
    nodes, root = _build(sent, table)
    ops = table["ops"]
    for name in table["op_order"]:
        if name == "as_marker":
            _as_marker(nodes, root, ops[name])
        elif name == "copula_swap":
            _CUR[0] = name
            _copula_swap(nodes, root, ops[name])
        elif name == "phrase_head_swap":
            for cfg in ops[name]:
                _CUR[0] = cfg["name"]
                _phrase_head_swap(nodes, root, cfg)
        elif name == "coord_lift":
            _CUR[0] = name
            _coord_lift(nodes, root, ops[name])
    _CUR[0] = None
    for n in nodes.values():
        if n is root:
            continue
        if n.par is root:
            n.label, n.rule = table["root_label"], "root"
            continue
        for r in table["rules"]:
            if _match(r, n, n.par):
                n.label, n.rule = r["label"], r["name"]
                break
        else:
            n.label, n.rule = table["default_label"], "UNMAPPED:" + n.ud
    ids = [i for i, n in nodes.items() if n is not root]
    heads = {i: (nodes[i].par.id if nodes[i].par is not root else 0) for i in ids}
    ok = sum(h == 0 for h in heads.values()) == 1
    for i in heads:
        seen, x = set(), i
        while x != 0 and x not in seen:
            seen.add(x)
            x = heads[x]
        ok = ok and x == 0
    return Conv(heads, {i: nodes[i].label for i in ids}, {i: nodes[i].orig for i in ids},
                {i: nodes[i].upos for i in ids}, {i: "+".join(nodes[i].ops + [nodes[i].rule]) for i in ids}, ok)


# ----------------------------------------------------------------------------- what is implied
def implied_subjects(sent: Sent) -> Dict[int, str]:
    """word id -> which subject its form implies though none is spoken (a class of ``naomi.trees.IMPLIED``), for every verb;
    "" where there is one, or none is implied. The people who made the treebank said so: by a link to a subject named with
    another verb ("he laughed and said": said -> he), or by the person and number of the verb ("quiero" -> I). Who it is, is
    not kept: only what kind of somebody."""
    kids: Dict[int, list] = {}
    for t in sent.toks:
        kids.setdefault(t.head, []).append(t)

    def feats(t):
        return dict(kv.split("=", 1) for kv in t.feats.split("|") if "=" in kv)

    out, by = {}, {t.id: t for t in sent.toks}
    for t in sent.toks:
        cop = next((k for k in kids.get(t.id, ()) if base(k.deprel) == "cop"), None)
        if t.upos not in ("VERB", "AUX") and cop is None or base(t.deprel) in ("aux", "cop"):
            continue
        at = cop.id if cop else t.id            # in the project's trees the copula heads its clause
        out[at] = ""
        if any(base(k.deprel) in ("nsubj", "csubj", "expl") and k.deprel not in ("expl:pv", "expl:pass", "expl:impers") for k in kids.get(t.id, ())):
            continue
        said = [s for s in sent.toks for d in s.deps.split("|") if d.startswith(f"{t.id}:nsubj")]
        if not said and base(t.deprel) == "xcomp" and t.head in by:         # "wants to buy": whoever is acted on, else whoever wants
            up = kids.get(t.head, ())
            said = next(([k] for r in ("iobj", "obj", "nsubj") for k in up if base(k.deprel) == r), [])
            if not said and out.get(t.head):
                out[at] = out[t.head]
                continue
        finite = [feats(x) for x in (t, cop, *(k for k in kids.get(t.id, ()) if base(k.deprel) == "aux")) if x is not None]
        verb = next((f for f in finite if "Person" in f or f.get("Mood") == "Imp"), {})
        if said:
            s, f = said[0], feats(said[0])
            many = f.get("Number") == "Plur" or any(base(k.deprel) == "conj" for k in kids.get(s.id, ()))
            who = f.get("Person", "3")[0] if s.upos == "PRON" else "3"
            out[at] = {"1": "WE" if many else "I", "2": "YOU"}.get(who) or ("THEY" if many else {"Masc": "HE", "Fem": "SHE"}.get(
                f.get("Gender"), "ONE") if s.upos == "PRON" and f.get("PronType") == "Prs" else "ONE")
        elif verb.get("Mood") == "Imp":
            out[at] = "YOU"
        elif "Person" in verb and any(f.get("VerbForm") == "Fin" for f in finite):
            many = verb.get("Number") == "Plur"
            out[at] = {"1": "WE" if many else "I", "2": "YOU"}.get(verb["Person"][0]) or ("THEY" if many else "ONE")
    return out


def how_it_is_said(sent: Sent) -> Tuple[Dict[int, str], Dict[int, bool], Dict[int, bool]]:
    """(what the form of each clause says beside its words: that it is wanted ("WANT", an order), open ("WHETHER", a yes-or-no
    question; "who" says so itself), felt ("FEEL", an exclamation), or "" nothing; for each verb whether its subject is
    the one acted on; for each preposition whether it brings in who does it), by word id, from the treebank's own marks."""
    kids: Dict[int, list] = {}
    for t in sent.toks:
        kids.setdefault(t.head, []).append(t)

    def feats(t):
        return dict(kv.split("=", 1) for kv in t.feats.split("|") if "=" in kv)

    force, passive, agent = {}, {}, {}
    asked = (sent.kind == "q" if sent.kind else any("?" in t.form for t in sent.toks[-3:])) and not any(
        "Int" in feats(t).get("PronType", "") for t in sent.toks)
    cried = any("!" in t.form for t in sent.toks[-3:])

    def head(t, top):
        mine = kids.get(t.id, ())
        cop = next((k for k in mine if base(k.deprel) == "cop"), None)
        verbal = cop is not None or t.upos in ("VERB", "AUX")
        parts = [t, *([cop] if cop else []), *(k for k in mine if base(k.deprel) == "aux")]
        at = cop.id if cop else t.id
        if any(feats(x).get("Mood") == "Imp" for x in parts):
            force[at] = "WANT"
        elif top:
            force[at] = "FEEL" if sent.kind == "intj" or not verbal and cried else "WHETHER" if asked and verbal else ""
        for k in mine:
            if top and base(k.deprel) in ("conj", "parataxis"):
                head(k, True)
            elif base(k.deprel) != "punct":
                head(k, False)
        if t.upos in ("VERB", "AUX"):
            passive[t.id] = any(k.deprel in ("nsubj:pass", "csubj:pass", "aux:pass", "expl:pass", "obl:agent") for k in mine) or feats(t).get("Voice") == "Pass"
        first = next((k for k in mine if base(k.deprel) == "case"), None)
        if first is not None:
            agent[first.id] = t.deprel == "obl:agent"

    for t in kids.get(0, ()):
        head(t, True)
    return force, passive, agent


# ----------------------------------------------------------------------------- alignment to the project's tokens
_Q = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def _norm(s: str) -> str:
    return "".join(s.lower().translate(_Q).split())


ALIGN_FAIL, ALIGN_OK, ALIGN_MASKED = "stream", "ok", "ok_masked"


def align(sent: Sent, ptoks: Sequence[str]):
    """-> (groups, status); groups[p] = treebank word ids that project token p consists of (empty = masked). Written-together words may be one
    token here and several there, word by word: as the letters go, or, where our files spell the parts out ("gonna": going to), as many tokens as
    there are parts. A word that we have without its mark ("mr." as "mr" and ".") is that word."""
    toks = [_norm(t) for t in ptoks]
    text, at = "".join(toks), [0]
    for t in toks:
        at.append(at[-1] + len(t))
    token_at = {c: p for p, c in enumerate(at[:-1]) if toks[p]}
    mw, by, units, i = {a: (b, f) for a, b, f in sent.mwts}, {t.id: t for t in sent.toks}, [], 0
    while i < len(sent.toks):
        t = sent.toks[i]
        last, form = mw.get(t.id, (t.id, t.form))
        units.append((_norm(form), [x for x in range(t.id, last + 1) if x in by]))
        i += len(units[-1][1])

    def ways(k, c):
        """[(where it ends, [(characters, word ids)])]: how the text from c on can be the unit k."""
        form, ids = units[k]
        parts = [_norm(by[x].form) for x in ids]
        apart = [(len(q), [x]) for q, x in zip(parts, ids)]
        if len(ids) > 1 and text.startswith("".join(parts), c):
            yield c + sum(map(len, parts)), apart
        if text.startswith(form, c):
            yield c + len(form), [(len(form), ids)]
        p = token_at.get(c)
        if p is None:
            return
        n = len(ids)
        if n > 1 and p + n <= len(toks):
            yield at[p + n], [(len(toks[p + j]), [ids[j]]) for j in range(n)]
        elif n == 1:                                            # one word there, spelled out in several here
            for m in (2, 3):
                if p + m <= len(toks):
                    yield at[p + m], [(at[p + m] - c, ids)]

    path, tried, c = [], set(), 0
    open_ = [ways(0, 0)] if units else []
    while open_ and len(path) < len(units):
        end, got = next(open_[-1], (None, None))
        if end is None:
            open_.pop()
            if path:
                path.pop()
            continue
        k = len(open_)
        if (k, end) in tried or (k == len(units)) != (end == len(text)):
            continue
        tried.add((k, end))
        path.append(got)
        if k < len(units):
            open_.append(ways(k, end))
    if len(path) < len(units) or not units:
        return None, ALIGN_FAIL
    p_of = [p for p, t in enumerate(toks) for _ in t]
    groups, masked, c = [[] for _ in ptoks], False, 0
    for n, ids in (x for got in path for x in got):
        ps = sorted(set(p_of[c:c + n]))
        c += n
        if len(ps) > 1:
            ps = [p for p in ps if any(ch.isalnum() for ch in toks[p])] or ps
            masked = True
        if len(ps) == 1:
            groups[ps[0]] += ids
    return groups, (ALIGN_MASKED if masked else ALIGN_OK)


@dataclass
class Link:
    head: int      # project token index, -1 = root
    label: str
    orig: str      # the treebank's own relation name
    flags: str     # operations + table rule that produced this link


def project_links(conv: Conv, groups, is_node: Sequence[bool]) -> Dict[int, Link]:
    """Converted tree -> links between project tokens (only for node tokens with an aligned word and head)."""
    w2p = {w: p for p, g in enumerate(groups) for w in g}
    res: Dict[int, Link] = {}
    for p, g in enumerate(groups):
        ws = [w for w in g if w in conv.heads]
        if not is_node[p] or not ws:
            continue
        gs = set(ws)
        rep = next((w for w in ws if conv.heads[w] not in gs), ws[0])
        h = conv.heads[rep]
        if h == 0:
            hp = -1
        else:
            hp = w2p.get(h)
            if hp is None or hp == p:
                continue
        res[p] = Link(hp, conv.labels[rep], conv.orig[rep], conv.flags[rep])
    return res


# ----------------------------------------------------------------------------- supervision composition
@dataclass
class Composed:
    head: List[int]                 # 0 = root, j+1 = token j, -1 = none
    rel: List[Optional[str]]
    source: List[str]
    flags: List[str]
    counts: Counter = field(default_factory=Counter)


def compose(sv_head, sv_rel, sv_sup, sv_unknown, links: Dict[int, Link], is_node) -> Composed:
    """Parser links win everywhere. A treebank link is added only for a parser-unknown token, if it exists, its head
    is a node, it makes no cycle with the links accepted so far, and (for a root claim) no root exists yet."""
    n = len(sv_head)
    head, rel = list(sv_head), list(sv_rel)
    source = [SRC_PARSER if s else SRC_UNKNOWN for s in sv_sup]
    flags = [""] * n
    cnt: Counter = Counter()
    cur = {i: sv_head[i] for i in range(n) if sv_sup[i]}
    has_root = any(h == 0 for h in cur.values())
    for i in range(n):
        if not sv_unknown[i]:
            continue
        L = links.get(i)
        if L is None:
            cnt["no_link"] += 1
            continue
        if L.head == -1:
            if has_root:
                cnt["root_conflict"] += 1
                continue
            new = 0
        else:
            if not is_node[L.head]:
                cnt["head_not_node"] += 1
                continue
            x, cyc = L.head, False
            while True:
                if x == i:
                    cyc = True
                    break
                h = cur.get(x)
                if h is None or h == 0:
                    break
                x = h - 1
            if cyc:
                cnt["cycle_dropped"] += 1
                continue
            new = L.head + 1
        cur[i] = new
        has_root = has_root or new == 0
        head[i], rel[i], source[i], flags[i] = new, L.label, SRC_TREEBANK, L.flags
        cnt["accepted"] += 1
    return Composed(head, rel, source, flags, cnt)
