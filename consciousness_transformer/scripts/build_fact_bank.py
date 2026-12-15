"""Build domain-general USVS FactBank (`runs/naomi_mind/fact_bank.pkl`) for LAYER_FACT retrieval.

Sources (strictly domain-general, zero FairytaleQA hardcodes):
  1. `data/gold_explications.json` NSM semantic explications
  2. USVS-indexed WordNet `causes()`, `entailments()`, `attributes()`, and stratified `definition()` glosses

Usage:
  python scripts/build_fact_bank.py --workers 6 --max-facts 2000
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pickle
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naomi.mind import DEFAULT_FACT_BANK  # noqa: E402
from naomi.reader import Reader  # noqa: E402
from naomi.types import Tree  # noqa: E402

_WORKER_READER: Optional[Reader] = None
_BRACKET_RE = re.compile(r"\[[^\]]*\]")
_PAREN_RE = re.compile(r"\([^)]*\)")


def _init_worker() -> None:
    global _WORKER_READER
    _WORKER_READER = Reader(use_parser=False, use_encoder=True, cache_path=None)


def _encode_sentence(sent: str) -> Optional[Tree]:
    assert _WORKER_READER is not None
    rr = _WORKER_READER.read(sent, 0)
    return rr.tree


def _clean_explications(path: Path) -> List[str]:
    if not path.exists():
        return []
    entries = json.loads(path.read_text(encoding="utf-8"))
    out: List[str] = []
    seen = set()
    for ent in entries:
        head = re.sub(r"\s+", " ", _BRACKET_RE.sub("", str(ent.get("word", "")).split("(")[0]).strip().lower())
        raw = str(ent.get("explication", "")).replace("he/she", "someone").replace("him/her", "someone")
        for part in raw.split(" / "):
            s = _BRACKET_RE.sub("", part).strip()
            s = s.lstrip("- ").strip().strip("'\"")
            s = re.sub(r"\b[XY]\b", "someone", s)
            s = re.sub(r"\s+", " ", s).lower()
            toks = s.split()
            if not (4 <= len(toks) <= 20):
                continue
            fact_s = f"{head} means {s}" if (head and head not in toks) else s
            if fact_s not in seen:
                seen.add(fact_s)
                out.append(fact_s if fact_s.endswith(".") else f"{fact_s} .")
    return out


def _collect_wordnet_facts(usvs, max_defs: int = 1600) -> List[str]:
    from nltk.corpus import wordnet as wn
    wn.ensure_loaded()

    rel_facts: List[str] = []
    by_lex: Dict[str, List[str]] = defaultdict(list)
    seen = set()

    def _add_fact(s: str, bucket: Optional[List[str]] = None) -> None:
        norm = re.sub(r"\s+", " ", s.strip().lower())
        if norm and norm not in seen:
            seen.add(norm)
            (rel_facts if bucket is None else bucket).append(norm)

    for sid in sorted(usvs.sense_ids):
        try:
            syn = wn.synset(sid)
        except Exception:
            continue
        lemmas = [lm.replace("_", " ") for lm in syn.lemma_names() if lm.replace("_", "").isalpha()]
        if not lemmas:
            continue
        w0 = lemmas[0]

        for c in syn.causes():
            cl = [lm.replace("_", " ") for lm in c.lemma_names() if lm.replace("_", "").isalpha()]
            if cl:
                _add_fact(f"{w0} causes {cl[0]} .")
        for e in syn.entailments():
            el = [lm.replace("_", " ") for lm in e.lemma_names() if lm.replace("_", "").isalpha()]
            if el:
                _add_fact(f"{w0} requires {el[0]} .")
        for a in syn.attributes():
            al = [lm.replace("_", " ") for lm in a.lemma_names() if lm.replace("_", "").isalpha()]
            if al:
                if syn.pos() == "n":
                    _add_fact(f"{al[0]} describes {w0} .")
                else:
                    _add_fact(f"{w0} describes {al[0]} .")

        if ".01" not in sid or " " in w0 or len(w0) < 3:
            continue
        defn = _PAREN_RE.sub("", syn.definition()).split(";")[0].strip().strip(".")
        def_toks = re.sub(r"\s+", " ", defn).split()
        if not (3 <= len(def_toks) <= 14):
            continue
        ln = syn.lexname()
        fact_s = f"{w0} means {defn} ."
        norm = re.sub(r"\s+", " ", fact_s.strip().lower())
        if norm not in seen:
            seen.add(norm)
            by_lex[ln].append(norm)

    # Round-robin across WordNet lexicographer categories so all semantic domains get balanced coverage
    def_facts: List[str] = []
    lex_keys = sorted(by_lex.keys())
    idx = 0
    while len(def_facts) < max_defs and lex_keys:
        progressed = False
        for lk in lex_keys:
            lst = by_lex[lk]
            if idx < len(lst):
                def_facts.append(lst[idx])
                progressed = True
                if len(def_facts) >= max_defs:
                    break
        if not progressed:
            break
        idx += 1

    return rel_facts + def_facts


def build_fact_bank(out_path: Path, max_facts: int = 2000, workers: int = 6) -> None:
    from nsm_ct.ground.usvs import load_usvs

    t0 = time.time()
    usvs = load_usvs(str(ROOT / "data" / "usvs"))
    expl = _clean_explications(ROOT / "data" / "gold_explications.json")
    wn_facts = _collect_wordnet_facts(usvs, max_defs=max(200, max_facts - len(expl)))

    # Deduplicate preserving explications + relational facts before general glosses
    candidates: List[str] = []
    seen = set()
    for s in expl + wn_facts:
        if s not in seen:
            seen.add(s)
            candidates.append(s)
        if len(candidates) >= max_facts:
            break

    print(f"[fact_bank] encoding {len(candidates)} candidate facts (explications={len(expl)}, wn={len(wn_facts)}) with workers={workers}...")
    trees: List[Tree] = []
    if workers > 1:
        with mp.Pool(processes=workers, initializer=_init_worker) as pool:
            for tr in pool.imap(_encode_sentence, candidates, chunksize=32):
                if tr is not None:
                    trees.append(tr)
    else:
        _init_worker()
        for s in candidates:
            tr = _encode_sentence(s)
            if tr is not None:
                trees.append(tr)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps({"trees": trees}, protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(out_path)
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[fact_bank] saved {len(trees)}/{len(candidates)} USVS trees to {out_path} ({sz_mb:.2f} MB) in {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(DEFAULT_FACT_BANK))
    ap.add_argument("--max-facts", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--typed-only", action="store_true", help="Build the companion WordNet type index only")
    args = ap.parse_args()
    from naomi.typed_fact_bank import build_typed_bank
    roots = json.loads((ROOT/'data/thought_loop/semantic_goal_grounding.json').read_text())['kind_senses']
    build_typed_bank(Path(args.out).with_suffix('.types.json'), roots)
    if args.typed_only:
        return
    build_fact_bank(Path(args.out), max_facts=args.max_facts, workers=args.workers)


if __name__ == "__main__":
    main()
