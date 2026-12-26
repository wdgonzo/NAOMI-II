"""Beside which words, and in which kind of clause, a language says the time with a helper that says nothing else ("did not", "do you"): counted.

  python scripts/count_helpers.py en=en_gum-ud-train.conllu ...      -> data/treebank/counted_helpers.json   {language: {"beside": {word or kind of clause: [how often, share]}}}

and beside each helper, how often the verb had which form: {language: {"after": {helper: [how often, {what the form says: share}]}}}.

Of every finite verb whose time its own form could say, the words that hang on it are counted, and whether such a helper hangs there too."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from naomi import treebank as TB  # noqa: E402
from naomi.decoder import says_only_time, _point  # noqa: E402
from naomi.trees import VERBAL  # noqa: E402

LEAST = 10
if __name__ == "__main__":
    table, out = TB.load_table(), {}
    for spec in sys.argv[1:]:
        lang, path = spec.split("=", 1)
        n, helped, alone, after = Counter(), Counter(), Counter(), defaultdict(Counter)
        for s in TB.read_conllu(path):
            force = TB.how_it_is_said(s)[0]
            for t in s.toks:
                kids = [k for k in s.toks if k.head == t.id]
                near = [k.form.lower() for k in kids if TB.tag_of(k, table) == VERBAL[1]]
                if near and TB.tag_of(t, table) == VERBAL[0]:           # the one nearest to it, as they stand
                    after[near[-1]].update(["", *(kv for kv in t.feats.split("|") if kv.split("=")[0] in ("VerbForm", "Tense"))])
                if TB.tag_of(t, table) != VERBAL[0] or not any(k.deprel.startswith("nsubj") for k in kids):
                    continue
                aux = [k.form.lower() for k in kids if TB.tag_of(k, table) == VERBAL[1]]
                empty = len(aux) == 1 and says_only_time(_point(lang, aux[0]))
                if (aux and not empty) or not aux and "VerbForm=Fin" not in t.feats:
                    continue
                if empty:
                    alone[aux[0]] += 1
                for w in {k.form.lower() for k in kids if k.form.lower() not in aux and TB.tag_of(k, table) in ("PART", "ADV")} | {f"({force[t.id]})" for _ in (0,) if t.id in force}:
                    n[w] += 1
                    helped[w] += empty
        out[lang] = {"beside": {w: [k, round(helped[w] / k, 3)] for w, k in sorted(n.items()) if k >= LEAST and helped[w]},
                     "empty": {w: k for w, k in sorted(alone.items()) if k >= LEAST},
                     "after": {w: [c[""], {k: round(v / c[""], 3) for k, v in c.items() if k}] for w, c in sorted(after.items()) if c[""] >= LEAST}}
    (ROOT / "data" / "treebank" / "counted_helpers.json").write_text(json.dumps(out, ensure_ascii=False, indent=0))
    print(lang, {w: x for w, x in out[lang]["after"].items() if x[0] > 100})
