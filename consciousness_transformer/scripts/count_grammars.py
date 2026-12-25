"""Count a grammar table for each language from its treebank: which part of speech takes which, on which side, as what. For languages that
we have no grammar file of. 1 where it is usual, 0.5 where it is met but seldom.

  python scripts/count_grammars.py NAME=FILE.conllu ...        [--out FILE]      -> data/treebank/counted_grammars.json.gz (counts only, no text)"""
import gzip, json, sys, warnings
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")
from naomi import treebank as TB  # noqa: E402
from naomi.trees import RELATIONS, TAG_ID, TAGS  # noqa: E402

if __name__ == "__main__":
    table, out, args, to = TB.load_table(), {}, sys.argv[1:], ROOT / "data" / "treebank" / "counted_grammars.json.gz"
    if "--out" in args:
        to = Path(args.pop(args.index("--out") + 1))
        args.remove("--out")
    for spec in args:
        name, path = spec.split("=", 1)
        n, of = Counter(), Counter()
        for s in TB.read_conllu(path):
            c = TB.convert(s, table)
            if not c.well_formed:
                continue
            tag = [TB.tag_of(t, table) for t in s.toks]
            for d, k in TB.project_links(c, [[t.id] for t in s.toks], [t.upos != "PUNCT" for t in s.toks]).items():
                if k.head >= 0 and tag[d] in TAG_ID and tag[k.head] in TAG_ID:
                    n[(tag[k.head], tag[d], int(d > k.head), k.label if k.label in RELATIONS else "MODIFICATION")] += 1
                    of[tag[d]] += 1
        out[name] = [[TAGS.index(h), TAGS.index(t), s, RELATIONS.index(r), 1.0 if c >= 0.01 * of[t] else 0.5] for (h, t, s, r), c in sorted(n.items()) if c >= 3 and c >= 0.001 * of[t]]
        print(name, len(out[name]), "links allowed; covers", round(sum(c for (h, t, s, r), c in n.items() if c >= 3 and c >= 0.001 * of[t]) / sum(n.values()), 3), flush=True)
    with gzip.open(to, "wt") as f:
        json.dump({"tags": TAGS, "relations": RELATIONS, "languages": out}, f)
