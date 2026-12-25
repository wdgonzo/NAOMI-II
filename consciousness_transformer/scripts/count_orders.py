"""What the decoder needs of a language beside its grammar table, counted from its treebank: scripts/count_grammars.py read finer, and the
forms of its words read backwards.

  python scripts/count_orders.py orders NAME=FILE.conllu ...   -> data/treebank/counted_orders.json.gz
      For every link (head, dependent, relation) that people make: on which side the dependent stands (share after the head), and how near to the
      head it stands on either side, among others on that side (share of the others it is nearer than). The grammar table says only whether a side
      is taken; "a red house" and "a house red" can both be met in English, but not equally often. And of the subjects that are no more than "I" or
      "she", the share that is said at all ("quiero").
  python scripts/count_orders.py forms LANG FILE.conllu ...    -> ../quantum_parser/lexicons/<lang>_paradigms.json.gz
      word class -> base form -> [[spelling, count, {what its form says: share}]]

Only counts are kept, no text."""
import gzip, json, sys, warnings
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")
from naomi import treebank as TB  # noqa: E402
from naomi.decoder import paradigms_of  # noqa: E402
from naomi.trees import RELATIONS, TAG_ID, TAGS  # noqa: E402

TABLE = TB.load_table()


def orders(path):
    after, near, named, silent = defaultdict(Counter), defaultdict(Counter), 0, 0
    for s in TB.read_conllu(path):
        c = TB.convert(s, TABLE)
        if not c.well_formed:
            continue
        tag, sides = [TB.tag_of(t, TABLE) for t in s.toks], defaultdict(list)
        for d, k in TB.project_links(c, [[t.id] for t in s.toks], [t.upos != "PUNCT" for t in s.toks]).items():
            if k.head >= 0 and tag[d] in TAG_ID and tag[k.head] in TAG_ID:
                kind = (TAG_ID[tag[k.head]], TAG_ID[tag[d]], RELATIONS.index(k.label if k.label in RELATIONS else "MODIFICATION"))
                after[kind][d > k.head] += 1
                sides[k.head, d > k.head].append((abs(d - k.head), kind))
                named += tag[d] == "PRON" and k.label == "SUBJECT"
        silent += sum(1 for k in TB.implied_subjects(s).values() if k)
        for (_h, side), ks in sides.items():
            ks = [k for _a, k in sorted(ks)]
            for i, k in enumerate(ks):
                if len(ks) > 1:
                    near[k][side, 0] += len(ks) - 1 - i         # farther ones: it is nearer than these
                    near[k][side, 1] += len(ks) - 1
    return {"named": round((named + 1) / (named + silent + 2), 3), "links": [[*k, sum(n.values()), round((n[True] + .5) / (sum(n.values()) + 1), 3), *(round((near[k][s, 0] + 1) / (near[k][s, 1] + 2), 3) for s in (False, True))]
            for k, n in sorted(after.items()) if sum(n.values()) >= 3]}


if __name__ == "__main__":
    if sys.argv[1] == "forms":
        lang, out = sys.argv[2], paradigms_of(TB.read_conllu(p) for p in sys.argv[3:])
        path, out = ROOT.parent / "quantum_parser" / "lexicons" / f"{lang}_paradigms.json.gz", {"words": out}
    else:
        out = {}
        for spec in sys.argv[2:]:
            name, path = spec.split("=", 1)
            out[name] = orders(path)
            print(name, len(out[name]["links"]), out[name]["named"], flush=True)
        path, out = ROOT / "data" / "treebank" / "counted_orders.json.gz", {"tags": TAGS, "relations": RELATIONS, "languages": out}
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode())
