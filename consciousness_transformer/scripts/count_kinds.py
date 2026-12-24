"""Everything that a spelling was marked as in the training treebanks, open classes and closed ones: what the counted word lists leave out.

  python scripts/count_kinds.py LANG FILE.conllu ...      -> ../quantum_parser/lexicons/<lang>_kinds.json.gz (spellings and counts, no text)

A part of speech counts if a spelling had it twice, or once in at most twenty."""
import gzip, json, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from naomi import treebank as TB  # noqa: E402

if __name__ == "__main__":
    table, seen = TB.load_table(), defaultdict(Counter)
    for path in sys.argv[2:]:
        for s in TB.read_conllu(path):
            for t in s.toks:
                seen[t.form.lower()][TB.tag_of(t, table)] += 1
    out = {w: {t: n for t, n in c.items() if n >= 2 or n >= 0.05 * sum(c.values())} for w, c in sorted(seen.items())}
    with gzip.GzipFile(ROOT.parent / "quantum_parser" / "lexicons" / f"{sys.argv[1]}_kinds.json.gz", "wb", mtime=0) as f:
        f.write(json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode())
    print(sys.argv[1], len(out), "spellings,", round(sum(map(len, out.values())) / len(out), 2), "parts of speech each")
