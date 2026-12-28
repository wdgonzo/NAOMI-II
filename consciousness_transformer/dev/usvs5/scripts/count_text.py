"""Lists for count_text.c, and the text itself.   count_text.py lists FOLDER FILE.parquet ...   |   count_text.py text K/N FILE.parquet ... > stdout
Words beside a thing: the 8,192 commonest. Things: every word of the wordnet that the text holds, in all its forms (the wordnet's own rules of forms)."""
import json, re, sys
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
sys.path[:0] = [str(Path(__file__).resolve().parent)]
def texts(files, k=0, n=1, step=1):
    for f in files:
        p = pq.ParquetFile(f); col = "text" if "text" in p.schema.names else "generic_sentence"
        for g in range(k, p.metadata.num_row_groups, n * step):
            yield from p.read_row_group(g, columns=[col]).column(0).to_pylist()
if sys.argv[1] == "text":
    k, n = map(int, sys.argv[2].split("/"))
    for t in texts(sys.argv[3:], k, n):
        sys.stdout.buffer.write(t.encode("utf8", "ignore") + b"\n")
else:
    from read_glosses3 import wordnet_as_named
    wn, _ = wordnet_as_named(); out = Path(sys.argv[2]); out.mkdir(exist_ok=True)
    word, c, pair = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*"), Counter(), Counter()
    many = {l.lower() for l in wn.all_lemma_names() if "_" in l and l.count("_") < 4}; first = {m.split("_")[0] for m in many}
    for t in texts(sys.argv[3:], 0, 1, 12):
        ws = word.findall(t.lower()); c.update(ws)
        for i, x in enumerate(ws):
            if x in first:
                for j in (2, 3, 4):
                    s = "_".join(ws[i:i + j]); s in many and pair.update((s,))
    (out / "words.txt").write_text("\n".join(w for w, _ in c.most_common(8192)) + "\n")
    things, rows = {}, []
    for w in list(c) + list(pair):
        for b in sorted({m for p in "nvar" for m in [wn.morphy(w, p)] if m}):
            rows.append(f"{w.replace('_', ' ')}\t{things.setdefault(b.lower(), len(things))}")
    (out / "things.tsv").write_text("\n".join(dict.fromkeys(rows)) + "\n"); (out / "things.json").write_text(json.dumps(list(things)))
    print(len(things), "things,", len(rows), "forms;", sum(c.values()), "words looked at")
