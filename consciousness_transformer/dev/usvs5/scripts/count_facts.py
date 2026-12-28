"""What general sentences say of things.   python scripts/count_facts.py train.parquet OUT

Source: GenericsKB (Bhakthavatsalam et al. 2020, CC BY 4.0): sentences about whole kinds ("Poodles are intelligent"), each with the thing it is about. Rows taken from the wordnet or ConceptNet are left
out: the first is known already. Counted is
in how many sentences about a thing each word occurs. Nothing is assumed about how a sentence is built: whether a word tells anything of a thing is seen on the things that people rated.
-> OUT.npz: times (things x words) and for each count one row of the source that shows it; OUT.json: the things, the words, sentences per thing"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
from read_glosses3 import wordnet_as_named          # noqa: E402

if __name__ == "__main__":
    wn, _ = wordnet_as_named()
    known = {l.lower() for l in wn.all_lemma_names()}
    word = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
    things, words, n, seen, row = {}, {}, Counter(), set(), 0
    R, C, W = [], [], []
    for b in pq.ParquetFile(sys.argv[1]).iter_batches(columns=["source", "term", "generic_sentence"]):
        r, c, w = [], [], []
        for src, t, g in zip(*(c_.to_pylist() for c_ in b.columns)):
            row += 1
            t = t.lower().replace(" ", "_")
            if src.startswith(("ConceptNet", "WordNet")) or t not in known:
                continue
            key = hash((t, g.rstrip(" .").lower()))
            if key in seen:
                continue
            seen.add(key)
            n[t] += 1
            i = things.setdefault(t, len(things))
            for x in set(word.findall(g.lower())):
                r.append(i), c.append(words.setdefault(x, len(words))), w.append(row - 1)
        R.append(np.array(r, np.int32)), C.append(np.array(c, np.int32)), W.append(np.array(w, np.int32))
    R, C, W = map(np.concatenate, (R, C, W))
    M = sparse.csr_matrix((np.ones(len(R), np.float32), (R, C)), (len(things), len(words)))
    M.sum_duplicates()
    o = np.lexsort((C, R))
    first = np.r_[True, (np.diff(R[o]) != 0) | (np.diff(C[o]) != 0)]
    np.savez_compressed(sys.argv[2] + ".npz", indptr=M.indptr, indices=M.indices, data=M.data, shown=W[o][first], shape=M.shape)
    Path(sys.argv[2] + ".json").write_text(json.dumps({"things": list(things), "words": list(words), "n": [n[t] for t in things]}))
    print(len(things), "things of the wordnet,", sum(n.values()), "sentences,", len(words), "words,", M.nnz, "counts")
