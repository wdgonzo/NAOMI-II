"""Questions about real story text (Grimm, public domain), end to end: read, remember, answer. Questions written before the run."""
import time
import train_write_loop as T
from naomi.memory import Memory
from naomi.reader import CT_DIR, Reader
from naomi.write_loop import Featurizer, SenseTable, WriteLoop, answer_from_memory
from nsm_ct.corpus_text import _split_raw_sentences

TEXT = (CT_DIR / "data" / "corpus" / "real_gutenberg_grimms_fairy_tales.txt").read_text()
ASK = {
    "There was once a fisherman who lived": [("Who lived in a pigsty?", "fisherman"), ("Who caught the fish?", None)],
    "A shepherd had a faithful dog": [("Who had a faithful dog?", "shepherd"), ("What did the shepherd have?", "dog"), ("Who was very old?", "sultan"),
                                       ("Who had lost all his teeth?", "sultan"), ("Who stole the sheep?", None)],
    "There was a man who had three sons": [("Who had three sons?", "man"), ("What did the man have?", "sons")],
    "An honest farmer had once an ass": [("What did the farmer have?", "ass"), ("Who had an ass?", "farmer")],
    "There was once a king, who had": [("Who had a daughter?", "king")],
}
usvs = T._sense_space()
fz = Featurizer(SenseTable(usvs, "real", 7), T.RELATIONS)
model, _ = WriteLoop.load(str(CT_DIR / "runs" / "write_loop_typed_2026-12-22" / "best.pt"), usvs, "cpu")
rd = Reader()
right = wrong = silent = 0
flat = " ".join(TEXT.split())
for opening, qs in ASK.items():
    at = flat.find(opening)
    if at < 0:
        print("not in this file:", opening)
        continue
    mem, t0 = Memory(usvs), time.time()
    sents = _split_raw_sentences(flat[at:at + 4000])[:20]
    for s in sents:
        rr = rd.read(s, known_names=mem.names())
        if rr.tree is not None:
            mem.store(rr, provenance={"source_id": s[:80]})
    print(f"{opening}... {len(sents)} sentences read in {time.time() - t0:.1f}s")
    for q, want in qs:
        r = rd.read(q, known_names=mem.names())
        a = answer_from_memory(model, mem, r.tree, fz, others=r.others)
        right, wrong, silent = right + (a.text == want), wrong + (a.text not in (None, want)), silent + (a.text is None and want is not None)
        print(f"   {q} want {want} got {a.text} ({a.score:.2f})", "" if a.text is None else a.trace[-1][:110])
print(f"right {right}, wrong {wrong}, no answer though there is one {silent}")
