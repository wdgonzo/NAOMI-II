"""Does the encoder offer EVERY way a sentence can be read? data/reading/all_ways.tsv has them by hand. Which is meant is not asked.

  python scripts/check_all_ways.py [ENCODER.pt] [--show]"""
import sys, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")
from naomi.reader import DEFAULT_ENCODER_CKPT, _sense_space, normalize  # noqa: E402
from naomi.trees import TAG_ID, TAGS, Batch, TreeEncoder, numbers, words_of  # noqa: E402
import torch  # noqa: E402


def main():
    a = [x for x in sys.argv[1:] if x[0] != "-"]
    enc = TreeEncoder.load(a[0] if a else DEFAULT_ENCODER_CKPT, _sense_space())
    n = {k: {"place": [0, 0, 0, 0], "kind": [0, 0, 0, 0]} for k in (.02, .003)}
    for line in (ROOT / "data" / "reading" / "all_ways.tsv").read_text(encoding="utf-8").splitlines():
        if line[:1] in "#":
            continue
        text, want = line.split("\t")
        ws = words_of(text, "en")
        toks = [w.token for w in ws]
        x = numbers(ws, enc.points, enc.sub_id)
        b = Batch([x], enc.points, len(enc.sub_id), ["en"])
        with torch.no_grad():
            tags = enc.net.tags(b.inputs(), b.lens)[0].exp().numpy()
            picks = enc._choices(x, enc.net.tags(b.inputs(), b.lens)[0].numpy(), 6)
            w, arcs = 0.0, 0.0
            for lp, p in picks:
                q = 2.718281828 ** lp
                arcs, w = arcs + q * enc.net.arcs(b.inputs([p]), b.lens, b.node, b.allowed([p]))[1][0].exp().numpy(), w + q
        arcs = arcs / w
        kind = "kind" if " = " in want else "place"
        word, ways = want.split(" = " if kind == "kind" else ": ")
        i = toks.index(word) if word in toks else [t.lower() for t in toks].index(word.lower())
        low = [t.lower() for t in toks]
        got = {v: float(tags[i, TAG_ID[v]] if kind == "kind" else arcs[i, low.index(v.lower()) + 1]) for v in ways.split()}
        for limit, c in n.items():
            has = [v >= limit for v in got.values()]
            c[kind][0] += 1; c[kind][1] += all(has); c[kind][2] += len(has); c[kind][3] += sum(has)
        if "--show" in sys.argv:
            print(text, {k: round(v, 3) for k, v in got.items()})
    for limit, c in n.items():
        for kind, (s, every, w, has) in c.items():
            print(f"offered from {limit}: {'where it hangs' if kind == 'place' else 'what it is'}: every way in {every} of {s} sentences, {has} of {w} ways")


if __name__ == "__main__":
    main()
