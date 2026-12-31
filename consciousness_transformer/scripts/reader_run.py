"""The reader goes on learning (scripts/train_trees.py) on a rented machine, from what lies ready in the same file as the talks.

    python scripts/reader_run.py --bundle TALKS.gz SET START.pt OUT.gz       SET: what train_trees.py --cache SET made; START.pt: the net that knows words (join_encoder.py --apart)
    python scripts/reader_run.py --pack OUT.gz --out DIR --minutes 15"""
import argparse
import gzip
import json
import pickle
import re
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", nargs=4), ap.add_argument("--pack"), ap.add_argument("--out"), ap.add_argument("--minutes", type=float, default=15), ap.add_argument("--lr", default="5e-4"), ap.add_argument("--batch", default="4000"), ap.add_argument("--every", default="4")
    a = ap.parse_args()
    if a.bundle:
        talks, set_, start, out = a.bundle
        with gzip.open(talks, "rb") as f:
            d = pickle.load(f)
        d["reader"] = {"set.train": Path(set_ + ".train").read_bytes(), "set.dev": Path(set_ + ".dev").read_bytes(), "start.pt": Path(start).read_bytes()}
        with gzip.open(out, "wb", compresslevel=3) as f:
            pickle.dump(d, f, protocol=4)
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.pack, "rb") as f:
        for name, x in pickle.load(f)["reader"].items():
            (out / name).write_bytes(x)
    p = subprocess.Popen([sys.executable, "-u", "scripts/train_trees.py", "--cache", str(out / "set"), "--init", str(out / "start.pt"), "--out", str(out), "--minutes", str(a.minutes), "--epochs", "200", "--batch", a.batch, "--lr", a.lr, "--measure", a.every], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    last = None
    for line in p.stdout:
        print(line, end="", flush=True)
        m = re.search(r"\{.*\}", line) if line.startswith("epoch") else None
        last = json.loads(m[0]) if m else last
    json.dump(last, open(out / "score.json", "w"), indent=1)
    sys.exit(p.wait())


if __name__ == "__main__":
    main()
