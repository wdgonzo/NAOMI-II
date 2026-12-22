"""Main model and its controls, same data and steps, one run per GPU at a time. Made for unattended sessions.

  python scripts/fair_test.py --out /kaggle/working/write_loop --hours 10.5

Times a short run first and picks one step count that fits every run into the session, so the comparison stays equal.
Finished runs are skipped and unfinished ones resume, so it can be started again on the same folder.
"""
import argparse
import json
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

RUNS = {"main": [], "no_writes": ["--no-writes", "--layers", "10"], "random_usvs": ["--vectors", "random"],
        "random_operators": ["--vectors", "random_operators"]}
TRAIN = [sys.executable, "-u", str(Path(__file__).with_name("train_write_loop.py"))]


def run(name, gpu, steps, out, extra=()):
    last = out / name / "last.pt"
    (out / name).mkdir(parents=True, exist_ok=True)
    cmd = TRAIN + ["--device", f"cuda:{gpu}", "--steps", str(steps), "--out", str(out / name), *RUNS[name], *extra]
    if last.exists():
        cmd += ["--resume", str(last)]
    with open(out / name / "log.txt", "a") as log:
        return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hours", type=float, default=10.5)
    ap.add_argument("--steps", type=int, default=20000, help="upper limit")
    ap.add_argument("--runs", nargs="+", default=list(RUNS), choices=list(RUNS))
    a = ap.parse_args()
    t0, gpus = time.time(), max(1, torch.cuda.device_count())
    plan = a.out / "plan.json"
    if plan.exists():
        steps = json.loads(plan.read_text())["steps"]
    else:
        probe = a.out / "timing"
        names = [n for n in ("main", "no_writes") if n in a.runs][:gpus] or a.runs[:1]
        ts = [threading.Thread(target=run, args=(n, i, 200, probe, ("--panel", "4", "--eval-every", "200"))) for i, n in enumerate(names)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        per = []
        for n in names:
            text = (probe / n / "log.txt").read_text()
            found = re.findall(r"([0-9.]+)s/step", text)
            if not found:
                print(text[-3000:])
                sys.exit(f"{n} did not train; see above")
            per.append(float(found[-1]))
        rounds = -(-len(a.runs) // gpus)
        left = a.hours * 3600 - (time.time() - t0) - rounds * 1200          # 20 minutes a round for scoring
        steps = min(a.steps, int(left / rounds / (1.15 * max(per))) // 1000 * 1000)
        if steps < 1000:
            sys.exit(f"Too slow for this session: {per} s/step")
        plan.write_text(json.dumps({"steps": steps, "s_per_step": per, "gpus": gpus}))
    print(f"{gpus} GPU(s), {steps} steps per run", flush=True)
    todo = queue.Queue()
    [todo.put(n) for n in a.runs if not (a.out / n / "eval.json").exists()]

    def worker(gpu):
        while True:
            try:
                n = todo.get_nowait()
            except queue.Empty:
                return
            print(f"{n}: started on GPU {gpu}", flush=True)
            print(f"{n}: exit {run(n, gpu, steps, a.out)} after {(time.time() - t0) / 3600:.1f} h", flush=True)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(gpus)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    res = {n: json.loads((a.out / n / "eval.json").read_text())["panels"] for n in a.runs if (a.out / n / "eval.json").exists()}
    for key in ("accuracy", "wrong_answers"):
        print(f"\n{key:<50}" + "".join(f"{n:>18}" for n in res))
        for panel in next(iter(res.values()), {}):
            print(f"{panel:<50}" + "".join(f"{x[panel][key]:>18.3f}" for x in res.values()))
    sys.exit(len(res) != len(a.runs))


if __name__ == "__main__":
    main()
