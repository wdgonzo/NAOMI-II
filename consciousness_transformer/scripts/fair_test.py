"""Main model and its controls, same data and steps, one or more runs per GPU. Made for unattended sessions.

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
    ap.add_argument("--per-gpu", type=int, default=1, help="runs sharing one GPU; these models are small, so a big GPU has room")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--steps", type=int, default=20000, help="upper limit")
    ap.add_argument("--runs", nargs="+", default=list(RUNS), choices=list(RUNS))
    a = ap.parse_args()
    t0, cards = time.time(), max(1, torch.cuda.device_count())
    gpus = cards * a.per_gpu            # places to run; place i uses card i % cards
    more = ("--workers", str(a.workers))
    plan = a.out / "plan.json"
    if plan.exists():
        steps = json.loads(plan.read_text())["steps"]
    else:
        probe = a.out / "timing"
        names = a.runs[:gpus]               # timed together, because they will share the machine
        ts = [threading.Thread(target=run, args=(n, i % cards, 200, probe, (*more, "--panel", "4", "--eval-every", "200"))) for i, n in enumerate(names)]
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
        plan.write_text(json.dumps({"steps": steps, "s_per_step": per, "places": gpus, "cards": cards}))
    print(f"{cards} GPU(s), {gpus} runs at a time, {steps} steps per run", flush=True)
    todo = queue.Queue()
    [todo.put(n) for n in a.runs if not (a.out / n / "eval.json").exists()]

    def worker(gpu):
        while True:
            try:
                n = todo.get_nowait()
            except queue.Empty:
                return
            print(f"{n}: started on GPU {gpu % cards}", flush=True)
            print(f"{n}: exit {run(n, gpu % cards, steps, a.out, more)} after {(time.time() - t0) / 3600:.1f} h", flush=True)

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
