# Runs on the rented machine, by itself (thinker_run.sh). Everything it learns from was made beforehand; it stops by itself when it gets no better.
import json, os, subprocess, sys
os.chdir("/content")
if not os.path.exists("N"):
    subprocess.run("git clone -q --depth 1 -b Claude_Redemption https://github.com/wdgonzo/NAOMI-II.git N", shell=True, check=True)
os.chdir("N/consciousness_transformer")
env = {**os.environ, "PYTHONPATH": "src:scripts", "PYTHONWARNINGS": "ignore", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def run(name, minutes, *more):
    print("##", name, flush=True)
    p = subprocess.Popen([sys.executable, "-u", "scripts/train_thinker.py", "--pack", "/content/talks.gz", "--out", f"/content/out/{name}", "--minutes", str(minutes), *more],
                         env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    os.makedirs("/content/out", exist_ok=True)
    with open(f"/content/out/{name}.log", "w") as f:
        for line in p.stdout:
            f.write(line), f.flush(), print(line[:600].rstrip("\n"), flush=True)          # a line of its own, however long it was: the end is looked for by line
    return p.wait()


runs = json.load(open("/content/runs.json"))           # [[name, minutes, more ...]]
if run("trial", 1, "--every", "0.5", *runs[0][2:]):
    raise SystemExit("THE TRIAL DID NOT TRAIN: nothing else is run")
for name, minutes, *more in runs:
    run(name, minutes, *more)
print("ALL DONE")
