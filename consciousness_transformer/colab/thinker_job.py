# Runs on the rented machine, by itself (thinker_run.sh). Everything it learns from was made beforehand; it stops by itself when it gets no better.
import json, os, subprocess, sys
HERE = os.environ.get("HERE", "/content")            # elsewhere only to try this script out
os.chdir(HERE)
if not os.path.exists("N"):
    subprocess.run("git clone -q --depth 1 -b Claude_Redemption https://github.com/wdgonzo/NAOMI-II.git N", shell=True, check=True)
os.chdir("N/consciousness_transformer")
env = {**os.environ, "PYTHONPATH": "src:scripts", "PYTHONWARNINGS": "ignore", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def run(name, minutes, *more):
    script, more = (more[0], more[1:]) if more and more[0].endswith(".py") else (how["script"], more)
    print("##", name, flush=True)
    p = subprocess.Popen([sys.executable, "-u", script, "--pack", f"{HERE}/talks.gz", "--out", f"{HERE}/out/{name}", "--minutes", str(minutes), *more],
                         env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    os.makedirs(f"{HERE}/out", exist_ok=True)
    with open(f"{HERE}/out/{name}.log", "w") as f:
        for line in p.stdout:
            f.write(line), f.flush(), print(line[:600].rstrip("\n"), flush=True)          # a line of its own, however long it was: the end is looked for by line
    return p.wait()


how = json.load(open(f"{HERE}/runs.json"))              # {"script": what trains, "runs": [[name, minutes, (another script), more ...]], "least": [which score of the first run, what it must be for the rest to be run] or none}
runs = how["runs"]
if run("trial", how.get("trial", 1), "--every", "0.5", *runs[0][2:], *(("--limit", "12") if "--limit" in runs[0] else ())):          # who knows nothing yet never says anything: no need to wait for it
    raise SystemExit("THE TRIAL DID NOT TRAIN: nothing else is run")
for i, (name, minutes, *more) in enumerate(runs):
    run(name, minutes, *more)
    if i == 0 and how.get("least"):
        *at, least = how["least"]
        got = json.load(open(f"{HERE}/out/{name}/score.json"))
        for k in at:
            got = got[k]
        if got < least:
            print(f"{' '.join(at)}: {got}, and {least} is the least: the rest is not worth the time")
            break
print("ALL DONE")
