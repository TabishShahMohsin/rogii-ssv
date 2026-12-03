"""Build self-contained Kaggle notebooks (the package source is embedded with %%writefile cells).

    python kaggle/build_notebook.py train  jobs.json  out.ipynb   # jobs: list of {"tag":..., "config":{...}}
    python kaggle/build_notebook.py submit models.json out.ipynb  # models: list of glob patterns under /kaggle/input
    python kaggle/build_notebook.py evaluate patterns.json out.ipynb

Training notebooks run the jobs two at a time, one per GPU of a "GPU T4 x2" session.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "ssv")


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)}


def package_cells():
    cells = [code("import os\nos.makedirs('/kaggle/working/ssv', exist_ok=True)\n")]
    for f in sorted(glob.glob(os.path.join(PKG, "*.py"))):
        cells.append(code(f"%%writefile /kaggle/working/ssv/{os.path.basename(f)}\n" + open(f).read()))
    return cells


TRAIN = r'''import subprocess, os, json, time, sys
os.chdir('/kaggle/working')
JOBS = %s
import torch
ngpu = max(1, torch.cuda.device_count())
T_START = time.time()
DEADLINE_H = float(os.environ.get('SSV_DEADLINE_H', str(JOBS[0].get('deadline_h', 11.4))))  # Kaggle stops a session at 12 h
# fold-safe neighbour inputs for every training well (CPU, ~1 min)
subprocess.run([sys.executable, '-c', 'from ssv.data import load_split; from ssv import neighbours; '
                'neighbours.train_cache(load_split("train"), "/kaggle/working/nb_train.pkl")'], check=True)
running, queue, done = {}, list(JOBS), {}
logs = {}
left_h = lambda: DEADLINE_H - (time.time() - T_START) / 3600

def est_h(job):
    # expected duration of a job: finished jobs of the same variant, else the running one's epoch pace, else the prior
    v = job['config'].get('tag')
    if v in done:
        return max(done[v]) * 1.05
    for j, p, t0, f in running.values():
        lp = f"/kaggle/working/runs/{j['tag']}/log.jsonl"
        if j['config'].get('tag') == v and os.path.exists(lp):
            n = len(open(lp).read().splitlines())          # initial evaluation + finished epochs
            if n >= 2:
                return (time.time() - t0) / 3600 / n * (job['config'].get('epochs', 15) + 1.5)
    return job.get('est_h', 0.0)

while queue or running:
    if left_h() <= 0:
        for g, (job, p, t0, f) in running.items():
            p.terminate(); print('deadline: stopped', job['tag'], flush=True)
        break
    for g in range(ngpu):
        if g in running:
            continue
        pick = next((j for j in queue if est_h(j) <= left_h()), None)
        if pick is None:
            if queue:
                print('GPU', g, 'idle: no queued job fits in', round(left_h(), 2), 'h:', [j['tag'] for j in queue], flush=True)
                queue = [] if not running else queue
            continue
        queue.remove(pick)
        job = pick
        out = f"/kaggle/working/runs/{job['tag']}"; os.makedirs(out, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS='2')
        f = open(out + '/stdout.txt', 'w')
        running[g] = (job, subprocess.Popen([sys.executable, '-m', 'ssv.train', '--config', json.dumps(job['config']),
                                             '--out', out, '--nb-cache', '/kaggle/working/nb_train.pkl'],
                                            env=env, stdout=f, stderr=subprocess.STDOUT), time.time(), f)
        print('started', job['tag'], 'on GPU', g, f'(estimate {est_h(job):.2f} h, {left_h():.2f} h left)', flush=True)
    time.sleep(30)
    for g, (job, p, t0, f) in list(running.items()):
        if p.poll() is not None:
            f.close(); del running[g]
            dt = (time.time() - t0) / 3600
            if p.returncode == 0:
                done.setdefault(job['config'].get('tag'), []).append(dt)
            tail = open(f"/kaggle/working/runs/{job['tag']}/stdout.txt").read().splitlines()[-3:]
            print('finished', job['tag'], 'exit', p.returncode, f'{dt:.2f} h', flush=True)
            for l in tail: print('   ', l[:400], flush=True)
    for g, (job, p, t0, f) in running.items():
        lp = f"/kaggle/working/runs/{job['tag']}/log.jsonl"
        if os.path.exists(lp):
            ls = open(lp).read().splitlines()
            if ls and logs.get(job['tag']) != ls[-1]:
                logs[job['tag']] = ls[-1]; print(job['tag'], ls[-1][:300], flush=True)
print('session done after', round((time.time() - T_START) / 3600, 2), 'h', flush=True)
'''

SUBMIT = r'''import glob, subprocess, sys, os
os.chdir('/kaggle/working')
PATTERNS = %s
models = sorted({m for pat in PATTERNS for m in glob.glob(pat, recursive=True)})
print(len(models), 'models'); [print('  ', m) for m in models]
assert models, 'no model.pt found under the inputs'
subprocess.run([sys.executable, '-m', 'ssv.predict', '--models', *models, '--out', '/kaggle/working/submission.csv'], check=True)
'''

EVALUATE = r'''import glob, subprocess, sys, os
os.chdir('/kaggle/working')
PATTERNS = %s
for name, pats in PATTERNS.items():
    files = sorted({m for pat in pats for m in glob.glob(pat, recursive=True)})
    print('=====', name, len(files), 'files', flush=True)
    subprocess.run([sys.executable, '-m', 'ssv.evaluate', *files], check=True)
'''


def main():
    kind, spec, out = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3]
    title = {"train": "Soft segment-Viterbi: training", "submit": "Soft segment-Viterbi: submission",
             "evaluate": "Soft segment-Viterbi: out-of-fold evaluation"}[kind]
    tmpl = {"train": TRAIN, "submit": SUBMIT, "evaluate": EVALUATE}[kind]
    cells = [md(f"# {title}\nSource: the `ssv` package of the paper's code release (embedded below).")]
    cells += package_cells() + [code(tmpl % json.dumps(spec, indent=1))]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    json.dump(nb, open(out, "w"), indent=1)
    print(out, len(cells), "cells")


if __name__ == "__main__":
    main()
