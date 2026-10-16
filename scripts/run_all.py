"""One-command runner: trains every method for every seed, then compares.

Order:
  phase A  PPO hyperparameter sweep (4 combos) + DQN seeds
  phase B  PPO seeds (uses the sweep-selected config)
  phase C  SAC seeds (discrete-action SAC)
  phase D  compare_all.py  -> results/comparison.{csv,md}
  phase E  make_figures.py -> results/figures/*.png, make_report.py -> docs/report.md

Run: python scripts/run_all.py
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import config as C

PY = sys.executable
LOGS = C.RESULTS / "logs"
LOGS.mkdir(parents=True, exist_ok=True)

ENV = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}


def sh(args, name):
    log = LOGS / f"{name}.log"
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.run([PY] + args, cwd=str(C.ROOT), stdout=f,
                            stderr=subprocess.STDOUT, env=ENV).returncode
    print(f"[{time.strftime('%H:%M:%S')}] {name}: rc={rc} ({time.time()-t0:.0f}s)",
          flush=True)
    return name, rc


def parallel(jobs, workers):
    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(sh, args, name) for name, args in jobs]
        for fu in as_completed(futs):
            results.append(fu.result())
    return results


def main():
    t0 = time.time()
    # Phase A
    jobs = [(f"ppo_sweep{i}", ["scripts/ppo_dispatch.py", "--sweep-one", str(i)])
            for i in range(4)]
    jobs += [(f"dqn_seed{s}", ["scripts/dqn_dispatch.py", "--seed", str(s), "--device", "cpu"])
             for s in C.SEEDS]
    parallel(jobs, workers=5)
    sh(["scripts/ppo_dispatch.py", "--aggregate-sweep"], "ppo_sweep_aggregate")

    # Phase B
    jobs = [(f"ppo_seed{s}", ["scripts/ppo_dispatch.py", "--seed", str(s)])
            for s in C.SEEDS]
    parallel(jobs, workers=5)

    # Phase C
    jobs = [(f"sac_seed{s}", ["scripts/sac_dispatch.py", "--seed", str(s), "--threads", "2"])
            for s in C.SEEDS]
    parallel(jobs, workers=5)

    # Phase D
    sh(["scripts/compare_all.py"], "compare_all")

    # Phase E
    sh(["scripts/make_figures.py"], "make_figures")
    sh(["scripts/make_report.py"], "make_report")

    print(f"run_all complete in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
