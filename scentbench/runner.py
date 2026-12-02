"""Threaded execution of a full (tasks x conditions) suite against one model."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

from .agent import run_episode
from .validator import score


def run_suite(client, cat, tasks, conditions, model, *, max_workers=24, k=20,
              max_turns=8, progress=True):
    jobs = [(t, cond) for t in tasks for cond in conditions]
    results = []

    def work(job):
        t, cond = job
        try:
            return run_episode(client, cat, t, cond, model, k=k, max_turns=max_turns)
        except Exception as e:  # never let one episode kill the suite
            m = score(cat, t, {"action": "final_answer", "perfumes": []},
                      condition=cond, model=model, env=None)
            m.malformed_actions = -1  # sentinel: crashed
            return m

    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(work, j) for j in jobs]
        for f in as_completed(futs):
            results.append(f.result())
            done += 1
            if progress and done % 50 == 0:
                print(f"    {done}/{len(jobs)} episodes", flush=True)
    return results
