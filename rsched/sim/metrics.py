"""Summary numbers for a simulated (or replayed) run.

Tool time is command execution only: sandbox start (lock wait + start) and
re-running hit calls are reported separately, the same convention as
``scripts/plot.py`` and the tbench README.

Two bounds on hits:
  ``reuse_bound``  every repeat of a cacheable key hits (calls - distinct keys);
                   independent of the replay and of any policy
  ``upper_bound``  hits + timing misses of this replay: what waiting alone could add
``gen_busy_frac`` is the share of step time with at least one generation
running. Generation times are fixed, so it is not an accelerator model.
"""

from __future__ import annotations

import math
import random
import statistics

from rsched.sim.engine import SimResult


def _rate(n, d):
    return n / d if d else 0.0


def summarize(res: SimResult) -> dict:
    tools = [c for c in res.calls if c.kind == "tool"]
    tests = [c for c in res.calls if c.kind == "score"]

    def block(cs):
        hits = sum(c.outcome in ("hit", "held_hit") for c in cs)
        timing = sum(c.outcome == "timing" for c in cs)
        cacheable = [c.key for c in cs if c.cacheable]
        return {
            "calls": len(cs),
            "hits": hits,
            "held_hits": sum(c.outcome == "held_hit" for c in cs),
            "timing": timing,
            "cold": sum(c.outcome == "cold" for c in cs),
            "hit_rate": _rate(hits, len(cs)),
            "upper_bound": _rate(hits + timing, len(cs)),
            "reuse_bound": _rate(len(cacheable) - len(set(cacheable)), len(cs)),
            "uncacheable": sum(not c.cacheable for c in cs),
            "cmd_s": sum(c.cmd_s for c in cs),
            "cmd_s_no_timeout": sum(c.cmd_s for c in cs if not c.timed_out),
            "wait_s": sum(c.wait_s for c in cs),
            "replay_s": sum(c.replay_s for c in cs),
        }

    steps = res.steps
    mk = [s.makespan for s in steps]
    tail = [s.makespan - statistics.median(s.rollout_ends) for s in steps if s.rollout_ends]
    return {
        "policy": res.policy.name,
        "run": res.run.path,
        "steps": len(steps),
        "tool": block(tools),
        "test": block(tests),
        "sandbox_s": sum(c.sandbox_s for c in res.calls),
        "sandbox_starts": sum(c.sandbox_s > 0 for c in res.calls),
        "timed_out_calls": sum(c.timed_out for c in tools),
        "makespan_mean": statistics.mean(mk) if mk else 0.0,
        "makespan_median": statistics.median(mk) if mk else 0.0,  # the mean is dominated by steps with a 600 s timeout
        "makespan_total": sum(mk),
        "makespans": mk,
        "gen_busy_frac": _rate(sum(s.gen_busy for s in steps), sum(mk)),
        "gen_seconds": sum(s.gen_seconds for s in steps),
        "straggler_tail_mean": statistics.mean(tail) if tail else 0.0,
        "scout_delay_s": sum(s.gated_s for s in steps),
    }


def total_change_ci(s: dict, base: dict, n: int = 2000, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """Bootstrap interval for the total-time change of ``s`` vs ``base`` on the same trace.

    Resamples steps with replacement, keeping each step's pair together (both
    policies replay the same steps), and takes the change in summed makespans.
    It shows how much a total depends on a few steps (e.g. one 600 s timeout).
    It does not cover run-to-run variation: that needs repeated runs.
    """
    a, b = s["makespans"], base["makespans"]
    k = len(b)
    if k == 0 or len(a) != k:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    xs = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        sb = sum(b[i] for i in idx)
        xs.append(sum(a[i] for i in idx) / sb - 1 if sb else 0.0)
    xs.sort()
    lo = xs[int((1 - level) / 2 * n)]
    hi = xs[min(n - 1, int((1 + level) / 2 * n))]
    return (lo, hi)
