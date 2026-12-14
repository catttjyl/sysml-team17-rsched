"""Simulator tests on a hand-written timeline (no GPU, no TVCache).

    pytest -q tests/test_sim.py
"""

from __future__ import annotations

import glob
import json
import os

import pytest

from rsched.sim import Policy, load_run, simulate, summarize

HERE = os.path.dirname(os.path.abspath(__file__))
SB = 16.0  # sandbox start
CMD = 2.0
TEST = 5.0


def _write(tmp_path, rollouts):
    """rollouts: list of (rid, [(kind, t_start, t_end, extra)]), all in group g, task T."""
    d = tmp_path / "run" / "timeline"
    d.mkdir(parents=True)
    ctx = lambda r: {"rollout": r, "task": "term|T", "uid": "g", "workload": "terminal", "cache": "tvcache"}
    lines = []
    for rid, evs in rollouts:
        t0 = evs[0][1]
        lines.append({"ev": "rollout_start", "t": t0, **ctx(rid)})
        for kind, a, b, extra in evs:
            if kind == "gen":
                lines.append({"ev": "gen_end", "t_start": a, "t": b, **ctx(rid)})
            elif kind == "tool":
                lines.append({"ev": "tool", "t": b, "t_start": a, "t_end": b, "error": None, **extra, **ctx(rid)})
            elif kind == "score":
                lines.append({"ev": "score", "t": b, "t_start": a, "t_end": b, **ctx(rid)})
        lines.append({"ev": "rollout_end", "t_start": t0, "t": evs[-1][2], **ctx(rid)})
    with open(d / "w.jsonl", "w") as fh:
        for e in sorted(lines, key=lambda e: e.get("t_start", e.get("t"))):
            fh.write(json.dumps(e) + "\n")
    return str(tmp_path / "run")


def _tool(key, seq, hit=False, sandbox=SB):
    return {"key": key, "seq": seq, "hit": hit, "sandbox_start_s": None if hit else sandbox}


@pytest.fixture
def siblings(tmp_path):
    """A fills k1 (1 -> 19, incl. sandbox start). B issues k1 at 2 and misses (timing);
    B then makes a second call k2. Both run the test."""
    a = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + CMD, _tool("k1", 1)), ("gen", 19, 20, {}),
         ("score", 20, 20 + TEST, {})]
    b = [("gen", 0, 2, {}), ("tool", 2, 2 + SB + CMD, _tool("k1", 1)), ("gen", 20, 21, {}),
         ("tool", 21, 21 + CMD, _tool("k2", 2, sandbox=None)), ("gen", 23, 24, {}),
         ("score", 24, 24 + TEST, {})]
    return _write(tmp_path, [("A", a), ("B", b)])


def test_default_replays_trace(siblings):
    run = load_run(siblings)
    s = summarize(simulate(run, Policy.parse("default"), sandbox="fixed"))
    assert s["tool"]["hits"] == 0 and s["tool"]["timing"] == 1
    assert s["sandbox_s"] == pytest.approx(2 * SB)
    assert s["tool"]["cmd_s"] == pytest.approx(3 * CMD)  # sandbox start not in tool time
    assert s["makespan_mean"] == pytest.approx(29.0)  # same as the trace


def test_hold_turns_timing_miss_into_hit_and_defers_sandbox(siblings):
    res = simulate(load_run(siblings), Policy.parse("hold:inf"), sandbox="fixed")
    s = summarize(res)
    assert s["tool"]["held_hits"] == 1 and s["tool"]["timing"] == 0
    b = [c for c in res.calls if c.rollout == "B"]
    k1, k2 = b[0], b[1]
    assert k1.t_end == pytest.approx(19.0, abs=0.01)  # waited for A's fill
    assert k1.sandbox_s == 0.0
    assert k2.sandbox_s == pytest.approx(SB)  # next executed call pays the deferred start
    assert k2.replay_s == pytest.approx(CMD)  # and re-runs the k1 it hit (no snapshot)


def test_bounded_hold_gives_up(siblings):
    s = summarize(simulate(load_run(siblings), Policy.parse("hold:5")))
    # B would need to wait 17 s for A's fill: gives up after 5 s and executes
    assert s["tool"]["timing"] == 1
    assert s["tool"]["wait_s"] == pytest.approx(5.0)


def test_scout_delays_siblings(siblings):
    res = simulate(load_run(siblings), Policy.parse("scout:inf"), sandbox="fixed")
    b0 = next(c for c in res.calls if c.rollout == "B")
    assert b0.outcome == "hit"  # started after A's first call finished
    assert summarize(res)["scout_delay_s"] == pytest.approx(19.0, abs=0.01)


def test_test_call_is_cached(tmp_path):
    """Two rollouts with no tool calls share the empty-history test key."""
    a = [("gen", 0, 1, {}), ("score", 1, 1 + SB + TEST, {})]
    b = [("gen", 0, 3, {}), ("score", 3, 3 + SB + TEST, {})]
    # C has a tool call, so the trace records this task's sandbox start
    c = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + CMD, _tool("k9", 1)), ("score", 19, 19 + TEST, {})]
    run = load_run(_write(tmp_path, [("A", a), ("B", b), ("C", c)]))
    s = summarize(simulate(run, Policy.parse("default"), sandbox="fixed"))
    assert s["test"]["timing"] == 1
    s = summarize(simulate(run, Policy.parse("hold:inf"), sandbox="fixed"))
    assert s["test"]["hits"] == 1
    assert s["sandbox_s"] == pytest.approx(2 * SB)  # A and C; B's test hit A's, no sandbox


RUN = os.path.join(HERE, "..", "results", "tbench_full_b4n8", "tb-easy_cache-on")


@pytest.mark.skipif(not glob.glob(os.path.join(RUN, "timeline", "*.jsonl")), reason="trace not present")
def test_default_matches_recorded_run():
    run = load_run(RUN)
    s = summarize(simulate(run, Policy.parse("default"), sandbox="fixed"))
    segs = [seg for st in run.steps for r in st.rollouts for seg in r.segs]
    assert s["tool"]["hits"] == sum(seg.trace_hit for seg in segs if seg.kind == "tool")
    assert s["test"]["hits"] == sum(seg.trace_hit for seg in segs if seg.kind == "score")
    trace_mk = sum(st.t_end - st.t0 for st in run.steps) / len(run.steps)
    assert s["makespan_mean"] == pytest.approx(trace_mk, rel=0.01)
    # the lock-queue model is not exact, but should stay close on the default schedule
    q = summarize(simulate(run, Policy.parse("default")))
    assert q["makespan_mean"] == pytest.approx(trace_mk, rel=0.05)


def _slow_scout(tmp_path, first_cmd, uncacheable=False):
    """A (the scout) starts first; its first call takes ``first_cmd`` s. B is ready 0.1 s later."""
    a = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + first_cmd, {**_tool("k1", 1), "uncacheable": uncacheable}),
         ("gen", 1 + SB + first_cmd, 2 + SB + first_cmd, {}),
         ("tool", 2 + SB + first_cmd, 2 + SB + first_cmd + CMD, _tool("k2", 2, sandbox=None)),
         ("score", 2 + SB + first_cmd + CMD, 2 + SB + first_cmd + CMD + TEST, {})]
    b = [("gen", 0.1, 1, {}), ("tool", 1, 1 + SB + CMD, _tool("k3", 1)), ("score", 1 + SB + CMD, 1 + SB + CMD + TEST, {})]
    return load_run(_write(tmp_path, [("A", a), ("B", b)]))


def test_scout_timeout_releases_siblings(tmp_path):
    """The scout's first call outlasts tau: siblings start after tau, not when it ends."""
    run = _slow_scout(tmp_path, first_cmd=100.0)
    s = summarize(simulate(run, Policy.parse("scout:5"), sandbox="fixed"))
    assert s["scout_delay_s"] == pytest.approx(5.0, abs=0.01)
    s = summarize(simulate(run, Policy.parse("scout:inf"), sandbox="fixed"))
    assert s["scout_delay_s"] == pytest.approx(SB + 100.0 + 1.0 - 0.1, abs=0.01)


def test_scout_gate_ignores_uncacheable_call(tmp_path):
    """A timed-out first call can't be hit, so it doesn't open the gate. Everything below it is
    uncacheable too, so here the gate only opens when the scout's rollout ends."""
    run = _slow_scout(tmp_path, first_cmd=CMD, uncacheable=True)
    res = simulate(run, Policy.parse("scout:inf"), sandbox="fixed")
    a_test = next(c for c in res.calls if c.rollout == "A" and c.kind == "score")
    b_start = min(c.t_issue for c in res.calls if c.rollout == "B")
    assert b_start >= a_test.t_end


def test_calls_below_uncacheable_are_not_cached(tmp_path):
    """Both rollouts time out on the same first call; their tests share a key but must not hit."""
    a = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + CMD, {**_tool("k1", 1), "uncacheable": True}), ("score", 19, 19 + TEST, {})]
    b = [("gen", 0, 30, {}), ("tool", 30, 30 + SB + CMD, {**_tool("k1", 1), "uncacheable": True}), ("score", 48, 48 + TEST, {})]
    run = load_run(_write(tmp_path, [("A", a), ("B", b)]))
    s = summarize(simulate(run, Policy.parse("hold:inf")))
    assert s["tool"]["hits"] == 0 and s["test"]["hits"] == 0
    assert s["test"]["uncacheable"] == 2


def test_sandbox_lock_queue(tmp_path):
    """Starts go through one lock: the second start waits for the first."""
    a = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + CMD, _tool("k1", 1)), ("score", 19, 19 + TEST, {})]
    b = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + CMD, _tool("k2", 1)), ("score", 19, 19 + TEST, {})]
    run = load_run(_write(tmp_path, [("A", a), ("B", b)]))
    run.sandbox_svc = 3.0
    res = simulate(run, Policy.parse("default"))
    waits = sorted(c.sandbox_s for c in res.calls if c.sandbox_s)
    assert waits == pytest.approx([3.0, 6.0])


def test_reuse_bound_is_policy_independent(siblings):
    run = load_run(siblings)
    bounds = [summarize(simulate(run, Policy.parse(p)))["tool"]["reuse_bound"] for p in ("default", "hold:inf", "scout:inf")]
    assert bounds == pytest.approx([1 / 3] * 3)


def test_no_lock_without_podman_starts(tmp_path):
    """A trace with no sandbox starts (SQL, local toy runs) gets no start lock in queue mode."""
    a = [("gen", 0, 1, {}), ("tool", 1, 1 + CMD, _tool("k1", 1, sandbox=None)), ("score", 3, 3 + TEST, {})]
    b = [("gen", 0, 1, {}), ("tool", 1, 1 + CMD, _tool("k2", 1, sandbox=None)), ("score", 3, 3 + TEST, {})]
    run = load_run(_write(tmp_path, [("A", a), ("B", b)]))
    q, f = (summarize(simulate(run, Policy.parse("default"), sandbox=m)) for m in ("queue", "fixed"))
    assert q["sandbox_s"] == 0.0 and q["makespan_mean"] == pytest.approx(f["makespan_mean"])


def test_queue_calibrated_to_trace_total(siblings):
    run = load_run(siblings)
    f = summarize(simulate(run, Policy.parse("default"), sandbox="fixed"))
    q = summarize(simulate(run, Policy.parse("default")))
    assert q["sandbox_s"] == pytest.approx(f["sandbox_s"], rel=1e-3)


def test_hold_cost_compares_wait_with_local_cost(tmp_path):
    """hold:cost waits only while the fill is nearer than B finishing the call itself."""
    a = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + 100, _tool("k1", 1)), ("score", 117, 117 + TEST, {})]
    b = [("gen", 0, 2, {}), ("tool", 2, 2 + SB + 100, _tool("k1", 1)), ("score", 118, 118 + TEST, {})]
    run = load_run(_write(tmp_path, [("A", a), ("B", b)]))
    inf = summarize(simulate(run, Policy.parse("hold:inf"), sandbox="fixed"))
    cost = summarize(simulate(run, Policy.parse("hold:cost"), sandbox="fixed"))
    # B issues at 2; A's fill lands at 117 (115 s away). Locally: 16 + 100 = 116 s, so waiting is cheaper
    assert inf["tool"]["held_hits"] == 1
    assert cost["tool"]["held_hits"] == 1
    run.steps[0].rollouts[1].sandbox_s = 0.0  # no start to pay: 100 s locally beats a 115 s wait
    assert summarize(simulate(run, Policy.parse("hold:cost"), sandbox="fixed"))["tool"]["held_hits"] == 0


def test_hold_cost_executes_when_cheaper(tmp_path):
    """The fill is 100 s away; B could run the 2 s command on its live sandbox: it executes."""
    a = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + 100, _tool("k1", 1)), ("score", 117, 117 + TEST, {})]
    b = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + CMD, _tool("k0", 1)), ("gen", 19, 20, {}),
         ("tool", 20, 20 + 100, _tool("k1", 2, sandbox=None)), ("score", 120, 120 + TEST, {})]
    run = load_run(_write(tmp_path, [("A", a), ("B", b)]))
    for seg in run.steps[0].rollouts[1].segs:  # B's k1 under its own prefix is the same key as A's here
        if seg.key == "k1":
            seg.cmd_s = CMD
    cost = summarize(simulate(run, Policy.parse("hold:cost"), sandbox="fixed"))
    assert cost["tool"]["held_hits"] == 0 and cost["tool"]["timing"] == 1


def test_error_closes_sandbox_and_replays_history(tmp_path):
    """c1 runs, c2 raises (sandbox closed), c3 must start a new sandbox and re-run c1 first.
    agent_loop logs an errored call with the previous call's seq (it is popped from the history)."""
    a = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + CMD, _tool("k1", 1)), ("gen", 19, 20, {}),
         ("tool", 20, 21, {**_tool("k2", 1, sandbox=None), "error": "boom"}), ("gen", 21, 22, {}),
         ("tool", 22, 22 + SB + CMD + CMD, _tool("k3", 2)), ("score", 42, 42 + TEST, {})]
    run = load_run(_write(tmp_path, [("A", a)]))
    res = simulate(run, Policy.parse("default"), sandbox="fixed")
    k3 = next(c for c in res.calls if c.key == "k3")
    assert k3.sandbox_s == pytest.approx(SB)
    assert k3.replay_s == pytest.approx(CMD)  # re-ran c1
    assert k3.cmd_s == pytest.approx(CMD)  # the trace's replay is not counted twice
    assert summarize(res)["makespan_mean"] == pytest.approx(42 + TEST, abs=0.01)


def test_hold_cost_with_tau_applies_both_limits(tmp_path):
    a = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + 100, _tool("k1", 1)), ("score", 117, 117 + TEST, {})]
    b = [("gen", 0, 2, {}), ("tool", 2, 2 + SB + 100, _tool("k1", 1)), ("score", 118, 118 + TEST, {})]
    run = load_run(_write(tmp_path, [("A", a), ("B", b)]))
    assert summarize(simulate(run, Policy.parse("hold:cost"), sandbox="fixed"))["tool"]["held_hits"] == 1
    s = summarize(simulate(run, Policy.parse("hold:cost+hold:10"), sandbox="fixed"))
    assert s["tool"]["held_hits"] == 0 and s["tool"]["wait_s"] == 0.0  # 115 s > 10 s: no wait at all


def test_hold_waits_on_a_timeout_then_executes(tmp_path):
    """A's call times out (no insert). Holding B can't know: it waits for A's end, finds nothing, runs."""
    a = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + 50, {**_tool("k1", 1), "uncacheable": True}),
         ("score", 67, 67 + TEST, {})]
    b = [("gen", 0, 2, {}), ("tool", 2, 2 + SB + 50, {**_tool("k1", 1), "uncacheable": True}),
         ("score", 68, 68 + TEST, {})]
    run = load_run(_write(tmp_path, [("A", a), ("B", b)]))
    s = summarize(simulate(run, Policy.parse("hold:inf"), sandbox="fixed"))
    assert s["tool"]["hits"] == 0
    assert s["tool"]["wait_s"] == pytest.approx(1 + SB + 50 - 2, abs=0.01)


def test_hit_on_snapshot_forks_instead_of_replaying(tmp_path):
    """B hits A's snapshotted k1, then misses k2: it forks (a sandbox start), no replay of k1."""
    a = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + 10, _tool("k1", 1)), ("score", 27, 27 + TEST, {})]
    b = [("gen", 0, 30, {}), ("tool", 30, 30.001, _tool("k1", 1, hit=True)), ("gen", 30, 31, {}),
         ("tool", 31, 31 + SB + CMD, _tool("k2", 2)), ("score", 49, 49 + TEST, {})]
    d = _write(tmp_path, [("A", a), ("B", b)])
    run = load_run(d)
    for seg in (x for st in run.steps for r in st.rollouts for x in r.segs):
        if seg.key == "k1":
            seg.snap = True
    res = simulate(run, Policy.parse("default"), sandbox="fixed")
    k2 = next(c for c in res.calls if c.key == "k2")
    assert k2.replay_s == 0.0 and k2.sandbox_s == pytest.approx(SB)


def test_hold_waits_once_not_behind_retries(tmp_path):
    """A, B and C time out on the same call. B waits for A, then runs it; C waits for A once too
    and must not queue again behind B's retry."""
    t = 50.0
    a = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + t, {**_tool("k1", 1), "uncacheable": True}), ("score", 67, 67 + TEST, {})]
    b = [("gen", 0, 2, {}), ("tool", 2, 2 + SB + t, {**_tool("k1", 1), "uncacheable": True}), ("score", 68, 68 + TEST, {})]
    c = [("gen", 0, 3, {}), ("tool", 3, 3 + SB + t, {**_tool("k1", 1), "uncacheable": True}), ("score", 69, 69 + TEST, {})]
    run = load_run(_write(tmp_path, [("A", a), ("B", b), ("C", c)]))
    res = simulate(run, Policy.parse("hold:inf"), sandbox="fixed")
    waits = {x.rollout: x.wait_s for x in res.calls if x.kind == "tool"}
    assert waits["B"] == pytest.approx(1 + SB + t - 2, abs=0.01)
    assert waits["C"] == pytest.approx(1 + SB + t - 3, abs=0.01)


def test_free_sandbox_costs_nothing(siblings):
    """sandbox="free" is a warm pool: no start is charged, everything else replays as before."""
    run = load_run(siblings)
    fixed = summarize(simulate(run, Policy.parse("default"), sandbox="fixed"))
    free = summarize(simulate(run, Policy.parse("default"), sandbox="free"))
    assert free["sandbox_s"] == 0.0 and free["sandbox_starts"] == 0
    assert free["tool"]["cmd_s"] == pytest.approx(fixed["tool"]["cmd_s"])
    assert free["makespan_total"] < fixed["makespan_total"]
    with pytest.raises(ValueError):
        simulate(run, Policy.parse("default"), sandbox="warm")


def test_free_sandbox_hold_saves_only_the_command(siblings):
    """With free starts, A's k1 ends at 1 + CMD = 3 s. B issues k1 at 2 s: holding means waiting 1 s
    for A instead of running it itself (2 s). No start time is involved either way."""
    run = load_run(siblings)
    d = simulate(run, Policy.parse("default"), sandbox="free")
    h = simulate(run, Policy.parse("hold:inf"), sandbox="free")
    b_d = next(c for c in d.calls if c.rollout == "B" and c.key == "k1")
    b_h = next(c for c in h.calls if c.rollout == "B" and c.key == "k1")
    assert b_d.t_end == pytest.approx(2 + CMD)
    assert b_h.outcome == "held_hit" and b_h.t_end == pytest.approx(1 + CMD, abs=0.01)
    assert summarize(h)["sandbox_s"] == 0.0



def test_policy_run_waits_are_dropped(tmp_path):
    """A trace recorded under hold: B waited 2 -> 19 for A's k1 and hit. The wait is the
    recorded policy's, not B's work, so the loader drops it (no 17 s gap)."""
    a = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + CMD, _tool("k1", 1)), ("gen", 19, 20, {}),
         ("score", 20, 20 + TEST, {})]
    held = {**_tool("k1", 1, hit=True), "t_hold": 2.0, "hold_wait_s": 17.0, "hold": "filled"}
    b = [("gen", 0, 2, {}), ("tool", 19, 19.1, held), ("gen", 19.1, 20, {}), ("score", 20, 20 + TEST, {})]
    path = _write(tmp_path, [("A", a), ("B", b)])
    f = os.path.join(path, "timeline", "w.jsonl")
    lines = [json.loads(x) for x in open(f)]
    for e in lines:
        if e["ev"] == "rollout_start":
            e["policy"] = "hold:inf"
    with open(f, "w") as fh:
        fh.writelines(json.dumps(e) + "\n" for e in lines)
    run = load_run(path)
    assert run.policy == "hold:inf"
    rb = next(r for s in run.steps for r in s.rollouts if r.id == "B")
    assert all(s.dur < 1.0 for s in rb.segs if s.kind == "gap")
    # replayed under default, B's call is a timing miss again (A is still running k1 at t=2)
    s = summarize(simulate(run, Policy.parse("default"), sandbox="fixed"))
    assert s["tool"]["timing"] == 1


def test_oracle_turns_timing_miss_into_free_hit(siblings):
    run = load_run(siblings)
    o = summarize(simulate(run, Policy.parse("oracle"), sandbox="fixed"))
    h = summarize(simulate(run, Policy.parse("hold:inf"), sandbox="fixed"))
    assert o["tool"]["hits"] == 1 and o["tool"]["timing"] == 0
    assert o["tool"]["wait_s"] == 0.0
    assert o["makespan_total"] <= h["makespan_total"]  # no waiting: never slower than holding


def test_total_change_ci():
    from rsched.sim.metrics import total_change_ci

    base = {"makespans": [10.0] * 19 + [100.0]}
    same = {"makespans": list(base["makespans"])}
    assert total_change_ci(same, base) == (0.0, 0.0)
    # one step 600 s slower: the point estimate is large, but the interval shows it rests on one step
    bad = {"makespans": [10.0] * 19 + [700.0]}
    lo, hi = total_change_ci(bad, base)
    assert lo < 1.0 < hi


def test_group_routes_siblings_to_one_replica(siblings):
    run = load_run(siblings)
    res = simulate(run, Policy.parse("group"), sandbox="fixed", gpu="shared")
    assert len(set(res.replica_of.values())) == 1  # one group: one replica
    spread = simulate(run, Policy.parse("default"), sandbox="fixed", gpu="shared")
    assert len(set(spread.replica_of.values())) == 2  # veRL's least-loaded routing spreads them
    with pytest.raises(ValueError):
        simulate(run, Policy.parse("group"), gpu="fixed")


def test_gpu_background_load_slows_generation(siblings):
    run = load_run(siblings)
    with pytest.raises(ValueError):
        simulate(run, Policy.parse("default"), gpu="fixed", gpu_bg=4)
    calm = summarize(simulate(run, Policy.parse("default"), sandbox="fixed", gpu="shared"))
    busy = summarize(simulate(run, Policy.parse("default"), sandbox="fixed", gpu="shared", gpu_bg=50))
    assert busy["makespan_total"] >= calm["makespan_total"]



def test_hold_est_needs_history(siblings):
    """At B's call nothing has finished yet, so there is no estimate: hold:est alone doesn't
    wait, and hold:est+hold:inf falls back to a plain hold."""
    run = load_run(siblings)
    alone = summarize(simulate(run, Policy.parse("hold:est"), sandbox="fixed"))
    assert alone["tool"]["timing"] == 1 and alone["tool"]["wait_s"] == 0.0
    capped = summarize(simulate(run, Policy.parse("hold:est+hold:inf"), sandbox="fixed"))
    assert capped["tool"]["hits"] == 1
    with pytest.raises(ValueError):
        Policy.parse("hold:est+hold:cost")


def test_test_limit_separate_from_tool_limit(tmp_path):
    """B's test is identical to A's (same history) and A's test runs 20 s: hold:10 gives up on
    it, hold:10+test:inf waits and hits. Tool calls keep the 10 s limit."""
    a = [("gen", 0, 1, {}), ("score", 1, 21, {})]
    b = [("gen", 0, 2, {}), ("score", 2, 22, {})]
    run = load_run(_write(tmp_path, [("A", a), ("B", b)]))
    short = summarize(simulate(run, Policy.parse("hold:10"), sandbox="fixed"))
    split = summarize(simulate(run, Policy.parse("hold:10+test:inf"), sandbox="fixed"))
    assert short["test"]["hits"] == 0
    assert split["test"]["hits"] == 1
    assert Policy.parse("hold:10+test:inf").hold_tau == 10.0
    assert Policy.parse("test:30").hold_tau == 0.0  # tests only


def test_hold_est_with_test_limit(tmp_path):
    """hold:est+test:inf: tests use the plain hold with no limit (no estimate needed)."""
    a = [("gen", 0, 1, {}), ("score", 1, 21, {})]
    b = [("gen", 0, 2, {}), ("score", 2, 22, {})]
    run = load_run(_write(tmp_path, [("A", a), ("B", b)]))
    assert summarize(simulate(run, Policy.parse("hold:est"), sandbox="fixed"))["test"]["hits"] == 0
    assert summarize(simulate(run, Policy.parse("hold:est+test:inf"), sandbox="fixed"))["test"]["hits"] == 1


@pytest.fixture
def two_starts(tmp_path):
    """A and B each run their own call at t=1, so both need a container at once."""
    a = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + CMD, _tool("k1", 1)), ("gen", 19, 20, {}), ("score", 20, 20 + TEST, {})]
    b = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + CMD, _tool("k2", 1)), ("gen", 19, 20, {}), ("score", 20, 20 + TEST, {})]
    run = load_run(_write(tmp_path, [("A", a), ("B", b)]))
    run.sandbox_svc = 10.0  # fixed lock time per start, no calibration
    return run


def test_start_slots_let_starts_overlap(two_starts):
    one = summarize(simulate(two_starts, Policy.parse("default"), sandbox="queue"))
    two = summarize(simulate(two_starts, Policy.parse("default"), sandbox="queue", start_slots=2))
    assert one["sandbox_s"] == pytest.approx(10.0 + 20.0)  # B queues behind A
    assert two["sandbox_s"] == pytest.approx(10.0 + 10.0)  # both start at once
    assert two["makespan_total"] < one["makespan_total"]
    with pytest.raises(ValueError):
        simulate(two_starts, Policy.parse("default"), sandbox="free", start_slots=2)


def test_prestart_hides_the_start_queue(two_starts):
    s = summarize(simulate(two_starts, Policy.parse("default"), sandbox="queue", prestart=True))
    assert s["sandbox_s"] == 0.0  # the first step's pool is filled during initialization
    free = summarize(simulate(two_starts, Policy.parse("default"), sandbox="free"))
    assert s["makespan_total"] == pytest.approx(free["makespan_total"])
    with pytest.raises(ValueError):
        simulate(two_starts, Policy.parse("default"), sandbox="fixed", prestart=True)


def test_cap_commands_cuts_long_commands(tmp_path):
    from rsched.sim.engine import cap_commands

    a = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + 30.0, _tool("k1", 1)), ("gen", 47, 48, {}), ("score", 48, 48 + TEST, {})]
    run = load_run(_write(tmp_path, [("A", a)]))
    cut = cap_commands(run, 10.0)
    seg = next(s for s in cut.steps[0].rollouts[0].segs if s.kind == "tool")
    assert seg.cmd_s == 10.0 and seg.timed_out and not seg.cacheable
    orig = next(s for s in run.steps[0].rollouts[0].segs if s.kind == "tool")
    assert orig.cmd_s == pytest.approx(30.0) and not orig.timed_out  # the run itself is unchanged
    full = summarize(simulate(run, Policy.parse("default"), sandbox="fixed"))
    short = summarize(simulate(cut, Policy.parse("default"), sandbox="fixed"))
    assert full["makespan_total"] - short["makespan_total"] == pytest.approx(20.0)
    assert short["timed_out_calls"] == 1


def test_eager_start_overlaps_first_generation(tmp_path):
    """A generates for 5 s before its first call: eager starts the container meanwhile."""
    a = [("gen", 0, 5, {}), ("tool", 5, 5 + SB + CMD, _tool("k1", 1)), ("gen", 23, 24, {}), ("score", 24, 24 + TEST, {})]
    run = load_run(_write(tmp_path, [("A", a)]))
    run.sandbox_svc = 10.0
    lazy = summarize(simulate(run, Policy.parse("default"), sandbox="queue"))
    eager = summarize(simulate(run, Policy.parse("default"), sandbox="queue", eager=True))
    assert lazy["sandbox_s"] == pytest.approx(10.0)
    assert eager["sandbox_s"] == pytest.approx(5.0)  # ready at 10, asked for at 5
    assert lazy["makespan_total"] - eager["makespan_total"] == pytest.approx(5.0)


def test_cap_only_timed_out_keeps_normal_commands(tmp_path):
    from rsched.sim.engine import cap_commands

    a = [("gen", 0, 1, {}), ("tool", 1, 1 + SB + 30.0, _tool("k1", 1)), ("gen", 47, 48, {}), ("score", 48, 48 + TEST, {})]
    run = load_run(_write(tmp_path, [("A", a)]))
    seg = next(s for s in cap_commands(run, 1e-3, only_timed_out=True).steps[0].rollouts[0].segs if s.kind == "tool")
    assert seg.cmd_s == pytest.approx(30.0)  # 30 s is not a timeout: kept


def test_score_hit_prefers_logged_flag():
    from rsched.sim.trace import score_hit

    slow, fast = {"t_start": 0.0, "t_end": 5.0}, {"t_start": 0.0, "t_end": 0.2}
    assert score_hit(fast, "tvcache") and not score_hit(slow, "tvcache")  # older runs: timing rule
    assert not score_hit(fast, "off")
    assert score_hit({**slow, "hit": True}) and not score_hit({**fast, "hit": False})  # flag wins
