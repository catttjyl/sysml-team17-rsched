"""Discrete-event replay of the rollout loop under a scheduling policy.

Model
-----
* Steps run one after another; between steps the trace's training time is
  replayed unchanged. The cache persists across steps (one TVCache per run).
* Every rollout replays its own segments. Overheads take their recorded time.
  Generations take their recorded time with ``gpu="fixed"`` (the default).
  With ``gpu="shared"`` they share the accelerator: a rollout sticks to the
  vLLM replica with the fewest generations running when its first generation
  starts (veRL's router), and each generation has an amount of work that
  progresses at ``run.gpu`` speed for the load on its replica (see
  ``gpu.py``). Under the recorded schedule both give the same times.
* Events can be cancelled, as in a classic discrete-event queue: a running
  generation's end is cancelled and rescheduled whenever its replica's load
  changes. A gen_end that fires for a rollout not generating is a bug and raises.
* A cacheable call with key K at time t:
    - an execution of K already finished  -> hit (``hit_latency``)
    - an execution of K is still running  -> the policy may wait for it, up to
      ``hold_tau`` seconds. If it finishes in time: hit. If not, the rollout
      gives up after ``hold_tau`` and executes (the wait is wasted)
    - otherwise                           -> execute
* An execution costs ``cmd_s``, plus a sandbox start if the rollout has none
  yet, plus re-running any calls it hit since its sandbox was last brought up
  to date. A hit on a snapshotted call instead means the next execution forks
  from the snapshot: a new sandbox start, and only later hits are re-run.
* A rollout can wait on any execution of the key in flight, including one
  that will time out (the scheduler can't know): it then finds no entry and
  executes itself. Only finished cacheable executions are hits.
* Sandbox starts (``sandbox="queue"``, the default) go through one FIFO lock
  shared by the whole run, as ``flock`` does on the node: each start holds it
  for ``run.sandbox_svc`` seconds, calibrated so that the default replay's
  total sandbox time equals the trace's (``lock_service``). ``sandbox="fixed"``
  instead charges each rollout its recorded start time wherever it starts
  (exact trace replay). ``sandbox="free"`` makes every start cost nothing, as
  with a warm pool of pre-started containers: it isolates what a schedule does
  by itself, without gains or losses that come from container-start contention.
  Runs without podman starts (SQL) have no lock.
  Hits never start a sandbox; a rollout whose calls and test all hit has none.
  A call that raises closes the sandbox (the executor does), so the next
  execution starts a new one.
* Start-lock variants (``sandbox="queue"`` only), for system policies that
  attack the start queue rather than reuse:
    - ``start_slots=K``: K starts may run at once (a K-slot semaphore instead of
      one ``flock``). Each start still takes the calibrated ``svc`` seconds, so this
      assumes podman does not slow down with K concurrent starts: an upper bound.
    - ``prestart=True``: a warm pool. Each rollout's container is started ahead of
      time, one per rollout, through the same lock: the first step's during
      initialization (before t=0), each later step's as soon as the lock is free
      after the previous step's starts (its tail, while the slowest rollouts
      finish). A rollout's first execution takes its pooled container, waiting
      only if it is not ready yet. Later starts (after an error or a snapshot
      fork) queue as usual, behind the pool's starts.
    - ``eager=True``: a rollout asks for its container when it starts, so the
      start overlaps its first generation instead of waiting for its first call.
* ``cap_commands(run, cap, only_timed_out=True)`` with a tiny cap removes the
  hung commands' time altogether: the ceiling for any timeout policy.
* ``cap_commands(run, cap)``: tool commands that ran longer than ``cap`` s are cut
  at ``cap`` and become timeouts (uncacheable). Later turns are replayed as
  recorded, although the model would have seen a timeout message instead.
* A finished execution is visible ``fill_lead`` seconds before its end (a test
  result is inserted before the sandbox is stopped).
* Hits return the recorded output, so later turns are unchanged.

Policies
--------
``default``          never wait (what veRL does today)
``hold:<tau>``       bounded delay: wait up to tau s for an in-flight filler
``oracle``           every timing miss is a free, instant hit: no wait, no execution.
                     Not a real policy (it would need to know the future); the
                     ceiling any reuse schedule could reach on this trace
``group``            batch-by-prompt: all rollouts of a group go to one vLLM replica
                     (gpu="shared"; each new group takes the replica with the fewest
                     groups). Combine with others: ``group+hold:10``
``hold:est``         hold:cost without the oracle: command times are estimated from
                     executions already finished in this run (median for the same
                     call, else the same task, else the run); a copy past its
                     predicted end is not waited on. ``hold:est+hold:10`` caps it
``hold:<a>+test:<b>`` tool calls wait up to a s, reward tests up to b s (e.g.
                     ``hold:10+test:inf``: tool calls can hang, tests are long)
``hold:cost``        wait only if the fill will be visible before this rollout could
                     finish the call itself (sandbox start + replay + command).
                     An oracle: it uses the call's true command time
``scout:<tau>``      one scout per group starts first; its siblings start when the
                     scout's first cacheable call (tool or test) finishes, or tau s
                     after they were ready, whichever is first
``scout:<a>+hold:<b>`` both
"""

from __future__ import annotations

import copy
import heapq
import itertools
import math
import statistics
from dataclasses import dataclass, field
from typing import Optional

from rsched.sim.trace import Rollout, Run


@dataclass(frozen=True)
class Policy:
    name: str = "default"
    hold_tau: float = 0.0
    scout_tau: Optional[float] = None
    hold_cost: bool = False
    oracle: bool = False
    hold_est: bool = False  # hold:est: hold:cost with estimated command times (no oracle)
    test_tau: Optional[float] = None  # test:<tau>: hold limit for reward tests (None: same as hold_tau)
    group: bool = False  # batch-by-prompt: route a group's rollouts to one replica (gpu="shared")

    @classmethod
    def parse(cls, spec: str) -> "Policy":
        hold, scout, cost, group, est, test = 0.0, None, False, False, False, None
        if spec == "oracle":
            return cls(spec, oracle=True)
        for part in spec.split("+"):
            kind, _, arg = part.partition(":")
            if kind == "hold" and arg == "cost":
                cost = True
                continue
            if kind == "hold" and arg == "est":
                est = True
                continue
            if kind == "group" and not arg:
                group = True
                continue
            val = math.inf if arg in ("", "inf") else float(arg)
            if kind == "default":
                continue
            if kind == "hold":
                hold = val
            elif kind == "scout":
                scout = val
            elif kind == "test":
                test = val
            else:
                raise ValueError(f"unknown policy {part!r}")
        if cost and est:
            raise ValueError("hold:cost and hold:est are alternatives")
        return cls(spec, hold, scout, cost, test_tau=test, hold_est=est, group=group)


@dataclass
class CallRec:
    step: int
    rollout: str
    uid: str
    kind: str  # tool | score
    seq: int
    key: str
    t_issue: float
    t_end: float
    outcome: str  # hit | held_hit | cold | timing (filler in flight, did not wait long enough) | uncacheable
    wait_s: float
    cmd_s: float  # executed command seconds (0 on hits)
    sandbox_s: float  # sandbox start paid by this call (queue wait + start)
    replay_s: float  # re-running earlier hit calls before this one
    timed_out: bool
    trace_hit: bool
    cacheable: bool


@dataclass
class StepRec:
    idx: int
    t0: float
    makespan: float  # first rollout start -> last rollout end
    gen_busy: float  # seconds with >= 1 generation running
    gen_seconds: float  # sum of generation time
    rollout_ends: list[float]
    gated_s: float  # sum of scout start delays


@dataclass
class SimResult:
    run: Run
    policy: Policy
    calls: list[CallRec] = field(default_factory=list)
    steps: list[StepRec] = field(default_factory=list)
    replica_of: dict = field(default_factory=dict)  # gpu="shared": rollout id -> replica it was routed to


class _R:
    __slots__ = ("ro", "i", "has_sandbox", "waited_i", "wait_acc", "started", "t_start", "gens", "done", "t_ready",
                 "stale", "hist", "gen_event", "gen_t0", "replica")

    def __init__(self, ro: Rollout):
        self.ro = ro
        self.i = 0
        self.has_sandbox = False
        self.waited_i = -1  # segment index we already gave up waiting on
        self.wait_acc = 0.0
        self.started = False
        self.t_start = 0.0
        self.gens: list[tuple[float, float]] = []
        self.done = 0.0
        self.t_ready = 0.0  # when the rollout would have started without gating
        self.stale = 0.0  # command seconds of hit calls not yet applied to the sandbox
        self.hist = 0.0  # command seconds of all successful calls (replayed after an error)
        self.gen_event = -1  # gpu="shared": id of this rollout's pending gen_end event
        self.gen_t0 = 0.0
        self.replica = -1  # gpu="shared": sticky vLLM replica, chosen at the first generation


def lock_service(run: Run) -> float:
    """Seconds each start holds the lock, so that the default replay's sandbox total matches the trace.

    The median uncontended start (~1.2 s) under-predicts the total by 10-23%: some
    starts are slow (pasta retries, up to ~35 s) and podman slows under load.
    """
    if run.sandbox_svc is None:
        target = sum(c.sandbox_s for c in simulate(run, Policy(), sandbox="fixed").calls)
        lo, hi = 0.0, 120.0
        for _ in range(30):
            run.sandbox_svc = (lo + hi) / 2
            got = sum(c.sandbox_s for c in simulate(run, Policy()).calls)
            lo, hi = (run.sandbox_svc, hi) if got < target else (lo, run.sandbox_svc)
        run.sandbox_svc = (lo + hi) / 2
    return run.sandbox_svc


def cap_commands(run: Run, cap: float, only_timed_out: bool = False) -> Run:
    """A copy of the run in which no tool command runs longer than ``cap`` s (a lower
    command timeout). A cut command becomes a timeout: uncacheable, visible at its end."""
    if cap <= 0:
        raise ValueError("cap must be > 0")
    if run.has_lock:
        lock_service(run)  # calibrate the start lock on the recorded commands
    new = copy.deepcopy(run)
    for step in new.steps:
        for ro in step.rollouts:
            for seg in ro.segs:
                if seg.kind == "tool" and seg.cmd_s > cap and (seg.timed_out or not only_timed_out):
                    seg.cmd_s = cap
                    seg.timed_out = True
                    seg.cacheable = False
                    seg.fill_lead = 0.0
    return new


def simulate(run: Run, policy: Policy, sandbox: str = "queue", gpu: str = "fixed", gpu_bg: float = 0.0,
             start_slots: int = 1, prestart: bool = False, eager: bool = False) -> SimResult:
    """``start_slots`` and ``prestart`` change the start lock (``sandbox="queue"`` only):
    see the module docstring. ``gpu_bg``: with gpu="shared", generations from other work already running on
    every replica (a busier GPU than the trace had). Beyond the fitted curve's last
    load, throughput is assumed saturated: per-sequence speed falls as 1/load."""
    if sandbox not in ("queue", "fixed", "free"):
        raise ValueError(f"sandbox must be 'queue', 'fixed' or 'free', not {sandbox!r}")
    if gpu not in ("fixed", "shared"):
        raise ValueError(f"gpu must be 'fixed' or 'shared', not {gpu!r}")
    if gpu_bg < 0 or (gpu_bg and gpu != "shared"):
        raise ValueError("gpu_bg needs gpu='shared' and must be >= 0")
    if policy.group and gpu != "shared":
        raise ValueError("the group policy routes generations: it needs gpu='shared'")
    if start_slots < 1:
        raise ValueError("start_slots must be >= 1")
    if (start_slots > 1 or prestart or eager) and sandbox != "queue":
        raise ValueError("start_slots, prestart and eager change the start lock: they need sandbox='queue'")
    if prestart and eager:
        raise ValueError("prestart already has each container ready: eager adds nothing")
    n_curve = len(run.gpu.speeds)

    def rel_at(load: int) -> float:
        x = load + gpu_bg
        if x <= n_curve:
            return run.gpu.relative(x)
        return run.gpu.relative(n_curve) * n_curve / x  # saturated: constant aggregate throughput

    if not run.has_lock and sandbox == "queue":
        sandbox = "fixed"  # no podman starts in this trace: nothing to queue
    svc = lock_service(run) if sandbox == "queue" else 0.0
    res = SimResult(run, policy)
    fill_end: dict[str, float] = {}  # key -> earliest time a started execution's result is visible
    inflight: dict[str, list[float]] = {}  # key -> when each started execution ends or becomes visible
    predicted: dict[str, list[Optional[float]]] = {}  # hold:est: key -> each execution's predicted end, same order
    done_execs: list[tuple[float, str, str, float]] = []  # hold:est: (end, task, key, command s) of executions

    def est_cmd(task: str, key: str, now: float) -> Optional[float]:
        """hold:est: command time estimated from executions finished by now: same call, else same
        task, else the whole run (medians). None before anything has finished."""
        fin = [(t, k, c) for e, t, k, c in done_execs if e <= now]
        for pick in ([c for t, k, c in fin if k == key], [c for t, k, c in fin if t == task], [c for _, _, c in fin]):
            if pick:
                return statistics.median(pick)
        return None
    slots = [-math.inf] * start_slots  # when each start slot is free; one slot = the node's flock

    def take_slot(now: float) -> float:
        """Queue a start at ``now``: returns when the container is ready."""
        k = min(range(len(slots)), key=slots.__getitem__)
        slots[k] = max(now, slots[k]) + svc
        return slots[k]

    def fill_pool(step, issue: float) -> dict[str, float]:
        """prestart: start one container per rollout of ``step`` from ``issue`` on."""
        return {ro.id: take_slot(issue) for ro in sorted(step.rollouts, key=lambda ro: ro.start)}

    pool: dict[str, float] = {}  # prestart: rollout id -> when its pooled container is ready
    if prestart and run.has_lock and run.steps:
        pool = fill_pool(run.steps[0], -math.inf)  # during initialization
    t = 0.0
    for si, step in enumerate(run.steps):
        t0 = t
        heap: list = []
        ctr = itertools.count()
        rs = [_R(ro) for ro in step.rollouts]

        # scout gating: per group, the earliest-starting rollout runs ahead
        scout_of: dict[str, _R] = {}
        gate_open: dict[str, Optional[float]] = {}
        waiters: dict[str, list[_R]] = {}
        if policy.scout_tau is not None:
            for r in sorted(rs, key=lambda r: r.ro.start):
                scout_of.setdefault(r.ro.uid, r)
            gate_open = {u: None for u in scout_of}
            waiters = {u: [] for u in scout_of}

        cancelled: set[int] = set()
        group_replica: dict[str, int] = {}  # policy.group: uid -> replica, per step
        n_groups = [0] * run.replicas

        def push(when: float, r: _R, tag: str = "run") -> int:
            eid = next(ctr)
            heapq.heappush(heap, (when, eid, tag, r))
            return eid

        for r in rs:
            r.t_ready = t0 + r.ro.start
            push(r.t_ready, r, "start")

        # gpu="shared": per replica, generations in progress as rollout -> [remaining work, last update]
        active: list[dict[_R, list[float]]] = [{} for _ in range(run.replicas)]

        def gpu_advance(k: int, now: float) -> None:
            if active[k]:
                rel = rel_at(len(active[k]))
                for st in active[k].values():
                    st[0] -= rel * (now - st[1])
                    st[1] = now

        def gpu_reschedule(k: int, now: float) -> None:
            """Replica k's load changed: cancel each running generation's end and schedule the new one."""
            if active[k]:
                rel = rel_at(len(active[k]))
                for rr, st in active[k].items():
                    cancelled.add(rr.gen_event)
                    rr.gen_event = push(now + max(0.0, st[0]) / rel, rr, "gen_end")

        def open_gate(uid: str, now: float) -> None:
            if gate_open.get(uid, 0.0) is None:
                gate_open[uid] = now
                for w in waiters[uid]:
                    if not w.started:
                        begin(w, max(now, w.t_ready))
                waiters[uid] = []

        def gate_after(r: _R, s, when: float) -> None:
            """The scout's first cacheable call opens its group's gate when it finishes."""
            if s.cacheable and scout_of.get(r.ro.uid) is r and gate_open[r.ro.uid] is None:
                push(when, r, "gate_open")

        def begin(r: _R, now: float) -> None:
            r.started = True
            r.t_start = now
            if eager and run.has_lock:  # ask for the container now, while the first turn generates
                pool[r.ro.id] = take_slot(now)
            push(now, r)

        while heap:
            now, eid, tag, r = heapq.heappop(heap)
            if eid in cancelled:
                cancelled.discard(eid)
                continue
            if tag == "gate_open":
                open_gate(r.ro.uid, now)
                continue
            if tag == "gen_end":
                k = r.replica
                if r not in active[k] or eid != r.gen_event:
                    raise RuntimeError(f"gen_end for rollout {r.ro.id} that is not generating (event {eid})")
                gpu_advance(k, now)
                del active[k][r]
                r.gens.append((r.gen_t0, now))
                r.i += 1
                gpu_reschedule(k, now)
                push(now, r)
                continue
            if tag in ("start", "gate_timeout"):
                if r.started:
                    continue
                uid = r.ro.uid
                gated = uid in scout_of and scout_of[uid] is not r and gate_open[uid] is None
                if gated and tag == "start":
                    waiters[uid].append(r)
                    if math.isfinite(policy.scout_tau):
                        push(now + policy.scout_tau, r, "gate_timeout")
                    continue
                begin(r, now)
                continue

            segs = r.ro.segs
            if r.i >= len(segs):
                r.done = now
                if scout_of.get(r.ro.uid) is r:
                    open_gate(r.ro.uid, now)
                continue
            s = segs[r.i]
            if s.kind == "gen" and gpu == "shared":
                if r.replica < 0 and policy.group and r.ro.uid in group_replica:
                    r.replica = group_replica[r.ro.uid]  # batch-by-prompt: join the group's replica
                    res.replica_of[r.ro.id] = r.replica
                elif r.replica < 0 and policy.group:  # a new group: replica with the fewest groups, then load
                    r.replica = min(range(run.replicas), key=lambda j: (n_groups[j], len(active[j]), j))
                    group_replica[r.ro.uid] = r.replica
                    n_groups[r.replica] += 1
                    res.replica_of[r.ro.id] = r.replica
                elif r.replica < 0:  # veRL: sticky to the replica with the fewest requests in flight
                    loads = [len(a) for a in active]
                    r.replica = loads.index(min(loads))
                    res.replica_of[r.ro.id] = r.replica
                k = r.replica
                gpu_advance(k, now)
                r.gen_t0 = now
                active[k][r] = [s.work, now]
                gpu_reschedule(k, now)
                continue
            if s.kind in ("gen", "gap") or (s.kind == "score" and s.key is None):  # SQL scoring: not a cache call
                if s.kind == "gen":
                    r.gens.append((now, now + s.dur))
                r.i += 1
                push(now + s.dur, r)
                continue

            # tool call or test
            fe = fill_end.get(s.key) if s.cacheable else None
            if fe is not None and fe <= now:
                if s.kind == "score":
                    lat = run.test_hit_latency if r.has_sandbox else run.test_hit_latency_cold
                else:
                    lat = run.hit_latency
                outcome = "hit" if r.wait_acc == 0.0 else "held_hit"
                _record(res, si, r, s, now - r.wait_acc, now + lat, outcome, r.wait_acc, 0.0, 0.0, 0.0)
                r.wait_acc = 0.0
                if s.snap:  # the next execution forks from this call's snapshot
                    r.stale = r.hist = 0.0
                    r.has_sandbox = False
                else:
                    r.stale += s.cmd_s
                    r.hist += s.cmd_s
                r.i += 1
                push(now + lat, r)
                gate_after(r, s, now + lat)
                continue
            # an execution of this key is in flight (it may time out and insert nothing)
            pend = min((x for x in inflight.get(s.key, ()) if x > now), default=None) if s.key else None
            # oracle: every timing miss is a free, instant hit (the ceiling for any reuse schedule)
            if policy.oracle and fe is not None:
                if s.kind == "score":
                    lat = run.test_hit_latency if r.has_sandbox else run.test_hit_latency_cold
                else:
                    lat = run.hit_latency
                _record(res, si, r, s, now, now + lat, "hit", 0.0, 0.0, 0.0, 0.0)
                if s.snap:
                    r.stale = r.hist = 0.0
                    r.has_sandbox = False
                else:
                    r.stale += s.cmd_s
                    r.hist += s.cmd_s
                r.i += 1
                push(now + lat, r)
                gate_after(r, s, now + lat)
                continue
            # A call waits at most once: if the execution it waited for inserts nothing (a timeout),
            # it runs the call itself rather than queueing behind a sibling's retry.
            # with test:<tau>, reward tests use the plain hold and its test limit under any policy
            plain_test = s.kind == "score" and policy.test_tau is not None
            if pend is not None and r.waited_i != r.i and policy.hold_est and not plain_test:
                # like hold:cost, but with estimated times: the sibling's copy should end at its
                # predicted end; my own run would take container start + replay + estimated command
                est = est_cmd(r.ro.task, s.key, now)
                lst = inflight[s.key]
                pe = predicted[s.key][lst.index(pend)]
                if est is None or pe is None:  # no estimate yet: plain bounded hold
                    limit = policy.hold_tau
                else:
                    own = _local_cost(r, s, now, sandbox, svc, min(slots), pool) - s.cmd_s + est
                    # a copy past its predicted end may hang: don't wait on it
                    limit = own if now < pe <= now + own else 0.0
                    if policy.hold_tau > 0:
                        limit = min(limit, policy.hold_tau)
                if limit > 0:
                    r.waited_i = r.i
                    if pend - now <= limit:
                        r.wait_acc += pend - now
                        push(pend, r)
                    else:  # the estimate was wrong: give up after limit
                        r.wait_acc += limit
                        push(now + limit, r)
                    continue
            elif pend is not None and r.waited_i != r.i and policy.hold_cost:
                limit = _local_cost(r, s, now, sandbox, svc, min(slots), pool)
                if policy.hold_tau > 0:  # hold:cost+hold:<tau>: both limits apply
                    limit = min(limit, policy.hold_tau)
                if pend - now <= limit:
                    r.wait_acc += pend - now
                    r.waited_i = r.i
                    push(pend, r)
                    continue
            elif pend is not None and r.waited_i != r.i and not policy.hold_cost and (not policy.hold_est or plain_test):
                remaining = pend - now
                tau = policy.test_tau if plain_test else policy.hold_tau
                if remaining <= tau:
                    r.wait_acc += remaining
                    r.waited_i = r.i
                    push(pend, r)
                    continue
                if tau > 0:
                    r.wait_acc += tau
                    r.waited_i = r.i  # give up after tau
                    push(now + tau, r)
                    continue
            # execute
            outcome = "timing" if fe is not None else ("cold" if s.cacheable else "uncacheable")
            sbx = 0.0
            if not r.has_sandbox:
                if sandbox == "queue" and r.ro.id in pool:  # prestart: take the pooled container
                    sbx = max(0.0, pool.pop(r.ro.id) - now)
                elif sandbox == "queue":
                    sbx = take_slot(now) - now
                elif sandbox == "fixed":
                    sbx = r.ro.sandbox_s
                r.has_sandbox = True
            replay, r.stale = r.stale, 0.0
            end = now + sbx + replay + s.cmd_s
            if s.cacheable:
                fill_end[s.key] = min(fill_end.get(s.key, math.inf), end - s.fill_lead)
            if s.key:
                inflight.setdefault(s.key, []).append(end - s.fill_lead if s.cacheable else end)
                if policy.hold_est:
                    e = est_cmd(r.ro.task, s.key, now)
                    predicted.setdefault(s.key, []).append(None if e is None else now + sbx + replay + e)
                    done_execs.append((end, r.ro.task, s.key, s.cmd_s))
            _record(res, si, r, s, now - r.wait_acc, end, outcome, r.wait_acc, s.cmd_s, sbx, replay)
            if s.error:  # the executor closes the sandbox; a new one must replay the history
                r.has_sandbox = False
                r.stale = r.hist
            elif s.snap:  # a snapshot of this state exists: nothing before it is ever re-run
                r.hist = 0.0
            else:
                r.hist += s.cmd_s
            r.wait_acc = 0.0
            r.i += 1
            push(end, r)
            gate_after(r, s, end)

        ends = [r.done for r in rs]
        t_last = max(ends)
        gated = sum(max(0.0, r.t_start - r.t_ready) for r in rs)
        res.steps.append(
            StepRec(si, t0, t_last - t0, _union([g for r in rs for g in r.gens]),
                    sum(b - a for r in rs for a, b in r.gens), [e - t0 for e in ends], gated)
        )
        t = t_last + (run.train_gaps[si] if si < len(run.train_gaps) else 0.0)
        if prestart and run.has_lock and si + 1 < len(run.steps):
            # the next batch is known; its starts queue behind this step's (during its tail)
            pool = fill_pool(run.steps[si + 1], t0)
    return res


def _local_cost(r: _R, s, now: float, sandbox: str, svc: float, lock_free: float, pool: dict) -> float:
    """Seconds until this rollout's own execution of the call would finish."""
    sbx = 0.0
    if not r.has_sandbox:
        if sandbox == "queue" and r.ro.id in pool:
            sbx = max(0.0, pool[r.ro.id] - now)
        elif sandbox == "queue":
            sbx = max(now, lock_free) + svc - now
        elif sandbox == "fixed":
            sbx = r.ro.sandbox_s
    return sbx + r.stale + s.cmd_s


def _record(res, si, r, s, t_issue, t_end, outcome, wait, cmd, sbx, replay) -> None:
    res.calls.append(
        CallRec(si, r.ro.id, r.ro.uid, s.kind, s.seq, s.key, t_issue, t_end, outcome, wait,
                cmd, sbx, replay, s.timed_out and cmd > 0, s.trace_hit, s.cacheable)
    )


def _union(iv: list[tuple[float, float]]) -> float:
    tot, cur_a, cur_b = 0.0, None, None
    for a, b in sorted(iv):
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                tot += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    if cur_b is not None:
        tot += cur_b - cur_a
    return tot
