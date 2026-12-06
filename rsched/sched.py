"""Reuse-aware scheduling policies for the agent loop: hold and scout.

The same policies as the simulator (``rsched/sim/engine.py``), run for real:

``default``            never wait (veRL as is)
``hold:<tau>``         before running a call, if a sibling is already running the
                       same call (same cache key), wait for it up to tau seconds,
                       then look it up (a hit if it finished in time). A call
                       waits at most once. ``hold:inf`` waits without a limit.
``scout:<tau>``        per group, the first rollout to start is the scout; its
                       siblings start once the scout's first tool call or test
                       finishes (or the scout ends), or after tau seconds
``hold:<a>+test:<b>``  tool calls wait up to a s, reward tests up to b s
                       (``hold:10+test:inf``: tool calls can hang, tests are long)
``scout:<a>+hold:<b>`` both

Set with ``RSCHED_POLICY`` (default ``default``). Policies only apply with the
cache on: with ``RSCHED_CACHE=off`` there is nothing to wait for.

State is per process. veRL v0.9.1 splits a step's batch into one contiguous
chunk per agent-loop worker (``AgentLoopManager.generate_sequences``), and
GRPO repeats each prompt n times next to each other, so with batch 4, n 8 and
4 workers every worker holds exactly one group, as asyncio tasks in one event
loop. Siblings in other processes are invisible: the timeline logs ``pid`` so
a run can check that every group stayed in one process.
"""

from __future__ import annotations

import asyncio
import math
import os
import time
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Policy:
    name: str = "default"
    hold_tau: float = 0.0  # 0: never hold
    scout_tau: Optional[float] = None  # None: no scout
    test_tau: Optional[float] = None  # hold limit for reward tests; None: same as hold_tau

    @classmethod
    def parse(cls, spec: str) -> "Policy":
        spec = (spec or "default").strip()
        hold, scout, test = 0.0, None, None
        if spec != "default":
            for part in spec.split("+"):
                kind, _, val = part.partition(":")
                if kind not in ("hold", "scout", "test") or not val:
                    raise ValueError(f"unknown policy part {part!r} in {spec!r} (want hold:<s>, test:<s> or scout:<s>)")
                tau = math.inf if val == "inf" else float(val)
                if tau <= 0:
                    raise ValueError(f"{part!r}: tau must be > 0")
                if kind == "hold":
                    hold = tau
                elif kind == "test":
                    test = tau
                else:
                    scout = tau
        return cls(spec, hold, scout, test)


@dataclass
class HoldResult:
    wait_s: float = 0.0
    outcome: str = "none"  # none (no sibling running it) | filled (it finished in time) | gave_up (tau ran out)


class _Group:
    __slots__ = ("scout", "gate", "opened_at")

    def __init__(self, scout: str):
        self.scout = scout
        self.gate = asyncio.Event()
        self.opened_at: Optional[float] = None


class Scheduler:
    """Per-process state shared by the agent loops of one worker."""

    def __init__(self, policy: Policy):
        self.policy = policy
        self._inflight: dict[str, asyncio.Event] = {}
        self._groups: dict[str, _Group] = {}

    # ------------------------------------------------------------------ hold
    async def hold(self, key: str, test: bool = False) -> HoldResult:
        """Wait for a sibling's running copy of ``key``, at most once, up to the limit
        (test_tau for a reward test if set, else hold_tau)."""
        limit = self.policy.test_tau if test and self.policy.test_tau is not None else self.policy.hold_tau
        ev = self._inflight.get(key)
        if ev is None or limit <= 0:
            return HoldResult()
        t0 = time.monotonic()
        tau = None if math.isinf(limit) else limit
        try:
            await asyncio.wait_for(asyncio.shield(ev.wait()), tau)
            outcome = "filled"
        except asyncio.TimeoutError:
            outcome = "gave_up"
        return HoldResult(time.monotonic() - t0, outcome)

    def begin(self, key: str) -> Optional[asyncio.Event]:
        """Mark ``key`` as running in this rollout, unless a sibling already runs it."""
        if key in self._inflight:
            return None
        ev = self._inflight[key] = asyncio.Event()
        return ev

    def end(self, key: str, token: Optional[asyncio.Event]) -> None:
        if token is None:
            return
        token.set()
        if self._inflight.get(key) is token:
            del self._inflight[key]

    # ------------------------------------------------------------------ scout
    async def scout_gate(self, uid: str, rollout: str) -> tuple[bool, float, str]:
        """Returns (is_scout, wait_s, outcome). Siblings wait for the scout's gate."""
        if self.policy.scout_tau is None or not uid:
            return False, 0.0, "none"
        g = self._groups.get(uid)
        if g is None:
            self._groups[uid] = _Group(rollout)
            return True, 0.0, "scout"
        if g.gate.is_set():
            return False, 0.0, "open"
        t0 = time.monotonic()
        tau = None if math.isinf(self.policy.scout_tau) else self.policy.scout_tau
        try:
            await asyncio.wait_for(asyncio.shield(g.gate.wait()), tau)
            outcome = "opened"
        except asyncio.TimeoutError:
            outcome = "timeout"
        return False, time.monotonic() - t0, outcome

    def scout_done(self, uid: str, rollout: str) -> None:
        """The scout's first tool call or test finished, or the scout ended: open the gate."""
        g = self._groups.get(uid)
        if g is not None and g.scout == rollout and not g.gate.is_set():
            g.opened_at = time.time()
            g.gate.set()


_SCHED: Optional[Scheduler] = None


def get_scheduler() -> Scheduler:
    """The process's scheduler, from RSCHED_POLICY (off when the cache is off)."""
    global _SCHED
    if _SCHED is None:
        spec = os.environ.get("RSCHED_POLICY", "default")
        if os.environ.get("RSCHED_CACHE", "tvcache") == "off":
            spec = "default"
        _SCHED = Scheduler(Policy.parse(spec))
    return _SCHED
