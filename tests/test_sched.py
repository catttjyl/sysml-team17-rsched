"""Hold and scout in the agent loop's scheduler (rsched/sched.py)."""

import asyncio
import math

import pytest

from rsched.sched import Policy, Scheduler


def run(coro):
    return asyncio.run(coro)


def test_parse():
    assert Policy.parse("default") == Policy("default", 0.0, None)
    assert Policy.parse("hold:10").hold_tau == 10.0
    assert Policy.parse("hold:inf").hold_tau == math.inf
    p = Policy.parse("scout:30+hold:5")
    assert (p.scout_tau, p.hold_tau) == (30.0, 5.0)
    for bad in ("hold", "hold:0", "wait:3", "hold:-1"):
        with pytest.raises(ValueError):
            Policy.parse(bad)


def test_no_hold_without_running_sibling():
    async def main():
        s = Scheduler(Policy.parse("hold:10"))
        r = await s.hold("k")
        assert (r.outcome, r.wait_s) == ("none", 0.0)

    run(main())


def test_default_never_waits_even_if_running():
    async def main():
        s = Scheduler(Policy.parse("default"))
        tok = s.begin("k")
        r = await s.hold("k")
        s.end("k", tok)
        assert r.outcome == "none"

    run(main())


def test_hold_waits_for_filler():
    async def main():
        s = Scheduler(Policy.parse("hold:10"))
        tok = s.begin("k")

        async def filler():
            await asyncio.sleep(0.05)
            s.end("k", tok)

        asyncio.get_running_loop().create_task(filler())
        r = await s.hold("k")
        assert r.outcome == "filled" and 0.03 < r.wait_s < 1.0
        assert s.begin("k") is not None  # the key is free again

    run(main())


def test_hold_gives_up_after_tau():
    async def main():
        s = Scheduler(Policy.parse("hold:0.05"))
        tok = s.begin("k")
        r = await s.hold("k")
        assert r.outcome == "gave_up" and r.wait_s >= 0.04
        s.end("k", tok)

    run(main())


def test_begin_only_first_runner_owns_key():
    async def main():
        s = Scheduler(Policy.parse("hold:10"))
        a = s.begin("k")
        assert s.begin("k") is None  # a second runner doesn't replace the first
        s.end("k", None)  # a non-owner's end is a no-op
        assert "k" in s._inflight
        s.end("k", a)
        assert "k" not in s._inflight

    run(main())


def test_scout_gate_opens_on_first_result():
    async def main():
        s = Scheduler(Policy.parse("scout:10"))
        assert await s.scout_gate("g", "scout") == (True, 0.0, "scout")

        async def scout():
            await asyncio.sleep(0.05)
            s.scout_done("g", "other")  # only the scout opens the gate
            await asyncio.sleep(0.05)
            s.scout_done("g", "scout")

        asyncio.get_running_loop().create_task(scout())
        is_scout, wait, outcome = await s.scout_gate("g", "sib")
        assert not is_scout and outcome == "opened" and wait >= 0.08
        assert await s.scout_gate("g", "late") == (False, 0.0, "open")
        assert await s.scout_gate("h", "x") == (True, 0.0, "scout")  # groups are independent

    run(main())


def test_scout_gate_timeout():
    async def main():
        s = Scheduler(Policy.parse("scout:0.05"))
        await s.scout_gate("g", "scout")
        _, wait, outcome = await s.scout_gate("g", "sib")
        assert outcome == "timeout" and wait >= 0.04

    run(main())


def test_no_scout_policy_or_uid():
    async def main():
        assert await Scheduler(Policy.parse("hold:5")).scout_gate("g", "r") == (False, 0.0, "none")
        assert await Scheduler(Policy.parse("scout:5")).scout_gate("", "r") == (False, 0.0, "none")

    run(main())


def test_many_waiters_one_filler():
    async def main():
        s = Scheduler(Policy.parse("hold:10"))
        tok = s.begin("k")
        waiters = [asyncio.ensure_future(s.hold("k")) for _ in range(7)]
        await asyncio.sleep(0.02)
        s.end("k", tok)
        res = await asyncio.gather(*waiters)
        assert all(r.outcome == "filled" for r in res)

    run(main())


def test_test_limit():
    p = Policy.parse("hold:0.05+test:inf")
    assert (p.hold_tau, p.test_tau) == (0.05, math.inf)

    async def main():
        s = Scheduler(p)
        tok = s.begin("t")

        async def filler():
            await asyncio.sleep(0.15)
            s.end("t", tok)

        asyncio.get_running_loop().create_task(filler())
        tool = await s.hold("t")  # tool limit 0.05 s: gives up
        test = await s.hold("t", test=True)  # no limit for tests: waits for the filler
        assert tool.outcome == "gave_up" and test.outcome == "filled"

    run(main())


def test_test_key_without_tool_calls():
    """A rollout that answers without any tool call still gets a test key (crashed before)."""
    import pytest

    pytest.importorskip("tvclient")
    from rsched.workloads.base import test_key

    class C:
        def __init__(self, s, m):
            self.s, self.m = s, m

        def serialize(self):
            return self.s

        def will_mutate_state(self):
            return self.m

    assert test_key("t", []) == test_key("t", [])
    assert test_key("t", []) != test_key("u", [])
    # only state-changing calls decide the test's key
    assert test_key("t", [C("ls", False), C("touch a", True)]) == test_key("t", [C("touch a", True)])


def test_path_key_with_no_tool_call():
    """A rollout that ran no command still gets a test key: its test runs on the
    untouched container, so every such sibling of a task shares one key."""
    pytest.importorskip("tvclient")
    from rsched.workloads.base import cache_path, path_key

    assert cache_path([]) == []
    assert path_key("t", []) == path_key("t", [])
    assert path_key("t", []) != path_key("u", [])
