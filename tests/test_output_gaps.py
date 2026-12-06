"""Output timing recorded by run_argv (the data for an idle-output timeout).
Needs tvclient (imported by rsched.workloads), not podman."""

import asyncio

import pytest

pytest.importorskip("tvclient")


def test_progress_records_longest_silence():
    from rsched.workloads.terminal import run_argv

    p: dict = {}
    code, out = asyncio.run(run_argv(["bash", "-c", "echo a; sleep 2; echo b; sleep 1"], 10, progress=p, poll_s=0.1))
    assert code == 0 and out.split() == ["a", "b"]
    assert p["first_output_s"] < 0.5
    assert 1.8 <= p["max_silence_s"] <= 2.6  # the 2 s sleep between outputs
    assert 0.8 <= p["trailing_silence_s"] <= 1.5
    assert p["out_bytes"] == 4


def test_progress_on_timeout():
    from rsched.workloads.terminal import run_argv

    p: dict = {}
    code, out = asyncio.run(run_argv(["bash", "-c", "echo a; sleep 30"], 1.5, progress=p, poll_s=0.1))
    assert code == -9
    assert 1.3 <= p["max_silence_s"] <= 2.0 and p["wall_s"] >= 1.5
