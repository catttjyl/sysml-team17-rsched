"""Start slots for podman container starts (RSCHED_START_SLOTS). Needs tvclient,
not podman: the lock is tested on its own."""

import asyncio

import pytest

pytest.importorskip("tvclient")


def test_start_slots_allow_k_holders(tmp_path, monkeypatch):
    from rsched.workloads import terminal_podman as tp

    monkeypatch.setattr(tp, "START_LOCK", str(tmp_path / "start.lock"))
    held, peak = set(), [0]

    async def start(i):
        async with tp.start_slot(slots=2, poll_s=0.01) as path:
            assert path not in held  # each holder has its own slot
            held.add(path)
            peak[0] = max(peak[0], len(held))
            await asyncio.sleep(0.1)
            held.discard(path)

    async def main():
        await asyncio.gather(*(start(i) for i in range(5)))

    asyncio.run(main())
    assert peak[0] == 2  # two at once, never three
