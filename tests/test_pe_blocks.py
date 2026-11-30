# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
import pytest

from okestro_partition import PEBlockAllocator, PERequest, pack_requests, round_up_block


def overlaps(allocs):
    used = [p for a in allocs for p in a.pes]
    return len(used) != len(set(used))


def test_round_up_block():
    assert [round_up_block(n) for n in (1, 2, 3, 4, 5, 8)] == [1, 2, 4, 4, 8, 8]
    with pytest.raises(ValueError):
        round_up_block(9)


def test_buddy_split_and_aligned_offsets():
    pa = PEBlockAllocator(8)
    x, y, z = pa.allocate("w1", 3), pa.allocate("w2", 2), pa.allocate("w3", 1)
    assert (x.offset, x.size) == (0, 4) and (y.offset, y.size) == (4, 2) and (z.offset, z.size) == (6, 1)
    assert all(a.offset % a.size == 0 for a in (x, y, z))
    assert pa.free_pe() == 1 and pa.layout() == ["w1"] * 4 + ["w2"] * 2 + ["w3", "."]
    assert pa.allocate("w4", 2) is None
    with pytest.raises(ValueError):
        pa.allocate("w1", 1)


def test_release_merges_buddies():
    pa = PEBlockAllocator(8)
    for name, n in (("w1", 3), ("w2", 2), ("w3", 1)):
        pa.allocate(name, n)
    assert pa.release("w2") and pa.allocate("w4", 2).size == 2
    for name in ("w1", "w3", "w4"):
        assert pa.release(name)
    assert pa.free == {1: [], 2: [], 4: [], 8: [0]}
    assert not pa.release("w1")


def test_two_four_pe_blocks_on_eight_pe_npu():
    pa = PEBlockAllocator(8)
    a, b = pa.allocate("serve", 4), pa.allocate("train", 4)
    assert (a.offset, b.offset) == (0, 4) and not overlaps([a, b]) and pa.free_pe() == 0


def test_fragmentation_index():
    pa = PEBlockAllocator(8)
    assert pa.fragmentation() == 0.0
    pa.allocate("a", 1)
    pa.allocate("b", 2)
    # 빈 PE 5개(1 + 4) 중 가장 큰 빈 블록 4 → 1 − 4/5
    assert pa.fragmentation() == 0.2
    with pytest.raises(ValueError):
        PEBlockAllocator(6)


def test_pack_maximizes_value_exhaustive():
    reqs = [PERequest("a", 4, 3), PERequest("b", 4, 2), PERequest("c", 2, 2), PERequest("d", 1, 1), PERequest("e", 3, 2.5)]
    placed, left = pack_requests(reqs, 8)
    assert sum(p.size for p in placed) <= 8 and not overlaps(placed)
    # 가치 최대: a(4 PE) + c(2) + d(1) = 6 (a + e = 5.5, a + b = 5 보다 크다)
    assert sorted(p.workload for p in placed) == ["a", "c", "d"] and sorted(left) == ["b", "e"]


def test_pack_heuristic_for_many_requests():
    reqs = [PERequest(f"r{i}", 1 + i % 3) for i in range(12)]
    placed, left = pack_requests(reqs, 8)
    assert sum(p.size for p in placed) <= 8 and not overlaps(placed) and left
    assert {p.workload for p in placed}.isdisjoint(left)
