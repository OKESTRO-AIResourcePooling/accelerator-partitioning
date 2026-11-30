# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""NPU 처리 요소(PE) 블록 비중첩 할당 최적화 모듈.

국산 NPU는 PE를 1·2·4·8개 단위 블록으로만 분할할 수 있고 블록은 정렬된 위치(크기의 배수 오프셋)에만
놓인다. 여러 워크로드의 PE 요청을 받아 겹치지 않게 블록을 배치하되 단편화를 최소화한다.
  - 온라인 할당(버디 방식): 요청을 블록 크기로 올림, 가장 작은 맞는 빈 블록을 쪼개서 사용, 해제 시 짝 블록과 병합
  - 일괄 배치(pack_requests): 요청 집합을 큰 것부터 배치하는 first-fit-decreasing 과 작은 집합에 대한 완전 탐색으로
    수용 요청 수(또는 가중 가치)를 최대화하는 배치를 찾는다
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

BLOCK_SIZES = (1, 2, 4, 8)


def round_up_block(n: int) -> int:
    for b in BLOCK_SIZES:
        if n <= b:
            return b
    raise ValueError(f"PE request {n} exceeds max block {BLOCK_SIZES[-1]}")


@dataclass
class PERequest:
    workload: str
    pe: int
    value: float = 1.0     # 일괄 배치 시 우선 가치


@dataclass
class PEAllocation:
    workload: str
    offset: int
    size: int

    @property
    def pes(self) -> List[int]:
        return list(range(self.offset, self.offset + self.size))


class PEBlockAllocator:
    """버디 방식 PE 블록 할당기 (총 PE 수는 2의 거듭제곱)."""

    def __init__(self, total_pe: int = 8):
        if total_pe & (total_pe - 1):
            raise ValueError("total_pe must be a power of two")
        self.total = total_pe
        self.free: Dict[int, List[int]] = {s: [] for s in BLOCK_SIZES if s <= total_pe}
        self.free[total_pe] = [0]
        self.allocs: Dict[str, PEAllocation] = {}

    def allocate(self, workload: str, pe: int) -> Optional[PEAllocation]:
        if workload in self.allocs:
            raise ValueError(f"{workload}: already allocated")
        size = round_up_block(pe)
        sizes = sorted(s for s in self.free if s >= size)
        for s in sizes:
            if self.free[s]:
                off = self.free[s].pop(0)
                while s > size:          # 쪼개기: 앞 절반 사용, 뒤 절반 빈 목록에
                    s //= 2
                    self.free[s].append(off + s)
                    self.free[s].sort()
                a = PEAllocation(workload, off, size)
                self.allocs[workload] = a
                return a
        return None

    def release(self, workload: str) -> bool:
        a = self.allocs.pop(workload, None)
        if a is None:
            return False
        off, size = a.offset, a.size
        while size < self.total:          # 짝 블록과 병합
            buddy = off ^ size
            if buddy in self.free[size]:
                self.free[size].remove(buddy)
                off = min(off, buddy)
                size *= 2
            else:
                break
        self.free[size].append(off)
        self.free[size].sort()
        return True

    def free_pe(self) -> int:
        return sum(s * len(v) for s, v in self.free.items())

    def fragmentation(self) -> float:
        """1 − (가장 큰 빈 블록 / 전체 빈 PE). 빈 PE가 없으면 0."""
        f = self.free_pe()
        if f == 0:
            return 0.0
        largest = max((s for s, v in self.free.items() if v), default=0)
        return round(1.0 - largest / f, 4)

    def layout(self) -> List[str]:
        """PE 별 소유 워크로드 표시 (빈 PE는 '.')."""
        cells = ["."] * self.total
        for a in self.allocs.values():
            for p in a.pes:
                cells[p] = a.workload
        return cells


def _try_pack(reqs: Sequence[PERequest], total: int) -> Optional[List[PEAllocation]]:
    alloc = PEBlockAllocator(total)
    out = []
    for r in reqs:
        a = alloc.allocate(r.workload, r.pe)
        if a is None:
            return None
        out.append(a)
    return out


def pack_requests(reqs: Sequence[PERequest], total_pe: int = 8, exhaustive_limit: int = 8) -> Tuple[List[PEAllocation], List[str]]:
    """요청 집합을 겹치지 않게 배치. 반환: (배치, 수용하지 못한 워크로드).

    수용 가치 합이 최대인 부분집합을 찾는다. 요청이 exhaustive_limit 이하이면 모든 부분집합을 가치 내림차순으로
    검사하고, 그보다 많으면 가치/PE 비율 내림차순 first-fit-decreasing 휴리스틱을 쓴다.
    """
    reqs = list(reqs)
    if len(reqs) <= exhaustive_limit:
        best, best_val = None, -1.0
        for k in range(len(reqs), 0, -1):
            for combo in itertools.combinations(reqs, k):
                val = sum(r.value for r in combo)
                if val <= best_val:
                    continue
                ordered = sorted(combo, key=lambda r: -round_up_block(r.pe))
                packed = _try_pack(ordered, total_pe)
                if packed is not None:
                    best, best_val = packed, val
            if best is not None and k * max((r.value for r in reqs), default=1.0) <= best_val:
                break
        chosen = best or []
    else:
        ordered = sorted(reqs, key=lambda r: (-r.value / round_up_block(r.pe), -round_up_block(r.pe)))
        alloc = PEBlockAllocator(total_pe)
        chosen = []
        for r in ordered:
            a = alloc.allocate(r.workload, r.pe)
            if a is not None:
                chosen.append(a)
    placed = {a.workload for a in chosen}
    return chosen, [r.workload for r in reqs if r.workload not in placed]
