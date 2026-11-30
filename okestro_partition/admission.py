# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""우선순위 연계 어드미션 및 적응형 타임 슬라이스 산정 모듈.

워크로드를 긴급·일반·백그라운드 3단계 우선순위로 받아들이고(어드미션), 목표 응답시간(SLO) 여유와 측정된
커널 실행 시간을 바탕으로 워크로드별 시간 분할 비율과 타임 슬라이스 길이를 적응적으로 산정한다.
Overcommit 상황에서는 모든 워크로드의 시간 비율을 같은 배율로 축소하고, 긴급 워크로드가 들어오면
낮은 우선순위의 비율을 먼저 줄인다. 제어 주기(기본 10ms)마다 산정 결과가 시간 분할 제어기에 전달된다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional


class Priority(IntEnum):
    URGENT = 0
    NORMAL = 1
    BACKGROUND = 2


PRIORITY_WEIGHT = {Priority.URGENT: 4.0, Priority.NORMAL: 2.0, Priority.BACKGROUND: 1.0}
PERIOD_MS = 10.0           # 제어 주기
MIN_SLICE_MS = 0.5
MAX_SLICE_MS = 8.0


@dataclass
class WorkloadProfile:
    name: str
    priority: Priority = Priority.NORMAL
    requested_share: float = 0.25        # 요청 시간 비율 (0~1)
    slo_ms: Optional[float] = None       # 목표 응답시간 (없으면 처리량 지향)
    kernel_ms: float = 1.0               # 측정된 평균 커널 실행 시간
    observed_latency_ms: float = 0.0     # 최근 관측 응답시간 (SLO 여유 계산용)


@dataclass
class SliceDecision:
    name: str
    share: float          # 확정 시간 비율
    slice_ms: float       # 타임 슬라이스 길이
    budget_ms: float      # 제어 주기당 사용 가능 시간(크레딧 충전량)
    reason: str = ""


def adaptive_slice(w: WorkloadProfile, share: float, period_ms: float = PERIOD_MS) -> SliceDecision:
    """SLO 여유·커널 실행 시간 기반 타임 슬라이스.

    - 슬라이스는 커널 실행 시간의 정수배로 두어 커널이 중간에 끊기지 않게 한다. 최대 슬라이스나 제어 주기당
      예산에 걸려도 그 안의 가장 큰 정수배를 쓴다(상·하한 사이에 정수배가 없을 때만 한계값).
    - SLO 여유(slo − 관측 지연)가 작을수록 슬라이스를 짧게 해 응답성을 높이고, 여유가 크면 길게 해 문맥 전환을 줄인다.
    - 처리량 지향(slo 없음) 워크로드는 긴 슬라이스를 쓴다.
    """
    budget = share * period_ms
    k = max(w.kernel_ms, 0.05)
    if w.slo_ms is None:
        target = MAX_SLICE_MS
        reason = "throughput"
    else:
        margin = max(w.slo_ms - w.observed_latency_ms, 0.0)
        ratio = min(margin / w.slo_ms, 1.0) if w.slo_ms > 0 else 1.0
        target = MIN_SLICE_MS + (MAX_SLICE_MS - MIN_SLICE_MS) * ratio
        reason = f"slo margin {ratio:.0%}"
    cap = min(MAX_SLICE_MS, budget if budget > 0 else MIN_SLICE_MS)
    n_lo = math.ceil(MIN_SLICE_MS / k - 1e-9)       # 하한 이상이 되는 가장 작은 정수배
    n_hi = math.floor(cap / k + 1e-9)               # 상한(최대 슬라이스·주기당 예산) 안의 가장 큰 정수배
    if n_lo <= n_hi:
        slice_ms = min(max(round(target / k), n_lo), n_hi) * k
    else:                                           # 상·하한 사이에 정수배가 없으면(커널이 예산보다 김) 한계값
        slice_ms = max(MIN_SLICE_MS, min(max(k, round(target / k) * k), cap))
    return SliceDecision(w.name, round(share, 6), round(slice_ms, 3), round(budget, 3), reason)


class AdmissionController:
    """우선순위별 어드미션과 시간 비율 배분."""

    def __init__(self, capacity: float = 1.0, overcommit: float = 1.0, reserve_urgent: float = 0.2, latency_alpha: float = 0.3):
        if not 0.0 < latency_alpha <= 1.0:
            raise ValueError("latency_alpha must be in (0, 1]")
        self.capacity = capacity               # 분배 가능한 시간 비율 합
        self.overcommit = overcommit           # 허용 오버커밋 배율
        self.reserve_urgent = reserve_urgent   # 긴급 워크로드용 예약 비율
        self.latency_alpha = latency_alpha     # 관측 지연 지수 가중 이동 평균(EWMA)의 새 값 가중치 (1.0 이면 평활 없음)
        self.workloads: Dict[str, WorkloadProfile] = {}
        self.rejected: List[str] = []
        self._observed: Dict[str, int] = {}    # 워크로드별 관측 횟수

    def admit(self, w: WorkloadProfile) -> bool:
        """요청 비율 합이 capacity × overcommit 을 넘으면 거절한다. 긴급은 예약분을 쓸 수 있다."""
        limit = self.capacity * self.overcommit
        if w.priority != Priority.URGENT:
            limit -= self.reserve_urgent
        used = sum(x.requested_share for x in self.workloads.values())
        if used + w.requested_share > limit + 1e-9:
            self.rejected.append(w.name)
            return False
        self.workloads[w.name] = w
        return True

    def remove(self, name: str) -> Optional[WorkloadProfile]:
        self._observed.pop(name, None)
        return self.workloads.pop(name, None)

    def observe(self, name: str, latency_ms: float, alpha: Optional[float] = None) -> float:
        """응답시간 관측값을 지수 가중 이동 평균으로 반영하고 평활된 값을 돌려준다.

        관측 지연이 한두 번 튀어도 SLO 여유와 타임 슬라이스가 주기마다 크게 오르내리지 않게 한다.
        첫 관측은 그대로 쓰고, 이후에는 `a × 새 값 + (1 − a) × 이전 값`(a = alpha, 기본은 latency_alpha)이다.
        """
        w = self.workloads[name]
        a = self.latency_alpha if alpha is None else alpha
        if not 0.0 < a <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        n = self._observed.get(name, 0)
        w.observed_latency_ms = latency_ms if n == 0 else a * latency_ms + (1.0 - a) * w.observed_latency_ms
        self._observed[name] = n + 1
        return w.observed_latency_ms

    def decide(self, period_ms: float = PERIOD_MS) -> List[SliceDecision]:
        """확정 비율: 요청 비율 × 우선순위 가중을 정규화하되 합이 capacity 를 넘으면 같은 배율로 축소.
        긴급 워크로드가 있으면 그 요청 비율을 먼저 보장하고 나머지를 배분한다."""
        ws = list(self.workloads.values())
        if not ws:
            return []
        urgent = [w for w in ws if w.priority == Priority.URGENT]
        others = [w for w in ws if w.priority != Priority.URGENT]
        shares: Dict[str, float] = {}
        guaranteed = min(sum(w.requested_share for w in urgent), self.capacity)
        scale_u = guaranteed / sum(w.requested_share for w in urgent) if urgent else 1.0
        for w in urgent:
            shares[w.name] = w.requested_share * scale_u
        remaining = max(self.capacity - guaranteed, 0.0)
        if others:
            weighted = {w.name: w.requested_share * PRIORITY_WEIGHT[w.priority] for w in others}
            total_req = sum(w.requested_share for w in others)
            if total_req <= remaining:
                for w in others:
                    shares[w.name] = w.requested_share
            else:
                tw = sum(weighted.values())
                for w in others:
                    shares[w.name] = remaining * weighted[w.name] / tw
        return [adaptive_slice(w, shares[w.name], period_ms) for w in ws]

    def snapshot(self) -> Dict[str, object]:
        return {"admitted": sorted(self.workloads), "rejected": list(self.rejected),
                "requested_total": round(sum(w.requested_share for w in self.workloads.values()), 4),
                "capacity": self.capacity, "overcommit": self.overcommit}
