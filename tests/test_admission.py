# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
import pytest

from okestro_partition import AdmissionController, Priority, WorkloadProfile, adaptive_slice
from okestro_partition.admission import MAX_SLICE_MS, MIN_SLICE_MS


def three_workloads():
    ac = AdmissionController(capacity=1.0, overcommit=1.2, reserve_urgent=0.2)
    assert ac.admit(WorkloadProfile("train", Priority.BACKGROUND, 0.5, None, 2.0))
    assert ac.admit(WorkloadProfile("serve", Priority.NORMAL, 0.4, 50.0, 0.8, observed_latency_ms=40.0))
    return ac


def test_admission_limit_and_urgent_reserve():
    ac = three_workloads()
    # 일반 우선순위는 1.0 × 1.2 − 0.2 = 1.0 까지: 0.9 + 0.5 는 거절
    assert not ac.admit(WorkloadProfile("big", Priority.NORMAL, 0.5))
    # 긴급은 예약분까지 쓸 수 있다: 0.9 + 0.3 ≤ 1.2
    assert ac.admit(WorkloadProfile("alarm", Priority.URGENT, 0.3, 20.0, 0.5, 5.0))
    snap = ac.snapshot()
    assert snap["admitted"] == ["alarm", "serve", "train"] and snap["rejected"] == ["big"]
    assert snap["requested_total"] == 1.2


def test_urgent_guaranteed_then_weighted_split():
    ac = three_workloads()
    ac.admit(WorkloadProfile("alarm", Priority.URGENT, 0.3, 20.0, 0.5, 5.0))
    dec = {d.name: d for d in ac.decide()}
    assert dec["alarm"].share == pytest.approx(0.3)
    assert sum(d.share for d in dec.values()) == pytest.approx(1.0)
    # 남은 0.7을 요청 비율 × 우선순위 가중(일반 2, 백그라운드 1)으로 나눈다: 0.8 : 0.5
    assert dec["serve"].share == pytest.approx(0.7 * 0.8 / 1.3, abs=1e-6)
    assert dec["train"].share == pytest.approx(0.7 * 0.5 / 1.3, abs=1e-6)


def test_requests_within_capacity_are_kept():
    ac = AdmissionController()
    ac.admit(WorkloadProfile("a", Priority.NORMAL, 0.3))
    ac.admit(WorkloadProfile("b", Priority.BACKGROUND, 0.2))
    dec = {d.name: d for d in ac.decide()}
    assert dec["a"].share == pytest.approx(0.3) and dec["b"].share == pytest.approx(0.2)
    assert ac.remove("a").name == "a" and [d.name for d in ac.decide()] == ["b"]
    assert AdmissionController().decide() == []


def test_slice_follows_slo_margin_and_throughput():
    tight = adaptive_slice(WorkloadProfile("t", Priority.NORMAL, 0.5, slo_ms=50, kernel_ms=0.5, observed_latency_ms=45), 0.5)
    loose = adaptive_slice(WorkloadProfile("l", Priority.NORMAL, 0.5, slo_ms=50, kernel_ms=0.5, observed_latency_ms=5), 0.5)
    batch = adaptive_slice(WorkloadProfile("b", Priority.BACKGROUND, 0.9, slo_ms=None, kernel_ms=2.0), 0.9)
    assert tight.slice_ms < loose.slice_ms <= MAX_SLICE_MS
    assert batch.reason == "throughput" and batch.slice_ms == MAX_SLICE_MS
    assert tight.reason == "slo margin 10%"
    for d in (tight, loose, batch):
        assert MIN_SLICE_MS <= d.slice_ms <= MAX_SLICE_MS


def test_budget_per_control_period():
    d = adaptive_slice(WorkloadProfile("w", kernel_ms=0.5), 0.25, period_ms=10.0)
    assert d.budget_ms == 2.5 and d.slice_ms <= 2.5
