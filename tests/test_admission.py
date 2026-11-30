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


def is_multiple(x, k):
    return abs(x / k - round(x / k)) < 1e-6


def test_slice_stays_integer_multiple_of_kernel_under_caps():
    # 처리량 지향 목표 8ms, 커널 3ms: 최대 슬라이스 8ms 안의 가장 큰 정수배는 6ms
    d = adaptive_slice(WorkloadProfile("t", kernel_ms=3.0), 1.0)
    assert d.slice_ms == 6.0
    # 주기당 예산 5ms(비율 0.5)에 걸릴 때도 커널 1.5ms의 정수배 4.5ms
    d = adaptive_slice(WorkloadProfile("b", kernel_ms=1.5), 0.5)
    assert d.slice_ms == 4.5 and d.slice_ms <= d.budget_ms
    # SLO 여유가 없어 목표가 하한(0.5ms)일 때 커널 0.4ms → 하한 이상의 가장 작은 정수배 0.8ms
    d = adaptive_slice(WorkloadProfile("s", slo_ms=10, kernel_ms=0.4, observed_latency_ms=12), 1.0)
    assert d.slice_ms == 0.8
    for kernel in (0.3, 0.7, 1.1, 2.3, 3.7):
        for share in (0.3, 0.6, 1.0):
            d = adaptive_slice(WorkloadProfile("w", kernel_ms=kernel), share)
            if kernel > d.budget_ms:          # 정수배가 들어갈 자리가 없는 경우는 아래 시험에서 본다
                continue
            assert is_multiple(d.slice_ms, kernel) and MIN_SLICE_MS <= d.slice_ms <= min(MAX_SLICE_MS, d.budget_ms) + 1e-9


def test_kernel_longer_than_budget_uses_budget():
    d = adaptive_slice(WorkloadProfile("long", kernel_ms=6.0), 0.4)     # 예산 4ms < 커널 6ms
    assert d.slice_ms == 4.0


def test_observe_ewma():
    ac = AdmissionController(latency_alpha=0.5)
    ac.admit(WorkloadProfile("s", Priority.NORMAL, 0.5, slo_ms=50, kernel_ms=0.5))
    assert ac.observe("s", 40) == 40                  # 첫 관측은 그대로
    assert ac.observe("s", 20) == pytest.approx(30)   # 0.5 × 20 + 0.5 × 40
    assert ac.observe("s", 0, alpha=1.0) == 0          # alpha 1.0 이면 평활 없음
    with pytest.raises(ValueError):
        ac.observe("s", 10, alpha=0)
    with pytest.raises(ValueError):
        AdmissionController(latency_alpha=1.5)
    ac.remove("s")
    ac.admit(WorkloadProfile("s", Priority.NORMAL, 0.5, slo_ms=50, kernel_ms=0.5))
    assert ac.observe("s", 12) == 12                   # 다시 받아들이면 처음부터


def slice_series(alpha, latencies):
    ac = AdmissionController(latency_alpha=alpha)
    assert ac.admit(WorkloadProfile("s", Priority.NORMAL, 0.8, slo_ms=50, kernel_ms=0.5))
    out = []
    for x in latencies:
        ac.observe("s", x)
        out.append(ac.decide()[0].slice_ms)
    return out


def test_ewma_damps_slice_oscillation():
    spiky = [10, 45] * 15                              # 응답시간이 주기마다 튀는 경우
    raw = slice_series(1.0, spiky)[10:]
    smooth = slice_series(0.2, spiky)[10:]
    assert max(raw) - min(raw) >= 5.0                  # 평활 없이는 1.0ms ↔ 6.5ms 를 오간다
    assert max(smooth) - min(smooth) <= 1.0
    # 평균 수준은 비슷하게 유지된다(지연 평균 27.5ms 근처의 여유)
    assert abs(sum(raw) / len(raw) - sum(smooth) / len(smooth)) < 1.0
