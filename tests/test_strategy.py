# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
import pytest

from okestro_partition import KneeEstimate, choose_strategy


def knee(ratio, gain=0.1):
    return KneeEstimate(ratio=ratio, value=1.0, plateau=1.0 + gain, gain_beyond=gain, uncertainty=0.0)


def total(choice):
    return sum(choice.shares.values())


def test_latency_first_when_only_one_has_slo():
    c = choose_strategy("serve", knee(0.4), "train", knee(0.7), slo_a=50.0)
    # SLO 워크로드에 Knee 이상(하한 0.5, 상한 0.9)을 보장한다
    assert c.strategy == "latency_first" and c.shares == {"serve": 0.5, "train": 0.5}
    c = choose_strategy("train", knee(0.7), "serve", knee(0.8), slo_b=30.0)
    assert c.strategy == "latency_first" and c.shares["serve"] == 0.8 and total(c) == pytest.approx(1.0)


def test_heterogeneous_pairing_for_different_kinds():
    c = choose_strategy("a", knee(0.6), "b", knee(0.9), kind_a="compute", kind_b="memory")
    assert c.strategy == "heterogeneous_pairing"
    assert c.shares["a"] == pytest.approx(0.6 / 1.5, abs=1e-4) and total(c) == pytest.approx(1.0)


def test_throughput_max_gives_spare_to_larger_gain():
    c = choose_strategy("a", knee(0.3, gain=0.05), "b", knee(0.4, gain=0.2))
    assert c.strategy == "throughput_max"
    assert c.shares == {"a": 0.3, "b": 0.7}


def test_fair_share_when_knees_exceed_capacity():
    c = choose_strategy("a", knee(0.6), "b", knee(0.9))
    assert c.strategy == "fair_share" and c.shares == {"a": 0.4, "b": 0.6}


def test_both_with_slo_falls_through_to_knee_rules():
    c = choose_strategy("a", knee(0.3), "b", knee(0.3), slo_a=10.0, slo_b=20.0)
    assert c.strategy == "throughput_max" and total(c) == pytest.approx(1.0)
