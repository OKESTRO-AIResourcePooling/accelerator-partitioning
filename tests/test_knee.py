# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
import math

import pytest

from okestro_partition import estimate_knee, gp_fit, gp_predict


def concave(noise=0.01):
    """1 − (1 − r)³ 꼴의 포화 곡선에 ±noise 잡음."""
    return [(r, 1 - (1 - r) ** 3 + (noise if i % 2 else -noise))
            for i, r in enumerate([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])]


def test_gp_interpolates_and_reports_uncertainty():
    xs, ys = [0.0, 0.25, 0.5, 0.75, 1.0], [0.0, 0.5, 0.8, 0.95, 1.0]
    m = gp_fit(xs, ys, length=0.25, noise=0.01)
    for x, y in zip(xs, ys):
        mu, sd = gp_predict(m, x)
        assert mu == pytest.approx(y, abs=0.01) and sd < 0.05
    _, sd_far = gp_predict(m, 3.0)        # 표본에서 먼 곳은 불확실도가 커진다
    assert sd_far > 0.9
    with pytest.raises(ValueError):
        gp_fit([0.5], [1.0])


def test_knee_of_saturating_curve():
    k = estimate_knee(concave())
    assert 0.3 <= k.ratio <= 0.6
    assert k.plateau > k.value and 0 <= k.gain_beyond < 1
    assert len(k.curve) == 101 and k.curve[0][0] == 0.1 and k.curve[-1][0] == 1.0
    assert k.uncertainty >= 0


def test_knee_of_clipped_linear_curve():
    """r × 1.6 이 1에서 잘리는 곡선의 Knee는 꺾이는 점(0.625) 근처다."""
    samples = [(r, min(1.0, r * 1.6) + (0.005 if i % 2 else 0)) for i, r in enumerate([0.1, 0.3, 0.5, 0.7, 0.9, 1.0])]
    k = estimate_knee(samples)
    assert 0.5 <= k.ratio <= 0.8


def test_knee_scales_with_raw_throughput_units():
    """처리량 단위(예: 초당 토큰)로 줘도 정규화 곡선에서 찾으므로 Knee 비율은 같다(잡음 항이 작을 때)."""
    base = estimate_knee(concave(noise=0.0))
    scaled = estimate_knee([(r, v * 1000) for r, v in concave(noise=0.0)])
    assert scaled.ratio == pytest.approx(base.ratio, abs=0.05)
    assert math.isfinite(scaled.gain_beyond)


from okestro_partition import gp_log_marginal_likelihood, select_hyperparameters  # noqa: E402

RS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def test_log_marginal_likelihood_closed_form_two_points():
    length, noise = 0.3, 0.1
    xs, ys = [0.2, 0.6], [1.0, 3.0]
    m = gp_fit(xs, ys, length, noise)
    a = 1 + noise ** 2
    b = math.exp(-0.5 * ((0.2 - 0.6) / length) ** 2)
    det = a * a - b * b
    z = [-1.0, 1.0]                                    # 평균(2.0)을 뺀 출력
    quad = (a * z[0] ** 2 - 2 * b * z[0] * z[1] + a * z[1] ** 2) / det
    expected = -0.5 * quad - 0.5 * math.log(det) - math.log(2 * math.pi)
    assert gp_log_marginal_likelihood(m) == pytest.approx(expected, rel=1e-9)


def test_selection_picks_larger_noise_for_noisy_measurements():
    clean = select_hyperparameters(RS, [1 - (1 - r) ** 3 for r in RS])
    noisy = select_hyperparameters(RS, [1 - (1 - r) ** 3 + e for r, e in zip(RS, [0.04, -0.05, 0.03, -0.04, 0.05, -0.03, 0.04, -0.05, 0.03, -0.02])])
    assert noisy.noise > clean.noise


def test_auto_is_invariant_to_output_units():
    samples = [(r, 1 - (1 - r) ** 3 + (0.01 if i % 2 else -0.01)) for i, r in enumerate(RS)]
    unit = estimate_knee(samples, auto=True)
    tokens = estimate_knee([(r, v * 1000) for r, v in samples], auto=True)       # 예: 초당 토큰 수
    assert tokens.ratio == unit.ratio and tokens.hyper["noise"] == unit.hyper["noise"]
    assert tokens.uncertainty == pytest.approx(unit.uncertainty * 1000, rel=1e-2)   # unit 쪽은 소수 넷째 자리 반올림
    # 고정 잡음 항을 출력 단위로 주면(커널 분산 1과 척도가 어긋남) 과하게 평활되어 Knee가 밀린다
    assert estimate_knee([(r, v * 1000) for r, v in samples], noise=20.0).ratio > unit.ratio + 0.1


def test_auto_uncertainty_reflects_measurement_noise():
    clean = estimate_knee([(r, 1 - (1 - r) ** 3) for r in RS], auto=True)
    noisy = estimate_knee([(r, 1 - (1 - r) ** 3 + (0.01 if i % 2 else -0.01)) for i, r in enumerate(RS)], auto=True)
    assert noisy.uncertainty > clean.uncertainty
    assert noisy.ratio == pytest.approx(clean.ratio, abs=0.02)
