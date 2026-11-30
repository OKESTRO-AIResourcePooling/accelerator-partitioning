# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""MFU 기반 SM 분할 Knee 지점 추정 및 시간·공간 공유 전략 선택 모듈.

워크로드마다 SM 분할 비율을 바꿔 가며 측정한 (비율 → 처리량 또는 MFU) 표본은 수가 적고 잡음이 섞인다.
가우시안 프로세스(RBF 커널) 회귀로 매끄러운 곡선과 불확실도를 복원한 뒤, 정규화 곡선에서 대각선과의 거리가
최대인 점(Knee)을 찾아 '이 비율 이상은 늘려도 이득이 작다'는 분할 비율을 추정한다. 두 워크로드의 Knee와
SLO 특성에 따라 4종 공유 전략(Throughput Max, Latency First, Heterogeneous Pairing, Fair Share) 중 하나를 고른다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


# --------------------------------------------------------------------------- 가우시안 프로세스 회귀 (자체 구현)
def _rbf(a: float, b: float, length: float) -> float:
    return math.exp(-0.5 * ((a - b) / length) ** 2)


def _cholesky(m: List[List[float]]) -> List[List[float]]:
    n = len(m)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = m[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                if s <= 0:
                    raise ValueError("matrix not positive definite")
                L[i][j] = math.sqrt(s)
            else:
                L[i][j] = s / L[j][j]
    return L


def _solve_chol(L: List[List[float]], b: List[float]) -> List[float]:
    n = len(L)
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(L[i][k] * y[k] for k in range(i))) / L[i][i]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (y[i] - sum(L[k][i] * x[k] for k in range(i + 1, n))) / L[i][i]
    return x


@dataclass
class GPModel:
    xs: List[float]
    mean: float
    length: float
    noise: float
    alpha: List[float]
    L: List[List[float]]


def gp_fit(xs: Sequence[float], ys: Sequence[float], length: float = 0.25, noise: float = 0.02) -> GPModel:
    """단위 구간 입력(0~1 비율) 기준 RBF 커널 GP. 출력은 평균을 뺀 뒤 적합한다."""
    n = len(xs)
    if n < 2:
        raise ValueError("need at least two samples")
    mean = sum(ys) / n
    K = [[_rbf(xs[i], xs[j], length) + (noise ** 2 if i == j else 0.0) for j in range(n)] for i in range(n)]
    L = _cholesky(K)
    alpha = _solve_chol(L, [y - mean for y in ys])
    return GPModel(list(xs), mean, length, noise, alpha, L)


def gp_predict(m: GPModel, x: float) -> Tuple[float, float]:
    """(평균, 표준편차)."""
    k = [_rbf(x, xi, m.length) for xi in m.xs]
    mu = m.mean + sum(ki * ai for ki, ai in zip(k, m.alpha))
    v = _solve_chol(m.L, k)
    var = 1.0 - sum(ki * vi for ki, vi in zip(k, v))
    return mu, math.sqrt(max(var, 0.0))


# --------------------------------------------------------------------------- Knee 추정
@dataclass
class KneeEstimate:
    ratio: float               # Knee 분할 비율 (0~1)
    value: float               # 그 지점의 예측 처리량/MFU
    plateau: float             # 최대 비율에서의 예측값
    gain_beyond: float         # Knee 이후 추가 이득 비율 (plateau/value − 1)
    uncertainty: float         # Knee 지점 예측 표준편차
    curve: List[Tuple[float, float]] = field(default_factory=list)


def estimate_knee(samples: Sequence[Tuple[float, float]], grid: int = 101, length: float = 0.25, noise: float = 0.02) -> KneeEstimate:
    """samples: [(SM 비율 0~1, 처리량 또는 MFU)]. 정규화 곡선에서 (0,0)-(1,1) 대각선과의 수직 거리 최대점."""
    xs = [s[0] for s in samples]
    ys = [s[1] for s in samples]
    m = gp_fit(xs, ys, length, noise)
    lo, hi = min(xs), max(xs)
    pts = []
    for i in range(grid):
        x = lo + (hi - lo) * i / (grid - 1)
        mu, sd = gp_predict(m, x)
        pts.append((x, mu, sd))
    y_min, y_max = min(p[1] for p in pts), max(p[1] for p in pts)
    best, best_d = pts[0], -1.0
    for x, mu, sd in pts:
        nx = (x - lo) / (hi - lo) if hi > lo else 0.0
        ny = (mu - y_min) / (y_max - y_min) if y_max > y_min else 0.0
        d = ny - nx   # 오목 곡선에서 대각선 위쪽 거리
        if d > best_d:
            best, best_d = (x, mu, sd), d
    plateau = pts[-1][1]
    return KneeEstimate(round(best[0], 4), round(best[1], 4), round(plateau, 4),
                        round(plateau / best[1] - 1.0, 4) if best[1] > 0 else 0.0, round(best[2], 4),
                        [(round(x, 3), round(mu, 4)) for x, mu, _ in pts])


# --------------------------------------------------------------------------- 공유 전략 선택
@dataclass
class StrategyChoice:
    strategy: str                       # throughput_max | latency_first | heterogeneous_pairing | fair_share
    shares: Dict[str, float]            # 워크로드별 SM 비율
    reason: str


def choose_strategy(a: str, knee_a: KneeEstimate, b: str, knee_b: KneeEstimate,
                    slo_a: Optional[float] = None, slo_b: Optional[float] = None,
                    kind_a: str = "compute", kind_b: str = "compute") -> StrategyChoice:
    """두 워크로드의 Knee·SLO·연산 특성으로 공유 전략과 SM 비율을 정한다.

    - Latency First: 한쪽만 SLO가 있으면 그 워크로드에 Knee 이상을 보장하고 나머지를 상대에게
    - Heterogeneous Pairing: 연산 특성이 다르면(compute vs memory-bound) 간섭이 작으므로 Knee 합이 1을 넘어도 함께 둔다
    - Throughput Max: Knee 합이 1 이하이면 각자 Knee 만큼 주고 남는 비율은 Knee 이후 이득이 큰 쪽에
    - Fair Share: 그 외에는 Knee 비례 배분
    """
    ka, kb = knee_a.ratio, knee_b.ratio
    if (slo_a is None) != (slo_b is None):
        lat, other = (a, b) if slo_a is not None else (b, a)
        k_lat = ka if lat == a else kb
        s_lat = min(max(k_lat, 0.5), 0.9)
        return StrategyChoice("latency_first", {lat: round(s_lat, 4), other: round(1 - s_lat, 4)}, f"{lat} has SLO; guaranteed knee ratio {k_lat:.2f}")
    if kind_a != kind_b:
        sa = ka / (ka + kb) if ka + kb > 0 else 0.5
        return StrategyChoice("heterogeneous_pairing", {a: round(sa, 4), b: round(1 - sa, 4)}, f"{kind_a}/{kind_b} pairing, knees {ka:.2f}+{kb:.2f}")
    if ka + kb <= 1.0:
        spare = 1.0 - ka - kb
        to_a = spare if knee_a.gain_beyond >= knee_b.gain_beyond else 0.0
        return StrategyChoice("throughput_max", {a: round(ka + to_a, 4), b: round(kb + spare - to_a, 4)}, f"knees fit ({ka:.2f}+{kb:.2f}); spare {spare:.2f} to larger gain")
    sa = ka / (ka + kb)
    return StrategyChoice("fair_share", {a: round(sa, 4), b: round(1 - sa, 4)}, f"knees exceed capacity ({ka:.2f}+{kb:.2f}); proportional")
