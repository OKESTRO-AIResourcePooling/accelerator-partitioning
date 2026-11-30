# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""okestro_partition: 이종 AI반도체(GPU·NPU)의 시간·공간 분할.

AI반도체 자원분해·풀링 환경에서 가속기 하나를 여러 워크로드가 나눠 쓰도록 자원 단위를 환산하고,
시간 비율·타임 슬라이스와 공간 분할(SM 비율, NPU PE 블록)을 산정한다.
"""

from .admission import AdmissionController, Priority, SliceDecision, WorkloadProfile, adaptive_slice
from .knee import (GPHyper, GPModel, KneeEstimate, StrategyChoice, choose_strategy, estimate_knee, gp_fit,
                   gp_log_marginal_likelihood, gp_predict, select_hyperparameters)
from .lsu import DeviceSpec, LSUAllocation, LSURegistry, lsu_of_device
from .pe_blocks import PEAllocation, PEBlockAllocator, PERequest, pack_requests, round_up_block

__version__ = "2.0.0"
