# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""논리 자원 단위(LSU) 환산 및 오버커밋 자원 등록·할당량 산출 모듈.

GPU·NPU처럼 구조가 다른 AI반도체를 하나의 논리 자원 단위(LSU, Logical Sharing Unit)로 환산해 클러스터
스케줄러(Kubernetes 확장 리소스)에 등록하고, 워크로드가 요청한 LSU 수에 비례해 SM 사용 상한·메모리 할당량·
MPS 비율·NPU PE 수를 자동 산출한다. Overcommit 배율을 적용하면 등록 LSU가 물리 LSU보다 커지며, 그때는
모든 할당의 실제 비율을 같은 배율로 축소해 합이 100%를 넘지 않게 유지한다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class DeviceSpec:
    """장치 하나의 물리 사양."""
    device_id: str
    kind: str                 # gpu | npu
    sm_count: int = 0         # GPU 스트리밍 멀티프로세서 수 (NPU는 0)
    memory_mib: int = 0
    pe_count: int = 0         # NPU 처리 요소(PE) 수 (GPU는 0)
    lsu_per_sm: float = 1.0   # SM 1개당 LSU (GPU)
    lsu_per_pe: float = 1.0   # PE 1개당 LSU (NPU)


def lsu_of_device(spec: DeviceSpec) -> int:
    """물리 LSU: GPU는 SM 수 × 계수, NPU는 PE 수 × 계수 (내림)."""
    if spec.kind == "gpu":
        return int(math.floor(spec.sm_count * spec.lsu_per_sm))
    if spec.kind == "npu":
        return int(math.floor(spec.pe_count * spec.lsu_per_pe))
    raise ValueError(f"unknown device kind: {spec.kind}")


@dataclass
class LSUAllocation:
    workload: str
    device_id: str
    lsu: int                      # 요청 LSU
    share: float                  # 물리 자원 대비 실제 비율 (0~1, 오버커밋 시 축소)
    sm_limit: int = 0             # GPU: 사용 가능한 SM 상한
    mps_percent: int = 0          # GPU: MPS 활성 스레드 비율(%)
    memory_mib: int = 0           # 메모리 할당량
    pe_count: int = 0             # NPU: 할당 PE 수
    env: Dict[str, str] = field(default_factory=dict)  # 컨테이너에 주입할 실행 환경


class LSURegistry:
    """장치별 등록 LSU(오버커밋 포함)와 할당 상태를 관리한다."""

    def __init__(self, overcommit: float = 1.0):
        if overcommit < 1.0:
            raise ValueError("overcommit must be >= 1.0")
        self.overcommit = overcommit
        self.devices: Dict[str, DeviceSpec] = {}
        self.registered: Dict[str, int] = {}          # device → 등록 LSU
        self.allocations: Dict[str, LSUAllocation] = {}  # workload → 할당

    # ----------------------------------------------------------------- 등록
    def register(self, spec: DeviceSpec) -> int:
        phys = lsu_of_device(spec)
        reg = int(math.floor(phys * self.overcommit))
        self.devices[spec.device_id] = spec
        self.registered[spec.device_id] = reg
        return reg

    def physical_lsu(self, device_id: str) -> int:
        return lsu_of_device(self.devices[device_id])

    def used_lsu(self, device_id: str) -> int:
        return sum(a.lsu for a in self.allocations.values() if a.device_id == device_id)

    def free_lsu(self, device_id: str) -> int:
        return self.registered[device_id] - self.used_lsu(device_id)

    def extended_resources(self) -> Dict[str, int]:
        """스케줄러에 광고할 확장 리소스 {"<kind>.lsu/<device>": 등록 LSU}."""
        return {f"{self.devices[d].kind}.lsu/{d}": n for d, n in self.registered.items()}

    # ----------------------------------------------------------------- 할당량 산출
    def _share(self, device_id: str, lsu: int) -> float:
        """요청 LSU → 실제 비율. 등록 LSU 기준 비율이므로 오버커밋 배율만큼 자동 축소된다."""
        return lsu / self.registered[device_id]

    def compute(self, workload: str, device_id: str, lsu: int) -> LSUAllocation:
        spec = self.devices[device_id]
        if lsu <= 0 or lsu > self.registered[device_id]:
            raise ValueError(f"{workload}: LSU {lsu} out of range 1..{self.registered[device_id]}")
        share = self._share(device_id, lsu)
        a = LSUAllocation(workload, device_id, lsu, round(share, 6))
        if spec.kind == "gpu":
            a.sm_limit = max(1, int(math.floor(spec.sm_count * share)))
            a.mps_percent = max(1, int(round(share * 100)))
            a.memory_mib = int(math.floor(spec.memory_mib * share))
            a.env = {"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(a.mps_percent),
                     "OKR_SM_LIMIT": str(a.sm_limit), "OKR_MEM_LIMIT_MIB": str(a.memory_mib),
                     "OKR_LSU": str(lsu)}
        else:
            a.pe_count = max(1, int(math.floor(spec.pe_count * share)))
            a.memory_mib = int(math.floor(spec.memory_mib * share))
            a.env = {"OKR_NPU_PE": str(a.pe_count), "OKR_MEM_LIMIT_MIB": str(a.memory_mib), "OKR_LSU": str(lsu)}
        return a

    def allocate(self, workload: str, device_id: str, lsu: int) -> LSUAllocation:
        if workload in self.allocations:
            raise ValueError(f"{workload}: already allocated")
        if lsu > self.free_lsu(device_id):
            raise ValueError(f"{workload}: insufficient LSU on {device_id} (free {self.free_lsu(device_id)}, need {lsu})")
        a = self.compute(workload, device_id, lsu)
        self.allocations[workload] = a
        return a

    def release(self, workload: str) -> Optional[LSUAllocation]:
        """작업 종료 시 LSU 회수 → 재등록(잔량 갱신)."""
        return self.allocations.pop(workload, None)

    def rebalance(self, device_id: str) -> List[LSUAllocation]:
        """오버커밋으로 실제 비율 합이 1을 넘을 때 같은 배율로 축소해 재산출한다 (물리 합 ≤ 100%)."""
        allocs = [a for a in self.allocations.values() if a.device_id == device_id]
        total = sum(a.share for a in allocs)
        if total <= 1.0:
            return allocs
        scale = 1.0 / total
        out = []
        for a in allocs:
            scaled = int(math.floor(a.lsu * scale)) or 1
            n = self.compute(a.workload, device_id, scaled)
            n.lsu = a.lsu  # 요청 LSU는 유지, 실제 비율만 축소
            self.allocations[a.workload] = n
            out.append(n)
        return out

    def summary(self, device_id: str) -> Dict[str, object]:
        return {"device": device_id, "kind": self.devices[device_id].kind, "physical_lsu": self.physical_lsu(device_id),
                "registered_lsu": self.registered[device_id], "used_lsu": self.used_lsu(device_id),
                "free_lsu": self.free_lsu(device_id), "overcommit": self.overcommit,
                "workloads": sorted(a.workload for a in self.allocations.values() if a.device_id == device_id)}
