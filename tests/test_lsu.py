# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
import pytest

from okestro_partition import DeviceSpec, LSURegistry, lsu_of_device


def gpu(device_id="gpu0", sm=178, mem=98304):
    return DeviceSpec(device_id, "gpu", sm_count=sm, memory_mib=mem)


def npu(device_id="npu0", pe=8, mem=32768):
    return DeviceSpec(device_id, "npu", pe_count=pe, memory_mib=mem)


def test_physical_lsu_by_kind():
    assert lsu_of_device(gpu()) == 178
    assert lsu_of_device(npu()) == 8
    assert lsu_of_device(DeviceSpec("g", "gpu", sm_count=10, lsu_per_sm=2.5)) == 25
    with pytest.raises(ValueError):
        lsu_of_device(DeviceSpec("x", "fpga"))


def test_overcommit_registration_and_extended_resources():
    reg = LSURegistry(overcommit=1.35)
    assert reg.register(gpu()) == 240          # floor(178 × 1.35)
    assert reg.register(npu()) == 10           # floor(8 × 1.35)
    assert reg.extended_resources() == {"gpu.lsu/gpu0": 240, "npu.lsu/npu0": 10}
    with pytest.raises(ValueError):
        LSURegistry(overcommit=0.9)


def test_two_half_requests_share_one_gpu():
    reg = LSURegistry(overcommit=1.35)
    reg.register(gpu())
    a = reg.allocate("job-a", "gpu0", 120)
    reg.allocate("job-b", "gpu0", 120)
    assert a.share == 0.5 and a.sm_limit == 89 and a.mps_percent == 50
    assert a.memory_mib == 49152
    assert a.env == {"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "50", "OKR_SM_LIMIT": "89",
                     "OKR_MEM_LIMIT_MIB": "49152", "OKR_LSU": "120"}
    assert reg.free_lsu("gpu0") == 0
    with pytest.raises(ValueError):
        reg.allocate("job-c", "gpu0", 1)


def test_npu_allocation_env():
    reg = LSURegistry(overcommit=1.35)
    reg.register(npu())
    n = reg.allocate("npu-a", "npu0", 4)
    assert n.pe_count == 3 and n.memory_mib == 13107
    assert n.env == {"OKR_NPU_PE": "3", "OKR_MEM_LIMIT_MIB": "13107", "OKR_LSU": "4"}


def test_release_and_duplicate():
    reg = LSURegistry()
    reg.register(gpu())
    reg.allocate("job", "gpu0", 50)
    with pytest.raises(ValueError):
        reg.allocate("job", "gpu0", 10)
    assert reg.release("job").lsu == 50 and reg.free_lsu("gpu0") == 178
    assert reg.release("job") is None


def test_out_of_range_request():
    reg = LSURegistry()
    reg.register(gpu())
    with pytest.raises(ValueError):
        reg.compute("w", "gpu0", 0)
    with pytest.raises(ValueError):
        reg.compute("w", "gpu0", 179)


def test_summary():
    reg = LSURegistry(overcommit=1.35)
    reg.register(gpu())
    reg.allocate("b", "gpu0", 30)
    reg.allocate("a", "gpu0", 10)
    s = reg.summary("gpu0")
    assert s == {"device": "gpu0", "kind": "gpu", "physical_lsu": 178, "registered_lsu": 240, "used_lsu": 40,
                 "free_lsu": 200, "overcommit": 1.35, "workloads": ["a", "b"]}


def test_raising_overcommit_recomputes_against_current_registration():
    reg = LSURegistry(overcommit=1.0)
    reg.register(gpu())
    reg.allocate("a", "gpu0", 120)                  # 120 / 178 = 0.674
    reg.set_overcommit(1.35)                        # 등록 240: a 는 0.5로 재산출
    assert reg.allocations["a"].share == 0.5 and reg.free_lsu("gpu0") == 120
    reg.allocate("b", "gpu0", 120)
    out = reg.rebalance("gpu0")
    # 저장된 비율 합이 아니라 요청 LSU 합(240)과 등록 LSU(240)를 비교하므로 축소하지 않는다
    assert [x.share for x in out] == [0.5, 0.5] and [x.sm_limit for x in out] == [89, 89]


def test_lowering_overcommit_scales_down_and_blocks_new_allocations():
    reg = LSURegistry(overcommit=1.35)
    reg.register(gpu())
    reg.allocate("a", "gpu0", 120)
    reg.allocate("b", "gpu0", 120)
    out = reg.set_overcommit(1.0)["gpu0"]           # 등록 178 < 요청 240
    assert sum(x.share for x in out) <= 1.0 and [x.lsu for x in out] == [120, 120]
    assert [x.share for x in out] == [0.5, 0.5] and [x.env["OKR_LSU"] for x in out] == ["89", "89"]
    assert reg.free_lsu("gpu0") == 178 - 240
    with pytest.raises(ValueError):
        reg.allocate("c", "gpu0", 1)
    reg.release("b")
    assert reg.set_overcommit(1.35)["gpu0"][0].share == 0.5
    with pytest.raises(ValueError):
        reg.set_overcommit(0.5)


@pytest.mark.parametrize("spec, message", [
    (DeviceSpec("x", "fpga"), "unknown device kind: fpga"),
    (DeviceSpec("g", "gpu", pe_count=8), "sm_count must be > 0"),
    (DeviceSpec("g", "gpu", sm_count=-1), "sm_count must be > 0"),
    (DeviceSpec("n", "npu", sm_count=178), "pe_count must be > 0"),
    (DeviceSpec("g", "gpu", sm_count=10, lsu_per_sm=0.0), "lsu_per_sm must be a finite number > 0"),
    (DeviceSpec("n", "npu", pe_count=8, lsu_per_pe=float("nan")), "lsu_per_pe must be a finite number > 0"),
    (DeviceSpec("g", "gpu", sm_count=10, memory_mib=-1), "memory_mib must be >= 0"),
    (DeviceSpec("n", "npu", pe_count=1, lsu_per_pe=0.5), "physical LSU is 0"),
])
def test_register_rejects_invalid_spec(spec, message):
    reg = LSURegistry()
    with pytest.raises(ValueError, match=message):
        reg.register(spec)
    assert reg.devices == {} and reg.registered == {}


def test_register_accepts_minimal_spec_and_reregistration():
    reg = LSURegistry()
    assert reg.register(DeviceSpec("n", "npu", pe_count=1)) == 1     # 메모리 용량 미지정 허용
    assert reg.register(DeviceSpec("n", "npu", pe_count=2)) == 2     # 같은 장치의 사양 갱신
