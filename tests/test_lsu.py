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
