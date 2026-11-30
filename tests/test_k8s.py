# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
import pytest

from okestro_partition import DeviceSpec, LSURegistry
from okestro_partition.k8s import container_fragment, node_status_patch, resource_name, to_yaml


def registry():
    reg = LSURegistry(overcommit=1.35)
    reg.register(DeviceSpec("gpu0", "gpu", sm_count=178, memory_mib=98304))
    reg.register(DeviceSpec("npu0", "npu", pe_count=8, memory_mib=32768))
    return reg


def test_resource_names_and_validation():
    assert resource_name("gpu", "gpu0") == "gpu.lsu/gpu0"
    assert resource_name("npu", "npu0", domain="example.com") == "example.com/npu-lsu-npu0"
    for bad in [("gpu", "gpu/0", None), ("gpu", "gpu0", "Example.com"), ("gpu", "gpu0", "kubernetes.io"),
                ("gpu", "x" * 64, None), ("gpu", "-gpu0", None)]:
        with pytest.raises(ValueError):
            resource_name(*bad)


def test_node_status_patch_matches_registration():
    reg = registry()
    p = node_status_patch(reg)
    assert p == {"status": {"capacity": {"gpu.lsu/gpu0": "240", "npu.lsu/npu0": "10"},
                            "allocatable": {"gpu.lsu/gpu0": "240", "npu.lsu/npu0": "10"}}}
    assert set(p["status"]["capacity"]) == set(reg.extended_resources())
    assert node_status_patch(reg, ["npu0"], domain="example.com")["status"]["capacity"] == {"example.com/npu-lsu-npu0": "10"}


def test_container_fragment():
    reg = registry()
    a = reg.allocate("serve-a", "gpu0", 120)
    c = container_fragment(reg, a)
    assert c["name"] == "serve-a"
    assert c["resources"] == {"limits": {"gpu.lsu/gpu0": "120"}, "requests": {"gpu.lsu/gpu0": "120"}}
    assert {"name": "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "value": "50"} in c["env"]
    assert [e["name"] for e in c["env"]] == sorted(e["name"] for e in c["env"])


def test_to_yaml():
    doc = {"name": "serve-a", "resources": {"limits": {"gpu.lsu/gpu0": "120"}},
           "env": [{"name": "OKR_LSU", "value": "120"}], "flags": [True, None, 1.5, "yes", "가속기"], "empty": {}, "none": []}
    assert to_yaml(doc) == "\n".join([
        "name: serve-a",
        "resources:",
        "  limits:",
        '    gpu.lsu/gpu0: "120"',
        "env:",
        "  - name: OKR_LSU",
        '    value: "120"',
        "flags:",
        "  - true",
        "  - null",
        "  - 1.5",
        '  - "yes"',
        '  - "가속기"',
        "empty: {}",
        "none: []",
    ])
