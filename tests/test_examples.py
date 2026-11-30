# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""examples/ 의 입력이 README에 적은 결과를 내는지 확인한다."""
import json
import pathlib

import pytest

from okestro_partition.__main__ import COMMANDS

EX = pathlib.Path(__file__).resolve().parent.parent / "examples"


def result(command, name):
    return COMMANDS[command][0](json.loads((EX / name).read_text(encoding="utf-8")))


def test_lsu_example():
    r = result("lsu", "lsu_gpu_npu.json")
    gpu = next(d for d in r["devices"] if d["device"] == "gpu0")
    assert (gpu["physical_lsu"], gpu["registered_lsu"], gpu["free_lsu"]) == (178, 240, 0)
    serve = [a for a in r["allocations"] if a["workload"].startswith("serve")]
    assert [(a["share"], a["sm_limit"], a["mps_percent"]) for a in serve] == [(0.5, 89, 50)] * 2
    assert [e["workload"] for e in r["errors"]] == ["batch-c"]


def test_slice_example():
    r = result("slice", "slice_mixed.json")
    d = {x["name"]: x for x in r["decisions"]}
    assert r["rejected"] == ["batch"] and d["alert"]["share"] == pytest.approx(0.3)
    assert sum(x["share"] for x in d.values()) == pytest.approx(1.0)


def test_pe_example():
    r = result("pe", "pe_npu8.json")
    assert [(a["workload"], a["offset"], a["size"]) for a in r["placed"]] == [("serve", 0, 4), ("train", 4, 4)]
    assert r["left"] == ["probe"] and r["fragmentation"] == 0.0


def test_knee_example():
    r = result("knee", "knee_pair.json")
    assert 0.4 <= r["knees"]["serve"]["ratio"] <= 0.55 and 0.55 <= r["knees"]["train"]["ratio"] <= 0.7
    assert r["strategy"]["strategy"] == "latency_first"
