# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
import json

import pytest

from okestro_partition.__main__ import main, table


def run(tmp_path, capsys, command, cfg, *extra):
    f = tmp_path / "in.json"
    f.write_text(json.dumps(cfg), encoding="utf-8")
    assert main([command, str(f), *extra]) == 0
    return capsys.readouterr().out


LSU = {"overcommit": 1.35,
       "devices": [{"id": "gpu0", "kind": "gpu", "sm_count": 178, "memory_mib": 98304},
                   {"id": "npu0", "kind": "npu", "pe_count": 8, "memory_mib": 32768}],
       "requests": [{"workload": "job-a", "device": "gpu0", "lsu": 120}, {"workload": "job-b", "device": "gpu0", "lsu": 120},
                    {"workload": "job-c", "device": "gpu0", "lsu": 1}, {"workload": "npu-a", "device": "npu0", "lsu": 4}]}


def test_lsu_json_and_table(tmp_path, capsys):
    r = json.loads(run(tmp_path, capsys, "lsu", LSU, "--json"))
    assert r["extended_resources"] == {"gpu.lsu/gpu0": 240, "npu.lsu/npu0": 10}
    assert [a["workload"] for a in r["allocations"]] == ["job-a", "job-b", "npu-a"]
    assert r["errors"][0]["workload"] == "job-c" and "insufficient" in r["errors"][0]["error"]
    out = run(tmp_path, capsys, "lsu", LSU)
    assert "등록 LSU" in out and "job-a" in out and "거절: job-c" in out


def test_slice(tmp_path, capsys):
    cfg = {"capacity": 1.0, "overcommit": 1.2, "reserve_urgent": 0.2,
           "workloads": [{"name": "train", "priority": "background", "requested_share": 0.5, "kernel_ms": 2.0},
                         {"name": "serve", "priority": "normal", "requested_share": 0.4, "slo_ms": 50, "kernel_ms": 0.8,
                          "observed_latency_ms": 40},
                         {"name": "big", "priority": "normal", "requested_share": 0.5},
                         {"name": "alarm", "priority": "urgent", "requested_share": 0.3, "slo_ms": 20, "kernel_ms": 0.5,
                          "observed_latency_ms": 5}]}
    r = json.loads(run(tmp_path, capsys, "slice", cfg, "--json"))
    assert r["rejected"] == ["big"] and abs(sum(d["share"] for d in r["decisions"]) - 1.0) < 1e-6
    assert "거절: big" in run(tmp_path, capsys, "slice", cfg)


def test_pe_pack_and_online(tmp_path, capsys):
    reqs = [{"workload": "a", "pe": 4, "value": 3}, {"workload": "b", "pe": 4, "value": 2}, {"workload": "c", "pe": 2, "value": 2},
            {"workload": "d", "pe": 1, "value": 1}, {"workload": "e", "pe": 3, "value": 2.5}]
    r = json.loads(run(tmp_path, capsys, "pe", {"total_pe": 8, "requests": reqs}, "--json"))
    assert sorted(a["workload"] for a in r["placed"]) == ["a", "c", "d"] and r["value"] == 6.0 and r["free_pe"] == 1
    r = json.loads(run(tmp_path, capsys, "pe", {"total_pe": 8, "mode": "online", "requests": reqs}, "--json"))
    assert [a["workload"] for a in r["placed"]] == ["a", "b"] and r["left"] == ["c", "d", "e"]
    out = run(tmp_path, capsys, "pe", {"total_pe": 8, "requests": reqs[:2]})
    assert "배치도 [a a a a b b b b]" in out


def test_knee_pair_gives_strategy(tmp_path, capsys):
    rs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    cfg = {"workloads": {"serve": {"samples": [[r, 1 - (1 - r) ** 3] for r in rs], "slo_ms": 50},
                         "train": {"samples": [[r, min(1.0, 1.6 * r)] for r in rs]}}}
    r = json.loads(run(tmp_path, capsys, "knee", cfg, "--json"))
    assert set(r["knees"]) == {"serve", "train"} and r["strategy"]["strategy"] == "latency_first"
    single = json.loads(run(tmp_path, capsys, "knee", {"samples": cfg["workloads"]["serve"]["samples"]}, "--json"))
    assert "strategy" not in single and 0.3 <= single["knees"]["workload"]["ratio"] <= 0.6


def test_bad_input_is_reported(tmp_path, capsys):
    f = tmp_path / "bad.json"
    f.write_text("{not json", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["lsu", str(f)])
    f.write_text(json.dumps({"devices": [{"kind": "gpu"}]}), encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["lsu", str(f)])


def test_table_aligns_wide_characters():
    from okestro_partition.__main__ import _width
    lines = table(["워크로드", "값"], [["가", 1], ["abcdefghij", 22]]).splitlines()
    # 둘째 열은 한글(폭 2)이 섞여도 같은 화면 위치에서 시작한다
    starts = [_width(lines[0][:lines[0].index("값")]), _width(lines[2][:lines[2].index("1")]), _width(lines[3][:lines[3].index("22")])]
    assert len(set(starts)) == 1 and starts[0] == 12


def test_slice_latency_samples_are_smoothed(tmp_path, capsys):
    base = {"name": "serve", "priority": "normal", "requested_share": 0.8, "slo_ms": 50, "kernel_ms": 0.5}
    raw = json.loads(run(tmp_path, capsys, "slice", {"latency_alpha": 1.0, "workloads": [dict(base, latency_samples=[10, 45])]}, "--json"))
    smooth = json.loads(run(tmp_path, capsys, "slice", {"latency_alpha": 0.2, "workloads": [dict(base, latency_samples=[10, 45])]}, "--json"))
    # 평활 없이는 마지막 45ms 로 여유 10% → 짧은 슬라이스, 평활하면 17ms 로 여유 66%
    assert raw["decisions"][0]["reason"] == "slo margin 10%" and smooth["decisions"][0]["reason"] == "slo margin 66%"
    assert smooth["decisions"][0]["slice_ms"] > raw["decisions"][0]["slice_ms"]


def test_knee_auto_reports_hyperparameters(tmp_path, capsys):
    rs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    r = json.loads(run(tmp_path, capsys, "knee", {"auto": True, "samples": [[x, 900 * (1 - (1 - x) ** 3)] for x in rs]}, "--json"))
    h = r["knees"]["workload"]["hyper"]
    assert set(h) == {"length", "noise", "scale"} and h["scale"] > 100


def test_lsu_manifest_output(tmp_path, capsys):
    out = run(tmp_path, capsys, "lsu", LSU, "--manifest")
    docs = out.split("\n---\n")
    assert len(docs) == 4                              # 노드 패치 1 + 할당 3 (거절된 job-c 제외)
    assert 'gpu.lsu/gpu0: "240"' in docs[0] and "name: job-a" in docs[1]
    m = json.loads(run(tmp_path, capsys, "lsu", LSU, "--manifest", "--json", "--domain", "example.com"))
    assert m["node_status_patch"]["status"]["capacity"]["example.com/gpu-lsu-gpu0"] == "240"
    assert [c["name"] for c in m["containers"]] == ["job-a", "job-b", "npu-a"]
    f = tmp_path / "in.json"
    with pytest.raises(SystemExit):
        main(["slice", str(f), "--manifest"])
    with pytest.raises(SystemExit):
        main(["lsu", str(f), "--manifest", "--domain", "Bad_Domain"])


@pytest.mark.parametrize("device, message", [
    ({"id": "gpu0", "kind": "gpu", "sm_count": 10}, "장치 이름 중복: gpu0 (devices[0]에서 이미 사용)"),
    ({"id": "x", "kind": "fpga"}, "unknown device kind: fpga"),
    ({"id": "gpu1", "kind": "gpu", "sm_count": 0}, "sm_count must be > 0 (got 0)"),
    ({"id": "gpu1", "kind": "gpu", "sm_count": "many"}, "many"),
    ({"kind": "gpu", "sm_count": 10}, "필수 키 없음: id"),
    ("gpu1", "devices[1]"),
])
def test_lsu_device_error_reports_position(tmp_path, capsys, device, message):
    f = tmp_path / "in.json"
    f.write_text(json.dumps({"devices": [{"id": "gpu0", "kind": "gpu", "sm_count": 178}, device]}), encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["lsu", str(f)])
    err = capsys.readouterr().err
    assert "devices[1]: " in err and message in err
