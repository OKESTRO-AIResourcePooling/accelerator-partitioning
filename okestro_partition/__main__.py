# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""명령행 도구: JSON 입력으로 LSU 할당·타임 슬라이스·PE 블록 배치·Knee 추정을 계산한다.

  python -m okestro_partition lsu   입력.json   장치 등록(오버커밋)과 LSU 요청 → 할당량·실행 환경
  python -m okestro_partition slice 입력.json   워크로드 어드미션 → 시간 비율·타임 슬라이스
  python -m okestro_partition pe    입력.json   NPU PE 요청 → 블록 배치·단편화 지수
  python -m okestro_partition knee  입력.json   SM 비율별 표본 → Knee 추정(두 워크로드면 공유 전략까지)

입력 파일 자리에 '-'를 주면 표준 입력에서 읽는다. 기본 출력은 표, --json 이면 JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from dataclasses import asdict
from typing import Dict, List, Sequence

from . import k8s
from .admission import AdmissionController, Priority, WorkloadProfile
from .knee import choose_strategy, estimate_knee
from .lsu import DeviceSpec, LSURegistry
from .pe_blocks import PEBlockAllocator, PERequest, pack_requests


# --------------------------------------------------------------------------- 출력
def _width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in s)


def table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    cells = [[str(h) for h in headers]] + [["" if c is None else str(c) for c in r] for r in rows]
    widths = [max(_width(r[i]) for r in cells) for i in range(len(headers))]
    lines = []
    for n, r in enumerate(cells):
        lines.append("  ".join(c + " " * (widths[i] - _width(c)) for i, c in enumerate(r)).rstrip())
        if n == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def _load(path: str) -> dict:
    if path == "-":
        return json.load(sys.stdin)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- 계산
def _device_spec(d: dict) -> DeviceSpec:
    return DeviceSpec(d["id"], d["kind"], sm_count=int(d.get("sm_count", 0)), memory_mib=int(d.get("memory_mib", 0)),
                      pe_count=int(d.get("pe_count", 0)), lsu_per_sm=float(d.get("lsu_per_sm", 1.0)),
                      lsu_per_pe=float(d.get("lsu_per_pe", 1.0)))


def build_lsu(cfg: dict):
    """입력으로 LSURegistry 를 만들고 요청을 차례로 할당한다. (registry, 할당 목록, 거절 목록).

    장치 사양이 잘못되었거나 장치 이름이 겹치면 devices 안의 위치(0부터)를 담은 ValueError 를 낸다.
    """
    reg = LSURegistry(overcommit=float(cfg.get("overcommit", 1.0)))
    position: Dict[str, int] = {}
    for i, d in enumerate(cfg.get("devices", [])):
        try:
            spec = _device_spec(d)
            if spec.device_id in position:
                raise ValueError(f"장치 이름 중복: {spec.device_id} (devices[{position[spec.device_id]}]에서 이미 사용)")
            reg.register(spec)
        except KeyError as e:
            raise ValueError(f"devices[{i}]: 필수 키 없음: {e.args[0]}") from e
        except (ValueError, TypeError, AttributeError, OverflowError) as e:
            raise ValueError(f"devices[{i}]: {e}") from e
        position[spec.device_id] = i
    allocations, errors = [], []
    for r in cfg.get("requests", []):
        try:
            allocations.append(reg.allocate(r["workload"], r["device"], int(r["lsu"])))
        except (KeyError, ValueError) as e:
            errors.append({"workload": r.get("workload"), "error": str(e).strip("'")})
    return reg, allocations, errors


def run_lsu(cfg: dict) -> dict:
    reg, allocations, errors = build_lsu(cfg)
    return {"overcommit": reg.overcommit, "extended_resources": reg.extended_resources(),
            "devices": [reg.summary(d) for d in reg.devices], "allocations": [asdict(a) for a in allocations], "errors": errors}


def lsu_manifests(cfg: dict, domain: str | None = None) -> dict:
    """노드 status 병합 패치와 할당마다의 컨테이너 명세 조각."""
    reg, allocations, _ = build_lsu(cfg)
    return {"node_status_patch": k8s.node_status_patch(reg, domain=domain),
            "containers": [k8s.container_fragment(reg, a, domain=domain) for a in allocations]}


def show_manifests(m: dict) -> str:
    docs = ["# 노드 확장 리소스 광고: kubectl patch node <노드> --subresource=status --type=merge -p '<아래 내용(JSON)>'\n"
            + k8s.to_yaml(m["node_status_patch"])]
    docs += [f"# 컨테이너 명세 조각: {c['name']} (파드 spec.containers[] 항목에 합친다)\n" + k8s.to_yaml(c) for c in m["containers"]]
    return "\n---\n".join(docs)


def _priority(v) -> Priority:
    if isinstance(v, int):
        return Priority(v)
    return Priority[str(v).upper()]


def run_slice(cfg: dict) -> dict:
    ac = AdmissionController(capacity=float(cfg.get("capacity", 1.0)), overcommit=float(cfg.get("overcommit", 1.0)),
                             reserve_urgent=float(cfg.get("reserve_urgent", 0.2)), latency_alpha=float(cfg.get("latency_alpha", 0.3)))
    for w in cfg.get("workloads", []):
        ok = ac.admit(WorkloadProfile(w["name"], _priority(w.get("priority", "normal")), float(w.get("requested_share", 0.25)),
                                      None if w.get("slo_ms") is None else float(w["slo_ms"]), float(w.get("kernel_ms", 1.0)),
                                      float(w.get("observed_latency_ms", 0.0))))
        for x in (w.get("latency_samples") or []) if ok else []:    # 관측 지연 기록 → EWMA 평활
            ac.observe(w["name"], float(x))
    decisions = ac.decide(float(cfg.get("period_ms", 10.0)))
    return {**ac.snapshot(), "decisions": [asdict(d) for d in decisions]}


def run_pe(cfg: dict) -> dict:
    total = int(cfg.get("total_pe", 8))
    reqs = [PERequest(r["workload"], int(r["pe"]), float(r.get("value", 1.0))) for r in cfg.get("requests", [])]
    if cfg.get("mode", "pack") == "online":
        pa = PEBlockAllocator(total)
        placed, left = [], []
        for r in reqs:
            a = pa.allocate(r.workload, r.pe)
            (placed.append(a) if a else left.append(r.workload))
    else:
        placed, left = pack_requests(reqs, total)
        pa = PEBlockAllocator(total)
        for a in sorted(placed, key=lambda a: -a.size):      # 배치도·단편화 계산용 재현
            pa.allocate(a.workload, a.size)
        placed = [pa.allocs[a.workload] for a in placed]
    return {"total_pe": total, "mode": cfg.get("mode", "pack"), "placed": [asdict(a) for a in placed], "left": left,
            "free_pe": pa.free_pe(), "fragmentation": pa.fragmentation(), "layout": pa.layout(),
            "value": round(sum(r.value for r in reqs if r.workload not in left), 6)}


def run_knee(cfg: dict) -> dict:
    kw = {k: cfg[k] for k in ("length", "noise", "auto") if k in cfg}
    if "samples" in cfg:
        ws = {cfg.get("name", "workload"): {"samples": cfg["samples"]}}
    else:
        ws = cfg.get("workloads", {})
    out: Dict[str, object] = {"knees": {}}
    knees = {}
    for name, w in ws.items():
        k = estimate_knee([(float(r), float(v)) for r, v in w["samples"]], **kw)
        knees[name] = k
        out["knees"][name] = {"ratio": k.ratio, "value": k.value, "plateau": k.plateau, "gain_beyond": k.gain_beyond,
                              "uncertainty": k.uncertainty, "hyper": k.hyper}
    if len(ws) == 2:
        (a, wa), (b, wb) = ws.items()
        c = choose_strategy(a, knees[a], b, knees[b], slo_a=wa.get("slo_ms"), slo_b=wb.get("slo_ms"),
                            kind_a=wa.get("kind", "compute"), kind_b=wb.get("kind", "compute"))
        out["strategy"] = asdict(c)
    return out


# --------------------------------------------------------------------------- 표 출력
def show_lsu(r: dict) -> str:
    dev = table(["장치", "종류", "물리 LSU", "등록 LSU", "사용", "가용", "워크로드"],
                [[d["device"], d["kind"], d["physical_lsu"], d["registered_lsu"], d["used_lsu"], d["free_lsu"], ",".join(d["workloads"])]
                 for d in r["devices"]])
    alloc = table(["워크로드", "장치", "LSU", "실제 비율", "SM 상한", "MPS %", "메모리 MiB", "PE"],
                  [[a["workload"], a["device_id"], a["lsu"], a["share"], a["sm_limit"] or "-", a["mps_percent"] or "-", a["memory_mib"],
                    a["pe_count"] or "-"] for a in r["allocations"]])
    parts = [f"오버커밋 배율 {r['overcommit']}", dev, "", alloc]
    parts += [f"거절: {e['error']}" for e in r["errors"]]
    return "\n".join(parts)


def show_slice(r: dict) -> str:
    t = table(["워크로드", "시간 비율", "슬라이스 ms", "주기당 ms", "사유"],
              [[d["name"], d["share"], d["slice_ms"], d["budget_ms"], d["reason"]] for d in r["decisions"]])
    tail = f"거절: {', '.join(r['rejected'])}" if r["rejected"] else "거절 없음"
    return f"{t}\n요청 합 {r['requested_total']} (용량 {r['capacity']} × 오버커밋 {r['overcommit']}), {tail}"


def show_pe(r: dict) -> str:
    t = table(["워크로드", "오프셋", "블록 크기"], [[a["workload"], a["offset"], a["size"]] for a in r["placed"]])
    return "\n".join([t, f"배치도 [{' '.join(r['layout'])}]",
                      f"빈 PE {r['free_pe']}/{r['total_pe']}, 단편화 지수 {r['fragmentation']}, 수용 가치 {r['value']}",
                      f"수용하지 못한 요청: {', '.join(r['left']) if r['left'] else '없음'}"])


def show_knee(r: dict) -> str:
    t = table(["워크로드", "Knee 비율", "Knee 값", "최대 비율 값", "추가 이득", "표준편차"],
              [[n, k["ratio"], k["value"], k["plateau"], f"{k['gain_beyond']:.1%}", k["uncertainty"]] for n, k in r["knees"].items()])
    if "strategy" in r:
        s = r["strategy"]
        t += f"\n공유 전략 {s['strategy']}: " + ", ".join(f"{n} {v:.0%}" for n, v in s["shares"].items()) + f" ({s['reason']})"
    return t


COMMANDS = {"lsu": (run_lsu, show_lsu), "slice": (run_slice, show_slice), "pe": (run_pe, show_pe), "knee": (run_knee, show_knee)}


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="okestro-partition", description="AI반도체 시간·공간 분할 계산 도구")
    p.add_argument("command", choices=sorted(COMMANDS), help="lsu | slice | pe | knee")
    p.add_argument("input", help="입력 JSON 파일 ('-' 는 표준 입력)")
    p.add_argument("--json", action="store_true", help="JSON으로 출력")
    p.add_argument("--manifest", action="store_true", help="lsu: Kubernetes 매니페스트 조각(YAML, --json 이면 JSON)으로 출력")
    p.add_argument("--domain", help="lsu --manifest: 확장 리소스 이름 접두 도메인 (예: example.com)")
    a = p.parse_args(argv)
    if a.manifest and a.command != "lsu":
        p.error("--manifest 는 lsu 명령에만 쓸 수 있음")
    try:
        cfg = _load(a.input)
    except (OSError, json.JSONDecodeError) as e:
        p.error(f"입력을 읽을 수 없음: {e}")
    run, show = COMMANDS[a.command]
    try:
        if a.manifest:
            m = lsu_manifests(cfg, a.domain)
            print(json.dumps(m, ensure_ascii=False, indent=2) if a.json else show_manifests(m))
            return 0
        result = run(cfg)
    except (KeyError, ValueError, TypeError) as e:
        p.error(f"입력 형식 오류: {e}")
    print(json.dumps(result, ensure_ascii=False, indent=2) if a.json else show(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
