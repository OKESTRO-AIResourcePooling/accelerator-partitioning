# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""LSU 등록·할당 결과를 Kubernetes 매니페스트 조각으로 내보낸다.

  node_status_patch     노드 확장 리소스(capacity·allocatable) 병합 패치
                        kubectl patch node <노드> --subresource=status --type=merge -p "$(...)"
  container_fragment    컨테이너 resources.limits·requests 와 env (파드 명세의 containers[] 항목에 합친다)
  to_yaml               표준 라이브러리만으로 쓰는 간단한 YAML 출력 (사전·목록·문자열·수·참거짓)

확장 리소스 이름은 기본으로 LSURegistry.extended_resources() 와 같은 `<종류>.lsu/<장치>` 형식이고,
domain 을 주면 `<domain>/<종류>-lsu-<장치>` 형식이다. 이름이 Kubernetes 규칙에 맞지 않으면 ValueError.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

from .lsu import LSUAllocation, LSURegistry

_DNS_SUBDOMAIN = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*$")
_NAME = re.compile(r"^[A-Za-z0-9]([-A-Za-z0-9_.]*[A-Za-z0-9])?$")


def resource_name(kind: str, device_id: str, domain: Optional[str] = None) -> str:
    """확장 리소스 이름. 접두(도메인) 253자·이름 63자 이내, kubernetes.io 계열 접두는 쓸 수 없다."""
    prefix, name = (domain, f"{kind}-lsu-{device_id}") if domain else (f"{kind}.lsu", device_id)
    if not (len(prefix) <= 253 and _DNS_SUBDOMAIN.match(prefix)) or prefix.endswith("kubernetes.io"):
        raise ValueError(f"invalid extended resource prefix: {prefix!r}")
    if not (len(name) <= 63 and _NAME.match(name)):
        raise ValueError(f"invalid extended resource name: {name!r}")
    return f"{prefix}/{name}"


def node_status_patch(reg: LSURegistry, device_ids: Optional[List[str]] = None, domain: Optional[str] = None) -> Dict[str, object]:
    """장치들의 등록 LSU를 노드 확장 리소스로 광고하는 status 병합 패치."""
    ids = list(reg.devices) if device_ids is None else device_ids
    res = {resource_name(reg.devices[d].kind, d, domain): str(reg.registered[d]) for d in ids}
    return {"status": {"capacity": dict(res), "allocatable": dict(res)}}


def container_fragment(reg: LSURegistry, alloc: LSUAllocation, name: Optional[str] = None,
                       domain: Optional[str] = None) -> Dict[str, object]:
    """할당 하나를 컨테이너 명세 조각으로: 확장 리소스 요청(=상한)과 실행 환경 변수."""
    rname = resource_name(reg.devices[alloc.device_id].kind, alloc.device_id, domain)
    qty = str(alloc.lsu)
    return {"name": name or alloc.workload,
            "resources": {"limits": {rname: qty}, "requests": {rname: qty}},
            "env": [{"name": k, "value": v} for k, v in sorted(alloc.env.items())]}


# --------------------------------------------------------------------------- YAML
_PLAIN = re.compile(r"^[A-Za-z_][A-Za-z0-9_./-]*$")
_RESERVED = {"true", "false", "yes", "no", "on", "off", "null", "y", "n", "~"}


def _scalar(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return json.dumps(v)
    s = str(v)
    if _PLAIN.match(s) and s.lower() not in _RESERVED:
        return s
    return json.dumps(s, ensure_ascii=False)        # JSON 문자열은 YAML 큰따옴표 문자열로도 유효하다


def to_yaml(obj, indent: int = 0) -> str:
    """사전·목록·스칼라를 블록 형식 YAML 문자열로."""
    pad = " " * indent
    lines: List[str] = []
    if isinstance(obj, dict):
        if not obj:
            return pad + "{}"
        for k, v in obj.items():
            key = _scalar(str(k))
            if isinstance(v, (dict, list)) and v:
                lines.append(f"{pad}{key}:")
                lines.append(to_yaml(v, indent + 2))
            else:
                lines.append(f"{pad}{key}: {_scalar(v) if not isinstance(v, (dict, list)) else ('{}' if isinstance(v, dict) else '[]')}")
    elif isinstance(obj, list):
        if not obj:
            return pad + "[]"
        for v in obj:
            if isinstance(v, (dict, list)) and v:
                body = to_yaml(v, indent + 2).splitlines()
                lines.append(f"{pad}- {body[0].lstrip()}")
                lines.extend(body[1:])
            else:
                lines.append(f"{pad}- {_scalar(v) if not isinstance(v, (dict, list)) else ('{}' if isinstance(v, dict) else '[]')}")
    else:
        lines.append(pad + _scalar(obj))
    return "\n".join(lines)
