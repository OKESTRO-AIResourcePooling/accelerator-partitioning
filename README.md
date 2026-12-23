# accelerator-partitioning

이종 AI반도체(GPU·NPU) 하나를 여러 워크로드가 나눠 쓰도록 **자원 단위를 환산하고 시간·공간 분할량을 산정**하는 모듈입니다.

[![CI](https://github.com/OKESTRO-AIResourcePooling/accelerator-partitioning/actions/workflows/ci.yml/badge.svg)](https://github.com/OKESTRO-AIResourcePooling/accelerator-partitioning/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-LGPL--3.0-blue.svg)](COPYING.LESSER)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)

## 과제에서의 자리

「AI반도체 컴퓨팅 자원분해 및 자원풀링 기술 개발」 과제의 1단계(2025~2027) 내용 가운데 AI반도체의 **시간 분할**(시간 슬라이스, 우선순위 기반 배분)과 **공간 분할**(SM 비율, NPU 처리 요소 블록), 워크로드 특성에 따른 공유 비율 결정에 해당합니다.
가속기 하나를 여러 워크로드에 나눠 주는 단위와 비율을 정하는 부분으로, 성능지표 2 「단일 AI 반도체 자원 활용률」(1단계 80% 이상, 2단계 99% 초과)과 관련됩니다.
이 저장소는 산정 논리를 담은 라이브러리이며, 활용률 측정값은 포함하지 않습니다.

이 저장소는 과제 컨소시엄(주관 오케스트로 AGI와 참여기관)의 공동 연구개발 성과물입니다. 참여기관과 역할은 [조직 소개](https://github.com/OKESTRO-AIResourcePooling)에 정리되어 있습니다.

| 모듈 | 하는 일 |
|---|---|
| `okestro_partition.lsu` | GPU(SM)·NPU(PE)를 논리 자원 단위(LSU)로 환산, 오버커밋 등록, 요청 LSU → SM 상한·MPS 비율·메모리·PE 수·실행 환경 변수 |
| `okestro_partition.admission` | 긴급·일반·백그라운드 우선순위 어드미션, 시간 비율 배분, SLO 여유 기반 적응형 타임 슬라이스 |
| `okestro_partition.pe_blocks` | NPU PE를 1·2·4·8개 정렬 블록으로 겹치지 않게 할당(버디 방식), 가치 최대 일괄 배치 |
| `okestro_partition.knee` | 가우시안 프로세스 회귀(주변 우도 기반 하이퍼파라미터 선택)로 SM 비율별 처리량 곡선 복원, Knee 지점 추정, 두 워크로드의 공유 전략 선택 |
| `okestro_partition.k8s` | LSU 등록·할당을 Kubernetes 노드 확장 리소스 패치와 컨테이너 명세 조각(YAML·JSON)으로 내보내기 |
| `okestro_partition.__main__` | 명령행 도구 `lsu`, `slice`, `pe`, `knee` |

표준 라이브러리만 사용합니다.

```bash
pip install -e .
python -m okestro_partition --help
```

## 1. 논리 자원 단위(LSU) 환산과 오버커밋 할당

구조가 다른 가속기를 하나의 단위로 셉니다. GPU는 SM 수, NPU는 PE 수에 계수를 곱해 물리 LSU를 구하고, 오버커밋 배율을 곱한 값을 등록 LSU로 스케줄러에 광고합니다.
요청 LSU는 등록 LSU에 대한 비율로 바뀌므로, 오버커밋을 해도 같은 장치에 놓인 워크로드들의 실제 비율 합은 1을 넘지 않습니다.

```python
from okestro_partition import DeviceSpec, LSURegistry

reg = LSURegistry(overcommit=1.35)
reg.register(DeviceSpec("gpu0", "gpu", sm_count=178, memory_mib=98304))   # 물리 178 LSU → 등록 240 LSU
a = reg.allocate("serve-a", "gpu0", 120)
a.share, a.sm_limit, a.mps_percent, a.memory_mib    # (0.5, 89, 50, 49152)
a.env    # {'CUDA_MPS_ACTIVE_THREAD_PERCENTAGE': '50', 'OKR_SM_LIMIT': '89', 'OKR_MEM_LIMIT_MIB': '49152', 'OKR_LSU': '120'}
reg.extended_resources()                            # {'gpu.lsu/gpu0': 240}
reg.release("serve-a")
```

운영 중에 `set_overcommit(배율)`로 배율을 바꾸면 모든 장치를 다시 등록하고 할당량을 현재 등록 LSU 기준으로 재산출합니다.
배율을 낮춰 요청 LSU 합이 등록 LSU를 넘으면 기존 할당의 실제 비율을 같은 배율로 줄이고(요청 LSU는 유지), 회수가 있을 때까지 새 할당을 거절합니다.

장치를 등록할 때 종류(`gpu`, `npu`)와 단위 수·계수·메모리 용량의 범위를 검사하고, 잘못된 사양은 등록하지 않고 `ValueError`로 알린다.
명령행 입력에서는 겹치는 장치 이름도 거부하며, 오류 메시지에 `devices[1]`처럼 입력 목록에서의 위치(0부터)를 함께 적는다.

### Kubernetes 매니페스트 조각으로 내보내기

`okestro_partition.k8s`는 등록 LSU를 노드 확장 리소스로 광고하는 status 병합 패치와, 할당마다 확장 리소스 요청과 실행 환경 변수를 담은 컨테이너 명세 조각을 만듭니다.
확장 리소스 이름은 `<종류>.lsu/<장치>`이고, `domain`을 주면 `<domain>/<종류>-lsu-<장치>`입니다. 이름이 Kubernetes 규칙에 맞지 않으면 오류를 냅니다.

```bash
python -m okestro_partition lsu examples/lsu_gpu_npu.json --manifest                 # YAML
python -m okestro_partition lsu examples/lsu_gpu_npu.json --manifest --json --domain example.com
```

```yaml
# 노드 확장 리소스 광고: kubectl patch node <노드> --subresource=status --type=merge -p '<아래 내용(JSON)>'
status:
  capacity:
    gpu.lsu/gpu0: "240"
    npu.lsu/npu0: "10"
  allocatable:
    gpu.lsu/gpu0: "240"
    npu.lsu/npu0: "10"
---
# 컨테이너 명세 조각: serve-a (파드 spec.containers[] 항목에 합친다)
name: serve-a
resources:
  limits:
    gpu.lsu/gpu0: "120"
  requests:
    gpu.lsu/gpu0: "120"
env:
  - name: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE
    value: "50"
  ...
```

환경 변수(`OKR_SM_LIMIT`, `OKR_MEM_LIMIT_MIB`, `OKR_NPU_PE` 등)를 실제 SM·메모리·PE 제한으로 옮기는 일은 노드의 디바이스 플러그인이나 컨테이너 실행 환경이 맡습니다.

## 2. 우선순위 어드미션과 적응형 타임 슬라이스

시간 분할 제어기 앞에서 워크로드를 받아들이고 제어 주기(기본 10ms)마다 시간 비율과 슬라이스 길이를 정합니다.

- 어드미션: 요청 비율 합이 `용량 × 오버커밋`에서 긴급 예약분을 뺀 한도를 넘으면 거절합니다. 긴급 워크로드는 예약분까지 쓸 수 있습니다.
- 배분: 긴급 워크로드의 요청 비율을 먼저 보장하고, 남은 비율을 `요청 비율 × 우선순위 가중`(긴급 4, 일반 2, 백그라운드 1)으로 나눕니다. 요청 합이 남은 비율 이내면 요청대로 줍니다.
- 슬라이스: 측정한 평균 커널 실행 시간의 정수배로 두어 커널이 중간에 끊기지 않게 합니다. SLO 여유(목표 응답시간 대비 관측 지연의 남은 몫)가 작을수록 짧게, 클수록 길게 하고, SLO가 없는 처리량 지향 워크로드는 최대 길이(8ms)를 씁니다. 최대 길이와 주기당 예산 안의 가장 큰 정수배를 고릅니다.

```python
from okestro_partition import AdmissionController, Priority, WorkloadProfile

ac = AdmissionController(capacity=1.0, overcommit=1.2, reserve_urgent=0.2)
ac.admit(WorkloadProfile("serve", Priority.NORMAL, 0.4, slo_ms=50, kernel_ms=0.8, observed_latency_ms=40))
ac.admit(WorkloadProfile("train", Priority.BACKGROUND, 0.5, slo_ms=None, kernel_ms=2.0))
for d in ac.decide():
    print(d.name, d.share, d.slice_ms, d.budget_ms)  # 시간 비율, 슬라이스(ms), 주기당 사용 가능 시간(ms)
```

관측 응답시간은 `observe()`로 넣으면 지수 가중 이동 평균(EWMA, 기본 새 값 가중치 `latency_alpha=0.3`)으로 평활해 SLO 여유를 계산합니다.
응답시간이 주기마다 10ms와 45ms를 오가는 경우(SLO 50ms, 커널 0.5ms), 평활 없이는 슬라이스가 1.0ms와 6.5ms 사이를 오가지만 `latency_alpha=0.2`에서는 3.5~4.5ms 안에 머뭅니다.
명령행 입력에서는 워크로드마다 `"latency_samples": [...]`로 관측값을 줄 수 있습니다.

```python
for x in (10, 45, 12, 44):
    ac.observe("serve", x)     # 평활된 관측 지연이 다음 decide()에 쓰인다
```

## 3. NPU 처리 요소(PE) 블록 할당

NPU의 PE는 1·2·4·8개 블록으로만, 블록 크기의 배수 위치에만 나눌 수 있다는 제약을 따릅니다.

- 온라인 할당: 요청을 블록 크기로 올린 뒤 가장 작은 맞는 빈 블록을 쪼개 쓰고, 해제할 때 짝 블록과 합칩니다(버디 방식).
- 일괄 배치: 요청이 적으면(기본 8개 이하) 모든 부분집합을 가치 순으로 따져 수용 가치 합이 가장 큰 배치를 찾고, 많으면 `가치 / PE` 순 first-fit-decreasing을 씁니다.
- 빈 PE 수, 단편화 지수(`1 − 가장 큰 빈 블록 / 빈 PE`), PE별 배치도를 제공합니다.

```python
from okestro_partition import PEBlockAllocator, PERequest, pack_requests

pa = PEBlockAllocator(total_pe=8)
pa.allocate("serve", 4), pa.allocate("train", 4)    # 오프셋 0, 4
placed, left = pack_requests([PERequest("a", 4, 3.0), PERequest("e", 3, 2.5), PERequest("c", 2, 2.0)], 8)
```

## 4. SM 분할 Knee 추정과 공유 전략

SM 비율을 바꿔 가며 잰 처리량(또는 MFU) 표본은 수가 적고 잡음이 섞입니다. RBF 커널 가우시안 프로세스 회귀(촐레스키 분해, 자체 구현)로 곡선과 예측 표준편차를 복원하고,
정규화한 곡선에서 대각선과의 거리가 가장 큰 점을 Knee, 즉 "이보다 비율을 늘려도 이득이 작은 지점"으로 잡습니다.

두 워크로드를 한 가속기에 함께 둘 때는 Knee, SLO 유무, 연산 특성으로 전략을 고릅니다.

| 전략 | 조건 | SM 비율 |
|---|---|---|
| Latency First | 한쪽만 SLO가 있음 | SLO 워크로드에 Knee 이상(0.5~0.9)을 보장하고 나머지를 상대에게 |
| Heterogeneous Pairing | 연산 특성이 다름(연산 집중 / 메모리 집중) | Knee 비례 |
| Throughput Max | Knee 합 ≤ 1 | 각자 Knee만큼, 남는 비율은 Knee 이후 이득이 큰 쪽에 |
| Fair Share | 그 밖 | Knee 비례 |

```python
from okestro_partition import choose_strategy, estimate_knee

k_serve = estimate_knee(serve_samples)       # [(SM 비율, 처리량), ...]
k_train = estimate_knee(train_samples)
choice = choose_strategy("serve", k_serve, "train", k_train, slo_a=50.0)
choice.strategy, choice.shares               # ('latency_first', {'serve': 0.5, 'train': 0.5})
```

길이 척도와 잡음 항은 기본값(0.25, 0.02) 대신 `estimate_knee(samples, auto=True)`로 고를 수 있습니다.
출력을 표준화한 뒤 길이 척도 8개 × 잡음 6개 격자에서 로그 주변 우도가 가장 큰 조합을 쓰므로(`select_hyperparameters`), 처리량을 초당 토큰 수처럼 큰 단위로 넣어도 MFU 비율로 넣은 것과 같은 Knee가 나오고, 예측 표준편차도 입력 단위로 나옵니다.
측정 잡음이 큰 표본에는 큰 잡음 항이 골라져 불확실도가 함께 커집니다. 기본값을 쓸 때는 잡음 항이 출력 단위 그대로이므로, 큰 단위의 출력에 큰 잡음 값을 주면 곡선이 지나치게 평활됩니다.
명령행 입력에서는 `"auto": true`로 켜고, 결과 JSON의 `hyper`에 고른 값이 남습니다.

## 5. 명령행 도구와 예제

`examples/`의 입력으로 네 계산을 해 본 결과입니다(합성 입력, 결정적).

```text
$ python -m okestro_partition lsu examples/lsu_gpu_npu.json
오버커밋 배율 1.35
장치  종류  물리 LSU  등록 LSU  사용  가용  워크로드
----  ----  --------  --------  ----  ----  ---------------
gpu0  gpu   178       240       240   0     serve-a,serve-b
npu0  npu   8         10        4     6     embed-a

워크로드  장치  LSU  실제 비율  SM 상한  MPS %  메모리 MiB  PE
--------  ----  ---  ---------  -------  -----  ----------  --
serve-a   gpu0  120  0.5        89       50     49152       -
serve-b   gpu0  120  0.5        89       50     49152       -
embed-a   npu0  4    0.4        -        -      13107       3
거절: batch-c: insufficient LSU on gpu0 (free 0, need 1)
```

GPU 1대(SM 178개)에 배율 1.35를 적용해 240 LSU를 등록하고, 120 LSU 요청 두 개가 각각 SM 89개·MPS 50%·메모리 절반으로 함께 실행되는 구성입니다.

```text
$ python -m okestro_partition slice examples/slice_mixed.json
워크로드  시간 비율  슬라이스 ms  주기당 ms  사유
--------  ---------  -----------  ---------  --------------
train     0.269231   2.0          2.692      throughput
serve     0.430769   1.6          4.308      slo margin 20%
alert     0.3        3.0          3.0        slo margin 75%
요청 합 1.2 (용량 1.0 × 오버커밋 1.2), 거절: batch
```

```text
$ python -m okestro_partition pe examples/pe_npu8.json
워크로드  오프셋  블록 크기
--------  ------  ---------
serve     0       4
train     4       4
배치도 [serve serve serve serve train train train train]
빈 PE 0/8, 단편화 지수 0.0, 수용 가치 5.0
수용하지 못한 요청: probe
```

```text
$ python -m okestro_partition knee examples/knee_pair.json
워크로드  Knee 비율  Knee 값  최대 비율 값  추가 이득  표준편차
--------  ---------  -------  ------------  ---------  --------
serve     0.478      0.3596   0.4232        17.7%      0.0152
train     0.604      0.5322   0.5535        4.0%       0.0153
공유 전략 latency_first: serve 50%, train 50% (serve has SLO; guaranteed knee ratio 0.48)
```

`--json`을 붙이면 같은 내용을 JSON으로 냅니다. 입력 형식은 `examples/`의 파일을 참고해 주세요.

## 프로그램 등록

2026년 한국저작권위원회 프로그램 등록(저작권자 오케스트로 AGI 주식회사). 이 저장소는 등록본을 바탕으로 명령행 도구, 예제, 테스트와 이후 개선을 더한 것입니다.

| 등록 명칭 | 모듈 |
|---|---|
| AI반도체 자원분해·풀링용 논리 자원 단위(LSU) 환산 및 오버커밋 할당량 산출 모듈 v2.0 | `okestro_partition/lsu.py` |
| AI반도체 자원분해·풀링용 우선순위 연계 어드미션 및 적응형 타임 슬라이스 산정 모듈 v2.0 | `okestro_partition/admission.py` |
| AI반도체 자원분해·풀링용 NPU 처리요소(PE) 블록 비중첩 할당 최적화 모듈 v2.0 | `okestro_partition/pe_blocks.py` |
| AI반도체 자원분해·풀링용 MFU 기반 SM 분할 Knee 지점 추정 및 공유 전략 선택 모듈 v2.0 | `okestro_partition/knee.py` |

## 테스트

```bash
pip install -e ".[dev]"
pytest -q
```

## 라이선스

과제 결과물은 **LGPL-3.0**을 바탕으로 공개하고, 네트워크 서비스로 활용하는 경우의 조건은 **AGPL-3.0**으로 보완하는 이중 라이선스 정책을 따릅니다.
이 저장소에는 네트워크 서비스로 동작하는 구성 요소가 없으므로 모든 파일이 [LGPL-3.0-or-later](COPYING.LESSER)입니다([GPL-3.0](COPYING)을 보완하는 조건).

| 파일 | 라이선스 |
|---|---|
| `okestro_partition/`, `tests/`, `examples/` 전체 | LGPL-3.0-or-later |

유료 서비스로 활용하려면 별도로 협의해 주세요.

## 사사

이 소프트웨어는 2025년도 정부(과학기술정보통신부)의 재원으로 정보통신기획평가원의 지원을 받아 수행된 연구의 결과물입니다.
(RS-2025-02220502, AI반도체 컴퓨팅 자원분해 및 자원풀링 기술 개발)

---

**English.** Temporal and spatial partitioning for heterogeneous AI accelerators in a disaggregated resource pool. `lsu` converts GPU SMs and NPU processing elements into a common Logical Sharing Unit, registers over-committed capacity as cluster extended resources, and derives per-workload SM limits, MPS thread percentages, memory quotas, NPU PE counts and container environment variables; `k8s` exports them as node extended-resource patches and container spec fragments. `admission` admits workloads by priority with an urgent reserve and computes time shares and adaptive time slices from SLO headroom and measured kernel durations. `pe_blocks` places NPU PE requests in aligned power-of-two blocks with a buddy allocator and value-maximizing batch packing. `knee` fits a Gaussian process to a few noisy throughput or MFU samples per SM ratio, locates the knee point and selects a sharing strategy for a pair of workloads. Pure Python standard library, LGPL-3.0-or-later. It is a joint research and development result of the project consortium led by OKESTRO AGI.
