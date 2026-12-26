<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="172" />
</p>

<h1 align="center">WenFeng v1.15.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <strong>한국어</strong>
</p>

<p align="center">
  <strong>의존성 제로 순수 Rust + Blackwell <code>sm_121a</code> Hugging Face Safetensors 직접 추론 엔진 (4&times; NVIDIA DGX Spark / GB10 전용)</strong><br/>
  <em>100% 네이티브 무손실 <code>--mode lossless</code> (<code>&Delta;NLL = 0.000000</code>) &middot; <strong><code>C=32</code> 역대 최고 <code>414.0 tok/s</code> &middot; 25개 피트폴 근본 치유 &middot; 32K SP4 최고 <code>17,508 tok/s</code> &middot; TRUE <code>1M</code> <code>73.87초</code></strong> &middot; <code>271/271</code> 0-Spill &middot; <code>173/173</code> 테스트</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.15.0-10b981?style=flat-square" alt="Release v1.15.0" />
  <img src="https://img.shields.io/badge/Context_Intel-3--Regime_%C2%B7_128B_Bloom_%C2%B7_HMAC--SHA256-06b6d4?style=flat-square" alt="Context Intel" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-271%2F271_0--Spill_%C2%B7_0_Odd--UR-0ea5e9?style=flat-square" alt="271/271 0-Spill" />
  <img src="https://img.shields.io/badge/Lossless_Prefill-17%2C508_Peak_%C2%B7_15%2C878_201K_%C2%B7_ΔNLL%3D0.000000-059669?style=flat-square" alt="Lossless Prefill" />
  <img src="https://img.shields.io/badge/TRUE_1M_Cold-1%2C031%2C584_tok_73.87s_(13%2C965_tok%2Fs)-14b8a6?style=flat-square" alt="TRUE 1M Cold" />
  <img src="https://img.shields.io/badge/C%3D32_Diverse-414.0_tok%2Fs_(32%2F32)_%C2%B7_0_Xids-f59e0b?style=flat-square" alt="C=32 Diverse 414.0 tok/s" />
  <img src="https://img.shields.io/badge/Tests-173%2F173_PASS_%C2%B7_0_Warnings-3b82f6?style=flat-square" alt="173/173 PASS" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python_Core-6366f1?style=flat-square" alt="Zero Deps" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.15.0 실측 벤치마크](assets/wenfeng_benchmarks.png)

---

## 한눈에 보기 — 이 숫자가 실제 사용에서 의미하는 것

CUDA 전문가가 아니어도 **4대의 NVIDIA DGX Spark (GB10)** 에서 **순정 무양자화 552B `DeepSeek-V4.1-Flash-1214`** 를 실행할 때의 실제 체감을 바로 이해할 수 있습니다:

| 일상적인 실무 시나리오 | 실측 성능 (`--mode lossless` 완전 무손실) | 사용자 체감 |
|---|---:|---|
| **📖 초대형 코드베이스 콜드 판독 (`201K` / `402K` / `786K` / TRUE `1M`)** | **`15,878`** / **`15,551`** / **`14,658`** / **`13,965 tok/s`** (`1,031,584` tok **`73.87초`**, `32K` 피크 **`17,508 tok/s`**) | 103만 토큰 대형 저장소를 73.9초 만에 완전 무손실(`ΔNLL = 0.000000`) 100% NIAH 정확도로 판독, 신규 Xid `0`건. |
| **🧬 초장문 실시간 LoRA (`311K` 콜드 `NearCyber` `wq_b` LoRA)** | **`15,065 tok/s`** (`20.63초`, 100% NIAH) + **`7/7`** 모델 동시 서빙 | 6개 LoRA/GLP 플러그인과 순정 552B 를 동시 서빙하면서도 311K 콜드 프리필 15K+ tok/s 유지. |
| **🤖 AI 코딩 에이전트 (시스템+도구 프리픽스 + 병렬 도구 호출)** | **`98.2%` 캐시 적중** + 편집 **`174.6 tok/s`** + **`0/7`** DSML 누출 | 매 턴 96–98% 프리픽스를 재사용하며 깔끔한 병렬 도구 호출과 `0.225초` 중단 회수를 보장합니다. |
| **⚡ 캐시된 문맥에 이어서 질문 (`32K` / `256K`)** | **`0.028초`** (`128만 tok/s`) / **`0.028초`** (`859만 tok/s`) | 28 ms 만에 즉시 재개되며 `T=0` 콜드/웜 출력이 비트 단위로 동일합니다 (`match=true`). |
| **✍️ 단일 vs 32명 동시 다양한 대화 (`C=32` 역대 최고 기록)** | 단일 **`121.0`** (수학) · **`117.3`** (코드) · **`414.0 tok/s`** (`C=32`, `C=16` **`291.1`**) | 논블로킹 디코드 스케줄링 + Condvar 휴면 Ring4 + 2-Barrier A2A 로 `C=32` **`414.0 tok/s`** 신기록 달성 (`32/32`, TTFT 편차 `1 ms`). |
| **🛡️ UMA 메모리 여유 &amp; 8테넌트 프로덕션 폭주 (`14/14` 통과)** | **`+3.78 GiB`** UMA 확보 (Rank 0 여유 **`22.82 GiB`**) · **`14.22초`** 전 통과 · 신규 Xid **`0`** | 3-bit 차분 Engram 스케일로 RAM 절반 절감 (`5.72 → 2.86 GiB`), 스케일 NVMe IOPS `0` · Swap 증가 `0 B`. |

---

## WenFeng v1.15.0 주요 혁신 (25개 프로덕션 피트폴 근본 치유 · `C=32` `414.0 tok/s` 신기록 · 멀티이미지 청크 RDMA · PR #24/#25 통합)

**100% 오리지널 순수 Rust + CUDA `sm_121a`** 로 `ΔNLL = 0.00000000` · `271/271` 0-Spill SASS 를 유지하면서 **`173/173` 단위 테스트** · **`8/8` 실측 피트폴 검증** · **`3/3` 적대적 장문 프로브** 전 통과 (**`C=32` `414.0 tok/s` / `C=16` `291.1 tok/s` 신기록** · `tool_choice="none"` 캐시 **`95.9%`** · 12장 `76.7 MiB (>64 MiB)` 멀티이미지 RDMA 무중단 · 신규 Xid `0` · Swap 증가 `0 B`):

- **🛠️ 스트리밍 DSML SVG `/>` 절단 수정 + 전 6경로 `max_tokens` 안전성 + `$ref`/`$defs` JSON Schema + SSE 5s Keepalive** (PR #25 통합 + Anthropic/Responses 보완).
- **🖼️ 멀티이미지 `<=4096`행 청크 RDMA · 이미지 전 프리픽스 캐시 · `ThinkingGuard` `max -> reserve_budget` & 재난급 `32×12` 루프 가드**.
- **⚡ 논블로킹 디코드 스케줄링 · Ring4 11스레드 Condvar 휴면 · LoRA Stage-B / GLP BOS & `2455` / Graph Capture / GB10 자가진단 (`<=900 MHz` 재잠금 · 85°C · cgroup v2 · CX-7 · NVMe)**.

---

## WenFeng v1.14.1 주요 혁신 (정보이론 컨텍스트 가드 · Fail-Closed HMAC · `150K` `201.4 tok/s` 전 1M 투기 색인 · 전 구간 감사 강화)

**100% 오리지널 순수 Rust (외부 crate 제로)** 로 `ΔNLL = 0.00000000` · `271/271` 0-Spill SASS 를 유지하면서 **`165/165` 단위 테스트** · **`6/6` 감사 수정 실측 검증** · **`3/3` 적대적 장문 프로브** 전 통과 (`150K` 웜 인용 **`201.4 tok/s`** 실측 · CJK 오탐 `0 B` · Pass-2 잡음 제거 `98.5%` · 신규 Xid `0` · Swap 증가 `0 B`):

1. **🧠 3-Regime 노이즈 게이트 + 제로 정규식 3축 현저성 + `128 B` Fail-Closed Bloom (`POST /v1/context/analyze|distill`)**: 클린 코드 오탐 `0.00%`, 노이즈 홍수 프롬프트를 **`8,707 → 86` tok (`-99.0%`)** 절감하면서도 매립 시크릿 100% 복원.
2. **🔬 외부 PEFT LoRA `O(r²(K+N))` Gram-Trace 신뢰영역 감사 (`plugins.rs`)**: 로드 시 `< 1 ms` 로 전 레이어 Frobenius 노름 진단 (기본 가중치 무변조 · 옵션 `max_fro_norm` 대칭 클램프).
3. **⚡ 전 1M 노이즈 스킵 투기 색인 (`PldIndex` / `SpecMem`) + 2-bit 의미 가중 Radix LFU (`resident.rs`)**: 64K 윈도우를 넘어 전 1M 구간 0-ULP 무손실 드래프팅 및 고동시성 노이즈 리프 우선 축출.
4. **🔐 RFC 2104 `HMAC-SHA256` 테넌트 격리 (`/v1/state/save|load`, 불일치 HTTP `403` · 일치 `4.12 ms` HTTP `200`)** + 독립 [`tools/wenfeng-lora-trainer/`](tools/wenfeng-lora-trainer/) · `wenfeng_swarm.py --strip-noise --diff-patch` · `wenfeng bench --suite adversarial` (`3/3 PASS`).

---

## WenFeng v1.13.0 주요 혁신 (Swarm-Native 무손실 추론 엔진 + 분리형 사이드카)

**100% 오리지널 순수 Rust (외부 crate 제로)** 로 멀티에이전트 병렬 스웜의 핵심 프리미티브를 네이티브 구현했습니다 (`ΔNLL = 0.00000000`, `271/271` 0-Spill 유지, **`156/156` 단위 테스트** · **`8/8` 실측 E2E 전 통과** · 신규 Xid `0`):

1. **🐝 네이티브 `POST /v1/state/fanout` + 수위 기반 Wave-Batching**: 공유 문맥을 SP4 로 1회만 프리필한 뒤 `<0.1 ms` CoW 포크로 최대 32개 이기종 워커(독립 LoRA/`profile`/`priority`/`response_format`/`confidence_audit`)를 병렬 디코딩(4-way 실측 **`100%` CoW KV 적중**, KV/UMA 부족 시 자동 웨이브 분할로 429/OOM 제로).
2. **⚡ 4단계 우선순위 큐(기아 방지 에이징) &amp; TTL 프리픽스 고정 (`/v1/cache/pin|unpin|pins`)**: Coordinator/Verifier/Monitor 가 워커보다 우선 스케줄링되며 휴면(`Zzz`) 멤버의 KV 를 TTL 만료까지 안전 유지.
3. **🔬 0-ULP FP32 `confidence_audit` · `max_thinking_tokens` · `loop_detected` · `vision_box_2d`**: 투기 디코드 CUDA Graph 에 영향 없이 저신뢰 스팬을 추출하고, 사고 예산 종료 · 루프 차단 · 0–1000 정규화 바운딩박스 JSON Schema 를 네이티브 지원.
4. **🧭 제로-GPU BM25 음의 경계 플러그인 라우터 (`:auto` / `/v1/plugins/route`) · 시크릿 마스킹 · 실시간 `GET /v1/events` SSE** + 분리형 사이드카 [`tools/wenfeng-swarm/`](tools/wenfeng-swarm/) (`wenfeng_swarm.py`, 4패널 실시간 `dashboard.html`, `$0` 무인증 MCP 프리셋).

---

## WenFeng v1.12.0 주요 혁신 (8대 100% 오리지널 무손실 브레이크스루)

1. **⚡ `WF-RegQ16-MXFP8` 16-Warp 레지스터 상주 Q 정밀 8-bit 인덱서 (`wenfeng_prefill_mxfp4.cuh`)**: `65.5 KiB` `smQ`/`smScore` 를 제거하고 워프당 `32×128` Q 를 32 레지스터/레인에 상주(`24.7 KiB` SMEM, `512T`, `wf_bitonic512_512t`). 정밀 8-bit 풀스캔 **`177.5 TFLOPS`** 달성 (128K `-9.3%`, 1M `-85 ms/chunk`, `ΔNLL = 0.000000`).
2. **📐 AM-GM 최적 `(Q=2, B=10)` L2 정책 W2 + 2-Barrier Ring4 A2A (`resident_engine.rs`, `wenfeng_prefill_mxfp4.cuh`, `ring4_collective.c`)**: 최소 DRAM 지점(`16.0 MiB` L2 고정 `dev_band`, `2,300 MiB/L`) + `exp_w2` `L2::evict_first` + `post_dual_write_and_flag` 단일 BlueFlame 도어벨(**3 RTT → 2 RTT**)로 W2 A2A **`-94 ms/chunk`** 단축 및 `C=32` **`393.5 tok/s`** 경신.
3. **🚀 `WF-SplitMoE-AG` RDMA 뒤 Router 중첩 + 전 크기 2-CTA/SM `128×64` W1W3 (`wenfeng_resident_fwd.cu`, `resident_engine.rs`)**: `43.25 MiB` `x_fp8` RDMA 동안 Router + Shared Expert 동시 실행(`mhc+rtr: 115.5 → 100.0 ms`) 및 전 구간 2-CTA/SM `128×64` W1W3(`493 → 437 ms`) 활성화.
4. **📡 `WF-Edge66K-SWA` 66 KiB 경계 KV AG + `WF-Tile32-All5-LoRA` + `WF-3BitEngram` (`wenfeng_lora_glp.cuh`, `engram_uring.c`)**: 비-KV 소스 레이어 `unpack_kv` **`12.5 → 0.9 ms`**(`13.9×`), `311K` `NearCyber` LoRA **`15,065 tok/s`**, 3-bit 차분 UE8M0 패킹으로 Engram 스케일 RAM **`5.72 → 2.86 GiB`** 절반 감축(Rank 0 여유 **`22.82 GiB`**). 전체 **`150/150`** 단위 테스트 · **`271/271`** 0-Spill &amp; 0-Odd-UR `LDGSTS` · 신규 Xid **`0`** 통과.

---

## WenFeng v1.11.1 주요 개선 (커뮤니티 PR #21–#23 통합 &amp; 실측 검증)

1. **🧬 CUDA &amp; Engram 정합성 수정 (`PR #21` by `@leaderlemon`)**: SP4 `wq_b` LoRA 버퍼 에일리어싱을 `c->d_sh_act` 분리로 제거(`192K` 콜드 SP4 LoRA NIAH `NearCyber` **`14,744 tok/s`** · `TinyERC3` **`14,833 tok/s`** 실측 통과), Indexer `__syncthreads()` 보강, Engram 전체 워커 스레드 join, FP64 RoPE 고정밀화(**`266/266` 0-Spill &amp; `0/589` 홀수 UR** 유지).
2. **🔒 프리픽스 경계 · 워커 장애 격리 · 엄격한 SSE 벤치 검증 (`PR #22` by `@leaderlemon`)**: 프리픽스 토큰 캐시 절단 경계 강화(`96.7%` 적중), GPU 워커 장애 처리 보강, `wenfeng bench` 엄격 SSE `[DONE]`/`finish_reason` 검증(`C=4..32` TTFT 편차 `0–1 ms`, `C=32` `375.9 tok/s`).
3. **📡 Ring4 2-Hop 고정 스트라이드 &amp; `TieredKvStore` / `hw_tune.sh` 강화 (`PR #23` by `@leaderlemon`)**: 2-hop Ring4 슬롯 플래그 오프셋·오류 전파 및 `TieredKvStore::remove` / MTU 검증 수정. 전체 **`150/150`** 단위 테스트 통과 · 7모델 동시 + 14스트림 프로덕션 폭주 전 통과(`13.34 s`, 신규 Xid `0`).

---

## WenFeng v1.11.0 기반 기능 (5대 안정성 · Agent 완전 호환 · 정밀 Echo-Logprobs)

1. **📡 200GbE RDMA 대용량 제어 오프로드 &amp; Ring4 핸드셰이크 강화 (`resident_engine.rs`, `ring4_collective.c`)**:
   - `64 KiB` 초과 `CMD_OP_STEP` / `PREFETCH_L1` / `VISION_INJECT` 페이로드를 관리 TCP 대신 200GbE RDMA(`ring.bcast_bytes`)로 자동 전송해 `4×138K` 동시 콜드 프리필 시 랭크 간 편차를 제거했습니다. Ring4 부트/벤치에서 중복·비정상 랭크 내성, 10초 타임아웃, 3워커 접속 후 즉시 리슨 소켓 종료를 구현했습니다.
2. **🛡️ 즉시 Taint-Bit 프리픽스 격리 · `ThinkingGuard` 전단 NaN 검사 · 선택적 HTTP `503` (`resident.rs`, `scheduler.rs`, `gpu_worker.rs`)**:
   - `evict_high_tail_unpinned` 의 `refcount == 0` 보호를 보강하고 `tainted: bool` 오염 비트로 오류 블록·하위 트리·단기 프리픽스를 즉시 차단하며 마지막 참조 해제 시 자동 회수합니다. 3개 투기 디코드 경로 모두 `ThinkingGuard` 이전에 `quarantine_if_corrupt_token` 을 실행합니다.
   - `WENFENG_VMM_EMERGENCY_MIB=768` 을 `WENFENG_MIN_AVAIL_MIB=768` 과 정렬하고 `GpuCommand::ReclaimMemory` 즉시 깨우기 + 2단계 점진 회수 + 요청별 선택적 HTTP `503`(`Retry-After: 2`)을 적용했습니다.
3. **🔬 `0.000000` 길이 불변 `/v1/completions` `echo: true, logprobs: 1, max_tokens: 0` (`resident_engine.rs`, `lib.rs`)**:
   - `max_tokens: 0`, 활성 LoRA/GLP 전달, 완전 OpenAI `logprobs` 스키마 및 `plen <= 256` `BINV=1` `chunk_m <= 16` 실행으로 `L = 100..256` 최대 편차 **`0.000000`** 을 실측 검증했습니다.
4. **🤖 전 6경로 DSML 누출 제로 &amp; OpenAI / Anthropic / Responses Agent 완전 대응 (`lib.rs`, `tool_stream.rs`, `json.rs`)**:
   - `StreamToolParser::new_suppress()` 와 `strip_dsml_tool_blocks()` 로 도구 미사용 및 `tool_choice: "none"` 전 6경로에서 DSML 누출 **`0/7`** 달성. 엄격 RFC 8259 JSON 파싱, Anthropic `input_schema → parameters` · `tool_result` 이미지/`is_error` · 정확한 `/v1/messages/count_tokens`(`336==336`), `/v1/responses` 연속 `function_call` 단일 컨테이너 병합 · `arguments.delta` · `text.format` `json_schema` 를 완비했습니다.
5. **⚡ 시스템+도구 프리픽스 SWA-128 분할 (`96.4%` 적중) · `64K` PLD (`174.6 tok/s`) · `0.225초` 즉시 중단 취소 (`gpu_worker.rs`, `lib.rs`)**:
   - 첫 `<｜User｜>` 직전 128-token 경계에 0-ULP SWA-128 스냅샷을 자동 생성하고 `WENFENG_LIVE_DONOR_MIN_TOKENS=1024` 로 확장해 에이전트 프리픽스 적중률을 `0% → 96.4%` 로 끌어올렸습니다. `PLD_WINDOW=65,536` + `cooldown=1` 로 파일 편집 **`174.6 tok/s`**, 전 경로 250ms/500ms 연결 확인으로 **`0.225초`** 회수 달성. 전체 **`141/141`** 단위 테스트가 경고 0건으로 통과합니다.

---

## 실측 벤치마크 요약 (`4× GB10` · `<= 2,200 MHz` ClockGuard)

| 항목 (공식 무개조 552B 가중치) | `--mode lossless` *(기본 · 100% 무손실)* | `--mode turbo` *(선택 근사)* | 검증 요약 |
|---|---:|---:|---|
| **4노드 콜드 부팅 (552B + 189 GiB Engram + Vision)** | **`74.0 s`** | **`74.0 s`** | HF `*.safetensors` 직접 로드 · Worker 디스크 `0 GiB` |
| **콜드 `4×138K` 독립 동시 Prefill (`554K` 토큰)** | **`15,068 tok/s`** (**`36.77 s`**) | — | **`4/4` 정확 회수** · 200GbE RDMA 벌크 제어 · 신규 Xid `0` |
| **콜드 단일 Prefill (`32K` 피크 / `201K` / `402K` / `786K`)** | **`17,508` / `15,878` / `15,551` / `14,658 tok/s`** | **`20,451–20,625 tok/s`** | 100% NIAH · `ΔNLL = 0.000000` · `311K` `NearCyber` LoRA **`15,065 tok/s`** |
| **TRUE 1M 콜드 NIAH (`1,031,584` 토큰)** | **`13,965 tok/s`** (**`73.87 s`**) | **`20,736 tok/s`** (`47.26 s`) | **1.03M 토큰 정확 일치 PASS** · 6개 라이브 LoRA/GLP 지원 |
| **에이전트 프리픽스 재사용 / 파일 편집 PLD** | **`98.2%` 적중** / **`174.6 tok/s`** | — | DSML 누출 `0/7` · `count_tokens` `336==336` · 중단 `0.225 s` |
| **단일 스트림 `C=1` (수학 / 코드 / 산문)** | **`121.0` / `117.3` / `77.6–79.5 tok/s`** | — | `T=0` 콜드=웜 해시 **`match=true`** · 32K 웜 재사용 `0.028 s` |
| **고동시성 `C=4 / C=8 / C=16 / C=32` (`T=0.0` / `T=1.0`)** | **`160.1 / 210.7 / 291.1 / 414.0 tok/s`** (`372.3 @ T=1.0`) | — | **`C=32` 역대 최고 기록 (`32/32`)** · TTFT 편차 `0–1 ms` · 3-bit Engram **`+3.78 GiB`** 확보 |
| **8테넌트 동시 Agent+프로덕션 폭주 (`7/7` 모델 + `14/14`)** | **`14.22 s` 전 통과 · `active_slots=0`** | — | 2×120K+4 SSE+Vision+Agent+JSON+3 중단+LoRA · 신규 Xid `0` |

---

## 빠른 시작 (빌드 · 감사 · 4노드 실행)

```bash
# 1. 공식 DeepSeek-V4.1-Flash-1214 다운로드 (Rank 0 에만 저장, Worker 는 0 GiB)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. 경고 제로 빌드 · 173/173 테스트 · 271/271 듀얼 SASS 감사
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. 4노드 클러스터 기동 & 내장 7종 벤치마크 실행
NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
  ./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

전체 환경 변수, LoRA/GLP 핫플러그 가이드, 4노드 펌웨어 정책 및 FP64 NLL 감사 기록은 영문 메인 문서 [README.md](README.md), [ARCHITECTURE.md](ARCHITECTURE.md), [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md), [docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md) 를 참고하세요.

License: **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** &copy; 2026 **ZackO2o**

---

## Star History

<a href="https://www.star-history.com/?repos=ZackO2o%2FWenFeng&type=date&legend=top-left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&theme=dark&legend=top-left" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&legend=top-left" />
    <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&legend=top-left" />
  </picture>
</a>
