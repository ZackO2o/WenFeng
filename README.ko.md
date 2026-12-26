<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="172" />
</p>

<h1 align="center">WenFeng v1.11.1</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <strong>한국어</strong>
</p>

<p align="center">
  <strong>의존성 제로 순수 Rust + Blackwell <code>sm_121a</code> Hugging Face Safetensors 직접 추론 엔진 (4&times; NVIDIA DGX Spark / GB10 전용)</strong><br/>
  <em>100% 네이티브 무손실 <code>--mode lossless</code> &middot; <strong>에이전트 프리픽스 <code>96.4%</code> 재사용 &middot; Echo-Logprobs <code>0.000000</code> 완전 불변 &middot; <code>192K</code> 콜드 SP4 LoRA <code>14,833 tok/s</code></strong> &middot; <code>266/266</code> 0-Spill &amp; <code>0/589</code> 홀수 UR &middot; <code>150/150</code> 테스트 통과</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.11.1-10b981?style=flat-square" alt="Release v1.11.1" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-266%2F266_0--Spill_%C2%B7_0%2F589_Odd--UR-06b6d4?style=flat-square" alt="266/266 0-Spill" />
  <img src="https://img.shields.io/badge/Agent_Prefix-96.4%25_Hit_(3.15x)_%C2%B7_0%2F7_DSML_Leaks-059669?style=flat-square" alt="Agent Prefix" />
  <img src="https://img.shields.io/badge/Echo_Logprobs-0.000000_L100..256_%C2%B7_max__tokens%3D0-14b8a6?style=flat-square" alt="Echo Logprobs" />
  <img src="https://img.shields.io/badge/4x138K_Cold-15%2C068_tok%2Fs_%C2%B7_4%2F4_NIAH_%C2%B7_0_Xids-f59e0b?style=flat-square" alt="4x138K Cold" />
  <img src="https://img.shields.io/badge/Tests-150%2F150_PASS_%C2%B7_0_Warnings-3b82f6?style=flat-square" alt="150/150 PASS" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python-6366f1?style=flat-square" alt="Zero Deps" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.11.1 실측 벤치마크](assets/wenfeng_benchmarks.png)

---

## 한눈에 보기 — 이 숫자가 실제 사용에서 의미하는 것

CUDA 전문가가 아니어도 **4대의 NVIDIA DGX Spark (GB10)** 에서 **순정 무양자화 552B `DeepSeek-V4.1-Flash-1214`** 를 실행할 때의 실제 체감을 바로 이해할 수 있습니다:

| 일상적인 실무 시나리오 | 실측 성능 (`--mode lossless` 완전 무손실) | 사용자 체감 |
|---|---:|---|
| **🤖 AI 코딩 에이전트의 `3.5K` 시스템+도구 프롬프트 재사용** | **`96.4%` 캐시 적중** (`680 ms → 216 ms`, **`3.15×`**) + 편집 **`174.6 tok/s`** | 새 턴과 병렬 에이전트에서 시스템 프롬프트의 ~96% 를 건너뛰며, 원시 DSML 누출 **`0/7`** 달성. |
| **📖 4개 독립 `138K` 문서 동시 콜드 판독 (`554K` 토큰) / TRUE `1M`** | **`15,068 tok/s`** (`36.8초`, `4/4` 정확 회수) / **`74.1초`** (`976K`) | 200페이지 분량의 서로 다른 코드베이스 4개를 동시 처리해도 OOM·신규 Xid 0건. |
| **🔬 정밀 평가·퍼플렉시티 (`echo: true, logprobs: 1, max_tokens: 0`)** | `L = 100..256` 최대 편차 **`0.000000`** (재현 편차 **`0.000000`**) | 프롬프트 길이와 무관하게 접두사 로그 확률이 비트 단위로 일치하며 OpenAI 4필드 및 LoRA/GLP 지원. |
| **⚡ 캐시된 문맥에 이어서 질문 (`32K` / `256K`)** | **`0.033초`** / **`0.028초`** (`859만 tok/s`) | 멀티턴 대화 및 코드 수정 시 즉시 응답하며, `T=0` 에서 콜드/웜 출력이 비트 단위로 동일합니다. |
| **✍️ 수학·코드·다중 동시 대화 (단일 vs 32명 동시)** | 단일 **`121.0`** (수학) · **`117.3`** (코드) · 32동시 **`378.7 tok/s`** | `ramp C=8` **`4.22초` PASS**, 32명 동시 요청도 오류 없이 안정 처리 (`32/32`). |
| **🛡️ 프로덕션 복원력 (중단 회수 · 선택적 503 · 6테넌트 폭주)** | 연결 중단 회수 **`0.225초`** · 폭주 **`7.50초`** 전 통과 · 신규 Xid **`0`** | `<think>` 중 끊겨도 225 ms 만에 GPU 슬롯 회수, 메모리 압박 시 초대형 요청만 HTTP 503 으로 선별 차단. |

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
| **콜드 단일 Prefill (`pp65K` / `pp131K` / `pp262K`)** | **`14,727` / `15,027` / `14,618 tok/s`** | **`20,451–20,625 tok/s`** | 100% NIAH · Echo-Logprobs 길이 불변 편차 **`0.000000`** |
| **TRUE 1M 콜드 NIAH (`976K` 토큰)** | **`13,176 tok/s`** (**`74.10 s`**) | **`20,736 tok/s`** (`47.26 s`) | **정확 일치 PASS** · LoRA+GLP 1M SP4 지원 |
| **에이전트 `3.5K` 프리픽스 재사용 / 파일 편집 PLD** | **`96.4%` 적중 (`3.15×`)** / **`174.6 tok/s`** | — | DSML 누출 `0/7` · `count_tokens` `336==336` · 중단 `0.225 s` |
| **단일 스트림 `C=1` (수학 / 코드 / 산문)** | **`121.0` / `117.3` / `77.3–79.1 tok/s`** | — | `T=0` 콜드=웜 해시 **`match=true`** · 32K 웜 재사용 `0.033 s` |
| **고동시성 `C=4 / C=8 / C=16 / C=32` + `ramp C=8`** | **`153.5 / 188.6 / 267.9 / 378.7 tok/s`** | — | `ramp C=8` **`PASS 4.22 s`** · `C=32` `32/32` PASS |
| **6테넌트 동시 Agent+프로덕션 폭주** | **`7.50 s` 전 통과 · `active_slots=0`** | — | 2×60K+4 SSE+Vision+Agent+JSON+4 중단+Echo-LP · 신규 Xid `0` |

---

## 빠른 시작 (빌드 · 감사 · 4노드 실행)

```bash
# 1. 공식 DeepSeek-V4.1-Flash-1214 다운로드 (Rank 0 에만 저장, Worker 는 0 GiB)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. 경고 제로 빌드 · 150/150 테스트 · 266/266 듀얼 SASS 감사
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
