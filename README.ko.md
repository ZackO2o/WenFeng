<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="168" />
</p>

<h1 align="center">WenFeng v1.20.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <strong>한국어</strong>
</p>

<p align="center">
  <strong>의존성 제로 순수 Rust + Blackwell <code>sm_121a</code> Hugging Face Safetensors 직접 추론 엔진 (4&times; NVIDIA DGX Spark / GB10 전용)</strong><br/>
  <em>100% 네이티브 무손실 <code>--mode lossless</code> (<code>&Delta;NLL = 0.000000</code>) &middot; <strong><code>17.0K</code> 콜드 Prefill (TRUE <code>1M</code> <code>14.6K</code> / <code>66.9s</code>) &middot; Code <code>117.3</code> / JSON <code>84.4–127.0</code> (+183%) / Agent <code>146.6</code> / GLP <code>144.1</code> &middot; <code>C=32</code> <code>396.3</code> &middot; <code>12.7ms</code> <code>/swarm</code></strong> &middot; <code>285/285</code> 0-Spill &middot; <code>262/262</code> 테스트</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.20.0-10b981?style=flat-square" alt="Release v1.20.0" />
  <img src="https://img.shields.io/badge/Lossless_Prefill-16%2C975_Peak_%C2%B7_1M_14%2C570-14b8a6?style=flat-square" alt="Lossless Prefill" />
  <img src="https://img.shields.io/badge/Lossless_C1-Code_117.3_%C2%B7_JSON_127.0_%C2%B7_Agent_146.6-059669?style=flat-square" alt="Lossless C=1" />
  <img src="https://img.shields.io/badge/C%3D32-396.3_T0_%C2%B7_392.4_T1.0_%C2%B7_0_Xids-f59e0b?style=flat-square" alt="C=32" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-285%2F285_0--Spill_%C2%B7_0_Odd--UR-0ea5e9?style=flat-square" alt="285/285 0-Spill" />
  <img src="https://img.shields.io/badge/Tests-262%2F262_PASS_%C2%B7_0_Warn-3b82f6?style=flat-square" alt="262/262 PASS" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python_Core-6366f1?style=flat-square" alt="Zero Deps" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.20.0 실측 벤치마크](assets/wenfeng_benchmarks.png)

---

## 한눈에 보기

**WenFeng** 은 무개조·무양자화 **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`** (189 GiB Engram + 32층 BF16 Vision 포함)를 Hugging Face `*.safetensors` 에서 **4대의 NVIDIA DGX Spark (GB10)** 로 직접 추론합니다 (**외부 Rust crate 0 · 코어 Python 0 · 오프라인 변환 없음 · Worker 디스크 `0 GiB`**).

| 실무 시나리오 (`4× GB10` · `<= 2,200 MHz ClockGuard`) | `--mode lossless` *(기본)* | 검증 요약 |
|---|---:|---|
| **📖 콜드 프리필 (`64K–131K` 피크 / `262K` / `524K` / TRUE `1M` 975K)** | **`16,975` / `16,612` / `15,845` / `14,570 tok/s`** | **975K 콜드 토큰**을 **`66.9 s`** (v1.18.0 대비 `-4.4 s` / v1.17.0 대비 `-20.3 s` · 32K 피크 `17,600 tok/s`) 만에 완전 무손실 판독 (`ΔNLL = 0.000000`). |
| **✍️ 단일 vs 고동시성 (`C=1` / `C=16` / `C=32`)** | **`92.8–231.0` / `290.7` / `396.3 tok/s`** | 동적 Hot-Vocab MXFP8 3L D-Spark + 0-µs Schema 강제 토큰 JSON 투기 (**`84.4–127.0 tok/s`, `+183%`**) + Agent JSON 이스케이프 가상 PLD (`write_file` **`146.6 tok/s`**) · Code `117.3` · Math `116.7` · `C=32 T=1.0 392.4`. |
| **⚡ 웜 캐시 재사용 &amp; 고부하 TTFT (`32K` / `2× 92K` 병렬 하)** | **`0.033초`** (`72×`) · **`0.34–1.6 s`** | 기아 방지 SRTF 로 `2× 92K` 병렬 프리필 하에서도 TTFT 를 `37.5 s → 0.34–1.6 s` 로 단축 (`T=0 match=true`); Idle Power Guard (`300–2200 MHz` 비동기 절전 + 100 Hz 백오프). |
| **🧬 단일 베이스 LoRA / GLP &amp; 제로 역전파 베이커** | **`99.3%` 제로카피 KV 공유** · **`144.1 tok/s` GLP (`+67.5%`)** | `L21–L39` 능력 보호 ReLU 반공간 플러그인 (`alpha=0.60` · GLP `SEG_GRAPH` + 동적 Hot-Vocab 로 **`144.1 tok/s`**). |
| **🤖 코딩 에이전트 · 멀티모달 &amp; 네이티브 `/swarm`** | **`12.7–20.7 ms` SSE** · **`<= 5.1s` 데이터 하트비트** | **Issue #73 표준 데이터 하트비트** (대형 `write_file` 버퍼링 중 5초마다 `delta:{}`/`ping`/`response.in_progress`), JSON 이스케이프 재작성 `RunawayDetector` 면제, 0-SEGV 정상 종료, **4096 응답 보장 (`8192 high`) + `thinking_budget`/`thinking_mode`**, Fail-Closed `logprobs`, PNG `tRNS`, Unicode `/swarm` + `wenfeng swarm` CLI ([docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md)). |

---

## 4대 핵심 아키텍처

1. **100% 무손실 Blackwell `sm_121a` 코어**: 네이티브 `MXFP8 × MXFP4` 384 전문가 MoE (2-CTA/SM `128×64` W1W3 · Rank-0 제로카피 2-Hop Engram Scatter `4×` 절감 · 512B 병합 `.sys` W2 리듀서 `27×` · 192-CTA 상주 Engram 언팩 `283×` · 융합 `QKVNorm+RoPE`), 2-Barrier 200GbE RoCEv2 Ring4 (`ro_mr=1` · `slab=posix` · `TINY_BASE=2048` · `idx_kslab=131072`), 8-Way S3-FIFO `io_uring` Engram, 탄력 CUDA VMM 1M KV 풀, `285/285` 0-Spill &amp; 0-Odd-UR `LDGSTS` SASS 듀얼 게이트 (전체 `wf_*` 포함).
2. **프로덕션 프로토콜 &amp; 정보이론 컨텍스트 가드**: OpenAI / Anthropic / `/v1/responses` / `/v1/nll` / `/v1/probe/hidden`, 멀티이미지 `<= 4,096`행 청크 RDMA, `#/$defs` JSON Schema FSM, 3-Regime 노이즈 게이트 (`-99.0%`), `128 B` `EvictionBloom`, RFC 2104 `HMAC-SHA256` 테넌트 격리.
3. **제로카피 핫플러그 &amp; 제로 역전파 베이커**: 최대 7개 PEFT LoRA + 7개 GLP v1–v4 무중단 로드, Gram-Trace 신뢰영역 감사, 활성 요청 `409 Conflict` 안전 언로드 보호, 세대 격리 `spec_alias_salt`, [bake_orth_lora.py](tools/wenfeng-lora-trainer/bake_orth_lora.py) 내장.
4. **GB10 하드웨어 자가치유**: `ClockGuard <= 2,200 MHz` + `<= 900 MHz` 자동 재잠금, `>= 85°C` 감시, cgroup v2 `MemGuard`, RAII Graph 캡처 보호, `catch_unwind` 경계 (신규 Xid `0` · Swap 증가 `0 B`).

---

## 빠른 시작

```bash
# 1. 공식 가중치를 Rank 0 에만 다운로드 (Worker 는 0 GiB)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. 경고 제로 빌드 · 260/260 단위 테스트 · 285/285 SASS 감사
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. 4노드 클러스터 기동 & 내장 벤치마크
export NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13
./scripts/launch_cluster.sh check-fw && ./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

상세 문서: [README.md](README.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md) · [docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md) · [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md) · [CONTRIBUTORS.md](CONTRIBUTORS.md)

---

## Star History

<a href="https://www.star-history.com/?repos=ZackO2o%2FWenFeng&type=date&legend=top-left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&theme=dark&legend=top-left" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&legend=top-left" />
    <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&legend=top-left" />
  </picture>
</a>

---

License: **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** &copy; 2026 **ZackO2o**
