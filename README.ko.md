<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="168" />
</p>

<h1 align="center">WenFeng v1.22.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <strong>한국어</strong>
</p>

<p align="center">
  <strong>의존성 제로 순수 Rust + Blackwell <code>sm_121a</code> Hugging Face Safetensors 직접 추론 엔진 (4&times; NVIDIA DGX Spark / GB10 전용)</strong><br/>
  <em>100% 네이티브 무손실 <code>--mode lossless</code> (<code>&Delta;NLL = 0.000000</code>) &middot; <strong>클러스터 VRAM <code>-16.16 GiB</code> 절감 (<code>82.61 GiB/카드</code>) &middot; 4-Rank Vision DP <code>5.40s</code> (43&times;720p) / <code>0.36s</code> 텍스트 일시정지 &middot; 0층 리플레이 <code>4.0ms</code> (45K) / <code>14.3ms</code> (250K) &middot; Agent <code>219.3</code> / Math <code>120.0</code> / JSON <code>106.2</code> / 융합 GLP <code>85.5</code> / Prose <code>83.2</code> &middot; <code>C=32</code> <code>397.2</code></strong> &middot; <code>288/288</code> 0-Spill &middot; <code>270/270</code> 테스트</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.22.0-10b981?style=flat-square" alt="Release v1.22.0" />
  <img src="https://img.shields.io/badge/4--Rank_Vision_DP-5.40s_43x720p_%C2%B7_0.36s_Pause-14b8a6?style=flat-square" alt="4-Rank Vision DP" />
  <img src="https://img.shields.io/badge/0--Layer_Replay-4.0ms_@45K_%C2%B7_14.3ms_@250K-059669?style=flat-square" alt="0-Layer Replay" />
  <img src="https://img.shields.io/badge/Lossless_C1-Agent_219.3_%C2%B7_Math_120.0_%C2%B7_JSON_106.2-f59e0b?style=flat-square" alt="Lossless C=1" />
  <img src="https://img.shields.io/badge/C%3D32-397.2_T0_%C2%B7_373.7_T1.0_%C2%B7_0_Xids-eab308?style=flat-square" alt="C=32" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-288%2F288_0--Spill_%C2%B7_0_Odd--UR-0ea5e9?style=flat-square" alt="288/288 0-Spill" />
  <img src="https://img.shields.io/badge/Tests-270%2F270_PASS_%C2%B7_0_Warn-3b82f6?style=flat-square" alt="270/270 PASS" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python_Core-6366f1?style=flat-square" alt="Zero Deps" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.22.0 실측 벤치마크](assets/wenfeng_benchmarks.png)

---

## 한눈에 보기

**WenFeng** 은 무개조·무양자화 **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`** (189 GiB Engram + 32층 BF16 Vision 포함)를 Hugging Face `*.safetensors` 에서 **4대의 NVIDIA DGX Spark (GB10)** 로 직접 추론합니다 (**외부 Rust crate 0 · 코어 Python 0 · 오프라인 변환 없음 · Worker 디스크 `0 GiB`**).

| 실무 시나리오 (`4× GB10` · `<= 2,200 MHz ClockGuard`) | `--mode lossless` *(기본)* | 검증 요약 |
|---|---:|---|
| **📖 콜드 프리필 &amp; VRAM 압축 (`131K` / `262K` / `524K` / TRUE `1M`)** | **`16,312` / `16,072` / `14,343` / `14,570 tok/s`** | **무손실 MoE Scale 압축으로 `-4.04 GiB/카드` (`-16.16 GiB` 클러스터 절감, `0.00000 KL`)** + `L39 M=1` 슬라이스 + `W13_CSZ=512` (`75.5 s` 부팅, `MemAvailable = 26,160 MiB`). |
| **✍️ 단일 vs 고동시성 (`C=1` / `C=16` / `C=32`)** | **`83.2–219.3` / `271.0` / `397.2 tok/s`** | **융합 D-Spark Tap + 레지스터 내 융합 GLP** (무검열 GLP 산문 **`85.5 tok/s`**) · Agent `write_file` **`219.3 tok/s`** · Math **`120.0`** · Code **`107.9`** · JSON **`106.2`** · Prose **`83.2`** · `C=32` **`397.2 tok/s`**. |
| **⚡ 0층 `LAST_HIDDEN_REPLAY` 즉시 리플레이 (`45K` / `250K` 정확 일치)** | **`4.0 ms`** (`822×`) · **`14.3 ms`** (`1,090×`) | `10 KB` 은닉 벡터 및 홀수 길이 CSA2 carry 스냅샷으로 40층 전체를 생략하고 0-ULP 정확 일치 리플레이 (`T=0 match=true`). |
| **🧬 단일 베이스 LoRA / GLP &amp; 제로 역전파 베이커** | **`99.3%` 제로카피 KV 공유** · **`144.1 tok/s` GLP (`+67.5%`)** | `L21–L39` 능력 보호 ReLU 반공간 플러그인 (`alpha=0.60` · GLP `SEG_GRAPH` + 동적 Hot-Vocab 로 **`144.1 tok/s`**). |
| **🖼️ 4-Rank 분산 Vision DP + 텍스트 디코드 인터리빙 (`43× 720p` PNG)** | **`5.40 s` TTFT · `0.36 s` 최대 정지** | 4대 Spark가 32층 BF16 Vision (`~926 MiB/카드`, `0.47 s` RDMA 동기화)을 공유하고 8스레드 병렬 CPU 전처리 + 4이미지 마이크로배치마다 활성 텍스트 스트림으로 양보 (`0-ULP` 완전 무손실). |
| **🤖 코딩 에이전트 · 멀티모달 &amp; 네이티브 `/swarm`** | **`12.7–20.7 ms` SSE** · **`<= 4.7s` 데이터 하트비트** | **500ms 주기 Issue #73/#77 데이터 하트비트** (실측 `4.70s`), stop 경계 `logprobs` 접두사 보존, 노이즈 제거 심볼 Fail-Closed Bloom, `/v1/state/*` &amp; `/v1/cache/*` 통합 구조화 에러, 엄격한 TTL/동시성 검증, `/v1/state/fork` 메타데이터 완전 상속 ([docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md)). |

---

## 4대 핵심 아키텍처

1. **100% 무손실 Blackwell `sm_121a` 코어**: 네이티브 `MXFP8 × MXFP4` 384 전문가 MoE (2-CTA/SM `128×64` W1W3 · Rank-0 제로카피 2-Hop Engram Scatter `4×` 절감 · 512B 병합 `.sys` W2 리듀서 `27×` · 192-CTA 상주 Engram 언팩 `283×` · 융합 `QKVNorm+RoPE`), 2-Barrier 200GbE RoCEv2 Ring4 (`ro_mr=1` · `slab=posix` · `TINY_BASE=2048` · `idx_kslab=131072`), 8-Way S3-FIFO `io_uring` Engram, 탄력 CUDA VMM 1M KV 풀, `288/288` 0-Spill &amp; 0-Odd-UR `LDGSTS` SASS 듀얼 게이트 (전체 `wf_*` 포함).
2. **프로덕션 프로토콜 &amp; 정보이론 컨텍스트 가드**: OpenAI / Anthropic / `/v1/responses` / `/v1/nll` / `/v1/probe/hidden`, 멀티이미지 `<= 4,096`행 청크 RDMA, `#/$defs` JSON Schema FSM, 3-Regime 노이즈 게이트 (`-99.0%`), `128 B` `EvictionBloom`, RFC 2104 `HMAC-SHA256` 테넌트 격리.
3. **제로카피 핫플러그 &amp; 제로 역전파 베이커**: 최대 7개 PEFT LoRA + 7개 GLP v1–v4 무중단 로드, Gram-Trace 신뢰영역 감사, 활성 요청 `409 Conflict` 안전 언로드 보호, 세대 격리 `spec_alias_salt`, [bake_orth_lora.py](tools/wenfeng-lora-trainer/bake_orth_lora.py) 내장.
4. **GB10 하드웨어 자가치유**: `ClockGuard <= 2,200 MHz` + `<= 900 MHz` 자동 재잠금, `>= 85°C` 감시, cgroup v2 `MemGuard`, RAII Graph 캡처 보호, `catch_unwind` 경계 (신규 Xid `0` · Swap 증가 `0 B`).

---

## 빠른 시작

```bash
# 1. 공식 가중치를 Rank 0 에만 다운로드 (Worker 는 0 GiB)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. 경고 제로 빌드 · 270/270 단위 테스트 · 288/288 SASS 감사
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
