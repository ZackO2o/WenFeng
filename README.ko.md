<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="168" />
</p>

<h1 align="center">WenFeng v1.23.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <strong>한국어</strong>
</p>

<p align="center">
  <strong>의존성 제로 순수 Rust + Blackwell <code>sm_121a</code> Hugging Face Safetensors 직접 추론 엔진 (4&times; NVIDIA DGX Spark / GB10 전용)</strong><br/>
  <em>100% 네이티브 무손실 <code>--mode lossless</code> &middot; <code>&le; 2,200 MHz</code> ClockGuard &middot; <strong>공식 SparkModelBench Protocol v5: 종합 <code>88.9</code> (2200MHz 무손실 #1) &middot; Quality <code>25.0/25.0</code> &middot; Fidelity <code>20.0/20.0</code> &middot; Concurrency <code>8.0/8.0</code> (<code>C8 = 447.5 tok/s</code>) &middot; Structured <code>309.4</code> / Code <code>107.8</code> / Prose <code>71.1 tok/s</code> &middot; 131K 콜드 프리필 <code>16,935 tok/s</code></strong> &middot; <code>-3,713</code> LOC 감축 &middot; <code>271/271</code> 0-Spill &middot; <code>270/270</code> 테스트</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.23.0-10b981?style=flat-square" alt="Release v1.23.0" />
  <img src="https://img.shields.io/badge/SparkModelBench_v5-88.9_%C2%B7_%231_2200MHz_Lossless-059669?style=flat-square" alt="SparkModelBench v5 88.9" />
  <img src="https://img.shields.io/badge/Quality_%26_Fidelity-25.0%2F25_%C2%B7_20.0%2F20_%C2%B7_24%2F24_Needles-14b8a6?style=flat-square" alt="Quality 25/25 Fidelity 20/20" />
  <img src="https://img.shields.io/badge/Concurrency-8.0%2F8_%231_%C2%B7_C8_447.5_tok%2Fs-f59e0b?style=flat-square" alt="Concurrency 8.0/8" />
  <img src="https://img.shields.io/badge/Lossless_Decode-Struct_309.4_%C2%B7_Code_107.8_%C2%B7_Prose_71.1-eab308?style=flat-square" alt="Lossless Decode" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-271%2F271_0--Spill_%C2%B7_0_Odd--UR-0ea5e9?style=flat-square" alt="271/271 0-Spill" />
  <img src="https://img.shields.io/badge/Tests-270%2F270_PASS_%C2%B7_0_Warn-3b82f6?style=flat-square" alt="270/270 PASS" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python_Core-6366f1?style=flat-square" alt="Zero Deps" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.23.0 공식 SparkModelBench Protocol v5 벤치마크](assets/wenfeng_benchmarks.png)

---

## 한눈에 보기

**WenFeng** 은 무개조·무양자화 **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`** (189 GiB Engram + 32층 BF16 Vision 포함)를 Hugging Face `*.safetensors` 에서 **4대의 NVIDIA DGX Spark (GB10)** 로 직접 추론합니다 (**외부 Rust crate 0 · 코어 Python 0 · 오프라인 변환 없음 · Worker 디스크 `0 GiB`**).

| 공식 SparkModelBench Protocol v5 (`4× GB10` · `<= 2,200 MHz` 무손실) | 실측치 (`--mode lossless`) | 검증 요약 |
|---|---:|---|
| **🏆 공식 종합 점수 (TP4 · `2,200 MHz` 락)** | **`88.9` (`88.93`)** | **2,200 MHz 무손실 엔진 #1** (`VALIDATION_ERRORS: []`) · **Quality `25.0/25.0`** (`12/12` 태스크 · `15/15` 게이트) · **Fidelity `20.0/20.0`** (`24/24` 니들 · `32K NLL 0.5547`). |
| **📖 콜드 프리필 (`8K / 32K / 65K / 131K / 262K`)** | **`12.2K / 16.4K / 16.9K / 16.9K / 16.6K tok/s`** | `cold_cache_verified: true` (`2,190–2,197 MHz`) · 웜 리플레이 **`6.0/6.0`** (262K `14.77M tok/s`, `82.55 GiB/카드`, `74.3 s` 부팅). |
| **✍️ 공식 무손실 디코드 (`Structured / Code / Prose`)** | **`309.4 / 107.8 / 71.1 tok/s`** | `15/15` 게이트 통과 · `geomean = 133.3 tok/s` · **Structured `309.4 tok/s` 전체 리더보드 #1** (100% 타깃 검증 무손실). |
| **🚀 다중 동시성 (`C1 / C2 / C4 / C8`)** | **`107.1 / 188.1 / 270.6 / 447.5 tok/s`** | **Concurrency `8.0 / 8.0` 만점 (전체 리더보드 #1)**, `C8` 최대 `473.8 tok/s`, 중단 0 · Xid 0. |
| **⚡ 스태거드 `C4` (`4× 16K` 동시 프리필 + 디코드)** | **`15.83 s` · 최대 정지 `0.57 s`** | `100%` 완료 (`3.0/3.0`) · `max_gap 0.57 s` (`3.0/3.0` 만점). |
| **🧹 `v1.23.0` 경량화 리팩토링 &amp; 무결점 검증** | **`-3,713` LOC · `271/271` 0-Spill** | 죽은 CUDA 커널 16개 · 불필요 환경변수 70+ 제거, P0 D-Spark FFN 폴백 수정, `270/270` 단위 · `16/16` 프로덕션 E2E 전항 통과, 경고 0. |

---

## 4대 핵심 아키텍처

1. **100% 무손실 Blackwell `sm_121a` 코어**: 네이티브 `MXFP8 × MXFP4` 384 전문가 MoE (2-CTA/SM `128×64` W1W3 · Rank-0 제로카피 2-Hop Engram Scatter `4×` 절감 · 512B 병합 `.sys` W2 리듀서 `27×` · 192-CTA 상주 Engram 언팩 `283×` · 융합 `QKVNorm+RoPE`), 2-Barrier 200GbE RoCEv2 Ring4 (`ro_mr=1` · `slab=posix` · `TINY_BASE=2048` · `idx_kslab=131072`), 8-Way S3-FIFO `io_uring` Engram, 탄력 CUDA VMM 1M KV 풀, `271/271` 0-Spill &amp; 0-Odd-UR `LDGSTS` SASS 듀얼 게이트 (전체 `wf_*` 포함).
2. **프로덕션 프로토콜 &amp; 정보이론 컨텍스트 가드**: OpenAI / Anthropic / `/v1/responses` / `/v1/nll` / `/v1/probe/hidden`, 멀티이미지 `<= 4,096`행 청크 RDMA, `#/$defs` JSON Schema FSM, 3-Regime 노이즈 게이트 (`-99.0%`), `128 B` `EvictionBloom`, RFC 2104 `HMAC-SHA256` 테넌트 격리.
3. **제로카피 핫플러그 &amp; 제로 역전파 베이커**: 최대 7개 PEFT LoRA + 7개 GLP v1–v4 무중단 로드, Gram-Trace 신뢰영역 감사, 활성 요청 `409 Conflict` 안전 언로드 보호, 세대 격리 `spec_alias_salt`, [bake_orth_lora.py](tools/wenfeng-lora-trainer/bake_orth_lora.py) 내장.
4. **GB10 하드웨어 자가치유**: `ClockGuard <= 2,200 MHz` + `<= 900 MHz` 자동 재잠금, `>= 85°C` 감시, cgroup v2 `MemGuard`, RAII Graph 캡처 보호, `catch_unwind` 경계 (신규 Xid `0` · Swap 증가 `0 B`).

---

## 빠른 시작

```bash
# 1. 공식 가중치를 Rank 0 에만 다운로드 (Worker 는 0 GiB)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. 경고 제로 빌드 · 270/270 단위 테스트 · 271/271 SASS 감사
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
