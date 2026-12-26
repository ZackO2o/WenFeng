<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="168" />
</p>

<h1 align="center">WenFeng v1.17.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <strong>한국어</strong>
</p>

<p align="center">
  <strong>의존성 제로 순수 Rust + Blackwell <code>sm_121a</code> Hugging Face Safetensors 직접 추론 엔진 (4&times; NVIDIA DGX Spark / GB10 전용)</strong><br/>
  <em>100% 네이티브 무손실 <code>--mode lossless</code> (<code>&Delta;NLL = 0.000000</code>) &middot; <strong>Prose <code>95.5</code> 콜드 / <code>187.5</code> 웜 &middot; Code <code>116.3</code> &middot; <code>12.5K</code> 콜드 Prefill (<code>985K</code> 1M PASS) &middot; <code>C=32</code> <code>394.9</code> / <code>377.2</code> (<code>T=1.0</code>)</strong> &middot; <code>282/282</code> 0-Spill &middot; <code>200/200</code> 테스트</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.17.0-10b981?style=flat-square" alt="Release v1.17.0" />
  <img src="https://img.shields.io/badge/Lossless_C1-Prose_95.5_%C2%B7_Code_116.3_tok%2Fs-059669?style=flat-square" alt="Lossless C=1" />
  <img src="https://img.shields.io/badge/Lossless_Prefill-12%2C540_Peak_%C2%B7_1M_11%2C296-14b8a6?style=flat-square" alt="Lossless Prefill" />
  <img src="https://img.shields.io/badge/C%3D32-394.9_T0_%C2%B7_377.2_T1.0_%C2%B7_0_Xids-f59e0b?style=flat-square" alt="C=32" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-282%2F282_0--Spill_%C2%B7_0_Odd--UR-0ea5e9?style=flat-square" alt="282/282 0-Spill" />
  <img src="https://img.shields.io/badge/Tests-200%2F200_PASS_%C2%B7_0_Warn-3b82f6?style=flat-square" alt="200/200 PASS" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python_Core-6366f1?style=flat-square" alt="Zero Deps" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.17.0 실측 벤치마크](assets/wenfeng_benchmarks.png)

---

## 한눈에 보기

**WenFeng** 은 무개조·무양자화 **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`** (189 GiB Engram + 32층 BF16 Vision 포함)를 Hugging Face `*.safetensors` 에서 **4대의 NVIDIA DGX Spark (GB10)** 로 직접 추론합니다 (**외부 Rust crate 0 · 코어 Python 0 · 오프라인 변환 없음 · Worker 디스크 `0 GiB`**).

| 실무 시나리오 (`4× GB10` · `<= 2,200 MHz ClockGuard`) | `--mode lossless` *(기본)* | 검증 요약 |
|---|---:|---|
| **📖 콜드 프리필 (`128K` 피크 / `256K` / `512K` / TRUE `1M` 985K)** | **`12,540` / `12,320` / `12,003` / `11,296 tok/s`** | **985K 콜드 토큰**을 `87.2 s` 만에 완전 무손실 판독 (`ΔNLL = 0.000000`). |
| **✍️ 단일 vs 고동시성 (`C=1` / `C=16` / `C=32`)** | **`95.5–187.5` / `274.4` / `394.9 tok/s`** | MXFP8 3L D-Spark + 1-Shot Batched Tree-Alt Markov (Prose `95.5`/`187.5` · Code `116.3` · Math `112.3`) · `C=32 T=1.0 377.2`. |
| **⚡ 웜 캐시 재사용 (`32K` Prefix Cache)** | **`0.033초`** (`72×` 가속) | `T=0` 콜드=웜 비트 단위 완전 일치 (`match=true`). |
| **🧬 단일 베이스 LoRA / GLP &amp; 제로 역전파 베이커** | **`99.3%` 제로카피 KV 공유** · **`0.75 MiB`** | `L21–L39` 능력 보호 ReLU 반공간 플러그인 (`ΔNLL = -0.0113` · XSTest `10/10` · `120.9 tok/s`). |
| **🤖 코딩 에이전트 · 무결점 SSE &amp; Swarm** | **`0` 깨진 SSE** · **`0` `loop_detected`** | HTTP `chunked` SSE, `<= 4 KiB` 도구 인자 청킹, 제로할당 정수 BPE, `Int(i64)` JSON, `WF-CopySAM`, `/v1/responses` `sequence_number`. |

---

## 4대 핵심 아키텍처

1. **100% 무손실 Blackwell `sm_121a` 코어**: 네이티브 `MXFP8 × MXFP4` 384 전문가 MoE, 2-Barrier 200GbE RoCEv2 Ring4, 3-bit 차분 UE8M0 RAM 상주 Engram (`+3.78 GiB` UMA 확보), 탄력 CUDA VMM 1M KV 풀, `271/271` 0-Spill &amp; 0-Odd-UR `LDGSTS` SASS 듀얼 게이트.
2. **프로덕션 프로토콜 &amp; 정보이론 컨텍스트 가드**: OpenAI / Anthropic / `/v1/responses` / `/v1/nll` / `/v1/probe/hidden`, 멀티이미지 `<= 4,096`행 청크 RDMA, `#/$defs` JSON Schema FSM, 3-Regime 노이즈 게이트 (`-99.0%`), `128 B` `EvictionBloom`, RFC 2104 `HMAC-SHA256` 테넌트 격리.
3. **제로카피 핫플러그 &amp; 제로 역전파 베이커**: 최대 7개 PEFT LoRA + 7개 GLP v1–v4 무중단 로드, Gram-Trace 신뢰영역 감사, 활성 요청 `409 Conflict` 안전 언로드 보호, 세대 격리 `spec_alias_salt`, [bake_orth_lora.py](tools/wenfeng-lora-trainer/bake_orth_lora.py) 내장.
4. **GB10 하드웨어 자가치유**: `ClockGuard <= 2,200 MHz` + `<= 900 MHz` 자동 재잠금, `>= 85°C` 감시, cgroup v2 `MemGuard`, RAII Graph 캡처 보호, `catch_unwind` 경계 (신규 Xid `0` · Swap 증가 `0 B`).

---

## 빠른 시작

```bash
# 1. 공식 가중치를 Rank 0 에만 다운로드 (Worker 는 0 GiB)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. 경고 제로 빌드 · 200/200 단위 테스트 · 282/282 SASS 감사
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
