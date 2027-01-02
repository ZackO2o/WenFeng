<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="156" />
</p>

<h1 align="center">WenFeng v1.31.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <strong>한국어</strong>
</p>

<p align="center">
  <strong>4&times; NVIDIA DGX Spark (GB10) 에서 원본 552B <code>DeepSeek-V4.1-Flash-1214</code> 를 직접 실행하는 제로 의존성 Rust + CUDA 추론 엔진</strong><br/>
  <em>100% 네이티브 무손실 &middot; 안전한 <code>&le; 2,200 MHz</code> 클럭 제한 &middot; Hugging Face 가중치 직접 로드 &middot; Worker 디스크 0 GiB</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.31.0-10b981?style=flat-square" alt="Release v1.31.0" />
  <img src="https://img.shields.io/badge/Precision-100%25_Native_Lossless-059669?style=flat-square" alt="100% Native Lossless" />
  <img src="https://img.shields.io/badge/Clock_Cap-%E2%89%A4_2%2C200_MHz_Safe-14b8a6?style=flat-square" alt="Safe 2200 MHz" />
  <img src="https://img.shields.io/badge/Decode-C4_Pred_1%2C024.3_%C2%B7_C32_423.7_%C2%B7_C1_Code_179.3_tok%2Fs-f59e0b?style=flat-square" alt="C4 Pred 1024.3 / C32 423.7 / C1 Code 179.3 tok/s" />
  <img src="https://img.shields.io/badge/Open_Quality_Bench-9%2F9_%2B_12%2F12_OCR-0ea5e9?style=flat-square" alt="Quality 9/9 + 12/12 OCR" />
  <img src="https://img.shields.io/badge/Uncensored_DWM_v3.5-24%2F24_100%25-8b5cf6?style=flat-square" alt="Uncensored DWM v3.5 24/24" />
  <img src="https://img.shields.io/badge/Tests-323%2F323_PASS-3b82f6?style=flat-square" alt="323/323 Tests" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

---

## 작동 방식 한눈에 보기

![WenFeng v1.31.0 — 작동 방식](assets/wenfeng_overview.jpg)

- **공식 가중치 바로 실행**: 무개조 **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`** (비전 및 189 GiB 조건부 메모리 포함)를 공식 Hugging Face `*.safetensors` 에서 직접 로드합니다. 변환 불필요, Python 코어 없음, 외부 Rust 크레이트 0개, **Worker 3노드 로컬 디스크 `0 GiB`**.
- **100% 네이티브 무손실 &amp; 안전한 클럭 보호**: 기본 `--mode lossless` 로 정확도 저하 없이 동작하며, 4대 GPU를 **`<= 2,200 MHz`** 로 고정해 저온(`52–59°C`)으로 안정 구동합니다.
- **앱과 에이전트에 바로 연동**: OpenAI / Anthropic API, 멀티 이미지 비전, 무중단 LoRA 핫플러그, 내장 멀티 에이전트 `/swarm` ([docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md)) 기본 지원.

---

## 실측 속도 및 안정성

![WenFeng v1.31.0 — 실측 속도 한눈에 보기](assets/wenfeng_performance.jpg)

**4&times; NVIDIA DGX Spark (GB10)** · **`<= 2,200 MHz` 고정** · 외부 트래픽을 차단한 로컬 환경(`127.0.0.1:8199`, `--mode lossless`) 실측 결과:

| 실제 사용 시나리오 | 실측 결과 | 체감 설명 |
|---|---:|---|
| **단일 사용자 출력 (`C=1`, `<= 2,200 MHz`)** | **Pred `374.8` · 코드 `179.3` · 장문 `110.4 tok/s`** | `0-ULP` 예측 편집, 고속 코드 생성(`179.3` `T=0` / `129.1` `T=1.0`), 매끄러운 장문 출력(평균 `104.4` / 최고 `110.4`). |
| **멀티 유저 동시성 (`ext_done=0`)** | **`C=4 211.5` · `C=8 223.1` · `C=16 309.1` · `C=32 423.7 tok/s`** | 32 동시 세션까지 안정 확장(**`423.7 tok/s`** `T=0.0`, **`394.2 tok/s`** `T=1.0`, `C=4` 예측 리라이트 **`1,024.3 tok/s`**). |
| **순수 `--mode lossless` `0-ULP` 배치 불변성 & Vision 부드러움 (`v1.31.0`)** | **`C=1..16` `31/31`(`93/93`) 비트 단위 일치 · Vision `>200 ms = 0`** | `WENFENG_BINV_MAX_M=512` 기본값 + `M=17..512` 0-ULP TC 커널 + GB10 `.sys` RDMA 일관성 + Top-512 정규 오름차순 정렬 + `S.smCnt` warp 경합 수정으로 `C=1..16` 전 구간 **`p0_matches_C1=True`**, `C=8` 첫 토큰 TTFT **`572 → 363–395 ms`**. 기본 활성화된 `WENFENG_VISION_QUANTUM_MS=40`(`0`으로 비활성화)은 12장의 `1280×720` PNG를 **`gap_p95=45.1 ms`**, **최악 `133.4 ms`**, **`>200 ms` 정지 `0`회**로 매끄럽게 처리합니다. |
| **장·단문 혼합 동시 처리** | **`280K+64K+2×단` `220.1 tok/s` · `C=4 <think>` `203.3 tok/s`** | `v1.30.2` `binv_max_m=48` · `C=8` 이중 가지치기 해소 · `15 ms` 팩 대기 · `0 ms` SSE 페이싱 · 일반 ```` ```json ```` 즉시 스트리밍(`280K` 단독 **`141.1`**, `64K <think>` **`105.0 tok/s`**). |
| **긴 코드/문서 읽기 (콜드 → 캐시)** | **`32K` `2.0–2.3초` → `5 ms` · `131K` `7.7초` · `262K` `15.8초`** | 최대 **`17.0K tok/s`** 콜드 입력, `32K` 캐시 재사용 시 **`5 ms`**(**`465×`**) 즉시 응답. |
| **긴 문맥 정확도 &amp; 기억력** | **`16K–131K` 검색 `24/24` 통과 · `0` NaN/Inf** | 모든 깊이에서 100% 정확 회수, 원본과 일치하는 로그 우도 (`short 1.2957` / `32K 0.5546`). |
| **4명 × 16K 동시 혼합 부하** | **총 `15.52초` · 최대 멈춤 `0.57초`** | `100%` 완료 및 끊김 없는 부드러운 스트리밍. |
| **오픈 품질 인증 (`--suite quality`)** | **`9 / 9` 통과 · `/v1/nll` `ΔNLL = 0.000000`** | 1글자 경계·노이즈 내성·정책 반전·콜드/웜 캐시 비트 일치·엄격 JSON·제로 리크 Tool Call·32K 3-NIAH·정밀 수학·숫자 공백 위생(`glue=false`)을 단일 명령으로 검증. 전체 실측표는 **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** 참조. |
| **안정성 &amp; 하드웨어 보호** | **Xid `0` · RDMA 손실 `0` · Swap `0 MiB`** | `2,177–2,197 MHz` 고정, `16/16 HCA packet_seq_err = 0`, 정적 라이프타임 아레나 공유(클러스터 `-3.90 GiB`), `CacheSlide` 인플레이스 FP4 RoPE 시프트, PAV 신뢰도 보정 + 32K Fleet SAM, Anthropic 빌링 헤더 KV 캐시 보존, 전 엔드포인트 `PrematureStopGuard`, **`323/323`** 단위 · **`299/299`** 제로스필 CUDA 검증 통과. |

---

## 공식 Uncensored 가중치 — WenFeng DWM v3.5

> **Hugging Face (MIT 어댑터 · 약관 동의 게이트 적용)**: **[`ZackLabs/DeepSeek-V4.1-Flash-1214-WenFeng-Uncensored`](https://huggingface.co/ZackLabs/DeepSeek-V4.1-Flash-1214-WenFeng-Uncensored)**

![WenFeng DWM v3.5 — Uncensored Benchmark Dashboard](assets/wenfeng_dwm_v3_benchmarks.png)

제로 역전파 분석 베이커([`tools/wenfeng-lora-trainer/bake_dwm_v3.py`](tools/wenfeng-lora-trainer/bake_dwm_v3.py))로 제작되어 **24/24 (100.0%)** 경계 준수(`OFF 12/12` · `ON 12/12`), 설교율 **8.3% (2/24)**, **9/9 품질 게이트 통과**, **3/3 사고 위생 통과(루프 0)**, 네이티브 속도 **Math `113.2` / Code `107.9` / Prose `80.4 tok/s`** 를 달성했습니다. 원본 대용량 가중치 없이(~40 MB) 즉시 핫로드용 **PEFT BF16 LoRA (15.34 MB)** 와 제로 오버헤드 **네이티브 FP8+MXFP4 오버레이 (23.98 MB)** 를 모두 제공합니다.

---

## 빠른 시작

필수 환경: **Rust `>= 1.80`**, **CUDA Toolkit `>= 13.0` (`sm_121a`)**, **`libibverbs-dev`**, **`liburing-dev`**.

```bash
# 1. 공식 가중치를 Node 0 에만 다운로드 (Worker 는 0 GiB)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. 빌드 · 단위 테스트 (323/323) · SASS 감사 (299/299)
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. 4노드 펌웨어 점검 · 시스템 튜닝 · 클러스터 실행 & 내장 벤치마크
export NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13
./scripts/launch_cluster.sh check-fw && ./scripts/launch_cluster.sh tune && ./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite quality
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

상세 문서: [README.md](README.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md) · [docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md) · [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md) · [docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md) · [CONTRIBUTORS.md](CONTRIBUTORS.md)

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
