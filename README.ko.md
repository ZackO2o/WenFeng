<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="156" />
</p>

<h1 align="center">WenFeng v1.23.0</h1>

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
  <img src="https://img.shields.io/badge/release-v1.23.0-10b981?style=flat-square" alt="Release v1.23.0" />
  <img src="https://img.shields.io/badge/SparkModelBench_v5-87.8_%C2%B7_%231_2200MHz_Lossless-059669?style=flat-square" alt="SparkModelBench v5 87.8" />
  <img src="https://img.shields.io/badge/Accuracy_%26_Long--Context-20%2F20_%C2%B7_24%2F24_Needles-14b8a6?style=flat-square" alt="Accuracy 20/20" />
  <img src="https://img.shields.io/badge/8--User_Throughput-462.1_tok%2Fs_(%231)-f59e0b?style=flat-square" alt="8-User 462.1 tok/s" />
  <img src="https://img.shields.io/badge/Tests-270%2F270_PASS-3b82f6?style=flat-square" alt="270/270 Tests" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

---

## 한눈에 보는 실측 성능 (외부 트래픽 완전 차단 · 로컬 격리 측정)

**4&times; NVIDIA DGX Spark (GB10)** · **`<= 2,200 MHz` 고정** · 모든 외부 API 채널을 차단한 격리 환경(`127.0.0.1:8199`)에서 공식 [Enntity/sparkmodelbench](https://github.com/Enntity/sparkmodelbench) Protocol v5 7개 전체 레인을 실측한 결과입니다 (`VALIDATION_ERRORS: []`).

| 핵심 체감 지표 | 실측 결과 (`--mode lossless`) | 쉬운 설명 |
|---|---:|---|
| **공식 종합 점수 (SparkModelBench v5)** | **`87.8 / 100`** | **`2,200 MHz` 네이티브 무손실 엔진 #1** (공식 검증 오류 0). |
| **정확도 &amp; 긴 문맥 기억력** | **`20.0 / 20.0`** (`24/24` 니들 통과) | `16K–131K` 장문 검색 `100%` 통과, 정확도 손실 없음 (`short 1.2957` / `32K 0.5546`). |
| **코딩 &amp; 에이전트 품질** | **`12/12` 검증 통과** (`23.9 / 25.0`) | 12개 태스크 · 15개 게이트 검증 통과 (탐색형 PDF 1건만 검증 통과 후 304.1초로 300초 제한 초과). |
| **긴 코드/문서 읽기 (콜드 입력)** | **`32K` `2.0초` · `131K` `7.7초` · `262K` `15.8초`** | `12.2K` (8K) / `16.4K` (32K) / `16.9K` (65K) / `17.0K` (131K) / `16.6K tok/s` (262K). 캐시 재사용 **`6–21 ms`**. |
| **단일 사용자 출력 속도 (무손실)** | **JSON `316.2` · Code `100.4` · Prose `71.3 tok/s`** | **구조화 JSON/표 출력 전체 리더보드 #1** (`316.2 tok/s`). |
| **팀 동시 접속 속도 (코드 생성)** | **`1명 152` · `2명 221` · `4명 292` · `8명 462.1 tok/s`** | **다중 동시성 전체 리더보드 #1 (`8.0/8.0`)** — 2위 대비 `+143 tok/s` 우세. |
| **4명 × 16K 혼합 부하 (`C4`)** | **총 `15.52초` · 최대 멈춤 `0.57초`** | `100%` 완료 · 매끄러운 스트리밍 (`max_gap 0.57 s`). |
| **안정성 &amp; 하드웨어 보호** | **Xid `0` · 크래시 `0` · Swap `0 MiB`** | `2,184–2,203 MHz`, `52–59°C`, `T=0` 100% 동일 재현, `270/270` 단위 · `16/16` 라이브 E2E 통과. |

---

## 공식 리더보드 투명 비교 (`TP4 · DeepSeek-V4.1-Flash`)

| 엔진 (`4× DGX Spark`) | 클럭 | 정밀도 | 종합 | 8명 동시 | JSON / Code / Prose (`tok/s`) | 131K 콜드 | 4×16K 혼합 |
|---|---|---|---:|---:|---:|---:|---:|
| **WenFeng v1.23.0** *(본 저장소)* | **`2,200 MHz`** | **네이티브 무손실** | **`87.8`** | **`462.1`** 🏆 | **`316.2`** 🏆 / `100.4` / `71.3` | `16,956` | `15.52 s` |
| `knapcio/ds41-fast v0.20.0` | `2,200 MHz` | 네이티브 무손실 | `86.5` | `312.4` | `187.9` / `136.5` / `92.4` | `18,040` | `13.42 s` |
| `Bonelli Pico W6 Native` | 무제한 | 네이티브 무손실 | `85.1` | `280.9` | `163.6` / `132.0` / `86.8` | `14,236` | `14.32 s` |
| `SparkSeek v0.7.0` | 무제한 | 네이티브 무손실 | `84.1` | `255.7` | `162.6` / `122.8` / `79.3` | `16,294` | `15.81 s` |
| `NaiZi v1.2.0` | `2,200 MHz` | 네이티브 무손실 | `83.4` | `307.1` | `133.1` / `102.2` / `72.8` | `17,512` | `14.98 s` |
| `Cohorra ds41-fast v1.0.0` | `2,520 MHz` *(OC)* | 네이티브 무손실 | `89.1` | `316.2` | `202.2` / `151.6` / `97.7` | `17,292` | `13.15 s` |
| `artik777 Wave 40 ST3` | `2,200 MHz` | 축소 정밀도 *(MXFP4 활성)* | `96.2` | `318.5` | `266.5` / `163.1` / `124.1` | `22,803` | `9.39 s` |

---

## 빠른 시작

```bash
# 1. 공식 가중치를 Rank 0 에만 다운로드 (Worker 는 0 GiB)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. 빌드 · 단위 테스트 (270/270) · SASS 감사 (271/271)
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. 4노드 클러스터 실행 & 내장 벤치마크
export NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13
./scripts/launch_cluster.sh check-fw && ./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

상세 문서: [README.md](README.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md) · [docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md) · [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md) · [docs/SWARM_INTEGRATION.md](docs/SWARM_INTEGRATION.md) · [CONTRIBUTORS.md](CONTRIBUTORS.md)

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
