<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="172" />
</p>

<h1 align="center">WenFeng v1.10.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <strong>한국어</strong>
</p>

<p align="center">
  <strong>의존성 제로 순수 Rust + Blackwell <code>sm_121a</code> Hugging Face Safetensors 직접 추론 엔진 (4&times; NVIDIA DGX Spark / GB10 전용)</strong><br/>
  <em>100% 네이티브 무손실 <code>--mode lossless</code> &middot; <strong>100페이지 코드베이스 <code>4.3초</code> 판독 &middot; 에이전트 4개 동시 <code>4.95초</code></strong> &middot; <code>266/266</code> 0-Spill &amp; <code>0/589</code> 홀수 UR <code>LDGSTS</code> &middot; <code>139/139</code> 테스트 통과</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.10.0-10b981?style=flat-square" alt="Release v1.10.0" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-266%2F266_0--Spill_%C2%B7_0%2F589_Odd--UR-06b6d4?style=flat-square" alt="266/266 0-Spill" />
  <img src="https://img.shields.io/badge/Live--Donor_4x65K-4.95s_(144K절감)_%C2%B7_4%2F4_NIAH-059669?style=flat-square" alt="Live-Donor 4x65K" />
  <img src="https://img.shields.io/badge/Cold_Lossless-131K_15.07K_%C2%B7_262K_14.76K_%C2%B7_1M_71.2s-14b8a6?style=flat-square" alt="Cold Lossless" />
  <img src="https://img.shields.io/badge/6테넌트_혼합부하-137ms_TTFT_%C2%B7_38.8ms_p95_%C2%B7_0_Xids-f59e0b?style=flat-square" alt="6-Tenant Storm" />
  <img src="https://img.shields.io/badge/Tests-139%2F139_PASS_%C2%B7_0_Warnings-3b82f6?style=flat-square" alt="139/139 PASS" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python-6366f1?style=flat-square" alt="Zero Deps" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.10.0 실측 벤치마크](assets/wenfeng_benchmarks.png)

---

## 한눈에 보기 — 이 숫자가 실제 사용에서 의미하는 것

CUDA 전문가가 아니어도 **4대의 NVIDIA DGX Spark (GB10)** 에서 **순정 무양자화 552B `DeepSeek-V4.1-Flash-1214`** 를 실행할 때의 실제 체감을 바로 이해할 수 있습니다:

| 일상적인 실무 시나리오 | 실측 성능 (`--mode lossless` 완전 무손실) | 사용자 체감 |
|---|---:|---|
| **📖 대규모 코드베이스 읽기 (`65K` / `131K` / `100만` 토큰)** | **`4.3초`** / **`8.7초`** / **`71.2초`** (`15,066 tok/s`) | ~100페이지 분량의 저장소를 4초, **100만 토큰** 전체 프로젝트를 약 71초 만에 품질 손실 없이 읽습니다. |
| **🤝 AI 코딩 에이전트 4개가 같은 65K 저장소를 동시에 열 때** | **전체 합계 `4.95초`** (`144,128` 토큰 절감, `4/4` 정확 회수) | 기존 ~18초 걸리던 중복 계산을 **Live-Donor** 가 실행 중 실시간 공유합니다 (실효 **`39,200 tok/s`**). |
| **⚡ 같은 문서에 이어서 질문하기 (`32K` / `256K` 캐시 적중)** | **`0.036초`** (`63.5×` 가속) / **`0.028초`** (`859만 tok/s`) | 멀티턴 대화 및 코드 수정 시 사실상 즉시 응답하며, `T=0` 에서 콜드/웜 출력이 비트 단위로 동일합니다. |
| **✍️ 코드·수학·문서 생성 (단일 사용자 vs 32명 동시 접속)** | 단일 **`118.1`** (수학) · **`116.3`** (코드) · 32동시 **`375.8 tok/s`** | 1인 사용 시 눈으로 따라가기 힘들 정도로 빠르며, 32명이 동시에 요청해도 오류 없이 안정 처리됩니다 (`32/32`). |
| **🌊 6개 워크로드 동시 프로덕션 폭주 (장문+채팅+LoRA+비전+JSON+중단)** | **TTFT `137 ms`** · **p95 간격 `38.8 ms`** · **오류 `0`건** | 2×50K 장문, 4개 어댑터, 32층 Vision, 엄격 JSON Schema, 클라이언트 강제 종료가 몰려도 채팅이 매끄럽습니다. |
| **🧩 초경량 배포 &amp; 투명한 검증** | **`0` Python · `0` 외부 크레이트 · Worker 디스크 `0 GiB`** | 단일 바이너리로 공식 Hugging Face `*.safetensors` 를 바로 로드하며 변환이 불필요합니다 (`266/266` 0-Spill 검증). |

---

## WenFeng v1.10.0 주요 업그레이드

1. **🛡️ Blackwell `sm_121a` 홀수 UR `LDGSTS` 실리콘 수정 &amp; 듀얼 SASS 게이트 (`wenfeng audit-sass`)**:
   - `np4_cp_async_ef_16` 의 홀수 UR `LDGSTS` 레지스터 페어 위험을 **`58 → 0`** (전체 **`589/589`** 명령 클린)으로 제거했습니다.
   - `wenfeng audit-sass` 가 전체 **`266/266`** 활성 커널에서 `LOCAL(LDL/STL) == 0` **및** `ODD_UR_LDGSTS == 0` 을 동시에 강제 검증합니다.
2. **🔒 4노드 `WFC2` 부팅 일치 검증 · Ring4 원자적 CAS 장애 래치 · 수치 안정성 강화**:
   - 64바이트 `WFC2` 핸드셰이크로 가중치 로드 전 버전·실행파일 해시·16비트 기능 마스크·모델 인덱스 해시·KV 설정을 4개 노드 전체에서 검증합니다.
   - C11 원자적 CAS(`ring4_latch_fault`)로 최초 원인 장애 코드를 보존하며, TCP Keepalive 유휴 대기와 120초 전송 대기를 분리해 장시간 유휴 상태에서도 끊김이 없습니다.
   - 전 어텐션/RoPE/MTP 커널에 0-spill Cody-Waite 다항식 RoPE(`<0.5 ULP`), `nr_safe_inv_l` 분모 가드, `UE8M0=255` NaN 바운딩박스 가드를 적용했습니다.
3. **⚡ 실시간 Live-Donor 프리픽스 공유 · 기아 방지 SRTF · `Pack-4K` 기본값**:
   - 미캐시 장문(`>= 4,096` 토큰) 동시 도착 시 후속 요청이 선두 리더의 커밋을 즉시 재사용해 콜드 `4×65K` 동시 버스트를 **`4.95초`**(`4/4` 정확 회수)에 완료합니다.
   - 무손실 기본 `WENFENG_MAX_PACK_M=4096` 및 3ms 이벤트 기반 배칭으로 `C=8` TTFT p50→p99 편차를 **`1 ms`**(`0.206s / 0.207s`)로 축소하고 `ramp C=8` 을 **`PASS 4.29초`** 로 통과했습니다.
4. **🧹 SSD 원리 기반 구조 정리 &amp; `+1.8 GiB` 클러스터 UMA 메모리 회수**:
   - 미사용 CUDA 커널 7개(`1,858`줄) 제거(`273 → 266` 커널), `eng_bf16_buf` / `SpecMem` 지연 초기화, 5.72 GiB Engram 스케일 `MADV_HUGEPAGE`(`0.96 s` 로드), VMM 언맵 전 SSD-TRIM `evict_high_tail_unpinned()` 도입으로 부팅 가용 메모리를 **Rank 0 `19.0 GiB` / Worker `27.6–28.1 GiB`** 로 끌어올렸습니다. 전체 **`139/139`** 단위 테스트가 경고 0건으로 통과합니다.

---

## 실측 벤치마크 요약 (`4× GB10` · `<= 2,200 MHz` ClockGuard)

| 항목 (공식 무개조 552B 가중치) | `--mode lossless` *(기본 · 100% 무손실)* | `--mode turbo` *(선택 근사)* | 검증 요약 |
|---|---:|---:|---|
| **4노드 콜드 부팅 (552B + 189 GiB Engram + Vision)** | **`81.6 s`** | **`81.6 s`** | HF `*.safetensors` 직접 로드 · Worker 디스크 `0 GiB` |
| **콜드 Prefill (`pp65K` / `pp131K` / `pp262K`)** | **`15,003` / `15,066` / `14,762 tok/s`** | **`20,451–20,625 tok/s`** | 100% NIAH · FP64 NLL 재현 편차 `0.00000000` |
| **TRUE 1M 3-Needle NIAH (`964K` 토큰)** | **`13,444 tok/s`** (**`71.75 s`**) | **`20,736 tok/s`** (`47.26 s`) | **`3/3` 정확 일치** · LoRA+GLP 1M SP4 지원 |
| **Live-Donor `4×65K` 동시 콜드 버스트** | **`4.95 s`** (실효 **`39,200 tok/s`**) | — | `144,128` 토큰 절감 · `4/4` 정확 일치 |
| **단일 스트림 `C=1` (수학 / 코드 / 산문)** | **`118.1` / `116.3` / `77.9–84.9 tok/s`** | — | `T=0` 콜드=웜 해시 **`match=true`** |
| **고동시성 `C=4 / C=8 / C=16 / C=32`** | **`154.5 / 190.3 / 268.0 / 375.8 tok/s`** | — | `C=8` TTFT 편차 `1 ms` · `C=32` `32/32` PASS |
| **6테넌트 동시 프로덕션 폭주 (`15.03 s`)** | **TTFT `137 ms` · p95 간격 `38.8 ms`** | — | OpenAI / Anthropic / Responses / Vision / 4 플러그인 · 신규 Xid `0` |

---

## 빠른 시작 (빌드 · 감사 · 4노드 실행)

```bash
# 1. 공식 DeepSeek-V4.1-Flash-1214 다운로드 (Rank 0 에만 저장, Worker 는 0 GiB)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. 경고 제로 빌드 · 139/139 테스트 · 266/266 듀얼 SASS 감사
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
