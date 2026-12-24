# FITQ Engram Assembler (`fitq-engram-assembler`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/Python-3.9%2B%20표준%20라이브러리-2563EB.svg" alt="Python 3.9+ Stdlib Only" /></a>
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/GPU-불필요-059669.svg" alt="No GPU Required" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-yellow.svg" alt="Apache-2.0" /></a>
</p>

호스트 측 n-gram / Engram 룩업 테이블이 제외된(`--table omit`) **FITQ 1.0** 모델을 로컬에서 무손실 결합·검증하는 **제로 의존성 순수 Python 도구**입니다.

`DeepSeek-V4.1-Flash-1214`의 Engram 테이블은 원본 FP8 **202.8 GB**이며, FITQ `4.0 bpw (t4 packedrow)`로 품질 손실 거의 없이 절반(`99.8 GB`)으로 줄여 `2.0 / 2.5 / 3.0 / 3.25 / 3.5 bpw` 전 모델에 **100% 공용**으로 결합합니다.

매 BPW 모델마다 100 GB씩 중복 다운로드할 필요 없이 **원하는 BPW 경량 모델 + 공용 Engram 팩 1개**만 받아 **GPU·PyTorch·재양자화 없이** SSD/NVMe 속도로 표준 FITQ 1.0 `model.fitq`를 조립합니다.

**빠른 이동:** [빠른 시작](#빠른-시작) · [주요 특징](#주요-특징) · [용량 비교](#용량-비교-deepseek-v41-flash-1214--20-bpw) · [CLI 옵션](#cli-옵션-assemble) · [라이선스](#라이선스)

---

## 빠른 시작

### 1. 베이스 모델 + 공용 4.0 bpw Engram 팩 다운로드

**DeepSeek-V4.1-Flash-1214** 예시:

```bash
# 베이스 모델 (--table omit, 2.0 bpw 기준 ~198.7 GB)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4 --local-dir ./ds-2.0bpw

# 공용 4.0 bpw Engram 팩 (t4 packedrow, ~99.8 GB — 2.0/2.5/3.0/3.25/3.5 bpw 전 모델 호환!)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw --local-dir ./ds-engram-4bpw
```

### 2. 로컬 조립 (GPU 불필요 · 재양자화 0초)

```bash
python fitq_assemble.py assemble \
  --base ./ds-2.0bpw \
  --engram ./ds-engram-4bpw \
  --out ./ds-2.0bpw-full
```

출력 디렉터리 `./ds-2.0bpw-full`에 완전한 단일 FITQ 1.0 모델(`model.fitq`, `model.fitq.sha256`, `SHA256SUMS.txt`, `config.json`, `tokenizer.json`, `fitq_stats.json` 등)이 생성됩니다.

### 3. FITQ 1.0 모델 점검 및 암호학적 무결성 검증

```bash
# 빠른 메타데이터 및 Engram 포함 여부 점검
python fitq_assemble.py inspect ./ds-2.0bpw-full

# 전체 무결성 검증 (헤더 서명 + weights_sha256 + 모든 텐서 SHA-256)
python fitq_assemble.py verify ./ds-2.0bpw-full

# 헤더 전용 빠른 검증
python fitq_assemble.py verify ./ds-2.0bpw-full --fast
```

---

## 주요 특징

- **제로 의존성**: Python 3.9+ 표준 라이브러리만 사용(`Windows` / `Linux` / `macOS`).
- **재양자화 0초 · GPU 불필요**: 사전 패킹된 바이너리 페이로드를 `8 MiB` 버퍼로 스트리밍(`1–4 GB/s`).
- **완벽한 FITQ 1.0 규격 준수 (`FORMAT.md` §4.2.1 & §5.6)**:
  - 정규 코드포인트 순서, 엄격한 64바이트 정렬 및 0-패딩 보장.
  - 저장된 헤더 바이트 기준 `meta.weights_sha256` 및 `meta.signature` 재계산.
  - 복사 중 단일 패스로 모든 텐서의 `SHA-256`을 `meta.tensor_sha256`과 대조 검증.
  - 사이드카 파일(`config.json`, `tokenizer.json`, `fitq_stats.json`) 자동 복사 및 `model.fitq.sha256` + `SHA256SUMS.txt` 생성.
  - 공식 `fitq verify`를 **경고 0 · 오류 0**으로 통과.

---

## 용량 비교 (`DeepSeek-V4.1-Flash-1214` @ `2.0 bpw`)

| 구성 | 베이스 `model.fitq` | Engram 테이블 | 전체 용량 | Engram 전체 적재 Host RAM |
| :--- | ---: | ---: | ---: | ---: |
| `--table omit` + 원본 FP8 샤드 | 198.7 GB | 202.8 GB | 401.4 GB | ~256 GB+ |
| **`Engram-FITQ-4.0bpw (t4)` 조립** | **198.7 GB** | **99.8 GB** | **298.5 GB (-103 GB)** | **~128 GB** |

---

## CLI 옵션 (`assemble`)

| 플래그 | 설명 |
| :--- | :--- |
| `--base PATH` | 베이스 FITQ 1.0 모델 디렉터리 또는 `model.fitq` (`--table omit`) |
| `--engram PATH` | 단독 FITQ 1.0 Engram 팩 디렉터리 또는 `.fitq` 파일 |
| `--out PATH` | 출력 모델 디렉터리(권장; 사이드카 복사 및 `SHA256SUMS.txt` 생성) 또는 `.fitq` 파일 |
| `--no-verify` | 복사 중 텐서별 페이로드 SHA-256 검증 생략 (헤더 서명은 항상 검증) |
| `--replace-tables` | `--base`에 기존 `role=table` 텐서가 이미 있을 경우 교체 |
| `--allow-mismatch` | `meta.source_model` 일치 검사 무시 |
| `--force` | 기존 출력 파일 덮어쓰기 |

---

## 라이선스

Apache-2.0 — [LICENSE](LICENSE) 참고.
