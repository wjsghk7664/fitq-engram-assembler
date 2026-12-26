# FITQ Engram Assembler (`fitq-engram-assembler`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/FITQ-1.0%20%26%202.0-7C3AED.svg" alt="FITQ 1.0 및 2.0" /></a>
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/Python-3.9%2B%20표준%20라이브러리-2563EB.svg" alt="Python 3.9+ 표준 라이브러리 전용" /></a>
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/GPU-불필요-059669.svg" alt="GPU 불필요" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-yellow.svg" alt="Apache-2.0" /></a>
</p>

호스트 측 n-gram / Engram 룩업 테이블이 제외된(`--table omit`) **FITQ 2.0**(샤드형 `.safetensors` + `fitq_manifest.json`) 및 **FITQ 1.0**(`model.fitq`) 모델을 로컬에서 무손실 결합·검증하는 **제로 의존성 순수 Python 도구**입니다.

매 BPW 변형(`2.0 / 2.5 / 3.0 / 3.25 / 3.5 bpw`)마다 동일한 **~100 GB** 양자화 Engram 테이블을 중복 다운로드할 필요가 없습니다.

경량 베이스 모델 1개와 공용 Engram 팩 1개만 내려받아 규격 준수 체크포인트를 로컬에서 조립합니다 — **FITQ 2.0에서는 `--link-mode auto|symlink|hardlink|copy` 기반 제로카피로 1초 미만**, FITQ 1.0에서는 SSD/NVMe 네이티브 속도로 동작하며 **GPU·PyTorch·NumPy·재양자화가 전혀 필요하지 않습니다**.

**빠른 이동:** [빠른 시작](#빠른-시작) · [주요 특징](#주요-특징) · [용량 비교](#용량-비교-deepseek-v41-flash-1214--20-bpw) · [CLI 옵션](#cli-옵션) · [테스트 실행](#테스트-실행) · [라이선스](#라이선스)

---

## 빠른 시작

### 1. 베이스 모델 + 공용 4.0 bpw Engram 팩 다운로드

**DeepSeek-V4.1-Flash-1214** 예시:

```bash
# 베이스 모델 (--table omit, 2.0 bpw 기준 ~198.7 GB)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4 --local-dir ./ds-2.0bpw

# 공용 4.0 bpw Engram 팩 (~99.8 GB — 2.0/2.5/3.0/3.25/3.5 bpw 전 모델 호환!)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw --local-dir ./ds-engram-4bpw
```

### 2. 로컬 조립 (FITQ 2.0 / FITQ 1.0 자동 감지)

```bash
# FITQ 2.0: 1초 미만 제로카피 조립 (샤드 링크 + fitq_manifest.json 병합 + model.safetensors.index.json 재색인)
# FITQ 1.0: 사전 패킹된 바이너리 페이로드를 단일 model.fitq로 스트리밍 결합
python fitq_assemble.py assemble \
  --base ./ds-2.0bpw \
  --engram ./ds-engram-4bpw \
  --out ./ds-2.0bpw-full
```

FITQ 2.0에서는 새 `--out` 디렉터리로 조립할 때 `--link-mode` 방식을 하나 선택해 명시할 수 있습니다(아래 예시는 상호 대안입니다):

```bash
# 기본값: 제로카피 링크 (POSIX는 symlink, Windows는 hardlink 우선, 필요 시 자동 copy 폴백)
python fitq_assemble.py assemble --base ./ds-2.0bpw --engram ./ds-engram-4bpw --out ./ds-2.0bpw-full --link-mode auto

# 명시적 대안 (택 1): symlink | hardlink | copy
python fitq_assemble.py assemble --base ./ds-2.0bpw --engram ./ds-engram-4bpw --out ./ds-2.0bpw-sym --link-mode symlink
python fitq_assemble.py assemble --base ./ds-2.0bpw --engram ./ds-engram-4bpw --out ./ds-2.0bpw-hl --link-mode hardlink
python fitq_assemble.py assemble --base ./ds-2.0bpw --engram ./ds-engram-4bpw --out ./ds-2.0bpw-copy --link-mode copy
```

- **FITQ 2.0 출력** (`./ds-2.0bpw-full`): 표준 번호가 재부여된 `model-0000k-of-0000n.safetensors` 샤드, `model.safetensors.index.json`(`weight_map` + `metadata.total_size`), 서명된 정규 `fitq_manifest.json`, `quantization_config`가 포함된 `config.json`, 토크나이저/부속 파일 및 `SHA256SUMS.txt`.
- **FITQ 1.0 출력** (`./ds-2.0bpw-full`): `model.fitq`, `model.fitq.sha256`, `SHA256SUMS.txt`, `config.json`, `tokenizer.json`, `fitq_stats.json` 등.

### 3. FITQ 1.0 / FITQ 2.0 모델 점검 및 암호학적 무결성 검증

```bash
# 빠른 메타데이터, 샤드 구성 및 Engram 포함 여부 점검 (v1/v2 자동 감지)
python fitq_assemble.py inspect ./ds-2.0bpw-full

# 전체 암호학적 무결성 검증 (매니페스트/헤더 서명 + weights_sha256 + 모든 샤드·텐서 SHA-256 + 정렬 + 값 불변식)
python fitq_assemble.py verify ./ds-2.0bpw-full

# 빠른 매니페스트/헤더 + 정렬 + 인덱스 검증 (전체 페이로드 해싱 생략)
python fitq_assemble.py verify ./ds-2.0bpw-full --fast
```

---

## 주요 특징

- **제로 의존성**: Python 3.9+ 표준 라이브러리만 사용 (`Windows` / `Linux` / `macOS` — PyTorch, NumPy, `safetensors` 패키지 불필요).
- **자동 감지 (`FITQ 2.0` 및 `FITQ 1.0`)**: `fitq_manifest.json`(v2)과 `model.fitq`(v1)을 자동 판별하며 v1+v2 혼용 입력은 안전하게 거부합니다.
- **FITQ 2.0 제로카피 조립 (`FORMAT.md` v2 규격 준수)**:
  - `--link-mode auto|symlink|hardlink|copy`로 **1초 미만**에 샤드를 링크하고, 표준 Hugging Face `model-0000k-of-0000n.safetensors` 파일명으로 자동 재번호 부여.
  - `--replace-tables`를 깔끔하게 지원(기존 단독 테이블 샤드는 제로카피로 제외, 혼합 샤드만 `256 B` / `16 KiB` 정렬 규격으로 최소 리팩).
  - 정규 ASCII `fitq_manifest.json`(`sort_keys=True`, `separators=(",",":")`, `ensure_ascii=True`, `allow_nan=False`) 생성, `meta.shards` 갱신, 부동소수점 비의존·레이아웃 불변 `meta.weights_sha256` 계산 및 `meta.signature` 서명.
  - `model.safetensors.index.json`(`weight_map`, `metadata.total_size`) 재색인 및 `config.json`의 `quantization_config` 동기화.
  - 전체 암호학적 검증기는 샤드 바이트 크기, `256 B` 헤더/텐서 정렬, `16 KiB` 샤드 패딩(`__fitq_pad_*` / `__fitq_shard_pad` 전 바이트 0 검증), 금지된 구형 `t2..t6` 코드 차단, 샤드별·텐서별 SHA-256, 스케일/부호/테일 패딩 비트 불변식 및 `meta.source_files`를 모두 검증합니다.
- **100% FITQ 1.0 하위 호환 (`FORMAT.md` §4.2.1 & §5.6)**:
  - 사전 패킹된 바이너리 페이로드를 `8 MiB` 버퍼로 디스크 네이티브 속도(`1–4 GB/s`) 스트리밍 처리하며 64바이트 정렬, 0-패딩 갭, `meta.weights_sha256`, `meta.signature`, `model.fitq.sha256`, `SHA256SUMS.txt`를 기존과 100% 동일하게 유지합니다.

---

## 용량 비교 (`DeepSeek-V4.1-Flash-1214` @ `2.0 bpw`)

| 구성 | 베이스 가중치 | Engram 테이블 | 전체 용량 | Engram 전체 적재 Host RAM |
| :--- | ---: | ---: | ---: | ---: |
| `--table omit` + 원본 FP8 샤드 | 198.7 GB | 202.8 GB | 401.4 GB | ~256 GB+ |
| **`Engram-FITQ-4.0bpw` 조립** | **198.7 GB** | **99.8 GB** | **298.5 GB (-103 GB)** | **~128 GB** |

---

## CLI 옵션

### `assemble`

| 플래그 | 설명 |
| :--- | :--- |
| `--base PATH` | `--table omit`으로 변환된 FITQ 1.0 또는 FITQ 2.0 베이스 모델 디렉터리(또는 `model.fitq`) |
| `--engram PATH` | 단독 FITQ 1.0 또는 FITQ 2.0 Engram 팩 디렉터리(또는 `.fitq` 파일) |
| `--out PATH` | 출력 모델 디렉터리(FITQ 2.0 필수, FITQ 1.0 권장) 또는 `.fitq` 파일(FITQ 1.0 전용) |
| `--link-mode MODE` | FITQ 2.0 샤드 배치 모드: `auto` *(기본값)*, `symlink`, `hardlink`, `copy` |
| `--verify-payloads` | FITQ 2.0: 제로카피 링크 완료 후 바이트 단위 샤드·텐서 전체 SHA-256 추가 검증 |
| `--no-verify` | 복사/리팩 중 텐서·샤드 페이로드 SHA-256 검증 생략 (헤더·서명은 항상 검증) |
| `--replace-tables` | `--base`에 기존 `role=table` / `role=table_const` 텐서가 있을 경우 교체 |
| `--allow-mismatch` | `meta.source_model` 일치 검사 무시 |
| `--force` | 기존 출력 체크포인트 덮어쓰기 (기본값은 크래시 안전 가드로 덮어쓰기 거부) |

### `verify` 및 `inspect`

| 명령 / 플래그 | 설명 |
| :--- | :--- |
| `verify TARGET` | FITQ 1.0 또는 FITQ 2.0 전체 암호학적 검증 (매니페스트/헤더, 서명, `weights_sha256`, 정렬, 인덱스, 샤드·텐서별 SHA-256, `source_files`) |
| `verify TARGET --fast` | 페이로드 해싱을 생략하고 매니페스트/헤더, 서명, `weights_sha256`, 샤드 정렬 및 인덱스만 고속 검증 |
| `verify TARGET --allow-trim` | FITQ 2.0: 트림된(`meta.trim`) 체크포인트 검증 허용 |
| `inspect TARGET` | 컨테이너 버전, 샤드 목록, 텐서 종류, 역할별 바이트 분포, `weights_sha256`, 서명 상태 및 Engram 포함 여부 출력 |

---

## 테스트 실행

```bash
python -m unittest discover -s tests -v
```

테스트 스위트는 외부 패키지 없이 실행되며 FITQ 1.0 회귀, FITQ 2.0 규격 `weights_sha256` 테스트 벡터, 재샤딩 불변성, `--link-mode auto|symlink|hardlink|copy`, 혼합 샤드 `--replace-tables`, 그리고 1비트 변조·정렬 위반·구형 코드 삽입 실패 케이스를 모두 검증합니다.

---

## 라이선스

Apache-2.0 — [LICENSE](LICENSE) 참고.
