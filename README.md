# FITQ Engram Assembler (`fitq-engram-assembler`)

Zero-dependency, pure-Python assembler and verifier for **FITQ 1.0** models with omitted host-side n-gram / Engram lookup tables (`--table omit`).

Instead of downloading (or hosting) the same **100 GB** quantized Engram table redundantly inside every BPW variant (`2.0 / 2.5 / 3.0 / 3.25 / 3.5 bpw`), download:
1. Any compact `--table omit` **FITQ 1.0 base model** (`model.fitq`), and
2. One shared **FITQ 1.0 Engram pack** (e.g., `DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw`, `99.8 GB`),

then assemble a single, self-contained, spec-compliant **FITQ 1.0 `model.fitq`** locally at full SSD/NVMe speed — **no GPU, no PyTorch, no re-quantization required**.

---

## Key Features

- **Zero dependencies**: Python 3.9+ standard library only (`Windows` / `Linux` / `macOS`).
- **Zero re-quantization & zero GPU**: Streams pre-packed binary payloads directly (`8 MiB` buffer) at disk speed (`1–4 GB/s`).
- **Full FITQ 1.0 compliance (`FORMAT.md` §4.2.1 & §5.6)**:
  - Canonical code-point tensor & part ordering with strict 64-byte alignment and zero-filled gaps.
  - Recomputes `meta.weights_sha256` and `meta.signature` over stored header bytes.
  - Streams per-tensor `SHA-256` verification against `meta.tensor_sha256` in a single pass.
  - Copies model sidecars (`config.json`, `tokenizer.json`, `fitq_stats.json`, etc.) and writes `model.fitq.sha256` + `SHA256SUMS.txt`.
  - Output passes official `fitq verify` with **0 warnings and 0 errors**.

---

## Quick Start

### 1. Download base model + shared 4.0 bpw Engram pack

Example for **DeepSeek-V4.1-Flash-1214**:

```bash
# Base model (--table omit, ~198.7 GB for 2.0 bpw)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4 --local-dir ./ds-2.0bpw

# Shared 4.0 bpw Engram pack (t4 packedrow, ~99.8 GB — works with 2.0/2.5/3.0/3.25/3.5 bpw!)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw --local-dir ./ds-engram-4bpw
```

### 2. Assemble locally (no GPU required)

```bash
python fitq_assemble.py assemble \
  --base ./ds-2.0bpw \
  --engram ./ds-engram-4bpw \
  --out ./ds-2.0bpw-full
```

Output directory `./ds-2.0bpw-full` contains the complete, verified self-contained FITQ 1.0 model (`model.fitq`, `model.fitq.sha256`, `SHA256SUMS.txt`, `config.json`, `tokenizer.json`, `fitq_stats.json`, etc.).

### 3. Inspect or verify any FITQ 1.0 model

```bash
# Fast metadata & Engram status inspection
python fitq_assemble.py inspect ./ds-2.0bpw-full

# Full cryptographic verification (header signature + weights_sha256 + every tensor SHA-256)
python fitq_assemble.py verify ./ds-2.0bpw-full

# Header-only quick check
python fitq_assemble.py verify ./ds-2.0bpw-full --fast
```

---

## 한국어 안내

### 왜 분리 배포 + 로컬 조립인가요?
`DeepSeek-V4.1-Flash-1214`의 Engram 테이블은 원본 FP8 기준 **202.8 GB**이며, FITQ `4.0 bpw (t4 packedrow)`로 양자화하면 **품질 손실을 거의 없이 정확히 절반(`99.8 GB`)**으로 줄어듭니다.  
이 Engram 테이블은 `2.0 / 2.5 / 3.0 / 3.25 / 3.5 bpw` 모든 모델에 **100% 동일하게 공용**으로 들어갑니다.

- 매 BPW 모델마다 100 GB씩 중복 다운로드/업로드할 필요 없이, **원하는 BPW 경량 모델 + 공용 `Engram-FITQ-4.0bpw` 1개**만 받아 로컬에서 1줄 명령으로 조립합니다.
- **GPU 불필요 · 재양자화 0초 · 파이썬 기본 내장 라이브러리만 사용**하며, 조립 중 모든 텐서의 `SHA-256`을 검증하고 공식 `fitq verify`를 100% 통과하는 표준 FITQ 1.0 `model.fitq`를 생성합니다.

```bash
python fitq_assemble.py assemble --base ./ds-2.0bpw --engram ./ds-engram-4bpw --out ./ds-2.0bpw-full
```

---

## Size Comparison (`DeepSeek-V4.1-Flash-1214` @ `2.0 bpw`)

| Configuration | Base `model.fitq` | Engram Table | Total Size | Host RAM for Full Engram |
|---|---:|---:|---:|---:|
| `--table omit` + Upstream FP8 shards | 198.7 GB | 202.8 GB | 401.4 GB | ~256 GB+ |
| **Assembled with `Engram-FITQ-4.0bpw (t4)`** | **198.7 GB** | **99.8 GB** | **298.5 GB (-103 GB)** | **~128 GB** |

---

## CLI Options (`assemble`)

| Flag | Description |
|---|---|
| `--base PATH` | Base FITQ 1.0 model directory or `model.fitq` (`--table omit`) |
| `--engram PATH` | Standalone FITQ 1.0 Engram pack directory or `.fitq` file |
| `--out PATH` | Output model directory (recommended; copies sidecars & writes `SHA256SUMS.txt`) or `.fitq` file |
| `--no-verify` | Skip per-tensor payload SHA-256 check during copy (header signatures are always verified) |
| `--replace-tables` | Replace existing `role=table` tensors if `--base` already contains tables |
| `--allow-mismatch` | Override `meta.source_model` equality check |
| `--force` | Overwrite existing output file |

---

## License

Apache-2.0 (see [LICENSE](LICENSE)).
