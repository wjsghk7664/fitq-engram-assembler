# FITQ Engram Assembler (`fitq-engram-assembler`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/Python-3.9%2B%20Stdlib%20Only-2563EB.svg" alt="Python 3.9+ Stdlib Only" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/GPU-Not%20Required-059669.svg" alt="No GPU Required" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-yellow.svg" alt="Apache-2.0" /></a>
</p>

Zero-dependency, pure-Python assembler and cryptographic verifier for **FITQ 1.0** models with omitted host-side n-gram / Engram lookup tables (`--table omit`).

Avoid redundantly downloading the same **100 GB** quantized Engram table inside every BPW variant (`2.0 / 2.5 / 3.0 / 3.25 / 3.5 bpw`).

Download one compact base model + one shared Engram pack, then assemble a spec-compliant `model.fitq` locally at SSD/NVMe speed — **no GPU, no PyTorch, no re-quantization**.

**Jump to:** [Quick Start](#quick-start) · [Key Features](#key-features) · [Size Comparison](#size-comparison-deepseek-v41-flash-1214--20-bpw) · [CLI Options](#cli-options-assemble) · [License](#license)

---

## Quick Start

### 1. Download Base Model + Shared 4.0 bpw Engram Pack

Example for **DeepSeek-V4.1-Flash-1214**:

```bash
# Base model (--table omit, ~198.7 GB for 2.0 bpw)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4 --local-dir ./ds-2.0bpw

# Shared 4.0 bpw Engram pack (t4 packedrow, ~99.8 GB — works with 2.0/2.5/3.0/3.25/3.5 bpw!)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw --local-dir ./ds-engram-4bpw
```

### 2. Assemble Locally (No GPU Required)

```bash
python fitq_assemble.py assemble \
  --base ./ds-2.0bpw \
  --engram ./ds-engram-4bpw \
  --out ./ds-2.0bpw-full
```

Output `./ds-2.0bpw-full` contains the complete, verified FITQ 1.0 model (`model.fitq`, `model.fitq.sha256`, `SHA256SUMS.txt`, `config.json`, `tokenizer.json`, `fitq_stats.json`, etc.).

### 3. Inspect or Verify Any FITQ 1.0 Model

```bash
# Fast metadata & Engram status inspection
python fitq_assemble.py inspect ./ds-2.0bpw-full

# Full cryptographic verification (header signature + weights_sha256 + every tensor SHA-256)
python fitq_assemble.py verify ./ds-2.0bpw-full

# Header-only quick check
python fitq_assemble.py verify ./ds-2.0bpw-full --fast
```

---

## Key Features

- **Zero Dependencies**: Python 3.9+ standard library only (`Windows` / `Linux` / `macOS`).
- **Zero Re-Quantization & Zero GPU**: Streams pre-packed binary payloads (`8 MiB` buffer) at native disk speed (`1–4 GB/s`).
- **Full FITQ 1.0 Compliance (`FORMAT.md` §4.2.1 & §5.6)**:
  - Canonical code-point tensor/part ordering with strict 64-byte alignment and zero-filled gaps.
  - Recomputes `meta.weights_sha256` and `meta.signature` over stored header bytes.
  - Single-pass streaming per-tensor `SHA-256` verification against `meta.tensor_sha256`.
  - Copies model sidecars (`config.json`, `tokenizer.json`, `fitq_stats.json`) and writes `model.fitq.sha256` + `SHA256SUMS.txt`.
  - Passes official `fitq verify` with **0 warnings and 0 errors**.

---

## Size Comparison (`DeepSeek-V4.1-Flash-1214` @ `2.0 bpw`)

| Configuration | Base `model.fitq` | Engram Table | Total Size | Host RAM for Full Engram |
| :--- | ---: | ---: | ---: | ---: |
| `--table omit` + Upstream FP8 shards | 198.7 GB | 202.8 GB | 401.4 GB | ~256 GB+ |
| **Assembled with `Engram-FITQ-4.0bpw (t4)`** | **198.7 GB** | **99.8 GB** | **298.5 GB (-103 GB)** | **~128 GB** |

---

## CLI Options (`assemble`)

| Flag | Description |
| :--- | :--- |
| `--base PATH` | Base FITQ 1.0 model directory or `model.fitq` (`--table omit`) |
| `--engram PATH` | Standalone FITQ 1.0 Engram pack directory or `.fitq` file |
| `--out PATH` | Output directory (recommended; copies sidecars & writes `SHA256SUMS.txt`) or `.fitq` file |
| `--no-verify` | Skip per-tensor payload SHA-256 check during copy (header signatures are always verified) |
| `--replace-tables` | Replace existing `role=table` tensors if `--base` already contains tables |
| `--allow-mismatch` | Override `meta.source_model` equality check |
| `--force` | Overwrite existing output file |

---

## License

Apache-2.0 — see [LICENSE](LICENSE).
