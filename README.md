# FITQ Engram Assembler (`fitq-engram-assembler`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/FITQ-1.0%20%26%202.0-7C3AED.svg" alt="FITQ 1.0 and 2.0" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Python-3.9%2B%20Stdlib%20Only-2563EB.svg" alt="Python 3.9+ Stdlib Only" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/GPU-Not%20Required-059669.svg" alt="No GPU Required" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-yellow.svg" alt="Apache-2.0" /></a>
</p>

Zero-dependency, pure-Python assembler and cryptographic verifier for **FITQ 2.0** (sharded `.safetensors` + `fitq_manifest.json`) and **FITQ 1.0** (`model.fitq`) models converted with omitted host-side n-gram / Engram lookup tables (`--table omit`).

Avoid redundantly downloading the same **~100 GB** quantized Engram table inside every BPW variant (`2.0 / 2.5 / 3.0 / 3.25 / 3.5 bpw`).

Download one compact base model + one shared Engram pack, then assemble a spec-compliant checkpoint locally — **in under 1 second (zero-copy) for FITQ 2.0** via `--link-mode auto|symlink|hardlink|copy`, or at native SSD/NVMe speed for FITQ 1.0 — **no GPU, no PyTorch, no NumPy, no re-quantization**.

**Jump to:** [Quick Start](#quick-start) · [Key Features](#key-features) · [Size Comparison](#size-comparison-deepseek-v41-flash-1214--20-bpw) · [CLI Options](#cli-options) · [Running Tests](#running-tests) · [License](#license)

---

## Quick Start

### 1. Download Base Model + Shared 4.0 bpw Engram Pack

Example for **DeepSeek-V4.1-Flash-1214**:

```bash
# Base model (--table omit, ~198.7 GB for 2.0 bpw)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4 --local-dir ./ds-2.0bpw

# Shared 4.0 bpw Engram pack (~99.8 GB — works with 2.0/2.5/3.0/3.25/3.5 bpw!)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw --local-dir ./ds-engram-4bpw
```

### 2. Assemble Locally (Auto-Detects FITQ 2.0 vs FITQ 1.0)

```bash
# FITQ 2.0: zero-copy assembly in <1 second (links shards + merges fitq_manifest.json + re-indexes model.safetensors.index.json)
# FITQ 1.0: streams pre-packed binary payloads into a single verified model.fitq
python fitq_assemble.py assemble \
  --base ./ds-2.0bpw \
  --engram ./ds-engram-4bpw \
  --out ./ds-2.0bpw-full
```

For FITQ 2.0, you can choose one explicit `--link-mode` when assembling into a fresh `--out` directory (each command below is a mutually exclusive alternative):

```bash
# Default: zero-copy link (symlink on POSIX, hardlink on Windows, automatic copy fallback)
python fitq_assemble.py assemble --base ./ds-2.0bpw --engram ./ds-engram-4bpw --out ./ds-2.0bpw-full --link-mode auto

# Explicit alternatives (pick one): symlink | hardlink | copy
python fitq_assemble.py assemble --base ./ds-2.0bpw --engram ./ds-engram-4bpw --out ./ds-2.0bpw-sym --link-mode symlink
python fitq_assemble.py assemble --base ./ds-2.0bpw --engram ./ds-engram-4bpw --out ./ds-2.0bpw-hl --link-mode hardlink
python fitq_assemble.py assemble --base ./ds-2.0bpw --engram ./ds-engram-4bpw --out ./ds-2.0bpw-copy --link-mode copy
```

- **FITQ 2.0 output** (`./ds-2.0bpw-full`): renumbered `model-0000k-of-0000n.safetensors` shards, `model.safetensors.index.json` (`weight_map` + `metadata.total_size`), signed canonical `fitq_manifest.json`, `config.json` with `quantization_config`, tokenizer/companion files, and `SHA256SUMS.txt`.
- **FITQ 1.0 output** (`./ds-2.0bpw-full`): `model.fitq`, `model.fitq.sha256`, `SHA256SUMS.txt`, `config.json`, `tokenizer.json`, `fitq_stats.json`, etc.

### 3. Inspect or Verify Any FITQ 1.0 or FITQ 2.0 Model

```bash
# Fast metadata, shard layout & Engram status inspection (auto-detects v1 vs v2)
python fitq_assemble.py inspect ./ds-2.0bpw-full

# Full cryptographic verification (manifest/header signature + weights_sha256 + every shard & tensor SHA-256 + alignment + value checks)
python fitq_assemble.py verify ./ds-2.0bpw-full

# Fast manifest/header + alignment + index check (skips full payload hashing)
python fitq_assemble.py verify ./ds-2.0bpw-full --fast
```

---

## Key Features

- **Zero Dependencies**: Python 3.9+ standard library only (`Windows` / `Linux` / `macOS` — no PyTorch, no NumPy, no `safetensors` package).
- **Auto-Detection (`FITQ 2.0` & `FITQ 1.0`)**: Automatically detects `fitq_manifest.json` (v2) vs `model.fitq` (v1), and refuses mixed v1+v2 inputs.
- **FITQ 2.0 Zero-Copy Assembly (`FORMAT.md` v2 Compliant)**:
  - Sub-second (`<1 s`) shard linking via `--link-mode auto|symlink|hardlink|copy`, automatically renumbering shards to standard Hugging Face `model-0000k-of-0000n.safetensors` names.
  - Handles `--replace-tables` seamlessly (drops replaced whole table shards zero-copy, or repacks only mixed shards with strict `256 B` / `16 KiB` alignment).
  - Writes canonical ASCII `fitq_manifest.json` (`sort_keys=True`, `separators=(",",":")`, `ensure_ascii=True`, `allow_nan=False`), updates `meta.shards`, computes normative float-free layout-invariant `meta.weights_sha256`, and signs `meta.signature`.
  - Re-indexes `model.safetensors.index.json` (`weight_map`, `metadata.total_size`) and ensures `config.json` includes `quantization_config`.
  - Full cryptographic verifier checks shard byte sizes, `256 B` header/tensor alignment, `16 KiB` shard padding (`__fitq_pad_*` / `__fitq_shard_pad` all-zero bytes), illegal legacy `t2..t6` codes, per-shard SHA-256, per-tensor SHA-256, scale/sign/tail-pad bit invariants, and `meta.source_files`.
- **100% FITQ 1.0 Backward Compatibility (`FORMAT.md` §4.2.1 & §5.6)**:
  - Streams pre-packed binary payloads (`8 MiB` buffer) at native disk speed (`1–4 GB/s`) with strict 64-byte alignment, zero-filled gaps, `meta.weights_sha256`, `meta.signature`, `model.fitq.sha256`, and `SHA256SUMS.txt`.

---

## Size Comparison (`DeepSeek-V4.1-Flash-1214` @ `2.0 bpw`)

| Configuration | Base Weights | Engram Table | Total Size | Host RAM for Full Engram |
| :--- | ---: | ---: | ---: | ---: |
| `--table omit` + Upstream FP8 shards | 198.7 GB | 202.8 GB | 401.4 GB | ~256 GB+ |
| **Assembled with `Engram-FITQ-4.0bpw`** | **198.7 GB** | **99.8 GB** | **298.5 GB (-103 GB)** | **~128 GB** |

---

## CLI Options

### `assemble`

| Flag | Description |
| :--- | :--- |
| `--base PATH` | Base FITQ 1.0 or FITQ 2.0 model directory (or `model.fitq`) converted with `--table omit` |
| `--engram PATH` | Standalone FITQ 1.0 or FITQ 2.0 Engram pack directory (or `.fitq` file) |
| `--out PATH` | Output directory (required for FITQ 2.0; recommended for FITQ 1.0) or `.fitq` file (FITQ 1.0 only) |
| `--link-mode MODE` | FITQ 2.0 shard placement mode: `auto` *(default)*, `symlink`, `hardlink`, or `copy` |
| `--verify-payloads` | FITQ 2.0: also run full byte-level per-shard & per-tensor SHA-256 verification after zero-copy linking |
| `--no-verify` | Skip per-tensor/shard payload SHA-256 verification during copy/repack (headers/signatures are always verified) |
| `--replace-tables` | Replace existing `role=table` / `role=table_const` tensors if `--base` already contains tables |
| `--allow-mismatch` | Override `meta.source_model` equality check |
| `--force` | Overwrite an existing output checkpoint (crash-safe guard refuses overwrite by default) |

### `verify` & `inspect`

| Command / Flag | Description |
| :--- | :--- |
| `verify TARGET` | Full cryptographic verification for FITQ 1.0 or FITQ 2.0 (manifest/header, signature, `weights_sha256`, alignment, index, per-shard & per-tensor SHA-256, `source_files`) |
| `verify TARGET --fast` | Verify manifest/header, signatures, `weights_sha256`, shard alignment, and index without hashing full payloads |
| `verify TARGET --allow-trim` | FITQ 2.0: allow verifying trimmed (`meta.trim`) checkpoints |
| `inspect TARGET` | Print container format, shards, tensor kinds, role byte breakdown, `weights_sha256`, signature status, and Engram status |

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

The test suite requires zero external packages and validates FITQ 1.0 regression, the normative FITQ 2.0 `weights_sha256` vector, re-sharding invariance, `--link-mode auto|symlink|hardlink|copy`, mixed-shard `--replace-tables`, and 1-bit corruption / alignment / legacy-code negative failures.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).
