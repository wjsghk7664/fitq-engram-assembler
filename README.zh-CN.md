# FITQ Engram Assembler (`fitq-engram-assembler`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#快速开始"><img src="https://img.shields.io/badge/Python-3.9%2B%20Stdlib%20Only-2563EB.svg" alt="仅需 Python 3.9+ 标准库" /></a>
  <a href="#快速开始"><img src="https://img.shields.io/badge/GPU-Not%20Required-059669.svg" alt="无需 GPU" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-yellow.svg" alt="Apache-2.0 许可证" /></a>
</p>

零依赖、纯 Python 实现的组装与加密校验工具，面向省略主机侧 n-gram / Engram 查找表（`--table omit`）的 **FITQ 1.0** 模型。

避免在每个 BPW 变体（`2.0 / 2.5 / 3.0 / 3.25 / 3.5 bpw`）中重复下载相同的 **100 GB** 量化 Engram 表。

只需下载一个精简基础模型与一个共享 Engram 包，即可在本地以 SSD/NVMe 原生速度组装出符合规范的 `model.fitq` —— **无需 GPU、无需 PyTorch、无需重新量化**。

**快速导航：** [快速开始](#快速开始) · [核心特性](#核心特性) · [体积对比](#体积对比-deepseek-v41-flash-1214--20-bpw) · [CLI 选项](#cli-选项-assemble) · [许可证](#许可证)

---

## 快速开始

### 1. 下载基础模型 + 共享 4.0 bpw Engram 包

以 **DeepSeek-V4.1-Flash-1214** 为例：

```bash
# Base model (--table omit, ~198.7 GB for 2.0 bpw)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4 --local-dir ./ds-2.0bpw

# Shared 4.0 bpw Engram pack (t4 packedrow, ~99.8 GB — works with 2.0/2.5/3.0/3.25/3.5 bpw!)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw --local-dir ./ds-engram-4bpw
```

### 2. 本地组装（无需 GPU）

```bash
python fitq_assemble.py assemble \
  --base ./ds-2.0bpw \
  --engram ./ds-engram-4bpw \
  --out ./ds-2.0bpw-full
```

输出目录 `./ds-2.0bpw-full` 包含完整且经过校验的 FITQ 1.0 模型（`model.fitq`、`model.fitq.sha256`、`SHA256SUMS.txt`、`config.json`、`tokenizer.json`、`fitq_stats.json` 等）。

### 3. 检查或校验任意 FITQ 1.0 模型

```bash
# Fast metadata & Engram status inspection
python fitq_assemble.py inspect ./ds-2.0bpw-full

# Full cryptographic verification (header signature + weights_sha256 + every tensor SHA-256)
python fitq_assemble.py verify ./ds-2.0bpw-full

# Header-only quick check
python fitq_assemble.py verify ./ds-2.0bpw-full --fast
```

---

## 核心特性

- **零依赖**：仅需 Python 3.9+ 标准库（支持 `Windows` / `Linux` / `macOS`）。
- **无需重新量化、无需 GPU**：以原生磁盘速度（`1–4 GB/s`）流式复制预打包二进制负载（`8 MiB` 缓冲区）。
- **完全符合 FITQ 1.0 规范（`FORMAT.md` §4.2.1 & §5.6）**：
  - 按规范码位顺序排列张量/分片，严格执行 64 字节对齐并以零填充间隙。
  - 基于已存储的文件头字节重新计算 `meta.weights_sha256` 与 `meta.signature`。
  - 单遍流式逐张量 `SHA-256` 校验，并与 `meta.tensor_sha256` 核对。
  - 复制模型附属文件（`config.json`、`tokenizer.json`、`fitq_stats.json`），并生成 `model.fitq.sha256` 与 `SHA256SUMS.txt`。
  - 通过官方 `fitq verify` 检查，实现 **0 警告、0 错误**。

---

## 体积对比 (`DeepSeek-V4.1-Flash-1214` @ `2.0 bpw`)

| 配置方案 | 基础 `model.fitq` | Engram 表 | 总体积 | 完整 Engram 所需主机内存 |
| :--- | ---: | ---: | ---: | ---: |
| `--table omit` + 上游 FP8 分片 | 198.7 GB | 202.8 GB | 401.4 GB | ~256 GB+ |
| **使用 `Engram-FITQ-4.0bpw (t4)` 组装** | **198.7 GB** | **99.8 GB** | **298.5 GB (-103 GB)** | **~128 GB** |

---

## CLI 选项 (`assemble`)

| 参数 | 说明 |
| :--- | :--- |
| `--base PATH` | 基础 FITQ 1.0 模型目录或 `model.fitq` 文件（`--table omit`） |
| `--engram PATH` | 独立 FITQ 1.0 Engram 包目录或 `.fitq` 文件 |
| `--out PATH` | 输出目录（推荐；会同时复制附属文件并生成 `SHA256SUMS.txt`）或 `.fitq` 文件 |
| `--no-verify` | 复制期间跳过逐张量负载 SHA-256 校验（始终校验文件头签名） |
| `--replace-tables` | 若 `--base` 中已包含查找表，则替换现有的 `role=table` 张量 |
| `--allow-mismatch` | 忽略 `meta.source_model` 一致性检查 |
| `--force` | 覆盖已存在的输出文件 |

---

## 许可证

Apache-2.0 —— 详见 [LICENSE](LICENSE)。
