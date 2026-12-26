# FITQ Engram Assembler (`fitq-engram-assembler`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#快速开始"><img src="https://img.shields.io/badge/FITQ-1.0%20%26%202.0-7C3AED.svg" alt="FITQ 1.0 与 2.0" /></a>
  <a href="#快速开始"><img src="https://img.shields.io/badge/Python-3.9%2B%20Stdlib%20Only-2563EB.svg" alt="仅需 Python 3.9+ 标准库" /></a>
  <a href="#快速开始"><img src="https://img.shields.io/badge/GPU-Not%20Required-059669.svg" alt="无需 GPU" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-yellow.svg" alt="Apache-2.0 许可证" /></a>
</p>

零依赖、纯 Python 实现的组装与加密校验工具，面向省略主机侧 n-gram / Engram 查找表（`--table omit`）的 **FITQ 2.0**（分片 `.safetensors` + `fitq_manifest.json`）与 **FITQ 1.0**（`model.fitq`）模型。

避免在每个 BPW 变体（`2.0 / 2.5 / 3.0 / 3.25 / 3.5 bpw`）中重复下载相同的 **~100 GB** 量化 Engram 表。

只需下载一个精简基础模型与一个共享 Engram 包，即可在本地组装出符合规范的完整检查点 —— **FITQ 2.0 通过 `--link-mode auto|symlink|hardlink|copy` 实现 1 秒内零拷贝组装**，FITQ 1.0 以原生 SSD/NVMe 速度流式组装 —— **无需 GPU、无需 PyTorch、无需 NumPy、无需重新量化**。

**快速导航：** [快速开始](#快速开始) · [核心特性](#核心特性) · [体积对比](#体积对比-deepseek-v41-flash-1214--20-bpw) · [CLI 选项](#cli-选项) · [运行测试](#运行测试) · [许可证](#许可证)

---

## 快速开始

### 1. 下载基础模型 + 共享 4.0 bpw Engram 包

以 **DeepSeek-V4.1-Flash-1214** 为例：

```bash
# 基础模型 (--table omit，2.0 bpw 约 198.7 GB)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4 --local-dir ./ds-2.0bpw

# 共享 4.0 bpw Engram 包 (约 99.8 GB —— 兼容 2.0/2.5/3.0/3.25/3.5 bpw!)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw --local-dir ./ds-engram-4bpw
```

### 2. 本地组装（自动识别 FITQ 2.0 与 FITQ 1.0）

```bash
# FITQ 2.0：1 秒内零拷贝组装（链接分片 + 合并 fitq_manifest.json + 重建 model.safetensors.index.json）
# FITQ 1.0：流式合并预打包二进制负载为单一且经过校验的 model.fitq
python fitq_assemble.py assemble \
  --base ./ds-2.0bpw \
  --engram ./ds-engram-4bpw \
  --out ./ds-2.0bpw-full
```

对于 FITQ 2.0，在组装到新的 `--out` 目录时可显式选择一种 `--link-mode`（以下各命令为互斥替代方案）：

```bash
# 默认：零拷贝链接（POSIX 优先 symlink，Windows 优先 hardlink，必要时自动回退 copy）
python fitq_assemble.py assemble --base ./ds-2.0bpw --engram ./ds-engram-4bpw --out ./ds-2.0bpw-full --link-mode auto

# 显式替代模式（任选其一）：symlink | hardlink | copy
python fitq_assemble.py assemble --base ./ds-2.0bpw --engram ./ds-engram-4bpw --out ./ds-2.0bpw-sym --link-mode symlink
python fitq_assemble.py assemble --base ./ds-2.0bpw --engram ./ds-engram-4bpw --out ./ds-2.0bpw-hl --link-mode hardlink
python fitq_assemble.py assemble --base ./ds-2.0bpw --engram ./ds-engram-4bpw --out ./ds-2.0bpw-copy --link-mode copy
```

- **FITQ 2.0 输出**（`./ds-2.0bpw-full`）：重新编号的 `model-0000k-of-0000n.safetensors` 分片、`model.safetensors.index.json`（`weight_map` + `metadata.total_size`）、已签名的规范 `fitq_manifest.json`、包含 `quantization_config` 的 `config.json`、分词器/附属文件以及 `SHA256SUMS.txt`。
- **FITQ 1.0 输出**（`./ds-2.0bpw-full`）：`model.fitq`、`model.fitq.sha256`、`SHA256SUMS.txt`、`config.json`、`tokenizer.json`、`fitq_stats.json` 等。

### 3. 检查或校验任意 FITQ 1.0 或 FITQ 2.0 模型

```bash
# 快速查看元数据、分片布局与 Engram 状态（自动识别 v1 / v2）
python fitq_assemble.py inspect ./ds-2.0bpw-full

# 完整加密校验（清单/文件头签名 + weights_sha256 + 每个分片与张量 SHA-256 + 对齐 + 数值不变量）
python fitq_assemble.py verify ./ds-2.0bpw-full

# 快速校验清单/文件头 + 对齐 + 索引（跳过全量负载哈希）
python fitq_assemble.py verify ./ds-2.0bpw-full --fast
```

---

## 核心特性

- **零依赖**：仅依赖 Python 3.9+ 标准库（支持 `Windows` / `Linux` / `macOS` —— 无需 PyTorch、NumPy 或 `safetensors` 包）。
- **自动识别（`FITQ 2.0` 与 `FITQ 1.0`）**：自动识别 `fitq_manifest.json`（v2）与 `model.fitq`（v1），并拒绝混用 v1 与 v2 输入。
- **FITQ 2.0 零拷贝组装（完全符合 `FORMAT.md` v2 规范）**：
  - 通过 `--link-mode auto|symlink|hardlink|copy` 实现 **1 秒内** 分片链接，并自动按标准 Hugging Face `model-0000k-of-0000n.safetensors` 命名重新编号。
  - 完整支持 `--replace-tables`（整片表分片直接零拷贝剔除；混合分片仅重打包受影响分片，并严格保持 `256 B` / `16 KiB` 对齐）。
  - 生成规范 ASCII `fitq_manifest.json`（`sort_keys=True`、`separators=(",",":")`、`ensure_ascii=True`、`allow_nan=False`），更新 `meta.shards`，计算规范的无浮点、布局无关 `meta.weights_sha256`，并重新签名 `meta.signature`。
  - 重建 `model.safetensors.index.json`（`weight_map`、`metadata.total_size`），并确保 `config.json` 包含 `quantization_config`。
  - 完整加密校验器会逐项检查分片字节大小、`256 B` 头部/张量对齐、`16 KiB` 分片尾部填充（`__fitq_pad_*` / `__fitq_shard_pad` 全零验证）、拒绝非法旧版 `t2..t6` 编码、逐分片与逐张量 SHA-256、缩放/符号/尾部填充位不变量以及 `meta.source_files`。
- **100% FITQ 1.0 向后兼容（`FORMAT.md` §4.2.1 & §5.6）**：
  - 使用 `8 MiB` 缓冲区以原生磁盘速度（`1–4 GB/s`）流式复制预打包二进制负载，保持严格 64 字节对齐、零填充间隙、`meta.weights_sha256`、`meta.signature`、`model.fitq.sha256` 与 `SHA256SUMS.txt`。

---

## 体积对比 (`DeepSeek-V4.1-Flash-1214` @ `2.0 bpw`)

| 配置方案 | 基础权重 | Engram 表 | 总体积 | 完整 Engram 所需主机内存 |
| :--- | ---: | ---: | ---: | ---: |
| `--table omit` + 上游 FP8 分片 | 198.7 GB | 202.8 GB | 401.4 GB | ~256 GB+ |
| **使用 `Engram-FITQ-4.0bpw` 组装** | **198.7 GB** | **99.8 GB** | **298.5 GB (-103 GB)** | **~128 GB** |

---

## CLI 选项

### `assemble`

| 参数 | 说明 |
| :--- | :--- |
| `--base PATH` | 使用 `--table omit` 转换的 FITQ 1.0 或 FITQ 2.0 基础模型目录（或 `model.fitq`） |
| `--engram PATH` | 独立 FITQ 1.0 或 FITQ 2.0 Engram 包目录（或 `.fitq` 文件） |
| `--out PATH` | 输出目录（FITQ 2.0 必填；FITQ 1.0 推荐）或 `.fitq` 文件（仅 FITQ 1.0） |
| `--link-mode MODE` | FITQ 2.0 分片放置模式：`auto` *（默认）*、`symlink`、`hardlink` 或 `copy` |
| `--verify-payloads` | FITQ 2.0：零拷贝链接完成后，额外执行逐分片、逐张量的完整字节级 SHA-256 校验 |
| `--no-verify` | 复制/重打包期间跳过逐张量/分片负载 SHA-256 校验（始终校验文件头与签名） |
| `--replace-tables` | 若 `--base` 中已包含查找表，则替换现有的 `role=table` / `role=table_const` 张量 |
| `--allow-mismatch` | 忽略 `meta.source_model` 一致性检查 |
| `--force` | 覆盖已存在的输出检查点（默认启用防损坏写保护并拒绝原地覆盖） |

### `verify` 与 `inspect`

| 命令 / 参数 | 说明 |
| :--- | :--- |
| `verify TARGET` | 对 FITQ 1.0 或 FITQ 2.0 执行完整加密校验（清单/文件头、签名、`weights_sha256`、对齐、索引、逐分片与逐张量 SHA-256、`source_files`） |
| `verify TARGET --fast` | 仅校验清单/文件头、签名、`weights_sha256`、分片对齐与索引，跳过全量负载哈希 |
| `verify TARGET --allow-trim` | FITQ 2.0：允许校验裁剪版（`meta.trim`）检查点 |
| `inspect TARGET` | 输出容器格式、分片列表、张量类型、按角色字节统计、`weights_sha256`、签名状态及 Engram 状态 |

---

## 运行测试

```bash
python -m unittest discover -s tests -v
```

测试套件无需任何外部依赖，覆盖 FITQ 1.0 回归、FITQ 2.0 规范 `weights_sha256` 测试向量、重分片不变性、`--link-mode auto|symlink|hardlink|copy`、混合分片 `--replace-tables`，以及 1 比特篡改、对齐错误、旧编码混入等负向失败校验。

---

## 许可证

Apache-2.0 —— 详见 [LICENSE](LICENSE)。
