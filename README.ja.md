# FITQ Engram Assembler (`fitq-engram-assembler`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/FITQ-1.0%20%26%202.0-7C3AED.svg" alt="FITQ 1.0 および 2.0" /></a>
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/Python-3.9%2B%20Stdlib%20Only-2563EB.svg" alt="Python 3.9+ 標準ライブラリのみ" /></a>
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/GPU-Not%20Required-059669.svg" alt="GPU 不要" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-yellow.svg" alt="Apache-2.0" /></a>
</p>

ホスト側の n-gram / Engram ルックアップテーブルを省略（`--table omit`）した **FITQ 2.0**（シャード分割 `.safetensors` + `fitq_manifest.json`）および **FITQ 1.0**（`model.fitq`）モデル向けの、依存関係ゼロ・ピュア Python 製アセンブラおよび暗号学的検証ツールです。

各 BPW バリアント（`2.0 / 2.5 / 3.0 / 3.25 / 3.5 bpw`）ごとに同じ **約 100 GB** の量子化済み Engram テーブルを重複ダウンロードする無駄を省けます。

コンパクトなベースモデル 1 つと共有 Engram パック 1 つをダウンロードするだけで、仕様準拠のチェックポイントをローカルで結合できます — **FITQ 2.0 では `--link-mode auto|symlink|hardlink|copy` により 1 秒未満（ゼロコピー）**、FITQ 1.0 では SSD/NVMe ネイティブ速度で動作します（**GPU 不要、PyTorch 不要、NumPy 不要、再量子化不要**）。

**目次:** [クイックスタート](#クイックスタート) · [主な特徴](#主な特徴) · [サイズ比較](#サイズ比較-deepseek-v41-flash-1214--20-bpw) · [CLI オプション](#cli-オプション) · [テストの実行](#テストの実行) · [ライセンス](#ライセンス)

---

## クイックスタート

### 1. ベースモデルと共有 4.0 bpw Engram パックをダウンロード

**DeepSeek-V4.1-Flash-1214** の例:

```bash
# ベースモデル (--table omit、2.0 bpw で ~198.7 GB)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4 --local-dir ./ds-2.0bpw

# 共有 4.0 bpw Engram パック (~99.8 GB: 2.0/2.5/3.0/3.25/3.5 bpw すべてで利用可能)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw --local-dir ./ds-engram-4bpw
```

### 2. ローカルで結合 (FITQ 2.0 / FITQ 1.0 を自動検出)

```bash
# FITQ 2.0: 1 秒未満のゼロコピー結合 (シャードをリンク + fitq_manifest.json 統合 + model.safetensors.index.json 再生成)
# FITQ 1.0: パック済みバイナリペイロードを単一の検証済み model.fitq へストリーミング結合
python fitq_assemble.py assemble \
  --base ./ds-2.0bpw \
  --engram ./ds-engram-4bpw \
  --out ./ds-2.0bpw-full
```

FITQ 2.0 では、新しい `--out` ディレクトリへ結合する際に `--link-mode` を 1 つ明示選択できます（以下のコマンドは相互に排他的な選択肢です）:

```bash
# デフォルト: ゼロコピーリンク (POSIX は symlink、Windows は hardlink 優先、必要時は自動で copy にフォールバック)
python fitq_assemble.py assemble --base ./ds-2.0bpw --engram ./ds-engram-4bpw --out ./ds-2.0bpw-full --link-mode auto

# 明示モードの選択肢 (いずれか 1 つ): symlink | hardlink | copy
python fitq_assemble.py assemble --base ./ds-2.0bpw --engram ./ds-engram-4bpw --out ./ds-2.0bpw-sym --link-mode symlink
python fitq_assemble.py assemble --base ./ds-2.0bpw --engram ./ds-engram-4bpw --out ./ds-2.0bpw-hl --link-mode hardlink
python fitq_assemble.py assemble --base ./ds-2.0bpw --engram ./ds-engram-4bpw --out ./ds-2.0bpw-copy --link-mode copy
```

- **FITQ 2.0 出力**（`./ds-2.0bpw-full`）: 連番を再付与した `model-0000k-of-0000n.safetensors` シャード、`model.safetensors.index.json`（`weight_map` + `metadata.total_size`）、署名済みの正規 `fitq_manifest.json`、`quantization_config` を備えた `config.json`、トークナイザ/サイドカーファイル、および `SHA256SUMS.txt`。
- **FITQ 1.0 出力**（`./ds-2.0bpw-full`）: `model.fitq`、`model.fitq.sha256`、`SHA256SUMS.txt`、`config.json`、`tokenizer.json`、`fitq_stats.json` など。

### 3. 任意の FITQ 1.0 / FITQ 2.0 モデルの検査・検証

```bash
# メタデータ、シャード構成、Engram 状態の高速検査 (v1/v2 自動検出)
python fitq_assemble.py inspect ./ds-2.0bpw-full

# 完全な暗号学的検証 (マニフェスト/ヘッダー署名 + weights_sha256 + 全シャード・全テンソル SHA-256 + アライメント + 値不変条件)
python fitq_assemble.py verify ./ds-2.0bpw-full

# 高速なマニフェスト/ヘッダー・アライメント・インデックス検証 (フルペイロードのハッシュ計算を省略)
python fitq_assemble.py verify ./ds-2.0bpw-full --fast
```

---

## 主な特徴

- **依存関係ゼロ**: Python 3.9+ の標準ライブラリのみで動作します（`Windows` / `Linux` / `macOS` — PyTorch、NumPy、`safetensors` パッケージ不要）。
- **自動検出（`FITQ 2.0` と `FITQ 1.0`）**: `fitq_manifest.json`（v2）と `model.fitq`（v1）を自動判別し、v1 と v2 の混在入力は安全に拒否します。
- **FITQ 2.0 ゼロコピー結合（`FORMAT.md` v2 完全準拠）**:
  - `--link-mode auto|symlink|hardlink|copy` により **1 秒未満** でシャードをリンクし、標準 Hugging Face `model-0000k-of-0000n.safetensors` へ自動リナンバーします。
  - `--replace-tables` に対応（テーブル専用シャードはゼロコピーで除外し、混在シャードのみ厳密な `256 B` / `16 KiB` アライメントでリパック）。
  - 正規 ASCII `fitq_manifest.json`（`sort_keys=True`、`separators=(",",":")`、`ensure_ascii=True`、`allow_nan=False`）を出力し、`meta.shards` を更新、浮動小数点非依存・レイアウト不変の `meta.weights_sha256` を計算して `meta.signature` を署名します。
  - `model.safetensors.index.json`（`weight_map`、`metadata.total_size`）を再生成し、`config.json` の `quantization_config` を同期します。
  - 完全検証モードでは、シャードのバイトサイズ、`256 B` ヘッダー/テンソルアライメント、`16 KiB` シャードパディング（`__fitq_pad_*` / `__fitq_shard_pad` の全ゼロ検証）、禁止された旧 `t2..t6` コードの拒否、シャード単位およびテンソル単位の SHA-256、スケール/符号/末尾パディングビット不変条件、および `meta.source_files` を厳密にチェックします。
- **100% FITQ 1.0 後方互換（`FORMAT.md` §4.2.1 & §5.6）**:
  - パック済みバイナリペイロードを `8 MiB` バッファでディスク本来の速度（`1–4 GB/s`）でストリーミング結合し、厳密な 64 バイトアライメント、ゼロ埋めギャップ、`meta.weights_sha256`、`meta.signature`、`model.fitq.sha256`、`SHA256SUMS.txt` を維持します。

---

## サイズ比較 (`DeepSeek-V4.1-Flash-1214` @ `2.0 bpw`)

| 構成 | ベース重み | Engram テーブル | 合計サイズ | フル Engram 用のホスト RAM |
| :--- | ---: | ---: | ---: | ---: |
| `--table omit` + アップストリーム FP8 シャード | 198.7 GB | 202.8 GB | 401.4 GB | ~256 GB+ |
| **`Engram-FITQ-4.0bpw` による結合** | **198.7 GB** | **99.8 GB** | **298.5 GB (-103 GB)** | **~128 GB** |

---

## CLI オプション

### `assemble`

| フラグ | 説明 |
| :--- | :--- |
| `--base PATH` | `--table omit` で変換されたベースの FITQ 1.0 または FITQ 2.0 モデルディレクトリ（または `model.fitq`） |
| `--engram PATH` | スタンドアロンの FITQ 1.0 または FITQ 2.0 Engram パックディレクトリ（または `.fitq` ファイル） |
| `--out PATH` | 出力先ディレクトリ（FITQ 2.0 は必須、FITQ 1.0 は推奨）または `.fitq` ファイル（FITQ 1.0 のみ） |
| `--link-mode MODE` | FITQ 2.0 のシャード配置モード: `auto` *（デフォルト）*、`symlink`、`hardlink`、`copy` |
| `--verify-payloads` | FITQ 2.0: ゼロコピーリンク後にバイト単位のシャード・テンソル全 SHA-256 検証も実行 |
| `--no-verify` | コピー/リパック時のテンソル・シャードペイロード SHA-256 検証をスキップ（ヘッダー署名は常に検証） |
| `--replace-tables` | `--base` に既にテーブルが含まれる場合、既存の `role=table` / `role=table_const` テンソルを置換 |
| `--allow-mismatch` | `meta.source_model` の一致チェックをバイパス |
| `--force` | 既存の出力チェックポイントを上書き（デフォルトではクラッシュ安全ガードにより上書きを拒否） |

### `verify` と `inspect`

| コマンド / フラグ | 説明 |
| :--- | :--- |
| `verify TARGET` | FITQ 1.0 または FITQ 2.0 の完全な暗号学的検証（マニフェスト/ヘッダー、署名、`weights_sha256`、アライメント、インデックス、シャード・テンソル別 SHA-256、`source_files`） |
| `verify TARGET --fast` | フルペイロードのハッシュ計算を省略し、マニフェスト/ヘッダー、署名、`weights_sha256`、シャードアライメント、インデックスのみ高速検証 |
| `verify TARGET --allow-trim` | FITQ 2.0: トリム済み（`meta.trim`）チェックポイントの検証を許可 |
| `inspect TARGET` | コンテナ形式、シャード一覧、テンソル種別、ロール別バイト内訳、`weights_sha256`、署名状態、Engram 状態を表示 |

---

## テストの実行

```bash
python -m unittest discover -s tests -v
```

テストスイートは外部パッケージ不要で動作し、FITQ 1.0 リグレッション、FITQ 2.0 正規 `weights_sha256` テストベクトル、再シャード不変性、`--link-mode auto|symlink|hardlink|copy`、混在シャードの `--replace-tables`、および 1 ビット改ざん・アライメント違反・旧コード混入のネガティブ検証をすべて網羅します。

---

## ライセンス

Apache-2.0 です。詳細は [LICENSE](LICENSE) を参照してください。
