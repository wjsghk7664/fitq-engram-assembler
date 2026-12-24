# FITQ Engram Assembler (`fitq-engram-assembler`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/Python-3.9%2B%20Stdlib%20Only-2563EB.svg" alt="Python 3.9+ 標準ライブラリのみ" /></a>
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/GPU-Not%20Required-059669.svg" alt="GPU 不要" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-yellow.svg" alt="Apache-2.0" /></a>
</p>

ホスト側の n-gram / Engram ルックアップテーブルを省略（`--table omit`）した **FITQ 1.0** モデル向けの、依存関係ゼロ・ピュア Python 製アセンブラおよび暗号学的検証ツールです。

各 BPW バリアント（`2.0 / 2.5 / 3.0 / 3.25 / 3.5 bpw`）ごとに同じ **100 GB** の量子化済み Engram テーブルを重複ダウンロードする無駄を省けます。

コンパクトなベースモデル 1 つと共有 Engram パック 1 つをダウンロードするだけで、仕様準拠の `model.fitq` をローカルにて SSD/NVMe 速度で結合できます（**GPU 不要、PyTorch 不要、再量子化不要**）。

**目次:** [クイックスタート](#クイックスタート) · [主な特徴](#主な特徴) · [サイズ比較](#サイズ比較-deepseek-v41-flash-1214--20-bpw) · [CLI オプション](#cli-オプション-assemble) · [ライセンス](#ライセンス)

---

## クイックスタート

### 1. ベースモデルと共有 4.0 bpw Engram パックをダウンロード

**DeepSeek-V4.1-Flash-1214** の例:

```bash
# ベースモデル (--table omit、2.0 bpw で ~198.7 GB)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4 --local-dir ./ds-2.0bpw

# 共有 4.0 bpw Engram パック (t4 packedrow、~99.8 GB: 2.0/2.5/3.0/3.25/3.5 bpw すべてで利用可能)
hf download karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw --local-dir ./ds-engram-4bpw
```

### 2. ローカルで結合 (GPU 不要)

```bash
python fitq_assemble.py assemble \
  --base ./ds-2.0bpw \
  --engram ./ds-engram-4bpw \
  --out ./ds-2.0bpw-full
```

出力先の `./ds-2.0bpw-full` には、検証済みの完全な FITQ 1.0 モデル一式（`model.fitq`、`model.fitq.sha256`、`SHA256SUMS.txt`、`config.json`、`tokenizer.json`、`fitq_stats.json` など）が生成されます。

### 3. 任意の FITQ 1.0 モデルの検査・検証

```bash
# メタデータと Engram 状態の高速検査
python fitq_assemble.py inspect ./ds-2.0bpw-full

# 完全な暗号学的検証 (ヘッダー署名 + weights_sha256 + 全テンソルの SHA-256)
python fitq_assemble.py verify ./ds-2.0bpw-full

# ヘッダーのみの簡易チェック
python fitq_assemble.py verify ./ds-2.0bpw-full --fast
```

---

## 主な特徴

- **依存関係ゼロ**: Python 3.9+ の標準ライブラリのみで動作します（`Windows` / `Linux` / `macOS`）。
- **再量子化不要・GPU 不要**: パック済みのバイナリペイロードを `8 MiB` バッファでストリーミング処理し、ディスク本来の速度（`1–4 GB/s`）で結合します。
- **FITQ 1.0 完全準拠 (`FORMAT.md` §4.2.1 & §5.6)**:
  - 厳密な 64 バイトアライメントとゼロ埋めギャップを保ちながら、テンソル・パートを正規のコードポイント順に配置します。
  - 格納済みヘッダーバイト列から `meta.weights_sha256` と `meta.signature` を再計算します。
  - `meta.tensor_sha256` と照合し、各テンソルの `SHA-256` をシングルパスでストリーミング検証します。
  - モデルのサイドカーファイル（`config.json`、`tokenizer.json`、`fitq_stats.json`）をコピーし、`model.fitq.sha256` と `SHA256SUMS.txt` を書き出します。
  - 公式の `fitq verify` を **警告 0 件・エラー 0 件** で通過します。

---

## サイズ比較 (`DeepSeek-V4.1-Flash-1214` @ `2.0 bpw`)

| 構成 | ベース `model.fitq` | Engram テーブル | 合計サイズ | フル Engram 用のホスト RAM |
| :--- | ---: | ---: | ---: | ---: |
| `--table omit` + アップストリーム FP8 シャード | 198.7 GB | 202.8 GB | 401.4 GB | ~256 GB+ |
| **`Engram-FITQ-4.0bpw (t4)` による結合** | **198.7 GB** | **99.8 GB** | **298.5 GB (-103 GB)** | **~128 GB** |

---

## CLI オプション (`assemble`)

| フラグ | 説明 |
| :--- | :--- |
| `--base PATH` | ベースの FITQ 1.0 モデルディレクトリまたは `model.fitq`（`--table omit`） |
| `--engram PATH` | スタンドアロンの FITQ 1.0 Engram パックディレクトリまたは `.fitq` ファイル |
| `--out PATH` | 出力先ディレクトリ（推奨: サイドカーファイルをコピーし `SHA256SUMS.txt` を出力）または `.fitq` ファイル |
| `--no-verify` | コピー時のテンソル単位ペイロード SHA-256 検証をスキップ（ヘッダー署名は常に検証） |
| `--replace-tables` | `--base` に既にテーブルが含まれる場合、既存の `role=table` テンソルを置換 |
| `--allow-mismatch` | `meta.source_model` の一致チェックをバイパス |
| `--force` | 既存の出力ファイルを上書き |

---

## ライセンス

Apache-2.0 です。詳細は [LICENSE](LICENSE) を参照してください。
