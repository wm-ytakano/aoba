# AOBA を NVIDIA GeForce RTX 5090 で動かす（環境構築・実測性能・推奨構成）

> **言語 (Language)**: [English (rtx5090.md)](rtx5090.md) | 日本語

RTX 5090（Blackwell, `sm_120`, 32 GB GDDR7）1 枚での環境構築手順、実測スループット、および 32 GB VRAM に収まる推奨構成をまとめる。[`configurations_ja.md`](configurations_ja.md) の A100/H100 前提の構成表を補完する。

計測日: 2026-12-08 / AOBA `0.2.0`（`6f461e7`）

## 1. 計測環境

| 項目 | 値 |
| :--- | :--- |
| GPU | NVIDIA GeForce RTX 5090（170 SM, 31.4 GiB, compute capability 12.0） |
| ドライバ | 580.178.04（CUDA 13.0 対応） |
| CUDA Toolkit（`nvcc`） | 12.8（`/usr/local/cuda-12.8`） |
| PyTorch | `2.11.0+cu128`（`get_arch_list()` に `sm_120` を含む） |
| Triton | 3.6.0 |
| Python | 3.12（`uv` で作成した `.venv`） |
| ホスト | 32 論理コア, RAM 93 GB |

## 2. 環境構築

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python "numpy>=1.24" "scipy>=1.10" "xarray>=2025.1" "zarr>=3.0" "netcdf4>=1.6" "matplotlib>=3.7" ninja setuptools
uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e .
```

```bash
source config/rtx5090/env.sh
python -u setup_aoba.py --skip-tests --skip-smoke --device cuda
```

`setup_aoba.py` が Earth2014 地形データ（約 75 MB）を `data/boundary/earth2014_5min/` に取得し、179 本の融合 CUDA カーネルを `sm_120` 向けにコンパイルしてオートチューン（約 50 秒）を実行する。結果は `~/.cache/aoba/autotune/cuda_nvidia_geforce_rtx_5090_cc120_170sm.json` に保存される。

### 注意点

- **PyTorch は `cu128` 以上のビルドが必須**：`sm_120` を含まないビルド（cu126 以前）では動かない。また AOBA は融合カーネルを実行時に手元の `nvcc` で `load_inline` コンパイルするため、PyTorch の CUDA メジャーバージョンを `nvcc` に揃える（`nvcc` 12.8 なら `cu128`）。
- **`ninja` が `PATH` に必要**：`.venv` を有効化せずに実行すると `Ninja is required to load C++ extensions` でコンパイルが失敗する。
- **カーネルのコンパイル失敗は既定では警告のみ**：失敗すると AOBA は警告を出して PyTorch 演算へ黙ってフォールバックし、大幅に遅くなる（`src/aoba/kernels_cuda.py`）。`AOBA_REQUIRE_CUDA_KERNELS=1` で例外にして検知する。
- 上記の環境変数は [`config/rtx5090/env.sh`](../config/rtx5090/env.sh) にまとめてある（`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` を含む）。

## 3. 実測スループットと VRAM

各構成を `--years 1 --days-per-year 4〜6 --no-resume` で短縮積分し、2 日目以降の定常値を記録した。ピーク VRAM は `nvidia-smi` の `memory.used`（PyTorch のキャッシュと CUDA Graph プールを含む）。

| 構成 | TOML | 秒/モデル日 | SYPD | 時間/年 | ピーク VRAM | 結果 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `AG4z64 + OG7z64` スピンアップ | `config/presets/earth_g4z64_g7z64_all_esm_spinup.toml` | 12.5 | **18.9** | 1.27 | 23.5 GB | 成功（A100-40GB 実測 23.7 秒/日・10.0 SYPD の約 1.9 倍） |
| `AG6z64 + OG7z64` 標準（既定） | `config/aoba_default.toml` | — | — | — | > 32 GB | **OOM**（初回の海洋ステップ） |
| 同上＋`crm_col_chunk = 8192`, `rad_col_chunk = 16384` | — | — | — | — | > 32 GB | **OOM** |
| `AG6z64 + OG7z36` | [`config/rtx5090/ag6z64_og7z36_all_esm.toml`](../config/rtx5090/ag6z64_og7z36_all_esm.toml) | 30.6 | **7.7** | 3.10 | 25.2 GB | 成功 |
| `AG6z64 + OG6z32` | [`config/rtx5090/ag6z64_og6z32_all_esm.toml`](../config/rtx5090/ag6z64_og6z32_all_esm.toml) | 25.5 | **9.3** | 2.58 | 17.1 GB | 成功 |

- 成功した 3 構成ではいずれも融合カーネル・CUDA Graph のフォールバックは発生せず、GPU 使用率は 86–98%、平均消費電力は 210–385 W だった。
- オートチューン結果：OSSP は `bf16`、`allow_tf32`・CUDA Graphs・`torch.compile` が有効、CUDA ストリームは無効。
- `--days-per-year` で暦を縮めているため、月次処理（海洋・ESM 診断、月次出力）が通常より高頻度に走っている。上の値は実運用よりやや保守的である。

### OOM の原因

`AG6z64 + OG7z64` では、常駐状態だけで約 29 GB が確保された時点で海洋ステップの CUDA Graph キャプチャに失敗する。チャンク幅を下げても常駐分は変わらないため解消しない。VRAM の大半は `ocean_glevel = 7`, `ocean_nz = 64` の海洋状態が占める。なお起動時に表示される常駐量の推定値（`est resident=13.06GB`、`src/aoba/runtime.py` の `compute_optimal_chunks`）は実測を大きく下回る。

## 4. 推奨構成と運用フロー

| 段階 | 構成 | 目安 |
| :--- | :--- | :--- |
| 1. 結合スピンアップ（30 年） | `config/presets/earth_g4z64_g7z64_all_esm_spinup.toml`（変更不要） | 約 38 時間 |
| 2. 深海加速 | `scripts/run_offline_ogcm_spinup.py --years 1000 --stop-deep-drift 0.01` | 大気を回さないため軽量 |
| 3. 本番解像度 | `config/rtx5090/ag6z64_og7z36_all_esm.toml`（渦許容海洋を維持）または `ag6z64_og6z32_all_esm.toml`（速度優先）を `--init-from-restart` で起動 | 3.1 / 2.6 時間/年 |

```bash
source config/rtx5090/env.sh
python -u scripts/run_aoba.py --config config/presets/earth_g4z64_g7z64_all_esm_spinup.toml
```

本番段階では、G4 スピンアップのリスタートを汎用異格子リスタート再補間で引き継ぐ。

```bash
source config/rtx5090/env.sh
python -u scripts/run_aoba.py --config config/rtx5090/ag6z64_og7z36_all_esm.toml --init-from-restart ~/aoba_outputs/<spinup_run>/year_0030/restart.pt
```

- 本番構成は `config/aoba_default.toml` から海洋の 2 行（`ocean_glevel` / `ocean_nz`）だけを変えたもの。`OG7z64` 構成を使いたい場合は 40 GB 以上の GPU が必要。
- `crm_col_chunk = 0`（自動）のままでよい。
- 設計上 1 ジョブ = 1 GPU。GPU 1 枚では実験を直列に回す。

## 5. 出力容量の目安

| 構成 | 1 モデル年あたり | 内訳 |
| :--- | ---: | :--- |
| `AG4z64 + OG7z64` スピンアップ | 約 4.4 GB | `restart.pt` 2.6 GB, `monthly.zarr` 1.8 GB |
| `AG6z64 + OG6z32` | 約 5.5 GB | `restart.pt` 2.9 GB, `monthly.zarr` 0.9 GB, `snapshots.zarr` 0.8 GB, `cmip7_monthly.zarr` 0.5 GB |
| `AG6z64 + OG7z36` | 約 8.3 GB | CMIP7 出力・スナップショットを含む |

30 年スピンアップで約 130 GB になる。長期積分の前に `AOBA_OUTPUT_DIR` を十分な空きのあるディスクへ向け、必要なら `snapshots_enabled` / `highfreq_enabled` / `cmip7_output_enabled` を `false` にする。
