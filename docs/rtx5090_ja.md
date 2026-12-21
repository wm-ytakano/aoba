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
uv pip install --python .venv/bin/python "transformers>=4.50" "safetensors>=0.4" "huggingface-hub>=0.27"
uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e .
```

```bash
source config/rtx5090/env.sh
python -u setup_aoba.py --skip-gemma --skip-tests --skip-smoke --device cuda
```

`setup_aoba.py` が Earth2014 地形データ（約 75 MB）を `data/boundary/earth2014_5min/` に取得し、179 本の融合 CUDA カーネルを `sm_120` 向けにコンパイルしてオートチューン（約 50 秒）を実行する。結果は `~/.cache/aoba/autotune/cuda_nvidia_geforce_rtx_5090_cc120_170sm.json` に保存される。

本家 v3.x 以降、`setup_aoba.py` は `transformers`, `safetensors`, `huggingface-hub` も必須とし（HESM のローカル Gemma 統治でのみ使う。既定は `enable_socioecon = false`）、ISRIC SoilGrids v2.0 の土壌組成（既定 `use_soil_texture = true`）を `data/boundary/soil_texture/` に取得する。GeoTIFF 12 枚で約 15 分かかる。`--skip-gemma` で Gemma の重みの取得を省く。

### 注意点

- **PyTorch は `cu128` 以上のビルドが必須**：`sm_120` を含まないビルド（cu126 以前）では動かない。また AOBA は融合カーネルを実行時に手元の `nvcc` で `load_inline` コンパイルするため、PyTorch の CUDA メジャーバージョンを `nvcc` に揃える（`nvcc` 12.8 なら `cu128`）。
- **`ninja` が `PATH` に必要**：`.venv` を有効化せずに実行すると `Ninja is required to load C++ extensions` でコンパイルが失敗する。
- **カーネルのコンパイル失敗は既定では警告のみ**：失敗すると AOBA は警告を出して PyTorch 演算へ黙ってフォールバックし、大幅に遅くなる（`src/aoba/kernels_cuda.py`）。`AOBA_REQUIRE_CUDA_KERNELS=1` で例外にして検知する。
- 上記の環境変数は [`config/rtx5090/env.sh`](../config/rtx5090/env.sh) にまとめてある（`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` と、出力先 `AOBA_OUTPUT_DIR=/mnt/ssd/aoba_outputs` を含む）。出力先はメッシュキャッシュ `_mesh_cache/` の置き場所も兼ねる。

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

### 本家 v3.2.0 取り込み後（2026-12-21）

v3.2.0 では 24×24 の 3D CRM（`crm_dx = 1250 m`）、FP16 高速力学、OSSP 非同期教師が既定になった。`config/rtx5090/` の全構成を `make_configs.py` で作り直し、`--years 1 --days-per-year 4 --no-resume` の初期値スタートで実行した（G4 ALL-ESM のみ 1 年 12 日）。5 構成すべてが 32 GB に収まり、取り込み前より速い。

| 構成 | 秒/モデル日 | ピーク VRAM | 取り込み前（§3, §6） |
| :--- | ---: | ---: | ---: |
| `earth_g4z64_g7z64_spinup.toml` | 4.4 | 17.1 GB | 12.5 秒, 23.5 GB |
| `minimal_g4z56_g7z64_spinup.toml` | 5.0 | 14.0 GB | 9.3 秒, 14.2 GB |
| `ag6z64_og6z32_all_esm.toml` | 13.6 | 18.7 GB | 25.5 秒, 17.1 GB |
| `ag6z64_og7z36_all_esm.toml` | 16.5 | 25.1 GB | 30.6 秒, 25.2 GB |
| `minimal_ag6z56_og7z64.toml` | 12.2 | 20.9 GB | 16.7 秒, 20.7 GB |

- いずれも初期値からの短い積分で、通常の暦での長期積分の速度はまだ測っていない。
- 本家 v1.2.1 以降、既定設定で人為エアロゾル・人為窒素沈着・LULCC・火山性エアロゾルが有効になった（CMIP 1850 プロトコル）。最小構成ではこれらを `make_configs.py` で再び無効にし、30 年の最小構成スピンアップ（`spinup_minimal_g4z56_g7z64_pi_v23`）と揃えた。無効にしないと、海塩も DMS もないまま 1850 年の人為硫酸塩だけが CCN として雲に効く。
- **ウォームスタートの発散（本家 v3.2.0 でも再現、本ブランチで修正済み）**：最小構成スピンアップのリスタートから G4 ALL-ESM 構成を起動すると（`--init-from-restart .../spinup_minimal_g4z56_g7z64_pi_v23/year_0030/restart.pt --reset-clock`）、20〜27 モデル日で風が非有限値になり停止していた。`--days-per-year` の有無には関係しない。3D CRM と疎な教師プール（v2.0.0 `88a07f0` 以降の既定）では、OSSP 生徒ネットワークの運動量出力（上限 1 ステップ ±4 m/s、実測で最大 0.5 m/s 程度）がそのままホストの風に加わる。このため熱帯対流圏の風が数日で 100 m/s を超えて発散した。2D CRM の v1.2.1 はこの出力を使わないので起きなかった。修正後は 2D CRM と同じく、MYNN と下勾配の対流運動量輸送（`enable_conv_cmt`）をホストに適用する。

### OOM の原因

`AG6z64 + OG7z64` では、常駐状態だけで約 29 GB が確保された時点で海洋ステップの CUDA Graph キャプチャに失敗する。チャンク幅を下げても常駐分は変わらないため解消しない。VRAM の大半は `ocean_glevel = 7`, `ocean_nz = 64` の海洋状態が占める。なお起動時に表示される常駐量の推定値（`est resident=13.06GB`、`src/aoba/runtime.py` の `compute_optimal_chunks`）は実測を大きく下回る。

## 4. 推奨構成と運用フロー

| 段階 | 構成 | 目安 |
| :--- | :--- | :--- |
| 1. 結合スピンアップ（30 年） | [`config/rtx5090/earth_g4z64_g7z64_spinup.toml`](../config/rtx5090/earth_g4z64_g7z64_spinup.toml)（プリセットに出力変数の制限だけを加えたもの） | 約 38 時間 |
| 2. 深海加速 | `scripts/run_offline_ogcm_spinup.py --years 1000 --stop-deep-drift 0.01` | 大気を回さないため軽量 |
| 3. 本番解像度 | `config/rtx5090/ag6z64_og7z36_all_esm.toml`（渦許容海洋を維持）または `ag6z64_og6z32_all_esm.toml`（速度優先）を `--init-from-restart` で起動 | 3.1 / 2.6 時間/年 |

```bash
source config/rtx5090/env.sh
python -u scripts/run_aoba.py --config config/rtx5090/earth_g4z64_g7z64_spinup.toml
```

本番段階では、G4 スピンアップのリスタートを汎用異格子リスタート再補間で引き継ぐ。

```bash
source config/rtx5090/env.sh
python -u scripts/run_aoba.py --config config/rtx5090/ag6z64_og7z36_all_esm.toml --init-from-restart /mnt/ssd/aoba_outputs/<spinup_run>/year_0030/restart.pt --reset-clock
```

- **`--reset-clock` を必ず付ける。** リスタートはスピンアップ 30 年目の時刻を持っており、付けないと開始年が `min(years, 31)` になる。本番構成は `years = 10` なので、10 年目の 1 年だけを回して終わってしまう。

- 本番構成は `config/aoba_default.toml` から海洋の 2 行（`ocean_glevel` / `ocean_nz`）と `[output]` の出力設定（§5）だけを変えたもの。`OG7z64` 構成を使いたい場合は 40 GB 以上の GPU が必要。
- `config/rtx5090/*.toml` は、`config/rtx5090/make_configs.py` が本家の `config/aoba_default.toml` とプリセットに上書き値を当てて生成している。本家を取り込んだら `python config/rtx5090/make_configs.py` を実行し直す。上書き値を変えるときは、生成されたファイルではなくスクリプトを編集する。
- 本家 V23.1（2026-12-10 に取り込み）では月次処理が重くなり、最小構成 G4 の短縮積分（`--days-per-year 6`）は 9.3 秒/日から 18.0 秒/日になった。ただし通常の暦では **5.9 秒/日** で、取り込み前（6.2 秒/日）と変わらない。短縮積分は月次処理を高頻度に走らせるため、その分だけ遅く見える。§3 と §6 の実測値は取り込み前のもの。
- V21 以降、CMIP7 出力（`cmip7_output_enabled = true`）では、5 時間ごとの記録のたびに AMOC の流線関数と海洋熱輸送を CPU で計算し直す（海洋 G7・64 層で 1 回約 6 秒）。このため G6 の本番が 12.5 秒/日から 39 秒/日へ約 3 倍遅くなった（py-spy で計算時間の 72%）。最小構成の本番では CMIP7 出力を止め、12.8 秒/日に戻した。ALL-ESM の本番設定 2 つと本家の既定設定は CMIP7 出力が有効なので、同じ遅さになる。
- `crm_col_chunk = 0`（自動）のままでよい。
- 設計上 1 ジョブ = 1 GPU。GPU 1 枚では実験を直列に回す。

## 5. 出力変数の制限と出力容量

### 変数の制限（`[output].*_vars`）

`[output]` に、ストアごとに書き出す変数をカンマ区切りで指定するパラメータを追加した（空文字列なら全変数を出力）。

| パラメータ | 対象ストア |
| :--- | :--- |
| `monthly_mean_vars` | `monthly.zarr` |
| `snapshots_vars` | `snapshots.zarr` |
| `highfreq_vars` | `highfreq.zarr` と `zonal_waves.zarr`（共通のリスト） |
| `cmip7_vars` | `cmip7_monthly.zarr` |

- 制限されるのは時間次元を持つ変数だけで、座標とメッシュ・地形などの静的変数（`area_cell`, `mesh2d`, `z_topo`, `lat_cell_ocn` など）は常に残る。
- 存在しない変数名は起動後に 1 度だけ `[AOBA OUTPUT] ... not in this stream; ignored` と警告して無視する。`highfreq_vars` は 2 つのストアで共有するため警告しない。
- 指定した変数が 1 つも含まれないストアは作成しない。
- 書き出し時に絞るだけなので、計算量と VRAM は変わらない。

### `config/rtx5090/` の出力設定（コア気候変数）

3 つの TOML すべてで次のように設定した。

- `monthly_mean_vars`（63 変数）
  - 2D 大気・放射：`asr`, `olr`, `clt`, `lwp`, `iwp`, `prw`, `precip_mm_day`, `precip_snow_mm_day`, `evap_mm_day`, `lw_dn_sfc`, `sw1_dir_sfc`, `sw1_dif_sfc`, `sw2_dir_sfc`, `sw2_dif_sfc`, `tau_x_sfc`, `tau_y_sfc`
  - 地表・海氷・積雪・土壌水：`t_canopy`, `t_ocean_ml`, `m_seaice`, `siconc`, `sithick`, `swe_land`, `w_root`, `runoff_total`
  - エアロゾル：`aod_ss`, `aod_so4`, `aod_bc`, `aod_oc`, `dust_col_kgm2`
  - 降水同位体（降水量重みつき平均）：`precip_iso_mm_day`, `d18o_precip_pw_permil`, `dd_precip_pw_permil`, `dexcess_precip_pw_permil`
  - 河川・湖：`river_discharge_m3s`, `d18o_river_permil`, `dd_river_permil`, `f_lake`, `d18o_lake_permil`, `dd_lake_permil`
  - 陸域生態系・炭素：`lai`, `gpp`, `npp_land`, `nbp_land`, `c_veg`, `c_soil`, `fire_c_flux`, `h_canopy`, `f_evg`, `f_c4`, `koppen_code`, `koppen_major`
  - 海洋 2D：`ocn_eta`, `ocn_sss`, `ocn_h_bl`, `ocn_fgco2`, `ocn_intpp`, `ocn_chl_sfc`
  - 3D：`temp`, `u_zonal`, `v_merid`, `q_v`, `ocn_temp`, `ocn_sal`
- 外したもの：3D 海洋 BGC（`ocn_dic`, `ocn_alk`, `ocn_no3`, `ocn_o2`）、3D 海流（`ocn_u_zonal`, `ocn_v_merid`, `ocn_w_vel`）、`pres`, `o3_vmr` などのオゾン、雷・スプライト・TLE、OSSP シャドウ診断など。
- `snapshots_enabled = false`, `highfreq_enabled = false`
- `cmip7_vars = "tas,pr,rlut,rsut,rsdt,ts,psl,clt,hfls,hfss,tos,siconc"`。3D 変数は使わないので `cmip7_include_plev19 = false`, `cmip7_include_ocean_3d = false` にした。スピンアップ構成はプリセットと同じく `cmip7_output_enabled = false`。最小構成の本番 `minimal_ag6z56_og7z64.toml` も `cmip7_output_enabled = false` にした（§4 の V23.1 の注を参照）。

変数を足したい場合は、各 TOML の `monthly_mean_vars` に名前を追加する。ストアごとの全変数名は、`*_vars` を空にして短い積分を行い `xarray.open_zarr(...).data_vars` で確認できる。

### 日平均 2D 場（`daily.zarr`）

既存の出力では、格子ごとの日別の場は得られない。`daily_global.csv` は全球平均だけで、`daily_2d_t2pr.bin` は G4 以下の気温・降水に限られる。そこで、日平均を書き出す `daily.zarr` を追加した。

| パラメータ | 既定 | 内容 |
| :--- | :--- | :--- |
| `daily_mean_enabled` | `false` | `daily.zarr`（年ごとのフォルダ）を書き出す |
| `daily_mean_vars` | `"sst,prw,olr"` | 書き出す場（カンマ区切り） |

- 選べる場：`sst`（大気が見る SST＝`t_ocean_ml`、大気格子、陸は NaN）、`ocn_sst`（OGCM 最上層水温、海洋格子、陸は NaN）、`prw`（可降水量 CWV）、`olr`, `asr`, `precip_mm_day`, `t2_k`, `ts`。
- 毎ステップ積算した 00:00〜24:00 の平均で、時刻は各日の 12:00 になる。月平均は 5 時間ごとのサンプルを平均するので、日平均の作り方とは異なる。
- 開放海域では `sst` と `ocn_sst` が一致する（Niño3.4 域で差は 0.03 K 未満）。`ocn_sst` は海洋格子（G7）なので、容量は大気格子の場の 4 倍になる。
- `config/rtx5090/` の本番 3 構成では、`daily_mean_vars = "sst,prw,olr,precip_mm_day"` で有効にした。容量は G6 で 1 年あたり約 0.24 GB。スピンアップ構成では無効のまま。

### 出力容量の目安（1 モデル年あたり）

| 構成 | 制限なし（既定） | 制限あり（`config/rtx5090/`） |
| :--- | ---: | ---: |
| `AG4z64 + OG7z64` スピンアップ | `monthly.zarr` 1.8 GB | `monthly.zarr` 0.32 GB |
| `AG6z64 + OG7z36` | 約 4.6 GB（`monthly` + `snapshots` + `cmip7_monthly`） | 約 0.65 GB（`monthly` 0.63 GB + `cmip7_monthly` 0.02 GB） |

制限後はリスタート `restart.pt`（1 年に 1 つ、G4: 2.4 GB、G6+G7z36: 3.7 GB）が出力の大半を占め、30 年スピンアップでは合計約 80 GB になる。出力先 `/mnt/ssd`（空き約 1.2 TB）なら容量の問題はない。

## 6. 最小大気海洋結合構成

大気海洋結合（風応力・熱・淡水フラックス、SST、海氷）を調べるための構成。結合に直接関わらない物質循環・化学・発雷・高層大気を外している。

| ファイル | 用途 |
| :--- | :--- |
| [`config/rtx5090/minimal_g4z56_g7z64_spinup.toml`](../config/rtx5090/minimal_g4z56_g7z64_spinup.toml) | スピンアップ（`AG4z56 + OG7z64`, 30 年） |
| [`config/rtx5090/minimal_ag6z56_og7z64.toml`](../config/rtx5090/minimal_ag6z56_og7z64.toml) | 本番（`AG6z56 + OG7z64`） |

**残したもの**：埋め込み CRM（`enable_superparam`）と OSSP、3D OGCM（FCT-z*, GM/Redi, サブメソ, 潮汐混合）、EVP-ITD 海氷、海流相対風応力、波浪結合、河川ルーティング、地形性・非地形性重力波ドラッグ、RRTMGP＋3D-TICA、予報オゾン。陸面の生物物理（光合成・LAI・アルベド・蒸散）は陸面コアに組み込まれていて常に動く。

**外したもの**（すべて `false`）：海洋 BGC・O₂/OMZ・Fe/LNOx 結合、陸域 C/N・火災、動的湖沼、MAML サブグリッド地形・湿地、ダスト・自然／人為エアロゾル・人為窒素沈着・エアロゾル放射・積雪 BC・BVOC-SOA、土地利用変化（LULCC）、火山性エアロゾル、発雷・スプライト、水同位体、成層圏 CH₄→H₂O、OSSP シャドウ診断。

**簡略化したもの**：`z_top = 65 km`, `nz = 56`, `z_sponge_base = 52 km`（68 km 以上で起動する中間圏物理が止まる）、`microphysics_scheme = "two_moment"`。

**月平均出力**（43 変数）：§5 のコア気候変数から外した成分の変数（エアロゾル、炭素、海洋 BGC）を除き、3D 海流 `ocn_u_zonal`, `ocn_v_merid`, `ocn_w_vel` を加えた。

### 実測（`--days-per-year 4` の短縮積分、4 日目）

| 構成 | 秒/モデル日 | ピーク VRAM | 1 年あたり出力 |
| :--- | ---: | ---: | :--- |
| `AG6z56 + OG7z64`（最小構成） | 16.7 | 20.7 GB | `monthly` 1.5 GB, `cmip7_monthly` 0.02 GB, `restart.pt` 2.6 GB |
| `AG4z56 + OG7z64`（最小構成） | 9.3 | 14.2 GB | `monthly` 1.1 GB, `restart.pt` 1.4 GB |
| 参考：`AG4z64 + OG7z64`（ALL-ESM, §3） | 12.5 | 23.5 GB | — |

- **ALL-ESM ではメモリ不足になった `AG6 + OG7z64`（海洋 64 層）が、最小構成では 32 GB に収まる**（ピーク 20.7 GB）。主に海洋 BGC の 3D トレーサがなくなった分である。
- 短縮積分では月次処理が通常より高頻度に走るため、実運用は表の値より速い。通常の暦では、最小構成のスピンアップは **6.2 秒/モデル日で、30 年全体で約 19 時間かかった**。ALL-ESM のスピンアップは 1 年目の最初の 2〜3 か月で 8.0 秒/日だった。
- 最小構成は ALL-ESM と平衡状態が異なる（エアロゾルが CCN を通じて雲を変えるなど）。最小構成で解析する場合は、スピンアップも最小構成で行う。

### 実行方法

```bash
source config/rtx5090/env.sh
python -u scripts/run_aoba.py --config config/rtx5090/minimal_g4z56_g7z64_spinup.toml --out-dir /mnt/ssd/aoba_outputs/spinup_minimal_g4z56_g7z64_pi
python -u scripts/run_aoba.py --config config/rtx5090/minimal_ag6z56_og7z64.toml --out-dir /mnt/ssd/aoba_outputs/prod_minimal_ag6z56_og7z64_pi \
  --init-from-restart /mnt/ssd/aoba_outputs/spinup_minimal_g4z56_g7z64_pi/year_0030/restart.pt --reset-clock
```

本番では、大気が G4（2,562 セル）から G6（40,962 セル）に自動で再補間される。海洋格子は変わらない。
