# `jma_gpv` インストール・操作マニュアル (v0.1.4)

気象庁が配信する数値予報・解析・実況・ガイダンス・海洋・防災メッシュデータ（GRIB2 標準・RLE テンプレート 5.200/7.200・BUFR4・Shapefile および ZIP/TAR/GZ アーカイブ）を統一的な Python API で扱うための操作マニュアルです。

---

## 1. インストール方法

### 1.1 PyPI からのインストール（推奨）
```bash
# 基本インストール
pip install jma-gpv

# Cartopy / GeoPandas / rasterio / NetCDF4 / PyArrow 等の任意機能も含める場合
pip install "jma-gpv[all]"
```

### 1.2 ソースコードからの開発用インストール
リポジトリ直下（`pyproject.toml` があるフォルダ）で以下を実行します。

```bash
pip install -e ".[all]"
```

### 1.3 Windows 環境での注意点（`eccodes` / `cartopy`）
- `cfgrib` / `eccodes` は C ライブラリ（ecCodes）を利用します。pip だけで導入できない場合は `conda` / `mamba` 経由での導入が確実です（`conda install -c conda-forge cfgrib eccodes cartopy`）。
- 日本語フォルダ配下のファイルを直接 `cfgrib` に渡すと ecCodes が失敗する Windows 固有の問題がありますが、`jma_gpv` 内部の `JmaSession` が自動で ASCII 一時ディレクトリへ退避するため、利用側での特別な対策は不要です。

---

## 2. クイックスタート（最小 5 行）

```python
import jma_gpv as jg

info = jg.identify_file("data/mesmodel_171205.zip")             # 1. 種別自動判読
meta = jg.inspect_file("data/mesmodel_171205.zip")              # 2. 格納要素一覧
ds   = jg.load_dataset("data/mesmodel_171205.zip", variables=["t2m"], bbox="KANTO")  # 3. 読込
jg.plot_map(ds["t"], bbox="KANTO")                              # 4. 地図描画
jg.plot_timeseries(ds["t"], points={"東京": (35.68, 139.77)})   # 5. 時系列グラフ
```

---

## 3. 主要機能リファレンス

### 3.1 データ種別の自動判読 (`identify_file`)
気象庁配信命名規則（`Z__C_RJTD_...`）・サンプル ZIP 名・先頭バイナリからデータ種別とフォーマットを判読します。

```python
info = jg.identify_file("data/takashioguid_240329.zip")
print(info.product_code)       # "TAKASHIOGUID"
print(info.product_name_ja)    # "高潮ガイダンス格子点値"
print(info.format)             # "grib2_std"
print(info.is_sparse_coastal)  # True
```

### 3.2 格納要素の軽量確認 (`inspect_file`)
全データをデコードせずに、`load_dataset()` の各引数（`file_index`, `variables`, `param_keys`, `levels`, `steps`, `members`）にそのまま渡せる変数一覧を `DataFrame` で確認できます（デフォルト `summary=True`）。

```python
meta = jg.inspect_file("data/mesmodel_171205.zip")
print(meta[["file_index", "variable", "name_ja", "units", "param_key", "levels_hpa", "steps"]].to_string(index=False))

# GRIB2 バイナリの全メッセージ生ヘッダを見たい場合は summary=False
raw_meta = jg.inspect_file("data/epsg_jp.zip", summary=False, max_messages=30)
```

#### 変数名 (`variables`) の仕様と標準パラメータ対応表

GRIB2 ファイル本体には `"t2m"` や `"sp"` のような文字列の変数名は記録されておらず、WMO 規格の数値コード（`discipline`, `param_cat`, `param_num`）と面種別（`surf_type`）のみが格納されています。`jma_gpv` ではこれらを統一的に扱うため、**本ライブラリ独自の解決ルール**により次の優先順位で変数名（`variable`）を決定し、`inspect_file()` と `load_dataset()` で一致させています。

1. **プロダクト固有辞書**：`register_local_param(..., product_code=...)` で登録した定義
2. **地上高度面（`surf_type=103`）上書き**：気圧面と区別するため `t → t2m`, `r → r2m`, `u → u10`, `v → v10` へ変換（気象庁 MSM の地上 1.5 m 気温・湿度も `t2m` / `r2m` に統一）
3. **基本辞書（下表）**：WMO 標準および気象庁ローカルパラメータ
4. **未登録フォールバック**：辞書にない番号は `p_<discipline>_<param_cat>_<param_num>`（例：`p_0_19_200`）を自動付与（そのまま `variables=` に指定可能）

| `(disc, cat, num)` | 面種別 (`surf_type`) | `variable` | 日本語名 | 単位 | 主なエイリアス |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `(0, 0, 0)` | 等圧面 (`100`) 等 | `t` | 気温 | K | — |
| `(0, 0, 0)` | 地上高度 (`103`) | `t2m` | 地上気温 | K | — |
| `(0, 0, 6)` | — | `dpt` | 露点温度 | K | — |
| `(0, 1, 0)` | — | `q` | 比湿 | kg/kg | — |
| `(0, 1, 1)` | 等圧面 (`100`) 等 | `r` | 相対湿度 | % | — |
| `(0, 1, 1)` | 地上高度 (`103`) | `r2m` | 地上相対湿度 | % | — |
| `(0, 1, 8)` | — | `tp` | 降水量 | mm | `rain` |
| `(0, 1, 11)` | — | `sde` | 積雪深 | m | — |
| `(0, 1, 13)` | — | `sdwe` | 降雪量水当量 | kg/m^2 | — |
| `(0, 1, 52)` | — | `prate` | 降水強度 | mm/h | — |
| `(0, 1, 200)` | — | `rain_rate` | 降水強度 (RLE) | mm/h | — |
| `(0, 2, 2)` | 等圧面 (`100`) 等 | `u` | 東西風 | m/s | — |
| `(0, 2, 2)` | 地上高度 (`103`) | `u10` | 地上東西風 | m/s | — |
| `(0, 2, 3)` | 等圧面 (`100`) 等 | `v` | 南北風 | m/s | — |
| `(0, 2, 3)` | 地上高度 (`103`) | `v10` | 地上南北風 | m/s | — |
| `(0, 2, 8)` | — | `w` | 鉛直p速度 | Pa/s | — |
| `(0, 3, 0)` | — | `sp` | 地上気圧 | Pa | — |
| `(0, 3, 1)` | — | `prmsl` | 海面更正気圧 | Pa | `msl`, `pmsl` |
| `(0, 3, 5)` | — | `gh` | ジオポテンシャル高度 | gpm | `z` |
| `(0, 4, 7)` | — | `dswrf` | 下向き短波放射フラックス | W/m^2 | `sdswrf` |
| `(0, 6, 1)` | — | `tcc` | 全雲量 | % | — |
| `(0, 6, 3)` | — | `lcc` | 下層雲量 | % | — |
| `(0, 6, 4)` | — | `mcc` | 中層雲量 | % | — |
| `(0, 6, 5)` | — | `hcc` | 上層雲量 | % | — |
| `(0, 19, 0)` | — | `vis` | 視程 | m | — |
| `(0, 191, 192)` | — | `wx_cat` | 天気カテゴリ | category | — |
| `(10, 0, 3)` | — | `swh` | 有義波高 | m | — |
| `(10, 3, 0)` | — | `sst` | 海面水温 | K | — |
| `(10, 3, 1)` | — | `zos` | 海面高度 | m | `avg_zos` |
| `(10, 3, 201)` | — | `tide_pred` | 予測潮位 | m, T.P.基準 | — |

### 3.3 データの読み込み (`load_dataset` / `open_mf_dataset` / `to_dataframe`)

#### xarray.Dataset として読み込む
```python
# 変数・気圧面(hPa)・予報時間(h)・矩形エリアを絞って省メモリ読み込み
ds = jg.load_dataset(
    "data/epsg_jp.zip",
    variables=["t"],
    levels=[850, 500],
    steps=[0, 6, 12, 24],
    bbox="JAPAN",
)
```
- **大容量ガード**: デフォルトで `80 MB` 超の GRIB2 は、条件指定または代表要素のみを純 Python で軽量切り出ししてから `cfgrib` に渡すため、カーネルクラッシュを防ぎます。
- **複数ファイル結合**: フォルダやファイルリストから時刻別に結合する場合は `open_mf_dataset(paths, pattern="*.bin", concat_dim="valid_time")` を使用します。

#### pandas.DataFrame として読み込む
```python
# BUFR4（流域雨量指数）や Shapefile・GRIB2 を共通スキーマで DataFrame 化
df_ryuiki = jg.to_dataframe("data/ryuikishisu_zikyo_170920.zip", bbox="KANTO")
df_msm    = jg.to_dataframe(ds, drop_na=True, tz="Asia/Tokyo")
```

### 3.4 空間抽出・JIS メッシュ変換 (`spatial`)

| 関数 | 使い方例 | 説明 |
| :--- | :--- | :--- |
| `subset_bbox` | `jg.subset_bbox(ds, "KANTO")` または `(138, 141, 35, 37)` | プリセット名または `(lon_min, lon_max, lat_min, lat_max)` で切り出し |
| `extract_point` | `jg.extract_point(da, 35.65, 139.77, skip_nan=True)` | 指定地点を抽出。`skip_nan=True` で沿岸・海洋データの最寄り有効格子を自動探索 |
| `region_stats` | `jg.region_stats(da, bbox="KANTO", area_weighted=True)` | 領域平均・標準偏差・最小・最大・分位点・有効格子数を集計 |
| `latlon_to_mesh` | `jg.latlon_to_mesh(35.6812, 139.7671, level=3)` | 緯度経度 → JIS 地域メッシュ（1次/2次/3次） |
| `mesh_to_latlon` | `jg.mesh_to_latlon("53394611", pos="center")` | JIS 地域メッシュ → 緯度経度（中心 / 南西 / 北東） |

利用可能な矩形プリセット: `"JAPAN"`, `"HOKKAIDO"`, `"TOHOKU"`, `"KANTO"`, `"KANSAI"`, `"KYUSHU"`, `"OKINAWA"`, `"N_PACIFIC"`

### 3.5 気象物理量・アンサンブル計算 (`metrics`)

```python
t_c = jg.to_celsius(ds["t"])                      # K -> ℃
p_hpa = jg.to_hpa(ds["prmsl"])                    # Pa -> hPa
speed, wdir = jg.calc_wind(ds["u"], ds["v"])      # 風速(m/s), 風向(度)
ept = jg.calc_ept(ds["t"], ds["r"], 850.0)        # 相当温位(K)
rain_h = jg.accum_to_rate(ds["tp"], dim="step")   # 積算降水量 -> 時間強度(mm/h)

ens_st = jg.ensemble_stats(da_ens)                # mean, std, min, max, q10, q50, q90
prob   = jg.exceedance_prob(da_ens, threshold=20) # 超過確率 + Wilson 95%信頼区間
```

### 3.6 地図・時系列・アンサンブル可視化 (`plot`)

```python
# 1) 地図描画（沿岸疎格子は自動scatter切替、最大値星印＋周辺拡大図も自動生成可能）
jg.plot_map(
    da,
    bbox="JAPAN",
    style="auto",           # "jma_rain" / "kikikuru" / "weather_cat" / "diverging" 等
    mark_max=True,
    zoom_peak_pad=1.5,
    save_path="output/map.png",
)

# 2) 地点比較・領域時系列グラフ（警戒基準線付き）
jg.plot_timeseries(
    da,
    points={"東京湾": (35.65, 139.77), "大阪湾": (34.65, 135.43)},
    thresholds=[(0.5, "基準 +0.5m", "#dc2626")],
    tz="Asia/Tokyo",
    save_path="output/ts.png",
)

# 3) アンサンブルプルーム図（下段に閾値超過確率＋95%CI）
jg.plot_ensemble_plume(da_ens, point=(35.68, 139.77), threshold=276.0)
```

### 3.7 外部フォーマット出力 (`export`)

```python
jg.export_netcdf(ds, "output/kanto.nc")        # 圧縮 NetCDF4
jg.export_table(ds, "output/kanto.csv")        # CSV (UTF-8 BOM)
jg.export_table(ds, "output/kanto.parquet")    # Parquet（pyarrow要）
jg.export_geotiff(da, "output/kanto.tif")      # GeoTIFF（rasterio要、QGIS即表示可）
```

### 3.8 カスタムローカル変数の登録 (`register_local_param`)
気象庁の新規ローカルパラメータ番号が追加された場合、実行時に辞書へ追加できます。

```python
jg.register_local_param(
    (10, 3, 205),
    jg.ParamSpec("custom_tide", "カスタム潮位指標", "m", "diverging"),
    product_code="TAKASHIOGUID",
)
```

---

## 4. 本モジュール独自仕様（指定可能な値・出力スキーマ一覧）

GRIB2 や気象庁配信仕様ではなく、`jma_gpv` 独自のインターフェースとして定義している主な指定値一覧です（`variables` の命名仕様とパラメータ対応表は 3.2 節を参照）。

| 機能・引数 | 適用可能な値 |
| :--- | :--- |
| `bbox=`（領域プリセット） | `"JAPAN"`, `"HOKKAIDO"`, `"TOHOKU"`, `"KANTO"`, `"KANSAI"`, `"KYUSHU"`, `"OKINAWA"`, `"N_PACIFIC"`（大文字・小文字不問）、または `(lon_min, lon_max, lat_min, lat_max)` |
| `identify_file()` の `format` | `"grib2_std"`, `"grib2_rle"`, `"grib1"`, `"bufr4"`, `"shapefile"`, `"archive"`, `"unknown"` |
| `product_code`（全 35 種） | `"GSM"`, `"MSM"`, `"LFM"`, `"EPSG"`, `"EPST"`, `"MEPS"`, `"LEPS"`, `"EPSC"`, `"GSMGUID"`, `"MSMGUID"`, `"MEPSGUID"`, `"RANAL"`, `"NOWC"`, `"HIGHNOWC"`, `"TORNADO"`, `"THUNDER"`, `"SNOW"`, `"DOJO"`, `"DOSHA"`, `"HYOMEN"`, `"SHINSUI"`, `"RYUIKI"`, `"KOZUI"`, `"WFM"`, `"WEM"`, `"JPN"`, `"JPNICE"`, `"TAKASHIO"`, `"TAKASHIOGUID"`, `"KOUSA"`, `"UV"`, `"SUIKEI"`, `"HCAI"`, `"JRA55"`, `"TAIKI30M"` |
| 統一座標名 (`load_dataset`) | `lat`（昇順）, `lon`（昇順）, `level`（降順：地上 1000 hPa → 上空 100 hPa） |
| `extract_point(..., method=)` | `"nearest"`（`skip_nan=True` で `max_dist_km` 以内の最寄り有効格子を自動探索）, `"linear"` |
| `mesh_to_latlon(..., pos=)` | `"center"`（中心）, `"sw"`（南西角）, `"ne"`（北東角） |
| `latlon_to_mesh(..., level=)` | `1`（1次・4桁）, `2`（2次・6桁）, `3`（3次・8桁） |
| `plot_map(..., mode=)` | `"auto"`（疎格子・沿岸は自動 `scatter`）, `"pcolormesh"`, `"contourf"`, `"scatter"` |
| `plot_map(..., style=)` | `"auto"`, `"jma_rain"`, `"kikikuru"`, `"weather_cat"`, `"diverging"`, または任意の Matplotlib カラーマップ名 |
| `plot_timeseries(..., agg=)` | `"mean"`, `"max"`, `"min"`, `"p90"` |
| `plot_timeseries(..., kind=)` | `"auto"`（降水系は棒グラフ、その他は折れ線）, `"line"`, `"bar"` |
| `export_table()` の拡張子 | `.csv`（UTF-8 BOM 付き）, `.parquet`, `.pq` |
| 統計出力の標準キー | `region_stats`: `mean`, `std`, `min`, `max`, `valid_count`, `p10`/`p50`/`p90` ／ `ensemble_stats`: `mean`, `std`, `min`, `max`, `q10`/`q50`/`q90` ／ `exceedance_prob`: `prob`, `ci_low`, `ci_high`, `n_exceed`, `n_valid` |

詳細は [API リファレンス 第 10 章](api_reference.md#10-本モジュール独自仕様の-api-指定値出力スキーマ一覧) を参照してください。

---

## 5. テストの実行

```powershell
# 単体・実データ回帰テスト（pytest / 直接実行どちらも可）
python -m pytest -v
python .\tests\test_jma_gpv.py
```
