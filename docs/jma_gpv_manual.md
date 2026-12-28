# `jma_gpv` インストール・操作マニュアル (v0.1.0)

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
全データをデコードせずに、含まれる変数・高度・予報時間・メンバー・圧縮方式を `DataFrame` で一覧確認できます。

```python
meta_df = jg.inspect_file("data/epsg_jp.zip", max_messages=30)
print(meta_df[["file_name", "short_name", "name_ja", "units", "surf_val", "forecast_time", "pert_num"]])
```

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

## 4. テストの実行

```powershell
# 単体・実データ回帰テスト（pytest / 直接実行どちらも可）
pytest -v
python .\tests\test_jma_gpv.py
```
