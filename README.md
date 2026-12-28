# jma-gpv

気象庁が配信する各種 GPV・実況・解析・ガイダンス・海洋・防災メッシュデータ（GRIB2 標準・テンプレート 5.200/7.200 ランレングス圧縮・BUFR4・Shapefile およびネスト ZIP/TAR/GZ）を、フォーマットの違いを意識せず統一的な Python API で判読・抽出・解析・可視化するための汎用ライブラリです。

## 主な特徴

- **データ種別の自動判読 (`identify_file`)**: 気象庁配信命名規則（`Z__C_RJTD_...`）・サンプル ZIP 名・先頭バイナリからデータ種別とフォーマットを自動判定。
- **軽量メタデータ検査 (`inspect_file`)**: 全データを展開せずに格納変数・高度・予報時間・メンバー・圧縮方式を一覧化。`ecCodes` で `unknown` になる気象庁ローカルパラメータ（ガイダンス天気カテゴリ `JMA4.9`、高潮予測潮位 `No.30701` 等）も日本語名・単位へ自動解決。
- **統一データ読込 (`load_dataset`, `open_mf_dataset`, `to_dataframe`)**:
  - 100 MB 超の大容量アンサンブル GRIB2 は純 Python スキャナで対象フィールドのみ事前抽出し、メモリ枯渇やカーネルクラッシュを防止。
  - Windows の非 ASCII パス問題を回避する ASCII 一時ディレクトリ隔離・自動クリーンアップ内蔵。
  - 気象庁独自 RLE 圧縮（テンプレート 5.200/7.200）や FM94 BUFR4（流域雨量指数）も純 Python で直接デコード。
- **空間抽出・JIS メッシュ変換 (`subset_bbox`, `extract_point`, `region_stats`, `latlon_to_mesh`, `mesh_to_latlon`)**: プリセット領域（`JAPAN`, `KANTO`, `KANSAI`, `KYUSHU`, `N_PACIFIC` 等）切り出しや、沿岸・海洋データ向けの最寄り有効格子探索に対応。
- **気象物理量・アンサンブル統計 (`to_celsius`, `to_hpa`, `calc_wind`, `calc_ept`, `accum_to_rate`, `ensemble_stats`, `exceedance_prob`)**: 相当温位や Wilson 95% 信頼区間付き超過確率を算出。
- **地図・時系列・プルーム可視化 (`plot_map`, `plot_timeseries`, `plot_ensemble_plume`)**: 沿岸疎格子の自動 `scatter` 切替、気象庁配色プリセット、北太平洋 `0–360°` 対応、最大値拡大図、複数地点時系列比較に対応。
- **外部出力 (`export_netcdf`, `export_table`, `export_geotiff`)**: NetCDF / CSV / Parquet / GeoTIFF へ 1 行で書き出し。

## インストール

```bash
pip install jma-gpv

# 地図描画 (Cartopy)・GIS (GeoPandas / rasterio)・Parquet / NetCDF 出力も含める場合
pip install "jma-gpv[all]"
```

> **Windows 環境での補足**: `eccodes` / `cfgrib` / `cartopy` は C ライブラリを利用します。`pip` 単独で導入に失敗する場合は、先に `conda-forge` から依存ライブラリを導入してから `pip install jma-gpv` を実行してください。
> ```bash
> conda install -c conda-forge eccodes cfgrib cartopy
> pip install jma-gpv
> ```

## クイックスタート

```python
import jma_gpv as jg

# 1. 種別判読と中身確認
info = jg.identify_file("data/mesmodel_171205.zip")
meta = jg.inspect_file("data/mesmodel_171205.zip")

# 2. 関東エリアの気温だけ省メモリ読み込み（xarray.Dataset / DataFrame）
ds = jg.load_dataset("data/mesmodel_171205.zip", variables=["t2m"], bbox="KANTO")
df = jg.to_dataframe(ds, drop_na=True, tz="Asia/Tokyo")

# 3. 地図プロット＆複数地点の時系列グラフ
jg.plot_map(ds["t"], bbox="KANTO", title="MSM 関東 気温分布")
jg.plot_timeseries(
    jg.to_celsius(ds["t"]),
    points={"東京": (35.68, 139.77), "横浜": (35.44, 139.64)},
    title="地点別 気温時系列 (℃)",
)
```

## テスト

```bash
pytest -v
```

## ライセンス

MIT License（詳細は `LICENSE` を参照してください）。
