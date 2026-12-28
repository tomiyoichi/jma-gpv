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

## 対応データ種別

[気象庁 GPVサンプルデータ](https://www.data.jma.go.jp/developer/gpv_sample.html) で公開されているデータセットのうち、**ひまわり標準データを除く全データ種別で動作確認・テスト済み**です（詳細な操作手順は [docs/jma_gpv_manual.md](docs/jma_gpv_manual.md) を参照してください）。
[notebooks/](notebooks/)に各データ種別ごとのJupyter Notebookがあります。notebooks/dataに気象庁のサンプルデータを保存して動作確認ができます。
(Windows11のPython環境で動作チェックしております。その他のプラットフォームではフォントなど適宜調整してください。)

| カテゴリ | 主な対応データ種別 | 主なフォーマット |
| :--- | :--- | :--- |
| **数値予報モデル** | 全球数値予報モデル（GSM 全球域・日本域）、メソ数値予報モデル（MSM 地上・気圧面・モデル面）、局地数値予報モデル（LFM 地上・気圧面・モデル面）、三十分大気解析 | GRIB2（標準） |
| **ガイダンス** | GSM ガイダンス（格子形式・最大降水量／降雪量・視程）、MSM ガイダンス（格子形式・最大降水量・大雨発生確率）、MEPS ガイダンス（格子形式・最大降水量／降雪量・大雨発生確率） | GRIB2（標準・ローカル変数） |
| **アンサンブル予報** | 週間アンサンブル（EPSG 全球域・日本域）、台風アンサンブル（EPST）、メソアンサンブル（MEPS）、局地アンサンブル（LEPS）、2週間・1か月・6か月アンサンブル（EPSC） | GRIB2（大容量・複数メンバー） |
| **ナウキャスト・解析雨量・積雪** | 降水ナウキャスト（5分）、高解像度降水ナウキャスト、竜巻発生確度ナウキャスト、雷ナウキャスト、1kmメッシュ解析雨量／降水短時間予報、速報版、降水15時間予報、解析積雪深・解析降雪量 | GRIB2（テンプレート 5.200/7.200 RLE） |
| **防災指数・危険度分布** | 土壌雨量指数、表面雨量指数、土砂災害警戒判定メッシュ情報、浸水害・洪水警報の危険度分布（統合版含む）、流域雨量指数（実況・1時間・6時間予想） | GRIB2（RLE）、BUFR4、Shapefile |
| **海洋・波浪・高潮** | 波浪モデル（WFM）、波浪アンサンブル（WEM）、日本沿岸海況監視予測システム（日本近海域・北太平洋域・海氷）、高潮モデル格子点値、高潮ガイダンス格子点値 | GRIB2（標準・ローカル変数） |
| **環境・雲・再解析・推計** | 黄砂解析予測、紫外線解析・予測／オゾン全量予測、推計気象分布、高分解能雲情報（HCAI）、JRA-55 長期再解析データ | GRIB2（標準・RLE）、GRIB1 |

> ※ **ひまわり標準データ（HSD）** は別形式（気象衛星センター提供）のため対象外です。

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

## 引用・クレジット（Citation）

本ライブラリは MIT License のもとで提供しており、出力結果の公開時に引用を法的に強制するものではありません。  
ただし、論文・技術記事・図表・発表資料等で本ライブラリを利用された場合は、可能であれば以下のようなクレジット・引用を添えていただけると開発の励みになります（GitHub リポジトリ右側の **「Cite this repository」** からも引用形式をコピーできます）。

- **簡易表記例（記事・図表のキャプション等）**:
  ```text
  データ処理・可視化には Python ライブラリ jma-gpv (https://pypi.org/project/jma-gpv/) を使用
  ```
- **BibTeX 例**:
  ```bibtex
  @software{tomi_jma_gpv,
    author  = {TOMI, Yoichi},
    title   = {jma-gpv: A Python library for reading, analyzing, and visualizing JMA GPV data},
    version = {0.1.4},
    year    = {2026},
    url     = {https://github.com/tomiyoichi/jma-gpv}
  }
  ```

> ※ 気象庁が配信する元データ・サンプルデータを利用・公開する際は、気象庁の利用規約（出典明記など）にも従ってください。

## ライセンス

MIT License（詳細は `LICENSE` を参照してください）。
