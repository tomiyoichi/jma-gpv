# `jma_gpv` API リファレンスマニュアル (v0.1.5)

本ドキュメントは `jma_gpv` パッケージが提供するすべての公開関数・クラス・低水準デコーダについて、シグネチャ、引数（必須／任意・型・デフォルト値）、戻り値、機能解説、サンプルコード、注意事項を網羅した API リファレンスです。

## 目次

1. [型・データクラス・定数・例外 (`types` / `exceptions`)](#1-型データクラス定数例外)
2. [種別判読・ローカルパラメータ辞書 (`registry`)](#2-種別判読ローカルパラメータ辞書-registry)
3. [セッション・アーカイブ管理 (`session`)](#3-セッションアーカイブ管理-session)
4. [検査・統一読込・DataFrame 変換 (`io`)](#4-検査統一読込dataframe-変換-io)
5. [空間抽出・領域統計・JIS メッシュ (`spatial`)](#5-空間抽出領域統計jis-メッシュ-spatial)
6. [気象物理量・アンサンブル統計 (`metrics`)](#6-気象物理量アンサンブル統計-metrics)
7. [地図・時系列・プルーム可視化 (`plot`)](#7-地図時系列プルーム可視化-plot)
8. [外部フォーマット出力 (`export`)](#8-外部フォーマット出力-export)
9. [低水準バイナリデコーダ (`decoders`)](#9-低水準バイナリデコーダ-decoders)
10. [本モジュール独自仕様の API 指定値・出力スキーマ一覧](#10-本モジュール独自仕様の-api-指定値出力スキーマ一覧)

---

## 1. 型・データクラス・定数・例外

### 1.1 型エイリアス・定数
- **`FormatType`**: `Literal["grib2_std", "grib2_rle", "grib1", "bufr4", "shapefile", "archive", "unknown"]`
- **`BBox`**: `tuple[float, float, float, float]` — `(lon_min, lon_max, lat_min, lat_max)`（度）
- **`BBOX_PRESETS`**: `dict[str, BBox]`
  - `"JAPAN"`: `(122.0, 148.0, 24.0, 46.0)`
  - `"HOKKAIDO"`: `(139.0, 146.5, 41.0, 45.8)`
  - `"TOHOKU"`: `(138.5, 143.0, 36.8, 41.6)`
  - `"KANTO"`: `(137.5, 141.5, 34.5, 37.5)`
  - `"KANSAI"`: `(134.0, 137.0, 33.4, 35.9)`
  - `"KYUSHU"`: `(128.5, 132.5, 30.8, 34.2)`
  - `"OKINAWA"`: `(122.5, 131.5, 23.8, 28.5)`
  - `"N_PACIFIC"`: `(100.0, 260.0, 0.0, 65.0)`
- **`PRODUCT_CATALOG`**: `dict[str, tuple[str, bool, bool]]` — プロダクトコード → `(日本語名, is_ensemble, is_sparse_coastal)`

### 1.2 データクラス
- **`JmaFileInfo`** (`frozen=True`):
  - `path: Path`, `product_code: str`, `product_name_ja: str`, `format: FormatType`, `area: str | None`, `grid_spec: str | None`, `level_type: str | None`, `basetime_utc: datetime | None`, `forecast_range: str | None`, `is_ensemble: bool`, `is_sparse_coastal: bool`, `source_rule: str`, `raw_tokens: dict[str, Any]`
- **`ParamSpec`** (`frozen=True`):
  - `short_name: str`, `name_ja: str`, `units: str`, `recommended_cmap: str = "viridis"`, `is_categorical: bool = False`, `categories: dict[int, str] | None = None`, `spec_ref: str | None = None`

### 1.3 例外階層
- `JmaGpvError`（基底例外）
  - `JmaFormatError`: 未対応フォーマット・アーカイブ破損・対象ファイル未検出
  - `JmaDecodeError`: GRIB2 / RLE / BUFR4 バイナリデコード失敗
  - `JmaVariableNotFoundError`: 指定された変数・高度・ステップ・メンバーが存在しない
  - `JmaSpatialError`: 矩形範囲外・有効格子点なし・不正なメッシュコード
  - `JmaDependencyError`: 任意依存ライブラリ（`cfgrib`, `geopandas`, `rasterio`, `pyarrow` 等）未導入

---

## 2. 種別判読・ローカルパラメータ辞書 (`registry`)

### 2.0 変数名 (`variables`) の命名仕様と標準パラメータ対応表

GRIB2 バイナリには文字列の変数名が存在せず、数値コード `(discipline, param_cat, param_num)` と面種別 `surf_type` のみが格納されています。`jma_gpv` の `inspect_file()` および `load_dataset(..., variables=[...])` で使用する変数名は、**本ライブラリ独自の命名仕様**に基づき次の優先順位で決定されます。

1. **プロダクト固有辞書**：`register_local_param(..., product_code=...)` の登録値
2. **地上高度面（`surf_type=103`）上書き**：`(0,0,0)→t2m`（地上気温）、`(0,1,1)→r2m`（地上相対湿度）、`(0,2,2)→u10`（地上東西風）、`(0,2,3)→v10`（地上南北風）。気象庁 MSM の地上 1.5 m データも `t2m` / `r2m` に統一されます。
3. **基本辞書（`_BASE_PARAM_MAP`）**：下表の WMO 標準＋気象庁ローカル定義
4. **未登録フォールバック**：`p_<discipline>_<param_cat>_<param_num>`（例: `p_0_19_200`）。このまま `variables=` に渡して逆引きできます。

| `(disc, cat, num)` | 面種別 (`surf_type`) | `variable` | 日本語名 | 単位 | エイリアス |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `(0, 0, 0)` | 等圧面 (`100`) 等 / 地上 (`103`) | `t` / `t2m` | 気温 / 地上気温 | K | — |
| `(0, 0, 6)` | — | `dpt` | 露点温度 | K | — |
| `(0, 1, 0)` | — | `q` | 比湿 | kg/kg | — |
| `(0, 1, 1)` | 等圧面 (`100`) 等 / 地上 (`103`) | `r` / `r2m` | 相対湿度 / 地上相対湿度 | % | — |
| `(0, 1, 8)` | — | `tp` | 降水量 | mm | `rain` |
| `(0, 1, 11)` | — | `sde` | 積雪深 | m | — |
| `(0, 1, 13)` | — | `sdwe` | 降雪量水当量 | kg/m^2 | — |
| `(0, 1, 52)` | — | `prate` | 降水強度 | mm/h | — |
| `(0, 1, 200)` | — | `rain_rate` | 降水強度 (RLE) | mm/h | — |
| `(0, 2, 2)` | 等圧面 (`100`) 等 / 地上 (`103`) | `u` / `u10` | 東西風 / 地上東西風 | m/s | — |
| `(0, 2, 3)` | 等圧面 (`100`) 等 / 地上 (`103`) | `v` / `v10` | 南北風 / 地上南北風 | m/s | — |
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

### 2.1 `identify_file`
```python
jg.identify_file(path: str | Path, *, inspect_archive: bool = True) -> JmaFileInfo
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `path` | 必須 | `str \| Path` | — | 判定対象のファイルまたはアーカイブパス |
  | `inspect_archive` | 任意（キーワード専用） | `bool` | `True` | ZIP/TAR/GZ の場合、内部の代表実データも確認するか |
- **戻り値**: `JmaFileInfo`
- **機能解説**: 気象庁配信命名規則（`Z__C_RJTD_...`）、サンプル ZIP 名、ファイル先頭 64 KB のマジックバイト（`GRIB` Ed.1/2 + Section 5 `drt==200` 判定、`BUFR`, `.shp`）を組み合わせてデータ種別とフォーマットを自動判読します。
- **サンプルコード**:
  ```python
  import jma_gpv as jg
  info = jg.identify_file("data/takashioguid_240329.zip")
  print(info.product_code, info.product_name_ja, info.format, info.is_sparse_coastal)
  ```
- **注意事項**: `inspect_archive=True` の場合、一時ディレクトリへアーカイブを展開して先頭ファイルを検査するため、数百 MB の ZIP では数秒かかる場合があります。ファイル名のみで高速判定したい場合は `inspect_archive=False` を指定してください。

---

### 2.2 `parse_jma_filename`
```python
jg.parse_jma_filename(name: str) -> dict[str, Any]
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `name` | 必須 | `str` | — | ファイル名（パスではなくベース名推奨） |
- **戻り値**: `dict[str, Any]`（`product_code`, `basetime_utc`, `area`, `grid_spec`, `level_type`, `forecast_range`, `source_rule` 等の抽出トークン辞書）
- **機能解説**: ファイルアクセスを行わず、文字列パターンだけで気象庁配信命名規則やサンプル ZIP 名からメタ情報を抽出します。
- **サンプルコード**:
  ```python
  tokens = jg.parse_jma_filename("Z__C_RJTD_20200108060000_EPST_GPV_Rjp_Gll0p375deg_Lsurf_FD0000-0512_grib2.bin")
  print(tokens["product_code"], tokens["basetime_utc"])
  ```
- **注意事項**: 命名規則に一致しない任意リネーム済みファイルでは空辞書 `{}` を返します。

---

### 2.3 `resolve_param`
```python
jg.resolve_param(
    discipline: int,
    param_cat: int,
    param_num: int,
    *,
    product_code: str | None = None,
    surf_type: int | None = None,
    surf_val: float | None = None,
    eccodes_short_name: str | None = None,
    eccodes_units: str | None = None,
) -> ParamSpec
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `discipline` | 必須 | `int` | — | GRIB2 第0節 discipline 番号（例: 0=気象, 10=海洋） |
  | `param_cat` | 必須 | `int` | — | GRIB2 第4節 parameterCategory |
  | `param_num` | 必須 | `int` | — | GRIB2 第4節 parameterNumber |
  | `product_code` | 任意（キーワード専用） | `str \| None` | `None` | プロダクト固有上書き辞書を参照する際のコード（例: `"TAKASHIOGUID"`） |
  | `surf_type` | 任意（キーワード専用） | `int \| None` | `None` | GRIB2 第4節の面種別（`103`=地上高度面を指定すると `(0,0,0)`→`t2m`, `(0,2,2)`→`u10`, `(0,2,3)`→`v10`, `(0,1,1)`→`r2m` に解決） |
  | `surf_val` | 任意（キーワード専用） | `float \| None` | `None` | 面高度値（将来の拡張用） |
  | `eccodes_short_name` | 任意（キーワード専用） | `str \| None` | `None` | 未登録番号時のフォールバック変数名 |
  | `eccodes_units` | 任意（キーワード専用） | `str \| None` | `None` | 未登録番号時のフォールバック単位 |
- **戻り値**: `ParamSpec`
- **機能解説**: GRIB2 の 3 つ組番号と面種別から、変数名・日本語名・物理単位・推奨カラーマップ・カテゴリ定義を解決します。`ecCodes` で `unknown` になる気象庁ローカル番号（例: `(10, 3, 201)` → 予測潮位、`(0, 191, 192)` → 天気カテゴリ）も解決されます。
- **サンプルコード**:
  ```python
  spec = jg.resolve_param(10, 3, 201, product_code="TAKASHIOGUID")
  print(spec.short_name, spec.name_ja, spec.units)

  surf_t = jg.resolve_param(0, 0, 0, surf_type=103)
  print(surf_t.short_name, surf_t.name_ja)  # t2m 地上気温
  ```
- **注意事項**: 辞書未登録かつ `eccodes_short_name` が `"unknown"` の場合は `p_{disc}_{cat}_{num}` 形式の仮名が返ります（`load_dataset(..., variables=["p_0_6_4"])` のようにそのまま逆引き指定も可能です）。

---

### 2.4 `resolve_param_by_short_name`
```python
jg.resolve_param_by_short_name(
    short_name: str,
    *,
    eccodes_units: str | None = None,
) -> ParamSpec | None
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `short_name` | 必須 | `str` | — | `cfgrib`/`ecCodes` の変数名（`"t"`, `"t2m"`, `"gh"`, `"prmsl"` 等） |
  | `eccodes_units` | 任意（キーワード専用） | `str \| None` | `None` | 単位の上書き指定 |
- **戻り値**: `ParamSpec | None`（未一致または `"unknown"` 時は `None`）
- **機能解説**: 既に `ecCodes` が認識している標準 `shortName`（エイリアス `t2m`/`r2m`/`u10`/`v10`/`msl`/`z` 含む）から日本語名と推奨配色を引きます。
- **サンプルコード**:
  ```python
  spec = jg.resolve_param_by_short_name("t2m")
  print(spec.name_ja, spec.recommended_cmap)  # 地上気温 RdYlBu_r
  ```
- **注意事項**: `unknown` を渡した場合は常に `None` を返します。

---

### 2.5 `register_local_param`
```python
jg.register_local_param(
    key: tuple[int, int, int],
    spec: ParamSpec,
    *,
    product_code: str | None = None,
) -> None
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `key` | 必須 | `tuple[int, int, int]` | — | `(discipline, param_cat, param_num)` |
  | `spec` | 必須 | `ParamSpec` | — | 登録するメタデータ定義 |
  | `product_code` | 任意（キーワード専用） | `str \| None` | `None` | 特定プロダクト限定で上書きする場合に指定 |
- **戻り値**: `None`
- **機能解説**: 気象庁の新規ローカルパラメータや独自コードを実行時に辞書へ追加・上書きします。以降の `inspect_file` / `load_dataset` に即座に反映されます。
- **サンプルコード**:
  ```python
  jg.register_local_param(
      (10, 3, 205),
      jg.ParamSpec("surge_max", "最大潮位偏差", "m", "diverging"),
      product_code="TAKASHIOGUID",
  )
  ```
- **注意事項**: 登録内容は現在の Python プロセス内でのみ有効です（永続化はされません）。

---

## 3. セッション・アーカイブ管理 (`session`)

### 3.1 `JmaSession`（クラス / コンテキストマネージャ）
```python
jg.JmaSession(
    *,
    unpack_nested: bool = True,
    max_archive_depth: int = 2,
    prefix: str = "jma_gpv_",
)
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `unpack_nested` | 任意（キーワード専用） | `bool` | `True` | ZIP 内部の `.tar`/`.tar.gz`/`.gz`/`.zip` を自動展開するか |
  | `max_archive_depth` | 任意（キーワード専用） | `int` | `2` | ネスト展開の最大深さ |
  | `prefix` | 任意（キーワード専用） | `str` | `"jma_gpv_"` | 一時ディレクトリ名の接頭辞 |
- **主なメソッド**:
  - `resolve_inputs(path: str | Path) -> list[Path]`: ファイル・ディレクトリ・アーカイブを実データファイル一覧へ解決。
  - `ensure_ascii_path(path: Path) -> Path`: 非 ASCII パス（日本語フォルダ等）の場合、作業用 ASCII ディレクトリへコピーしたパスを返却。
  - `cleanup() -> None`: 作業用一時ディレクトリを削除。
- **機能解説**: Windows 環境における `ecCodes` の非 ASCII パス不具合と、気象庁サンプル ZIP 内の二重圧縮（`.zip` 内の `.tar.gz` 等）を一括吸収する作業領域マネージャです。
- **サンプルコード**:
  ```python
  with jg.JmaSession() as sess:
      files = sess.resolve_inputs("data/highnowc.zip")
      print(len(files), files[0].name)
  ```
- **注意事項**: `with` 構文を使わずに生成した場合は、使用後に必ず `sess.cleanup()` を呼んで一時領域を解放してください。

---

## 4. 検査・統一読込・DataFrame 変換 (`io`)

### 4.1 `inspect_file`
```python
jg.inspect_file(
    path: str | Path,
    *,
    summary: bool = True,
    max_messages: int | None = None,
) -> pd.DataFrame
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `path` | 必須 | `str \| Path` | — | 検査対象のファイル・アーカイブ・ディレクトリ |
  | `summary` | 任意（キーワード専用） | `bool` | `True` | `True` で `load_dataset()` 引数にそのまま渡せる変数単位の要約表、`False` で全メッセージ詳細行を返す |
  | `max_messages` | 任意（キーワード専用） | `int \| None` | `None` | 1 ファイルあたりの GRIB メッセージ走査上限（大容量ファイルの高速確認用） |
- **戻り値**: `pd.DataFrame`
  - **`summary=True`（デフォルト、GRIB）**: `file_index`（→ `file_index=`）, `file_name`, `variable`（→ `variables=[...]`）, `name_ja`, `units`, `param_key`（→ `param_keys=[...]`）, `levels_hpa`（→ `levels=[...]`）, `steps`（→ `steps=[...]`）, `members`（→ `members=[...]`）, `n_fields`（RLE の `field_index` 上限）, `lat_range`, `lon_range`。
  - **`summary=False`（GRIB 全メッセージ詳細）**: 上記の `file_index`, `variable`, `param_key`, `level_hpa` に加え、`msg_idx`, `edition`, `discipline`, `param_cat`, `param_num`, `pdt`, `surf_type`, `surf_val`, `forecast_time`, `pert_num`, `ni`, `nj`, `drt_num` 等の全ヘッダ列。
- **機能解説**: データ本体をデコードせずに、ファイル／アーカイブ内に格納されているメタデータを高速一覧化します。デフォルトの `summary=True` では `load_dataset()` の各引数に渡せる値をそのまま確認できます。GRIB1/GRIB2/BUFR4/Shapefile に対応。
- **サンプルコード**:
  ```python
  # load_dataset() の指定値を一覧確認（デフォルト: summary=True）
  meta = jg.inspect_file("data/mesmodel_171205.zip")
  print(meta[["file_index", "variable", "name_ja", "param_key", "levels_hpa", "steps"]].to_string(index=False))

  # 全メッセージのヘッダ詳細を確認したい場合
  raw_meta = jg.inspect_file("data/epsg_jp.zip", summary=False, max_messages=30)
  ```
- **注意事項**: Shapefile 検査時は任意依存の `geopandas` が必要です（未導入時は `JmaDependencyError`）。

---

### 4.2 `load_dataset`
```python
jg.load_dataset(
    path: str | Path,
    *,
    variables: Sequence[str] | None = None,
    param_keys: Sequence[tuple[int, int, int]] | None = None,
    levels: Sequence[float] | None = None,
    steps: Sequence[int] | None = None,
    members: Sequence[int] | None = None,
    bbox: BBox | str | None = None,
    wrap_lon_180: bool = False,
    memory_guard_mb: float = 80.0,
    field_index: int = 0,
    file_index: int = 0,
    missing_level: int | None = 0,
) -> xr.Dataset
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `path` | 必須 | `str \| Path` | — | 読込対象のファイル・アーカイブ・ディレクトリ |
  | `variables` | 任意（キーワード専用） | `Sequence[str] \| None` | `None` | 読み込む変数名リスト（例: `["t2m", "tp"]`, `["tide_pred"]`） |
  | `param_keys` | 任意（キーワード専用） | `Sequence[tuple[int, int, int]] \| None` | `None` | GRIB2 `(disc, cat, num)` での直接指定（`variables` より優先） |
  | `levels` | 任意（キーワード専用） | `Sequence[float] \| None` | `None` | 気圧面（hPa）フィルタ（例: `[850, 500]`） |
  | `steps` | 任意（キーワード専用） | `Sequence[int] \| None` | `None` | 予報時間（`forecast_time`、例: `[0, 6, 12]`）フィルタ |
  | `members` | 任意（キーワード専用） | `Sequence[int] \| None` | `None` | アンサンブル摂動番号フィルタ（例: `[1, 2, 3]`） |
  | `bbox` | 任意（キーワード専用） | `BBox \| str \| None` | `None` | 読込後に切り出す矩形領域またはプリセット名 |
  | `wrap_lon_180` | 任意（キーワード専用） | `bool` | `False` | `0..360°` 経度を `[-180, 180)` に変換するか |
  | `memory_guard_mb` | 任意（キーワード専用） | `float` | `80.0` | この容量（MB）を超える GRIB2 はバイナリ直接走査で軽量事前抽出を実施 |
  | `field_index` | 任意（キーワード専用） | `int` | `0` | RLE（テンプレート 5.200/7.200）データで取り出すフィールド番号 |
  | `file_index` | 任意（キーワード専用） | `int` | `0` | アーカイブ内に複数 GRIB がある場合に開くファイル番号 |
  | `missing_level` | 任意（キーワード専用） | `int \| None` | `0` | RLE デコード時に `NaN` 扱いとするレベル番号（`None` で無効） |
- **戻り値**: `xr.Dataset`（座標 `lat`, `lon`, `level` 標準化済み、日本語名・単位・推奨配色を `attrs` に付与済み）
- **機能解説**: 標準 GRIB2、大容量アンサンブル GRIB2、RLE 圧縮 GRIB2、GRIB1、BUFR4 をフォーマット自動判別で読み込み、統一座標の `xarray.Dataset` を返します。
- **サンプルコード**:
  ```python
  ds = jg.load_dataset("data/epsg_jp.zip", variables=["t"], levels=[850], steps=[0, 6, 12], bbox="JAPAN")
  print(ds)
  ```
- **注意事項**:
  - `memory_guard_mb` を超える大容量ファイルで `variables` 未指定の場合、クラッシュ防止のため最頻出の代表 1 要素のみを自動抽出します。複数要素が必要な場合は `variables` または `param_keys` を明示してください。
  - 北太平洋（`100°E–260°E`）など日付変更線を跨ぐデータでは `wrap_lon_180=False` のまま扱うことを推奨します。

---

### 4.3 `open_mf_dataset`
```python
jg.open_mf_dataset(
    paths: str | Path | Sequence[str | Path],
    *,
    pattern: str = "*",
    concat_dim: str = "file_idx",
    **load_kwargs: Any,
) -> xr.Dataset
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `paths` | 必須 | `str \| Path \| Sequence[str \| Path]` | — | フォルダパスまたはファイルパスのリスト |
  | `pattern` | 任意（キーワード専用） | `str` | `"*"` | `paths` がフォルダの際の glob パターン（例: `"*.bin"`） |
  | `concat_dim` | 任意（キーワード専用） | `str` | `"file_idx"` | 結合する次元名（例: `"time"`, `"step"`, `"valid_time"`） |
  | `**load_kwargs` | 任意 | `Any` | — | 各ファイル読込時に `load_dataset` へ転送される引数 |
- **戻り値**: `xr.Dataset`
- **機能解説**: 複数時刻や複数ファイルに分割された GPV データを一括読み込みし、1 つの `xarray.Dataset` に結合します。
- **サンプルコード**:
  ```python
  ds_all = jg.open_mf_dataset("data/hourly_grib/", pattern="*.bin", concat_dim="valid_time", bbox="KANTO")
  ```
- **注意事項**: 結合対象ファイル間で格子サイズ（`lat`, `lon`）が異なる場合は事前に同じ `bbox` を指定するか、同一解像度のファイル群を対象にしてください。

---

### 4.4 `to_dataframe`
```python
jg.to_dataframe(
    source: xr.Dataset | xr.DataArray | str | Path,
    *,
    drop_na: bool = True,
    include_valid_time: bool = True,
    tz: str | None = "Asia/Tokyo",
    bbox: BBox | str | None = None,
    **load_kwargs: Any,
) -> pd.DataFrame
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `source` | 必須 | `xr.Dataset \| xr.DataArray \| str \| Path` | — | 変換元の xarray オブジェクトまたはファイルパス |
  | `drop_na` | 任意（キーワード専用） | `bool` | `True` | データ変数がすべて `NaN` の行を除外するか |
  | `include_valid_time` | 任意（キーワード専用） | `bool` | `True` | `valid_time` 列のタイムゾーン変換を行うか |
  | `tz` | 任意（キーワード専用） | `str \| None` | `"Asia/Tokyo"` | `valid_time` の変換先タイムゾーン（`None` で UTC のまま） |
  | `bbox` | 任意（キーワード専用） | `BBox \| str \| None` | `None` | 変換前に切り出す矩形領域またはプリセット名 |
  | `**load_kwargs` | 任意 | `Any` | — | `source` がファイルパスの場合に `load_dataset` へ転送 |
- **戻り値**: `pd.DataFrame`（先頭列を `valid_time`, `step_hours`, `lat`, `lon`, `level`, `number` 順に整形）
- **機能解説**: 格子データ（GRIB2 / `xarray`）、点群メッシュデータ（BUFR4）、ベクタデータ（Shapefile）を共通スキーマの縦持ち `DataFrame` に変換します。
- **サンプルコード**:
  ```python
  df = jg.to_dataframe("data/ryuikishisu_zikyo_170920.zip", bbox="KANTO")
  print(df.head())
  ```
- **注意事項**: 高解像度・多ステップの全国格子を `bbox` なしで全件 `DataFrame` 化すると数百万〜数千万行になりメモリを消費します。事前に `bbox` や `steps` で絞り込むことを推奨します。

---

### 4.5 `standardize_grid_coords`
```python
jg.standardize_grid_coords(ds: xr.Dataset, *, wrap_lon_180: bool = False) -> xr.Dataset
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `ds` | 必須 | `xr.Dataset` | — | 座標正規化対象の Dataset |
  | `wrap_lon_180` | 任意（キーワード専用） | `bool` | `False` | `0..360°` 経度を `[-180, 180)` へ折り返すか |
- **戻り値**: `xr.Dataset`
- **機能解説**: `latitude`→`lat`、`longitude`→`lon`、`isobaricInhPa`/`pressure_level`→`level` にリネームし、`lat`/`lon` 昇順・`level` 降順へ並べ替えます。
- **サンプルコード**:
  ```python
  ds_std = jg.standardize_grid_coords(raw_ds)
  ```
- **注意事項**: `load_dataset` 内部で自動実行されるため、通常は外部から直接 `cfgrib` で開いた Dataset を整形する用途で使用します。

---

## 5. 空間抽出・領域統計・JIS メッシュ (`spatial`)

### 5.1 `resolve_bbox`
```python
jg.resolve_bbox(bbox: BBox | str) -> BBox
```
- **引数**: `bbox`（必須、`BBox | str`）— プリセット名または 4 要素タプル。
- **戻り値**: `BBox` — `(lon_min, lon_max, lat_min, lat_max)`
- **機能解説**: 文字列プリセット名（大文字・小文字不問）を数値タプルへ解決します。
- **サンプルコード**:
  ```python
  lon0, lon1, lat0, lat1 = jg.resolve_bbox("kanto")
  ```
- **注意事項**: 未定義プリセット名や要素数 4 以外のタプルは `JmaSpatialError` を送出します。

---

### 5.2 `subset_bbox`
```python
jg.subset_bbox(obj: T, bbox: BBox | str) -> T
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `obj` | 必須 | `xr.Dataset \| xr.DataArray \| pd.DataFrame` | — | 切り出し対象 |
  | `bbox` | 必須 | `BBox \| str` | — | 矩形 `(lon_min, lon_max, lat_min, lat_max)` またはプリセット名 |
- **戻り値**: 入力と同じ型（`Dataset` / `DataArray` / `DataFrame`）
- **機能解説**: 指定矩形内の格子点またはレコードを切り出します。データの経度系（`0–360°` / `±180°`）や緯度昇降順の差を自動吸収します。
- **サンプルコード**:
  ```python
  ds_kanto = jg.subset_bbox(ds, "KANTO")
  df_tokyo = jg.subset_bbox(df, (139.0, 140.2, 35.3, 36.0))
  ```
- **注意事項**: 指定範囲に格子点・レコードが 1 件も含まれない場合は `JmaSpatialError` を送出します。

---

### 5.3 `extract_point`
```python
jg.extract_point(
    obj: xr.Dataset | xr.DataArray,
    lat: float,
    lon: float,
    *,
    method: Literal["nearest", "linear"] = "nearest",
    skip_nan: bool = True,
    max_dist_km: float = 25.0,
) -> xr.Dataset | xr.DataArray
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `obj` | 必須 | `xr.Dataset \| xr.DataArray` | — | 抽出元データ |
  | `lat` | 必須 | `float` | — | 抽出地点の緯度（北緯・度） |
  | `lon` | 必須 | `float` | — | 抽出地点の経度（東経・度） |
  | `method` | 任意（キーワード専用） | `"nearest" \| "linear"` | `"nearest"` | 最寄り格子抽出または双線形補間 |
  | `skip_nan` | 任意（キーワード専用） | `bool` | `True` | 最寄り格子が全欠測のとき最寄り有効格子を探索するか |
  | `max_dist_km` | 任意（キーワード専用） | `float` | `25.0` | `skip_nan=True` 時の有効格子探索上限距離（km） |
- **戻り値**: 空間次元が縮約された `xr.Dataset | xr.DataArray`（`attrs` に `extracted_lat`, `extracted_lon`, `distance_km` を付与）
- **機能解説**: 指定緯度経度の時系列や鉛直プロファイルを抽出します。高潮・海況など沿岸のみ有効値を持つデータでも `skip_nan=True` で最寄りの有効沿岸点を自動取得できます。
- **サンプルコード**:
  ```python
  pt = jg.extract_point(ds["tide_pred"], 35.65, 139.77, skip_nan=True, max_dist_km=30.0)
  print(pt.attrs["extracted_lat"], pt.attrs["extracted_lon"], pt.attrs["distance_km"])
  ```
- **注意事項**: `max_dist_km` 以内に有効格子が存在しない場合は `JmaSpatialError` を送出します。

---

### 5.4 `region_stats`
```python
jg.region_stats(
    da: xr.DataArray,
    bbox: BBox | str | None = None,
    *,
    area_weighted: bool = True,
    percentiles: tuple[float, ...] = (10.0, 50.0, 90.0),
) -> pd.DataFrame
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `da` | 必須 | `xr.DataArray` | — | 集計対象の 2D/3D DataArray |
  | `bbox` | 任意 | `BBox \| str \| None` | `None` | 集計前に切り出す矩形領域（`None` で全域） |
  | `area_weighted` | 任意（キーワード専用） | `bool` | `True` | `cos(lat)` の面積重み付き平均を使うか |
  | `percentiles` | 任意（キーワード専用） | `tuple[float, ...]` | `(10.0, 50.0, 90.0)` | 算出するパーセンタイル値（0–100） |
- **戻り値**: `pd.DataFrame`（列: `mean`, `std`, `min`, `max`, `valid_count`, `p10`, `p50`, `p90` 等＋時間・高度軸列）
- **機能解説**: 指定領域内の空間統計量を時刻・ステップ・高度ごとに集計します。
- **サンプルコード**:
  ```python
  stats = jg.region_stats(ds["t"].isel(level=0), bbox="KANTO")
  print(stats[["valid_time", "mean", "max", "valid_count"]])
  ```
- **注意事項**: 全格子が `NaN` の時刻は `valid_count=0`、統計量は `NaN` になります。

---

### 5.5 `mesh_to_latlon` / `latlon_to_mesh`
```python
jg.mesh_to_latlon(
    mesh_code: str | int | np.ndarray | pd.Series,
    *,
    pos: Literal["center", "sw", "ne"] = "center",
) -> tuple[np.ndarray, np.ndarray]

jg.latlon_to_mesh(
    lat: float | np.ndarray,
    lon: float | np.ndarray,
    *,
    level: Literal[1, 2, 3] = 3,
) -> str | np.ndarray
```
- **引数**:
  - `mesh_to_latlon`: `mesh_code`（必須、4桁=1次 / 6桁=2次 / 8桁=3次メッシュ）、`pos`（任意、`"center"` 中心 / `"sw"` 南西端 / `"ne"` 北東端）。
  - `latlon_to_mesh`: `lat`, `lon`（必須、度）、`level`（任意、`1 | 2 | 3`、デフォルト `3`）。
- **戻り値**: `mesh_to_latlon` は `(lat, lon)`（スカラー入力時は `tuple[float, float]`）、`latlon_to_mesh` はメッシュコード文字列または配列。
- **機能解説**: JIS X 0410 地域メッシュコードと緯度経度を相互変換します。
- **サンプルコード**:
  ```python
  code = jg.latlon_to_mesh(35.6812, 139.7671, level=3)  # "53394611"
  lat, lon = jg.mesh_to_latlon(code, pos="center")
  ```
- **注意事項**: 日本周辺（東経 100° 以上、北緯 0° 以上）の JIS X 0410 規格範囲が前提です。

---

## 6. 気象物理量・アンサンブル統計 (`metrics`)

### 6.1 `to_celsius` / `to_hpa`
```python
jg.to_celsius(da: xr.DataArray) -> xr.DataArray
jg.to_hpa(da: xr.DataArray) -> xr.DataArray
```
- **引数**: `da`（必須、`xr.DataArray`）
- **戻り値**: 単位変換済み `xr.DataArray`（`attrs["units"]` を `"℃"` / `"hPa"` へ更新）
- **機能解説**: Kelvin→摂氏、Pa→hPa へ変換します。既に変換済みの単位属性を持つ場合は二重変換を防いでそのまま返します。
- **サンプルコード**:
  ```python
  t_c = jg.to_celsius(ds["t"])
  p_hpa = jg.to_hpa(ds["prmsl"])
  ```
- **注意事項**: 単位属性が空の場合は K / Pa とみなして変換を行います。

---

### 6.2 `calc_wind`
```python
jg.calc_wind(u: xr.DataArray, v: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]
```
- **引数**: `u`（必須、東西風 m/s）、`v`（必須、南北風 m/s）
- **戻り値**: `(wind_speed, wind_dir)` — 風速（m/s）と気象風向（度、北風=0°・東風=90°・南風=180°・西風=270°）
- **機能解説**: 風ベクトル成分から風速と気象学上の風向（風が吹いてくる方位角）を算出します。
- **サンプルコード**:
  ```python
  speed, direction = jg.calc_wind(ds["u"], ds["v"])
  ```
- **注意事項**: `u` と `v` の座標は内部で `xr.align(..., join="inner")` により自動整合されます。

---

### 6.3 `calc_ept`
```python
jg.calc_ept(
    temp_k: xr.DataArray,
    rh_pct: xr.DataArray,
    pressure_hpa: float | xr.DataArray,
) -> xr.DataArray
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `temp_k` | 必須 | `xr.DataArray` | — | 気温（K） |
  | `rh_pct` | 必須 | `xr.DataArray` | — | 相対湿度（%） |
  | `pressure_hpa` | 必須 | `float \| xr.DataArray` | — | 気圧（hPa、定数または気圧面座標配列） |
- **戻り値**: `xr.DataArray`（相当温位 K、`name="ept"`）
- **機能解説**: Bolton 近似式により 2D/3D の相当温位（Equivalent Potential Temperature）を計算します。
- **サンプルコード**:
  ```python
  ept850 = jg.calc_ept(ds["t"].sel(level=850), ds["r"].sel(level=850), 850.0)
  ```
- **注意事項**: 相対湿度が `<= 0` の格子は対数発散を避けるため `NaN` として処理されます。

---

### 6.4 `accum_to_rate`
```python
jg.accum_to_rate(da: xr.DataArray, *, dim: str = "step") -> xr.DataArray
```
- **引数**: `da`（必須、積算降水量）、`dim`（任意、時間差分を取る次元名、デフォルト `"step"`）
- **戻り値**: `xr.DataArray`（時間降水強度 mm/h）
- **機能解説**: 積算降水量の隣接ステップ差分を時間間隔（時間）で割り、降水強度（mm/h）へ変換します。負値は `0.0` でクリップします。
- **サンプルコード**:
  ```python
  rain_rate = jg.accum_to_rate(ds["tp"], dim="step")
  ```
- **注意事項**: 差分計算のため、出力の `dim` 方向の要素数は入力より 1 少なくなります。

---

### 6.5 `ensemble_stats`
```python
jg.ensemble_stats(
    da: xr.DataArray,
    *,
    member_dim: str = "number",
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
) -> xr.Dataset
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `da` | 必須 | `xr.DataArray` | — | アンサンブル次元を含む DataArray |
  | `member_dim` | 任意（キーワード専用） | `str` | `"number"` | メンバー次元名 |
  | `quantiles` | 任意（キーワード専用） | `Sequence[float]` | `(0.1, 0.5, 0.9)` | 算出する分位点（0.0–1.0） |
- **戻り値**: `xr.Dataset`（変数: `mean`, `std`, `min`, `max`, `q10`, `q50`, `q90` 等）
- **機能解説**: アンサンブル全メンバーの代表統計量を一括算出します。
- **サンプルコード**:
  ```python
  st = jg.ensemble_stats(ds["t"])
  jg.plot_map(st["std"], title="アンサンブルスプレッド (K)")
  ```
- **注意事項**: `member_dim` が存在しない場合は `JmaSpatialError` を送出します。

---

### 6.6 `exceedance_prob`
```python
jg.exceedance_prob(
    da: xr.DataArray,
    threshold: float,
    *,
    member_dim: str = "number",
    z_score: float = 1.959964,
) -> xr.Dataset
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `da` | 必須 | `xr.DataArray` | — | アンサンブル DataArray |
  | `threshold` | 必須 | `float` | — | 超過判定閾値（`da >= threshold`） |
  | `member_dim` | 任意（キーワード専用） | `str` | `"number"` | メンバー次元名 |
  | `z_score` | 任意（キーワード専用） | `float` | `1.959964` | Wilson 信頼区間の z 値（デフォルトは 95% 信頼区間） |
- **戻り値**: `xr.Dataset`（変数: `prob`, `ci_low`, `ci_high`, `n_exceed`, `n_valid`）
- **機能解説**: アンサンブルメンバーのうち閾値以上となる確率（0.0–1.0）と Wilson 信頼区間を算出します。
- **サンプルコード**:
  ```python
  ep = jg.exceedance_prob(ds["tp"], threshold=20.0)
  print((ep["prob"] * 100).max())
  ```
- **注意事項**: 確率の単位は割合（`0.0〜1.0`）です。パーセント表示する場合は 100 倍してください。

---

## 7. 地図・時系列・プルーム可視化 (`plot`)

### 7.1 `plot_map`
```python
jg.plot_map(
    data: xr.Dataset | xr.DataArray | pd.DataFrame,
    *,
    var: str | None = None,
    bbox: BBox | str | None = None,
    mode: Literal["auto", "pcolormesh", "contourf", "scatter"] = "auto",
    style: str = "auto",
    title: str | None = None,
    cbar_label: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    contour_da: xr.DataArray | None = None,
    wind_uv: tuple[xr.DataArray, xr.DataArray] | None = None,
    mark_max: bool = False,
    zoom_peak_pad: float | None = None,
    figsize: tuple[float, float] = (9.5, 6.8),
    dpi: int = 120,
    save_path: str | Path | None = None,
    show: bool = True,
) -> tuple[Figure, Axes]
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `data` | 必須 | `xr.Dataset \| xr.DataArray \| pd.DataFrame` | — | 描画対象データ |
  | `var` | 任意（キーワード専用） | `str \| None` | `None` | Dataset / DataFrame 時の対象変数名・列名（未指定時は先頭） |
  | `bbox` | 任意（キーワード専用） | `BBox \| str \| None` | `None` | 表示矩形またはプリセット名 |
  | `mode` | 任意（キーワード専用） | `"auto" \| "pcolormesh" \| "contourf" \| "scatter"` | `"auto"` | 描画方式（`"auto"` で沿岸・疎格子を自動 `scatter` 化） |
  | `style` | 任意（キーワード専用） | `str` | `"auto"` | `"auto"`, `"jma_rain"`, `"kikikuru"`, `"weather_cat"`, `"diverging"`, または任意の Matplotlib cmap 名 |
  | `title` / `cbar_label` | 任意（キーワード専用） | `str \| None` | `None` | 図タイトル／カラーバーラベル（未指定時は自動生成） |
  | `vmin` / `vmax` | 任意（キーワード専用） | `float \| None` | `None` | カラースケール下限・上限 |
  | `contour_da` | 任意（キーワード専用） | `xr.DataArray \| None` | `None` | 等圧線・等値線を重ね描きする DataArray |
  | `wind_uv` | 任意（キーワード専用） | `tuple[xr.DataArray, xr.DataArray] \| None` | `None` | 風羽根（ノット換算）を重ね描きする `(u, v)` タプル |
  | `mark_max` | 任意（キーワード専用） | `bool` | `False` | 最大値地点に星印（`★`）と凡例を表示するか |
  | `zoom_peak_pad` | 任意（キーワード専用） | `float \| None` | `None` | 指定時、最大値周辺 `±zoom_peak_pad°` の拡大図を追加生成 |
  | `figsize` / `dpi` | 任意（キーワード専用） | `tuple[float, float]` / `int` | `(9.5, 6.8)` / `120` | 図サイズ・解像度 |
  | `save_path` | 任意（キーワード専用） | `str \| Path \| None` | `None` | PNG 等への保存パス（拡大図併用時は `*_zoom` も自動保存） |
  | `show` | 任意（キーワード専用） | `bool` | `True` | `plt.show()` で画面表示するか（バッチ実行時は `False`） |
- **戻り値**: `tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]`
- **機能解説**: 指定エリアの地図と気象データを重ね合わせます。沿岸細密データ（有効格子率 < 8% 等）は自動的に海岸線手前（`zorder=4`）の `scatter` で描画され、カラーバー高さは地図軸に厳密一致、北太平洋（経度 > 180°）は自動的に日付変更線中心投影に切り替わります。
- **サンプルコード**:
  ```python
  jg.plot_map(ds["tide_pred"], mark_max=True, zoom_peak_pad=1.5, save_path="output/tide.png", show=False)
  ```
- **注意事項**: 3 次元以上の DataArray を渡した場合は自動的に先頭の `step` / `level` / `number` スライスを描画します。特定時刻を描く場合は `.isel(step=3)` 等で事前に切り出してください。

---

### 7.2 `plot_timeseries`
```python
jg.plot_timeseries(
    data: xr.Dataset | xr.DataArray | pd.DataFrame,
    *,
    var: str | None = None,
    points: dict[str, tuple[float, float]] | None = None,
    bbox: BBox | str | None = None,
    agg: Literal["mean", "max", "min", "p90"] = "mean",
    kind: Literal["auto", "line", "bar"] = "auto",
    tz: str | None = "Asia/Tokyo",
    thresholds: list[tuple[float, str, str]] | None = None,
    title: str | None = None,
    ylabel: str | None = None,
    figsize: tuple[float, float] = (9.0, 4.2),
    dpi: int = 110,
    save_path: str | Path | None = None,
    show: bool = True,
) -> tuple[Figure, Axes]
```
- **引数**:
  | 引数名 | 必須/任意 | 型 | デフォルト | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `data` | 必須 | `xr.Dataset \| xr.DataArray \| pd.DataFrame` | — | 時系列描画対象 |
  | `var` | 任意（キーワード専用） | `str \| None` | `None` | 対象変数名・列名 |
  | `points` | 任意（キーワード専用） | `dict[str, tuple[float, float]] \| None` | `None` | 比較する地点辞書 `{ラベル: (lat, lon)}` |
  | `bbox` | 任意（キーワード専用） | `BBox \| str \| None` | `None` | 領域集計する矩形（`points` 未指定時） |
  | `agg` | 任意（キーワード専用） | `"mean" \| "max" \| "min" \| "p90"` | `"mean"` | 領域集計時の統計量 |
  | `kind` | 任意（キーワード専用） | `"auto" \| "line" \| "bar"` | `"auto"` | `"auto"` では降水量系を棒グラフ、他を折れ線グラフ化 |
  | `tz` | 任意（キーワード専用） | `str \| None` | `"Asia/Tokyo"` | 横軸時刻のタイムゾーン |
  | `thresholds` | 任意（キーワード専用） | `list[tuple[float, str, str]] \| None` | `None` | 水平基準線 `[(値, ラベル, 色), ...]` |
  | `title` / `ylabel` | 任意（キーワード専用） | `str \| None` | `None` | タイトル・縦軸ラベル |
  | `figsize` / `dpi` / `save_path` / `show` | 任意（キーワード専用） | 各型 | `(9.0, 4.2)` / `110` / `None` / `True` | 出力制御 |
- **戻り値**: `tuple[Figure, Axes]`
- **機能解説**: 単一・複数地点の比較グラフ、または矩形領域集計の時系列グラフを描画します。
- **サンプルコード**:
  ```python
  jg.plot_timeseries(
      ds["tide_pred"],
      points={"東京湾": (35.65, 139.77), "大阪湾": (34.65, 135.43)},
      thresholds=[(0.5, "警戒 +0.5m", "#dc2626")],
  )
  ```
- **注意事項**: `points` 指定時は内部で `extract_point(..., skip_nan=True)` を呼ぶため、沿岸データでも最寄り有効格子が自動取得されます。

---

### 7.3 `plot_ensemble_plume`
```python
jg.plot_ensemble_plume(
    da: xr.DataArray,
    *,
    point: tuple[float, float] | None = None,
    bbox: BBox | str | None = None,
    member_dim: str = "number",
    threshold: float | None = None,
    tz: str | None = "Asia/Tokyo",
    title: str | None = None,
    ylabel: str | None = None,
    figsize: tuple[float, float] = (9.5, 5.4),
    dpi: int = 110,
    save_path: str | Path | None = None,
    show: bool = True,
) -> tuple[Figure, Axes | tuple[Axes, Axes]]
```
- **引数**: `da`（必須、アンサンブル次元と時間次元を持つ DataArray）、`point`（任意、`(lat, lon)`）、`bbox`（任意、矩形平均用）、`member_dim`（任意、`"number"`）、`threshold`（任意、指定時は下段に超過確率＋Wilson 95% CI 棒グラフを追加）、その他表示・保存オプション。
- **戻り値**: `tuple[Figure, Axes]`（`threshold` 指定時は `tuple[Figure, tuple[Axes, Axes]]`）
- **機能解説**: 全メンバーのスパゲッティプロット・アンサンブル平均・10–90% 分位帯を描画し、閾値指定時は超過確率パネルを併記します。
- **サンプルコード**:
  ```python
  jg.plot_ensemble_plume(ds["t"], point=(35.68, 139.77), threshold=276.0)
  ```
- **注意事項**: `member_dim` または時間次元（`step`/`time`/`valid_time`）が存在しない場合は `JmaSpatialError` を送出します。

---

### 7.4 描画ユーティリティ・カラーマップ関数
- **`setup_japanese_font() -> None`**: OS 別日本語フォント（Windows: Meiryo / MS Gothic 等）とマイナス記号を設定。インポート時に自動実行されます。
- **`setup_map_axis(ax: Axes, extent: BBox, *, global_view: bool = False, ocean_color: str = "#eef6ff") -> dict[str, Any]`**: 海岸線・陸地・経緯度グリッドを設定し、`plot`/`scatter` に渡す座標変換キーワード辞書（Cartopy 利用時は `{"transform": ccrs.PlateCarree()}`）を返します。
- **`get_jma_precipitation_cmap(min_threshold: float = 0.5) -> tuple[ListedColormap, BoundaryNorm, list[float]]`**: 気象庁配色指針に基づく 8 段階降水強度カラーマップ。
- **`get_jma_kikikuru_cmap() -> tuple[ListedColormap, BoundaryNorm, list[int]]`**: キキクル 5 段階カラーマップ。
- **`get_jma_weather_category_cmap() -> tuple[ListedColormap, BoundaryNorm, list[int], list[str]]`**: JMA4.9 天気カテゴリ（1=晴れ〜5=雪）カラーマップとラベル。

---

## 8. 外部フォーマット出力 (`export`)

### 8.1 `export_netcdf`
```python
jg.export_netcdf(ds: xr.Dataset | xr.DataArray, path: str | Path, *, complevel: int = 4) -> Path
```
- **引数**: `ds`（必須）、`path`（必須、出力先 `.nc` パス）、`complevel`（任意、zlib 圧縮レベル 1–9、デフォルト `4`）。
- **戻り値**: 保存先 `Path`
- **機能解説**: NetCDF4 へ書き出します。`attrs` 内の辞書や bool 値は文字列へ安全変換し、`netCDF4` 未導入環境では非圧縮 NetCDF へ自動フォールバックします。
- **サンプルコード**:
  ```python
  jg.export_netcdf(ds, "output/msm_kanto.nc")
  ```
- **注意事項**: 出力先の親ディレクトリが存在しない場合は自動作成されます。

---

### 8.2 `export_table`
```python
jg.export_table(
    obj: xr.Dataset | xr.DataArray | pd.DataFrame,
    path: str | Path,
    *,
    drop_na: bool = True,
    tz: str | None = "Asia/Tokyo",
) -> Path
```
- **引数**: `obj`（必須）、`path`（必須、`.csv` または `.parquet`/`.pq`）、`drop_na`（任意、`True`）、`tz`（任意、`"Asia/Tokyo"`）。
- **戻り値**: 保存先 `Path`
- **機能解説**: 拡張子に応じて UTF-8 BOM 付き CSV（Excel で文字化けしない形式）または Parquet へ書き出します。
- **サンプルコード**:
  ```python
  jg.export_table(ds, "output/msm_kanto.csv")
  jg.export_table(ds, "output/msm_kanto.parquet")
  ```
- **注意事項**: `.parquet` 出力には `pyarrow`（または `fastparquet`）が必要です。未対応拡張子は `JmaFormatError` を送出します。

---

### 8.3 `export_geotiff`
```python
jg.export_geotiff(da: xr.DataArray, path: str | Path, *, crs: str = "EPSG:4326") -> Path
```
- **引数**: `da`（必須、`(lat, lon)` を含む DataArray）、`path`（必須、`.tif` パス）、`crs`（任意、座標参照系、デフォルト `"EPSG:4326"`）。
- **戻り値**: 保存先 `Path`
- **機能解説**: 2 次元格子データを DEFLATE 圧縮の `float32` GeoTIFF として出力します（緯度北→南の GeoTIFF 規約へ自動反転）。QGIS 等でそのまま開けます。
- **サンプルコード**:
  ```python
  jg.export_geotiff(ds["rain_rate"], "output/rain_kanto.tif")
  ```
- **注意事項**: `rasterio` が必要です（未導入時は `JmaDependencyError`）。等間隔緯度経度格子を前提としています。

---

## 9. 低水準バイナリデコーダ (`decoders`)

通常は `jma_gpv.io` の高水準 API から自動呼び出しされますが、独自のバッチ処理や詳細検査では `from jma_gpv.decoders import ...` で直接利用できます。

### 9.1 `scan_grib_file`
```python
from jma_gpv.decoders import scan_grib_file
df = scan_grib_file(filepath: str | Path, *, max_messages: int | None = None) -> pd.DataFrame
```
- **機能解説**: `ecCodes` に依存せず、`memoryview` によるゼロコピー走査で GRIB1/GRIB2 全フィールドのヘッダ情報を DataFrame 化します。
- **注意事項**: ZIP は直接渡せないため、展開済みの GRIB ファイルを指定してください。

### 9.2 `extract_grib2_subset`
```python
from jma_gpv.decoders import extract_grib2_subset
n_written = extract_grib2_subset(
    filepath: str | Path,
    output_path: str | Path,
    *,
    param_keys: Collection[tuple[int, int, int]] | None = None,
    discipline: int | None = None,
    param_cat: int | None = None,
    param_num: int | None = None,
    surf_type: int | None = None,
    surf_val: float | None = None,
    surf_vals: Collection[float] | None = None,
    pdt: int | None = None,
    steps: Collection[int] | None = None,
    members: Collection[int] | None = None,
    pert_num_min: int | None = None,
    max_fields: int | None = None,
) -> int
```
- **機能解説**: 大容量 GRIB2 から条件一致フィールドだけを軽量 GRIB2 ファイルへ書き出します。複数フィールド連結メッセージおよび共有ビットマップ（`sec6[5] == 254`）に対応し、書き出したフィールド数を返します。
- **注意事項**: `surf_val` / `surf_vals` は GRIB2 内部単位（気圧面は Pa、例: 850 hPa = `85000.0`）で指定します。

### 9.3 `decode_jma_rle_grib2` / `decode_jma_rle_codes` / `map_levels_to_physical_values`
```python
from jma_gpv.decoders import decode_jma_rle_grib2, decode_jma_rle_codes, map_levels_to_physical_values
da, meta = decode_jma_rle_grib2(
    filepath: str | Path,
    *,
    field_index: int = 0,
    missing_level: int | None = 0,
    return_levels: bool = False,
) -> tuple[xr.DataArray, dict[str, Any]]
```
- **機能解説**: 気象庁独自 GRIB2 テンプレート 5.200 / 7.200（解析雨量・ナウキャスト・キキクル等）を外部ライブラリ不要の独自実装でデコードします。`return_levels=True` で代表値換算前の整数レベル番号を取得できます。
- **注意事項**: 指定 `field_index` が存在しない場合は `JmaDecodeError` を送出します。

### 9.4 `inspect_bufr4_file` / `decode_jma_ryuiki_bufr4`
```python
from jma_gpv.decoders import inspect_bufr4_file, decode_jma_ryuiki_bufr4
meta_df = inspect_bufr4_file(filepath: str | Path) -> pd.DataFrame
df, meta = decode_jma_ryuiki_bufr4(filepath: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]
```
- **機能解説**: 気象庁 流域雨量指数（FM94 BUFR 第4版・配信資料に関する仕様 No.10501）のヘッダ検査および NumPy ビット展開デコードを行い、`river_id`, `mesh_code`, `lat`, `lon`, `index_val`, `index_max` 列を持つ `DataFrame` とメタデータ辞書を返します。
- **注意事項**: 流域雨量指数（No.10501）の記述子表に特化しています。未対応の BUFR 記述子が含まれる場合は `JmaDecodeError` を送出します。

### 9.5 `decode_grib2_signed_int32` / `decode_grib2_signed_int8`
```python
from jma_gpv.decoders import decode_grib2_signed_int32, decode_grib2_signed_int8
```
- **機能解説**: GRIB2 独自の符号・絶対値表現（最上位ビットが符号フラグ）の 32bit / 8bit 整数を Python の符号付き `int` へ変換する補助関数です。

---

## 10. 本モジュール独自仕様の API 指定値・出力スキーマ一覧

本章では、気象庁や GRIB2 の国際規格ではなく、**`jma_gpv` 独自のインターフェース仕様として定義している引数・プリセット・出力列名・属性名**を横断的に整理しています（`variables` の命名仕様とパラメータ対応表は [2.0 節](#20-変数名-variables-の命名仕様と標準パラメータ対応表) を参照してください）。

### 10.1 プロダクトコード (`product_code` / `PRODUCT_CATALOG`)

`identify_file()` の `JmaFileInfo.product_code`、および `resolve_param()` / `register_local_param()` の `product_code=` に指定できる 35 種の独自コードです（大文字・小文字不問）。

| カテゴリ | 指定値 (`product_code`) |
| :--- | :--- |
| 数値予報モデル | `"GSM"`, `"MSM"`, `"LFM"`, `"JRA55"`, `"TAIKI30M"` |
| アンサンブル | `"EPSG"`, `"EPST"`, `"MEPS"`, `"LEPS"`, `"EPSC"` |
| ガイダンス | `"GSMGUID"`, `"MSMGUID"`, `"MEPSGUID"` |
| 降水・ナウキャスト・雪 | `"RANAL"`, `"NOWC"`, `"HIGHNOWC"`, `"TORNADO"`, `"THUNDER"`, `"SNOW"` |
| 指数・キキクル | `"DOJO"`, `"DOSHA"`, `"HYOMEN"`, `"SHINSUI"`, `"RYUIKI"`, `"KOZUI"` |
| 海洋・波浪・高潮 | `"WFM"`, `"WEM"`, `"JPN"`, `"JPNICE"`, `"TAKASHIO"`, `"TAKASHIOGUID"` |
| 環境・推計・雲 | `"KOUSA"`, `"UV"`, `"SUIKEI"`, `"HCAI"` |

### 10.2 フォーマット種別 (`FormatType`)

`identify_file()` の `JmaFileInfo.format` が取り得る 7 つの固定値です。

| 値 | 意味 |
| :--- | :--- |
| `"grib2_std"` | 標準 GRIB2（単純圧縮・複素圧縮・アンサンブル等、`cfgrib` で読込） |
| `"grib2_rle"` | 気象庁独自ランレングス圧縮 GRIB2（Template 5.200 / 7.200、独自デコーダで読込） |
| `"grib1"` | GRIB Edition 1（JRA-55 等） |
| `"bufr4"` | BUFR Edition 4（流域雨量指数等、独自デコーダで読込） |
| `"shapefile"` | ESRI Shapefile（洪水危険度分布等、`geopandas` で読込） |
| `"archive"` | 内部に未対応／判定不能なファイルを含む圧縮アーカイブ |
| `"unknown"` | 判別不能 |

### 10.3 領域プリセット (`bbox` / `BBOX_PRESETS`)

`load_dataset()`, `subset_bbox()`, `region_stats()`, `plot_map()`, `plot_timeseries()`, `plot_ensemble_plume()`, `to_dataframe()` の `bbox=` には 4 要素タプル `(lon_min, lon_max, lat_min, lat_max)` のほか、以下の 8 種のプリセット名（大文字・小文字不問）を指定できます。

| プリセット名 | `(lon_min, lon_max, lat_min, lat_max)`（度） |
| :--- | :--- |
| `"JAPAN"` | `(122.0, 148.0, 24.0, 46.0)` |
| `"HOKKAIDO"` | `(139.0, 146.5, 41.0, 45.8)` |
| `"TOHOKU"` | `(138.5, 143.0, 36.8, 41.6)` |
| `"KANTO"` | `(137.5, 141.5, 34.5, 37.5)` |
| `"KANSAI"` | `(134.0, 137.0, 33.4, 35.9)` |
| `"KYUSHU"` | `(128.5, 132.5, 30.8, 34.2)` |
| `"OKINAWA"` | `(122.5, 131.5, 23.8, 28.5)` |
| `"N_PACIFIC"` | `(100.0, 260.0, 0.0, 65.0)` |

### 10.4 統一座標名と独自付与属性 (`attrs`)

`load_dataset()` / `standardize_grid_coords()` は `cfgrib` や各フォーマットの差異を吸収し、以下の座標名・並び順・独自属性へ正規化します。

- **統一座標名と並び順**:
  - `latitude` → **`lat`**（南→北の昇順）
  - `longitude` → **`lon`**（西→東の昇順、`wrap_lon_180=True` で `-180..180` へ折返し）
  - `pressure_level` / `isobaricInhPa` → **`level`**（降順：地上 1000 hPa → 上空 100 hPa）
- **独自付与 `Dataset.attrs`**: `jma_product_code`, `jma_product_name_ja`, `jma_format`, `is_sparse_coastal`
- **独自付与 `DataArray.attrs`**: `jma_name_ja`, `recommended_cmap`, `is_sparse_coastal`, `jma_categories`（カテゴリ要素時）、および `extract_point()` 実行時に追加される `requested_lat`, `requested_lon`, `extracted_lat`, `extracted_lon`, `distance_km`

### 10.5 空間抽出・JIS メッシュ・統計出力の独自指定値

| 対象関数 | 引数／出力 | 適用可能な値・仕様 |
| :--- | :--- | :--- |
| `extract_point()` | `method=` | `"nearest"`（最寄り格子、`skip_nan=True` で `max_dist_km` 以内の有効格子を自動探索）／ `"linear"`（双線形補間） |
| `mesh_to_latlon()` | `pos=` | `"center"`（メッシュ中心）／ `"sw"`（南西端）／ `"ne"`（北東端） |
| `latlon_to_mesh()` | `level=` | `1`（1次・4桁）／ `2`（2次・6桁）／ `3`（3次・8桁） |
| `region_stats()` | 戻り値列名 | `mean`, `std`, `min`, `max`, `valid_count`, `p{int(p)}`（デフォルト `p10`, `p50`, `p90`） |
| `ensemble_stats()` | 戻り値変数名 | `mean`, `std`, `min`, `max`, `q{XX}`（デフォルト `q10`, `q50`, `q90`） |
| `exceedance_prob()` | 戻り値変数名 | `prob`（0..1）, `ci_low`, `ci_high`（Wilson 95% 信頼区間）, `n_exceed`, `n_valid` |

### 10.6 可視化 (`plot`) の独自指定値

| 対象関数 | 引数 | 適用可能な値 |
| :--- | :--- | :--- |
| `plot_map()` | `mode=` | `"auto"`（疎格子・沿岸データまたは有効格子率 < 8% で自動的に `scatter` 切替）／ `"pcolormesh"` ／ `"contourf"` ／ `"scatter"` |
| `plot_map()` | `style=` | `"auto"`（`attrs["recommended_cmap"]` を自動選択）／ 独自プリセット `"jma_rain"`（気象庁 8 段階降水）・`"kikikuru"`（キキクル 5 段階）・`"weather_cat"`（天気 5 種）・`"diverging"`（0 中心対称 `RdBu_r`）／ その他任意の Matplotlib カラーマップ名（`"viridis"`, `"RdYlBu_r"`, `"turbo"` 等） |
| `plot_timeseries()` | `agg=` | `"mean"`, `"max"`, `"min"`, `"p90"`（`bbox` または全域の空間集計時） |
| `plot_timeseries()` | `kind=` | `"auto"`（降水系変数は棒グラフ、それ以外は折れ線）／ `"line"` ／ `"bar"` |
| `plot_timeseries()` | `thresholds=` | `(値, ラベル, 色)` の 3 要素タプルリスト（例: `[(0.5, "警戒基準", "#dc2626")]`） |

### 10.7 外部出力 (`export`) の独自指定値

| 対象関数 | 引数／拡張子 | 適用可能な値 |
| :--- | :--- | :--- |
| `export_table()` | `path` の拡張子 | `.csv`（UTF-8 BOM 付き `utf-8-sig`）／ `.parquet`・`.pq`（任意依存 `pyarrow` / `fastparquet` が必要） |
| `export_netcdf()` | `complevel=` | `0`〜`9`（デフォルト `4`。`netCDF4` 未導入環境では `scipy` 非圧縮へフォールバック） |
| `export_geotiff()` | `crs=` | EPSG コード等の座標参照系文字列（デフォルト `"EPSG:4326"`、緯度は北→南の降順に自動整形） |
