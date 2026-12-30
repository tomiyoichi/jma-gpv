# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""気象庁 GPV データの外部フォーマット（NetCDF / CSV / Parquet / GeoTIFF）出力モジュール。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .exceptions import JmaDependencyError, JmaFormatError, JmaSpatialError
from .io import to_dataframe


def export_netcdf(
    ds: xr.Dataset | xr.DataArray,
    path: str | Path,
    *,
    complevel: int = 4,
) -> Path:
    """Dataset または DataArray を zlib 圧縮付き NetCDF ファイルへ書き出す。

    Args:
        ds (xr.Dataset | xr.DataArray): 書き出し対象の気象データ。
            DataArray の場合は単一変数の Dataset へ変換して出力する。
        path (str | Path): 出力先 NetCDF ファイルパス（親ディレクトリは自動作成）。
        complevel (int): zlib 圧縮レベル（1〜9、デフォルト 4）。数値が大きいほど高圧縮だが処理時間が増える。

    Returns:
        out_path (Path): 書き出しが完了した出力ファイルパス。

    Note:
        - NetCDF 属性として直接保存できない型（dict / list / tuple / bool）は文字列へ安全変換する。
        - netCDF4 エンジンが利用できない環境では、自動的に非圧縮の標準エンジン（scipy 等）へフォールバックする。
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # DataArray の場合は変数名（未設定時は "value"）を与えて Dataset 化する
    target = ds.to_dataset(name=ds.name or "value") if isinstance(ds, xr.DataArray) else ds

    # NetCDF 属性に dict / list / tuple / bool 等が含まれると書き出しエラーになるため文字列へ変換
    clean = target.copy()
    clean.attrs = {k: (str(v) if isinstance(v, (dict, list, tuple, bool)) else v) for k, v in clean.attrs.items()}
    for vname in clean.data_vars:
        clean[vname].attrs = {
            k: (str(v) if isinstance(v, (dict, list, tuple, bool)) else v) for k, v in clean[vname].attrs.items()
        }

    # 全データ変数に対して zlib 圧縮エンコーディングを指定
    encoding = {v: {"zlib": True, "complevel": complevel} for v in clean.data_vars}
    try:
        clean.to_netcdf(out_path, encoding=encoding)
    except Exception:
        # netCDF4 未導入環境やエンコーディング非対応時は非圧縮出力へフォールバック
        clean.to_netcdf(out_path)
    return out_path


def export_table(
    obj: xr.Dataset | xr.DataArray | pd.DataFrame,
    path: str | Path,
    *,
    drop_na: bool = True,
    tz: str | None = "Asia/Tokyo",
) -> Path:
    """出力ファイル拡張子（.csv / .parquet / .pq）に応じて表形式ファイルへ書き出す。

    Args:
        obj (xr.Dataset | xr.DataArray | pd.DataFrame): 書き出し対象データ。
            xarray オブジェクトの場合は内部で `to_dataframe()` を呼び出して変換する。
        path (str | Path): 出力先ファイルパス（`.csv`, `.parquet`, `.pq` のいずれか）。
        drop_na (bool): xarray 変換時に NaN を含む行を除外するか（デフォルト True）。
        tz (str | None): 時刻列のタイムゾーン変換先（デフォルト `"Asia/Tokyo"`、None で変換なし）。

    Returns:
        out_path (Path): 書き出しが完了した出力ファイルパス。

    Note:
        - CSV は Excel での文字化けを防ぐため BOM 付き UTF-8（`utf-8-sig`）で出力する。
        - Parquet 出力には任意依存の `pyarrow` または `fastparquet` が必要（未導入時は `JmaDependencyError`）。
        - 未対応の拡張子を指定した場合は `JmaFormatError` を送出する。
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # DataFrame 以外の入力（Dataset / DataArray）は統一表形式へ変換する
    df = obj if isinstance(obj, pd.DataFrame) else to_dataframe(obj, drop_na=drop_na, tz=tz)

    suffix = out_path.suffix.lower()
    if suffix == ".csv":
        # Excel で直接開いた際の日本語文字化け防止のため UTF-8 (BOM 付き) で保存
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
    elif suffix in (".parquet", ".pq"):
        try:
            df.to_parquet(out_path, index=False)
        except ImportError as exc:
            raise JmaDependencyError("Parquet 出力には pyarrow または fastparquet が必要です (`pip install pyarrow`)。") from exc
    else:
        raise JmaFormatError(f"未対応の表出力拡張子です: {suffix}（.csv または .parquet を指定してください）")
    return out_path


def export_geotiff(
    da: xr.DataArray,
    path: str | Path,
    *,
    crs: str = "EPSG:4326",
) -> Path:
    """2次元 DataArray (lat, lon) を DEFLATE 圧縮付き GeoTIFF へ書き出す。

    Args:
        da (xr.DataArray): 書き出し対象の格子データ（少なくとも `lat`, `lon` 次元を持つこと）。
        path (str | Path): 出力先 GeoTIFF ファイルパス（親ディレクトリは自動作成）。
        crs (str): 出力ラスタの座標参照系（デフォルト `"EPSG:4326"` / WGS84 経緯度）。

    Returns:
        out_path (Path): 書き出しが完了した GeoTIFF ファイルパス。

    Note:
        - `lat`, `lon` 以外の次元（`step`, `level`, `number` 等）が残っている場合は先頭インデックス（0番目）を自動抽出する。
        - 等間隔の正方・矩形経緯度格子を前提としてアフィン変換（`from_origin`）を構築するため、不等間隔格子には厳密対応しない。
        - 任意依存パッケージ `rasterio` が必要（未導入時は `JmaDependencyError`、`lat`/`lon` 欠如時は `JmaSpatialError`）。
    """
    if "lat" not in da.dims or "lon" not in da.dims:
        raise JmaSpatialError(f"GeoTIFF 出力には (lat, lon) 次元が必要です（dims={da.dims}）。")

    # 3次元以上の場合は (lat, lon) 以外の次元を先頭スライスへ縮約する
    arr = da
    for d in list(arr.dims):
        if d not in ("lat", "lon"):
            arr = arr.isel({d: 0})

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # rasterio を用いて軽量かつ GIS ソフト（QGIS 等）で即表示可能な形式で出力
    try:
        import rasterio
        from rasterio.transform import from_origin
    except ImportError as exc:
        raise JmaDependencyError("GeoTIFF 出力には rasterio が必要です (`pip install rasterio`)。") from exc

    lats = arr["lat"].values
    lons = arr["lon"].values
    vals = arr.transpose("lat", "lon").values.astype(np.float32)

    # GeoTIFF 規約（北→南の lat 降順）に合わせて、昇順配列の場合は上下反転する
    if lats[0] < lats[-1]:
        lats = lats[::-1]
        vals = vals[::-1, :]

    # 格子中心座標から左上隅（北西端）のピクセル境界を算出してアフィン変換を作成
    dx = float(abs(lons[1] - lons[0])) if len(lons) > 1 else 0.01
    dy = float(abs(lats[1] - lats[0])) if len(lats) > 1 else 0.01
    transform = from_origin(float(lons[0]) - dx / 2.0, float(lats[0]) + dy / 2.0, dx, dy)

    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=vals.shape[0],
        width=vals.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=np.nan,
        compress="deflate",
    ) as dst:
        dst.write(vals, 1)

    return out_path
