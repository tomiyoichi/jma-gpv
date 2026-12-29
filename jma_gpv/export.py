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
    """Dataset / DataArray を圧縮 NetCDF ファイルへ書き出す。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target = ds.to_dataset(name=ds.name or "value") if isinstance(ds, xr.DataArray) else ds

    # NetCDF 属性に dict 等が含まれる場合は文字列へ安全変換
    clean = target.copy()
    clean.attrs = {k: (str(v) if isinstance(v, (dict, list, tuple, bool)) else v) for k, v in clean.attrs.items()}
    for vname in clean.data_vars:
        clean[vname].attrs = {
            k: (str(v) if isinstance(v, (dict, list, tuple, bool)) else v) for k, v in clean[vname].attrs.items()
        }

    encoding = {v: {"zlib": True, "complevel": complevel} for v in clean.data_vars}
    try:
        clean.to_netcdf(out_path, encoding=encoding)
    except Exception:
        # netCDF4 未導入環境では scipy エンジン（非圧縮）へフォールバック
        clean.to_netcdf(out_path)
    return out_path


def export_table(
    obj: xr.Dataset | xr.DataArray | pd.DataFrame,
    path: str | Path,
    *,
    drop_na: bool = True,
    tz: str | None = "Asia/Tokyo",
) -> Path:
    """拡張子（.csv / .parquet）に応じて表形式ファイルへ書き出す。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = obj if isinstance(obj, pd.DataFrame) else to_dataframe(obj, drop_na=drop_na, tz=tz)

    suffix = out_path.suffix.lower()
    if suffix == ".csv":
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
    """2次元 DataArray (lat, lon) を GeoTIFF（QGIS 等で即表示可能）へ書き出す。"""
    if "lat" not in da.dims or "lon" not in da.dims:
        raise JmaSpatialError(f"GeoTIFF 出力には (lat, lon) 次元が必要です（dims={da.dims}）。")

    arr = da
    for d in list(arr.dims):
        if d not in ("lat", "lon"):
            arr = arr.isel({d: 0})

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # rasterio 優先で軽量出力
    try:
        import rasterio
        from rasterio.transform import from_origin
    except ImportError as exc:
        raise JmaDependencyError("GeoTIFF 出力には rasterio が必要です (`pip install rasterio`)。") from exc

    lats = arr["lat"].values
    lons = arr["lon"].values
    vals = arr.transpose("lat", "lon").values.astype(np.float32)

    # GeoTIFF は北→南（lat降順）で格納する
    if lats[0] < lats[-1]:
        lats = lats[::-1]
        vals = vals[::-1, :]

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
