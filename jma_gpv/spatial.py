# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""気象庁 GPV 空間抽出・地点抽出・領域統計・JIS 地域メッシュ変換モジュール。"""

from __future__ import annotations

from typing import Literal, TypeVar

import numpy as np
import pandas as pd
import xarray as xr

from .exceptions import JmaSpatialError
from .types import BBOX_PRESETS, BBox

T = TypeVar("T", xr.Dataset, xr.DataArray, pd.DataFrame)


def resolve_bbox(bbox: BBox | str) -> BBox:
    """プリセット名または 4 要素タプルを (lon_min, lon_max, lat_min, lat_max) へ解決する。"""
    if isinstance(bbox, str):
        key = bbox.upper()
        if key not in BBOX_PRESETS:
            raise JmaSpatialError(f"未定義の領域プリセットです: {bbox}（利用可能: {list(BBOX_PRESETS)}）")
        return BBOX_PRESETS[key]
    if len(bbox) != 4:
        raise JmaSpatialError(f"bbox は (lon_min, lon_max, lat_min, lat_max) の4要素で指定してください: {bbox}")
    return (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))


def _normalize_lon_bounds(lon_min: float, lon_max: float, data_lons: np.ndarray) -> tuple[float, float]:
    """データの経度系（0..360 vs -180..180）に合わせて矩形の経度範囲を調整する。"""
    if data_lons.size == 0:
        return lon_min, lon_max
    if float(np.nanmax(data_lons)) > 180.0:
        if lon_min < 0.0:
            lon_min = lon_min % 360.0
        if lon_max < 0.0:
            lon_max = lon_max % 360.0
    return lon_min, lon_max


def subset_bbox(obj: T, bbox: BBox | str) -> T:
    """Dataset / DataArray / DataFrame から指定矩形エリア（またはプリセット名）を切り出す。"""
    lon_min, lon_max, lat_min, lat_max = resolve_bbox(bbox)

    if isinstance(obj, pd.DataFrame):
        if "lat" not in obj.columns or "lon" not in obj.columns:
            raise JmaSpatialError("DataFrame に 'lat' または 'lon' 列が存在しません。")
        lon_min, lon_max = _normalize_lon_bounds(lon_min, lon_max, obj["lon"].to_numpy())
        mask = (
            (obj["lat"] >= lat_min)
            & (obj["lat"] <= lat_max)
            & (obj["lon"] >= lon_min)
            & (obj["lon"] <= lon_max)
        )
        sub_df = obj.loc[mask].reset_index(drop=True)
        if sub_df.empty:
            raise JmaSpatialError(f"指定矩形 {bbox} に含まれるレコードがありません。")
        return sub_df  # type: ignore[return-value]

    if "lat" not in obj.coords or "lon" not in obj.coords:
        raise JmaSpatialError("xarray オブジェクトに 'lat' または 'lon' 座標が存在しません。")

    lon_min, lon_max = _normalize_lon_bounds(lon_min, lon_max, obj["lon"].values)
    lat_slice = slice(lat_min, lat_max) if float(obj["lat"][0]) <= float(obj["lat"][-1]) else slice(lat_max, lat_min)
    lon_slice = slice(lon_min, lon_max) if float(obj["lon"][0]) <= float(obj["lon"][-1]) else slice(lon_max, lon_min)
    sub = obj.sel(lat=lat_slice, lon=lon_slice)
    if sub.sizes.get("lat", 0) == 0 or sub.sizes.get("lon", 0) == 0:
        raise JmaSpatialError(f"指定矩形 {bbox} に含まれる格子点がありません。")
    return sub  # type: ignore[return-value]


def _haversine_km(lat1: float | np.ndarray, lon1: float | np.ndarray, lat2: float | np.ndarray, lon2: float | np.ndarray) -> np.ndarray:
    """2点間の大円距離（km）を算出する。"""
    r = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def extract_point(
    obj: xr.Dataset | xr.DataArray,
    lat: float,
    lon: float,
    *,
    method: Literal["nearest", "linear"] = "nearest",
    skip_nan: bool = True,
    max_dist_km: float = 25.0,
) -> xr.Dataset | xr.DataArray:
    """指定した緯度・経度における値（または時系列・鉛直プロファイル）を抽出する。

    skip_nan=True の場合、最寄り格子が全て欠測（沿岸・海洋データ等）なら
    max_dist_km 以内の最寄り有効格子点を自動探索する。
    """
    if "lat" not in obj.coords or "lon" not in obj.coords:
        raise JmaSpatialError("xarray オブジェクトに 'lat' または 'lon' 座標が存在しません。")

    lons = obj["lon"].values
    lats = obj["lat"].values
    target_lon = lon % 360.0 if (float(np.nanmax(lons)) > 180.0 and lon < 0.0) else lon

    if method == "linear":
        pt = obj.interp(lat=lat, lon=target_lon, method="linear")
        pt.attrs = dict(obj.attrs)
        pt.attrs["requested_lat"] = float(lat)
        pt.attrs["requested_lon"] = float(lon)
        return pt

    # 最寄り格子を探索
    pt = obj.sel(lat=lat, lon=target_lon, method="nearest")
    sel_lat = float(pt["lat"].values)
    sel_lon = float(pt["lon"].values)
    dist_km = float(_haversine_km(lat, target_lon, sel_lat, sel_lon))

    # 全欠測チェック
    def _is_all_nan(x: xr.Dataset | xr.DataArray) -> bool:
        if isinstance(x, xr.DataArray):
            return not bool(np.isfinite(x.values).any())
        return not any(bool(np.isfinite(da.values).any()) for da in x.data_vars.values())

    if skip_nan and _is_all_nan(pt):
        # 探索範囲（緯度経度ウィンドウ）を絞ってから有効格子点までの距離を計算
        deg_pad = max(max_dist_km / 80.0, 0.25)
        win = obj.sel(
            lat=slice(lat - deg_pad, lat + deg_pad),
            lon=slice(target_lon - deg_pad, target_lon + deg_pad),
        )
        if win.sizes.get("lat", 0) == 0 or win.sizes.get("lon", 0) == 0:
            raise JmaSpatialError(f"指定地点 ({lat:.3f}, {lon:.3f}) 周辺に格子点がありません。")

        ref_da = win if isinstance(win, xr.DataArray) else next(iter(win.data_vars.values()))
        non_spatial = [d for d in ref_da.dims if d not in ("lat", "lon")]
        valid_2d = np.isfinite(ref_da).any(dim=non_spatial).values if non_spatial else np.isfinite(ref_da.values)

        if not valid_2d.any():
            raise JmaSpatialError(f"指定地点 ({lat:.3f}, {lon:.3f}) の {max_dist_km} km 以内に有効格子点がありません。")

        w_lon2d, w_lat2d = np.meshgrid(win["lon"].values, win["lat"].values)
        dists = _haversine_km(lat, target_lon, w_lat2d, w_lon2d)
        dists_valid = np.where(valid_2d, dists, np.inf)
        flat_idx = int(np.argmin(dists_valid))
        min_dist = float(dists_valid.flat[flat_idx])
        if not np.isfinite(min_dist) or min_dist > max_dist_km:
            raise JmaSpatialError(
                f"指定地点 ({lat:.3f}, {lon:.3f}) から {max_dist_km} km 以内に有効格子点が見つかりません（最寄り: {min_dist:.1f} km）。"
            )
        iy, ix = np.unravel_index(flat_idx, valid_2d.shape)
        pt = win.isel(lat=int(iy), lon=int(ix))
        sel_lat = float(pt["lat"].values)
        sel_lon = float(pt["lon"].values)
        dist_km = min_dist

    pt.attrs = dict(obj.attrs)
    pt.attrs["requested_lat"] = float(lat)
    pt.attrs["requested_lon"] = float(lon)
    pt.attrs["extracted_lat"] = sel_lat
    pt.attrs["extracted_lon"] = sel_lon
    pt.attrs["distance_km"] = round(dist_km, 3)
    return pt


def region_stats(
    da: xr.DataArray,
    bbox: BBox | str | None = None,
    *,
    area_weighted: bool = True,
    percentiles: tuple[float, ...] = (10.0, 50.0, 90.0),
) -> pd.DataFrame:
    """矩形領域内の統計量（平均・標準偏差・最小・最大・分位点・有効格子数）を時刻・ステップごとに算出する。"""
    sub = subset_bbox(da, bbox) if bbox is not None else da
    spatial_dims = [d for d in ("lat", "lon") if d in sub.dims]
    if not spatial_dims:
        raise JmaSpatialError("空間次元 ('lat', 'lon') が含まれていません。")

    iter_dims = [d for d in sub.dims if d not in ("lat", "lon")]
    lats = sub["lat"].values if "lat" in sub.coords else None
    cos_w = np.cos(np.radians(lats)) if (area_weighted and lats is not None and lats.ndim == 1) else None

    def _calc_one(arr_2d: np.ndarray) -> dict[str, float]:
        mask = np.isfinite(arr_2d)
        valid = arr_2d[mask]
        if valid.size == 0:
            row = {"mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan, "valid_count": 0}
            for p in percentiles:
                row[f"p{int(p)}"] = np.nan
            return row
        if cos_w is not None and arr_2d.ndim == 2 and arr_2d.shape[0] == cos_w.size:
            w2d = np.broadcast_to(cos_w[:, None], arr_2d.shape)
            mean_val = float(np.sum(arr_2d[mask] * w2d[mask]) / np.sum(w2d[mask]))
        else:
            mean_val = float(np.mean(valid))
        row = {
            "mean": mean_val,
            "std": float(np.std(valid)),
            "min": float(np.min(valid)),
            "max": float(np.max(valid)),
            "valid_count": int(valid.size),
        }
        for p in percentiles:
            row[f"p{int(p)}"] = float(np.percentile(valid, p))
        return row

    if not iter_dims:
        rec = _calc_one(sub.values)
        if "valid_time" in sub.coords:
            rec["valid_time"] = pd.to_datetime(sub.coords["valid_time"].values)
        return pd.DataFrame([rec])

    # 主な反復軸（step / valid_time / time 等）で集計
    rows: list[dict[str, object]] = []
    stacked = sub.stack(_idx=iter_dims)
    for i in range(stacked.sizes["_idx"]):
        sl = stacked.isel(_idx=i)
        rec: dict[str, object] = {}
        for d in iter_dims:
            rec[d] = sl.coords[d].values.item() if sl.coords[d].ndim == 0 else sl.coords[d].values
        if "valid_time" in sl.coords and "valid_time" not in rec:
            rec["valid_time"] = pd.to_datetime(sl.coords["valid_time"].values)
        rec.update(_calc_one(sl.values))
        rows.append(rec)
    return pd.DataFrame(rows)


def mesh_to_latlon(
    mesh_code: str | int | np.ndarray | pd.Series,
    *,
    pos: Literal["center", "sw", "ne"] = "center",
) -> tuple[np.ndarray, np.ndarray]:
    """JIS X 0410 地域メッシュコード（4桁:1次 / 6桁:2次 / 8桁:3次）を緯度・経度（度）へ変換する。"""
    codes = np.asarray(mesh_code, dtype=str)
    scalar = codes.ndim == 0
    flat = np.atleast_1d(codes)
    offset = 0.5 if pos == "center" else (0.0 if pos == "sw" else 1.0)

    lats = np.empty(flat.size, dtype=np.float64)
    lons = np.empty(flat.size, dtype=np.float64)
    for i, c in enumerate(flat):
        s = c.strip()
        if len(s) not in (4, 6, 8) or not s.isdigit():
            raise JmaSpatialError(f"JIS メッシュコードは4/6/8桁の数字で指定してください: {c}")
        p = int(s[0:2])
        u = int(s[2:4])
        if len(s) == 4:
            lats[i] = (p + offset) / 1.5
            lons[i] = (u + 100) + offset
        elif len(s) == 6:
            q, v = int(s[4]), int(s[5])
            lats[i] = p / 1.5 + (q + offset) * (5.0 / 60.0)
            lons[i] = (u + 100) + (v + offset) * (7.5 / 60.0)
        else:
            q, v, r, w = int(s[4]), int(s[5]), int(s[6]), int(s[7])
            lats[i] = p / 1.5 + q * (5.0 / 60.0) + (r + offset) * (30.0 / 3600.0)
            lons[i] = (u + 100) + v * (7.5 / 60.0) + (w + offset) * (45.0 / 3600.0)

    if scalar:
        return float(lats[0]), float(lons[0])  # type: ignore[return-value]
    return lats.reshape(codes.shape), lons.reshape(codes.shape)


def latlon_to_mesh(
    lat: float | np.ndarray,
    lon: float | np.ndarray,
    *,
    level: Literal[1, 2, 3] = 3,
) -> str | np.ndarray:
    """緯度・経度（度）から JIS X 0410 地域メッシュコード（1次/2次/3次）を算出する。"""
    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)
    scalar = lat_arr.ndim == 0 and lon_arr.ndim == 0
    la, lo = np.broadcast_arrays(np.atleast_1d(lat_arr), np.atleast_1d(lon_arr))

    p = np.floor(la * 1.5).astype(np.int64)
    u = np.floor(lo - 100.0).astype(np.int64)
    rem_lat1 = la * 60.0 - p * 40.0
    rem_lon1 = (lo - 100.0 - u) * 60.0
    q = np.floor(rem_lat1 / 5.0).astype(np.int64)
    v = np.floor(rem_lon1 / 7.5).astype(np.int64)
    r = np.floor((rem_lat1 - q * 5.0) / 0.5).astype(np.int64)
    w = np.floor((rem_lon1 - v * 7.5) / 0.75).astype(np.int64)

    if level == 1:
        out = np.array([f"{pi:02d}{ui:02d}" for pi, ui in zip(p.flat, u.flat)], dtype=object)
    elif level == 2:
        out = np.array([f"{pi:02d}{ui:02d}{qi}{vi}" for pi, ui, qi, vi in zip(p.flat, u.flat, q.flat, v.flat)], dtype=object)
    else:
        out = np.array(
            [f"{pi:02d}{ui:02d}{qi}{vi}{ri}{wi}" for pi, ui, qi, vi, ri, wi in zip(p.flat, u.flat, q.flat, v.flat, r.flat, w.flat)],
            dtype=object,
        )

    if scalar:
        return str(out[0])
    return out.reshape(la.shape)
