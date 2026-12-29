# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""気象物理量の派生計算・単位換算・アンサンブル統計モジュール。"""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import xarray as xr

from .exceptions import JmaSpatialError


def to_celsius(da: xr.DataArray) -> xr.DataArray:
    """気温 DataArray を Kelvin から摂氏 (℃) へ変換する（既に ℃ の場合はそのまま返す）。"""
    units = str(da.attrs.get("units", "")).strip()
    if units in ("℃", "degC", "C", "°C"):
        return da
    out = da - 273.15
    out.attrs = dict(da.attrs)
    out.attrs["units"] = "℃"
    return out


def to_hpa(da: xr.DataArray) -> xr.DataArray:
    """気圧 DataArray を Pa から hPa へ変換する（既に hPa の場合はそのまま返す）。"""
    units = str(da.attrs.get("units", "")).strip().lower()
    if units == "hpa":
        return da
    out = da / 100.0
    out.attrs = dict(da.attrs)
    out.attrs["units"] = "hPa"
    return out


def calc_wind(u: xr.DataArray, v: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
    """東西風 u・南北風 v (m/s) から風速 (m/s) と気象風向 (度: 北風=0°, 東風=90°) を算出する。"""
    u_al, v_al = xr.align(u, v, join="inner")
    speed = np.hypot(u_al, v_al)
    speed.name = "wind_speed"
    speed.attrs = {"jma_name_ja": "風速", "units": "m/s", "recommended_cmap": "viridis"}

    # 気象風向（風が吹いてくる方向）
    wdir = (np.degrees(np.arctan2(-u_al, -v_al)) + 360.0) % 360.0
    wdir.name = "wind_dir"
    wdir.attrs = {"jma_name_ja": "風向", "units": "deg", "recommended_cmap": "twilight"}
    return speed, wdir


def calc_ept(
    temp_k: xr.DataArray,
    rh_pct: xr.DataArray,
    pressure_hpa: float | xr.DataArray,
) -> xr.DataArray:
    """気温 (K)・相対湿度 (%)・気圧 (hPa) から相当温位 (K) を算出する（Bolton 近似式）。"""
    t_al, r_al = xr.align(temp_k, rh_pct, join="inner")
    if isinstance(pressure_hpa, xr.DataArray):
        p_al, t_al, r_al = xr.broadcast(pressure_hpa, t_al, r_al)
        p_vals = p_al.values.astype(np.float64)
    else:
        p_vals = np.full(t_al.shape, float(pressure_hpa), dtype=np.float64)

    t_vals = t_al.values.astype(np.float64)
    r_raw = r_al.values.astype(np.float64)
    rh = np.where((~np.isfinite(r_raw)) | (r_raw <= 0.0), np.nan, np.minimum(r_raw, 100.0))

    t_c = t_vals - 273.15
    es = 6.112 * np.exp((17.67 * t_c) / (t_c + 243.5))
    e = es * (rh / 100.0)
    w = 0.622 * e / np.maximum(p_vals - e, 1.0)
    tl = (1.0 / ((1.0 / (t_vals - 55.0)) - (np.log(rh / 100.0) / 2840.0))) + 55.0
    theta_e = t_vals * ((1000.0 / p_vals) ** (0.2854 * (1.0 - 0.28 * w))) * np.exp(
        ((3.376 / tl) - 0.00254) * (1000.0 * w) * (1.0 + 0.81 * w)
    )

    out = xr.DataArray(
        theta_e.astype(np.float32),
        coords=t_al.coords,
        dims=t_al.dims,
        name="ept",
        attrs={"jma_name_ja": "相当温位", "units": "K", "recommended_cmap": "turbo"},
    )
    return out


def accum_to_rate(da: xr.DataArray, *, dim: str = "step") -> xr.DataArray:
    """積算降水量から時間間隔あたりの降水強度 (mm/h) へ差分変換する。"""
    if dim not in da.dims:
        raise JmaSpatialError(f"指定次元 '{dim}' が DataArray に存在しません（dims={da.dims}）。")
    diff = da.diff(dim=dim)
    coord = da.coords[dim].values
    if np.issubdtype(coord.dtype, np.timedelta64):
        dt_h = np.diff(coord).astype("timedelta64[s]").astype(np.float64) / 3600.0
    elif np.issubdtype(coord.dtype, np.datetime64):
        dt_h = np.diff(coord).astype("timedelta64[s]").astype(np.float64) / 3600.0
    else:
        dt_h = np.diff(coord.astype(np.float64))
    dt_da = xr.DataArray(np.maximum(dt_h, 1e-6), coords={dim: diff.coords[dim]}, dims=(dim,))
    rate = (diff / dt_da).clip(min=0.0)
    rate.name = f"{da.name or 'tp'}_rate"
    rate.attrs = dict(da.attrs)
    rate.attrs["jma_name_ja"] = "降水強度"
    rate.attrs["units"] = "mm/h"
    rate.attrs["recommended_cmap"] = "jma_rain"
    return rate


def _fast_nanquantiles(
    da: xr.DataArray,
    member_dim: str,
    quantiles: Sequence[float],
) -> dict[str, xr.DataArray]:
    """NaN を含む多次元配列でも NumPy の非ベクトル化ループを避けて高速に分位点を算出する。"""
    if not quantiles:
        return {}

    axis = da.get_axis_num(member_dim)
    arr = np.moveaxis(np.asarray(da.values, dtype=np.float64), axis, 0)
    other_dims = tuple(d for d in da.dims if d != member_dim)
    other_shape = arr.shape[1:]
    other_coords = {k: v for k, v in da.coords.items() if member_dim not in v.dims}

    m = arr.shape[0]
    n_cols = int(np.prod(other_shape)) if other_shape else 1
    out: dict[str, xr.DataArray] = {}

    if m == 0 or n_cols == 0:
        for q in quantiles:
            q_key = f"q{int(round(q * 100)):02d}"
            out[q_key] = xr.DataArray(np.full(other_shape, np.nan, dtype=np.float64), coords=other_coords, dims=other_dims)
        return out

    # np.sort は NaN を各列の末尾へ集めるため、非NaN個数 counts で各分位点位置を直接参照できる
    sorted_2d = np.sort(arr.reshape(m, n_cols), axis=0)
    counts = np.sum(~np.isnan(sorted_2d), axis=0)
    valid_mask = counts > 0
    max_idx = np.maximum(counts - 1, 0)
    cols = np.arange(n_cols)

    for q in quantiles:
        q_key = f"q{int(round(q * 100)):02d}"
        pos = float(q) * max_idx
        lo = np.floor(pos).astype(np.intp)
        hi = np.ceil(pos).astype(np.intp)
        frac = pos - lo
        v_lo = sorted_2d[lo, cols]
        v_hi = sorted_2d[hi, cols]
        res = np.where(valid_mask, v_lo + frac * (v_hi - v_lo), np.nan)
        out[q_key] = xr.DataArray(res.reshape(other_shape), coords=other_coords, dims=other_dims)

    return out


def ensemble_stats(
    da: xr.DataArray,
    *,
    member_dim: str = "number",
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
) -> xr.Dataset:
    """アンサンブル次元に沿って平均・標準偏差・最小・最大・分位点を一括算出する。"""
    if member_dim not in da.dims:
        raise JmaSpatialError(f"アンサンブル次元 '{member_dim}' が存在しません（dims={da.dims}）。")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0", category=RuntimeWarning)
        vars_dict: dict[str, xr.DataArray] = {
            "mean": da.mean(dim=member_dim, skipna=True),
            "std": da.std(dim=member_dim, skipna=True),
            "min": da.min(dim=member_dim, skipna=True),
            "max": da.max(dim=member_dim, skipna=True),
        }
    vars_dict.update(_fast_nanquantiles(da, member_dim, quantiles))

    ds = xr.Dataset(vars_dict, attrs=dict(da.attrs))
    for v in ds.data_vars.values():
        v.attrs["units"] = da.attrs.get("units", "")
    return ds


def exceedance_prob(
    da: xr.DataArray,
    threshold: float,
    *,
    member_dim: str = "number",
    z_score: float = 1.959964,
) -> xr.Dataset:
    """アンサンブルの閾値超過確率 (0..1) と Wilson 95% 信頼区間 (ci_low, ci_high) を算出する。"""
    if member_dim not in da.dims:
        raise JmaSpatialError(f"アンサンブル次元 '{member_dim}' が存在しません（dims={da.dims}）。")
    valid = xr.ufuncs.isfinite(da) if hasattr(xr, "ufuncs") else np.isfinite(da)
    n_valid = valid.sum(dim=member_dim).astype(np.float64)
    n_exceed = ((da >= threshold) & valid).sum(dim=member_dim).astype(np.float64)

    n_safe = xr.where(n_valid > 0, n_valid, np.nan)
    p_hat = n_exceed / n_safe
    z2 = z_score**2
    denom = 1.0 + z2 / n_safe
    center = (p_hat + z2 / (2.0 * n_safe)) / denom
    half = (z_score * np.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n_safe)) / n_safe)) / denom

    ci_low = (center - half).clip(min=0.0, max=1.0)
    ci_high = (center + half).clip(min=0.0, max=1.0)

    return xr.Dataset(
        {
            "prob": p_hat.assign_attrs({"jma_name_ja": "超過確率", "units": "1"}),
            "ci_low": ci_low.assign_attrs({"jma_name_ja": "超過確率95%CI下限", "units": "1"}),
            "ci_high": ci_high.assign_attrs({"jma_name_ja": "超過確率95%CI上限", "units": "1"}),
            "n_exceed": n_exceed.astype(np.int32),
            "n_valid": n_valid.astype(np.int32),
        },
        attrs={"threshold": float(threshold), "source_var": str(da.name or "")},
    )
