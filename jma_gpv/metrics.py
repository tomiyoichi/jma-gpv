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
    """気温 DataArray を絶対温度 (K) から摂氏 (℃) へ変換する。

    Args:
        da (xr.DataArray): 気温データ配列。単位属性 ``attrs["units"]`` が
            ``"℃"`` / ``"degC"`` / ``"C"`` / ``"°C"`` の場合は変換をスキップする。

    Returns:
        out (xr.DataArray): 摂氏 (℃) に変換された DataArray。
            既に摂氏の場合は入力 ``da`` をそのまま返す。

    Note:
        - ``attrs["units"]`` が未設定または ``"K"`` 等の場合、無条件に ``273.15`` を減算する。
        - 元の属性を複製したうえで ``attrs["units"] = "℃"`` を設定する。
    """
    units = str(da.attrs.get("units", "")).strip()
    if units in ("℃", "degC", "C", "°C"):
        return da
    out = da - 273.15
    out.attrs = dict(da.attrs)
    out.attrs["units"] = "℃"
    return out


def to_hpa(da: xr.DataArray) -> xr.DataArray:
    """気圧 DataArray をパスカル (Pa) からヘクトパスカル (hPa) へ変換する。

    Args:
        da (xr.DataArray): 気圧データ配列。単位属性 ``attrs["units"]`` が
            大文字・小文字を問わず ``"hpa"`` の場合は変換をスキップする。

    Returns:
        out (xr.DataArray): ヘクトパスカル (hPa) に変換された DataArray。
            既に hPa の場合は入力 ``da`` をそのまま返す。

    Note:
        - ``attrs["units"]`` が ``"hpa"`` 以外の場合、無条件に ``100.0`` で除算する。
        - 元の属性を複製したうえで ``attrs["units"] = "hPa"`` を設定する。
    """
    units = str(da.attrs.get("units", "")).strip().lower()
    if units == "hpa":
        return da
    out = da / 100.0
    out.attrs = dict(da.attrs)
    out.attrs["units"] = "hPa"
    return out


def calc_wind(u: xr.DataArray, v: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
    """東西風・南北風成分から風速および気象風向を算出する。

    Args:
        u (xr.DataArray): 東西風成分 (m/s、東向きが正)。
        v (xr.DataArray): 南北風成分 (m/s、北向きが正)。

    Returns:
        tuple[xr.DataArray, xr.DataArray]: 以下の2要素タプル。
            - speed (xr.DataArray): 風速 (m/s)、名前 ``"wind_speed"``。
            - wdir (xr.DataArray): 気象風向 (度、0〜360°、北風=0°・東風=90°)、名前 ``"wind_dir"``。

    Note:
        - ``u`` と ``v`` の座標は ``xr.align(..., join="inner")`` で共通部分に揃えてから計算する。
        - 気象風向は「風が吹いてくる方向」を表すため、ベクトル反転 ``(-u, -v)`` に対して ``arctan2`` を適用している。
        - 無風 (``u=0, v=0``) では ``arctan2(0, 0) = 0.0`` となる。
    """
    # 座標の不一致によるブロードキャストずれを防ぐため共通格子で整列
    u_al, v_al = xr.align(u, v, join="inner")
    speed = np.hypot(u_al, v_al)
    speed.name = "wind_speed"
    speed.attrs = {"jma_name_ja": "風速", "units": "m/s", "recommended_cmap": "viridis"}

    # 気象風向（風が吹いてくる方向: 北=0°, 東=90°, 南=180°, 西=270°）
    wdir = (np.degrees(np.arctan2(-u_al, -v_al)) + 360.0) % 360.0
    wdir.name = "wind_dir"
    wdir.attrs = {"jma_name_ja": "風向", "units": "deg", "recommended_cmap": "twilight"}
    return speed, wdir


def calc_ept(
    temp_k: xr.DataArray,
    rh_pct: xr.DataArray,
    pressure_hpa: float | xr.DataArray,
) -> xr.DataArray:
    """気温・相対湿度・気圧から相当温位 (K) を Bolton (1980) の近似式で算出する。

    Args:
        temp_k (xr.DataArray): 気温データ配列 (K)。
        rh_pct (xr.DataArray): 相対湿度データ配列 (%)。
        pressure_hpa (float | xr.DataArray): 気圧 (hPa)。単一等圧面の場合はスカラー値、
            多次元気圧場の場合は DataArray を指定する。

    Returns:
        out (xr.DataArray): 相当温位 (K、float32)、名前 ``"ept"``。

    Note:
        - ``temp_k`` と ``rh_pct`` は内部結合で座標整列し、``pressure_hpa`` が DataArray の場合はブロードキャストする。
        - 相対湿度が非有限値または 0 以下の格子点は NaN 扱いとし、100% 超の過飽和値は 100% にクリップする。
        - 混合比計算時のゼロ割・負分母を避けるため、乾燥空気分圧 ``p - e`` は最小 ``1.0`` hPa で下限クリップする。
        - 入力気温は Kelvin (K) 前提であり、摂氏 (℃) をそのまま渡すと誤った結果となる。
    """
    t_al, r_al = xr.align(temp_k, rh_pct, join="inner")
    if isinstance(pressure_hpa, xr.DataArray):
        p_al, t_al, r_al = xr.broadcast(pressure_hpa, t_al, r_al)
        p_vals = p_al.values.astype(np.float64)
    else:
        p_vals = np.full(t_al.shape, float(pressure_hpa), dtype=np.float64)

    t_vals = t_al.values.astype(np.float64)
    r_raw = r_al.values.astype(np.float64)
    # 対数計算エラー防止のため RH<=0 や非有限値を NaN とし、100%超は上限クリップ
    rh = np.where((~np.isfinite(r_raw)) | (r_raw <= 0.0), np.nan, np.minimum(r_raw, 100.0))

    # Bolton (1980) による飽和水蒸気圧 es・水蒸気圧 e・混合比 w・持ち上げ凝結温度 tl・相当温位 theta_e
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
    """積算降水量から指定時間次元に沿った時間あたりの降水強度 (mm/h) へ差分変換する。

    Args:
        da (xr.DataArray): 積算降水量データ配列 (mm)。
        dim (str): 差分を取る時間軸の次元名（既定: ``"step"``）。

    Returns:
        rate (xr.DataArray): 降水強度 (mm/h) の DataArray。指定次元長は入力より 1 少なくなる。

    Note:
        - ``dim`` が ``da.dims`` に存在しない場合は ``JmaSpatialError`` を送出する。
        - 座標が ``timedelta64`` または ``datetime64`` 型の場合は秒差分を 3600 で割って時間 (h) に換算し、
          それ以外の数値座標はそのまま時間単位として扱う。
        - 数値誤差やリセットによる負の差分は ``clip(min=0.0)`` で 0 に丸める。
        - 座標間隔が 0 のゼロ割を避けるため、時間差 ``dt_h`` は最小 ``1e-6`` で下限クリップする。
    """
    if dim not in da.dims:
        raise JmaSpatialError(f"指定次元 '{dim}' が DataArray に存在しません（dims={da.dims}）。")
    diff = da.diff(dim=dim)
    coord = da.coords[dim].values
    # 座標の型に応じて時間間隔（時間単位）を算出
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
    """NaN を含む多次元配列に対して指定軸の分位点をベクトル化ソートで高速算出する。

    Args:
        da (xr.DataArray): 入力データ配列。
        member_dim (str): 分位点を集計する次元名（アンサンブルメンバー次元など）。
        quantiles (Sequence[float]): 算出する分位点（0.0〜1.0 の範囲、例: ``(0.1, 0.5, 0.9)``）。

    Returns:
        out (dict[str, xr.DataArray]): ``"q10"``, ``"q50"`` などのキーと、
            ``member_dim`` を除いた各分位点 DataArray の辞書。

    Note:
        - NumPy 標準の ``np.nanquantile`` が NaN を含む多次元配列で Python ループにフォールバックし
          低速化する問題を回避するため、1回の ``np.sort`` と線形補間で全格子を一括計算する。
        - 全メンバーが NaN の格子点では NaN を返す。
        - 分位点キー名は ``f"q{int(round(q * 100)):02d}"`` 形式で生成されるため、
          パーセント整数値が重複する分位点（例: 0.101 と 0.102）を渡すと後勝ちで上書きされる。
    """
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
        # 連続線形補間位置 (lo, hi, frac) を全列まとめて算出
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
    """アンサンブル次元に沿って平均・標準偏差・最小・最大・分位点を一括算出する。

    Args:
        da (xr.DataArray): アンサンブルメンバー次元を含むデータ配列。
        member_dim (str): アンサンブルメンバー次元名（既定: ``"number"``）。
        quantiles (Sequence[float]): 算出する分位点リスト（既定: ``(0.1, 0.5, 0.9)``）。

    Returns:
        ds (xr.Dataset): ``mean``, ``std``, ``min``, ``max`` および ``q10`` 等の分位点変数を
            格納した Dataset。各変数に元データの ``units`` 属性を引き継ぐ。

    Note:
        - ``member_dim`` が存在しない場合は ``JmaSpatialError`` を送出する。
        - 全メンバーが NaN の領域（海洋・領域外など）で発生する NumPy の ``RuntimeWarning`` は内部で抑制する。
        - 標準偏差 ``std`` は xarray 既定（母標準偏差 ``ddof=0``）で算出される。
    """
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
    """アンサンブルの閾値超過確率 (0..1) と Wilson 信頼区間を算出する。

    Args:
        da (xr.DataArray): アンサンブルメンバー次元を含むデータ配列。
        threshold (float): 超過判定の閾値（``da >= threshold`` を超過とみなす）。
        member_dim (str): アンサンブルメンバー次元名（既定: ``"number"``）。
        z_score (float): 信頼区間の標準正規分位点（既定: ``1.959964`` ＝両側 95% 信頼区間）。

    Returns:
        xr.Dataset: 以下の変数を含む Dataset。
            - ``prob``: 超過確率 (0〜1)。
            - ``ci_low``: Wilson 信頼区間下限 (0〜1)。
            - ``ci_high``: Wilson 信頼区間上限 (0〜1)。
            - ``n_exceed``: 閾値以上となった有効メンバー数 (int32)。
            - ``n_valid``: 非 NaN の有効メンバー数 (int32)。

    Note:
        - ``member_dim`` が存在しない場合は ``JmaSpatialError`` を送出する。
        - 有効メンバー数 ``n_valid == 0`` の格子点では ``prob``, ``ci_low``, ``ci_high`` は NaN となる。
        - 二項比率の信頼区間には極端な確率（0 や 1 付近）でも区間が破綻しにくい Wilson スコア区間を使用している。
    """
    if member_dim not in da.dims:
        raise JmaSpatialError(f"アンサンブル次元 '{member_dim}' が存在しません（dims={da.dims}）。")
    valid = xr.ufuncs.isfinite(da) if hasattr(xr, "ufuncs") else np.isfinite(da)
    n_valid = valid.sum(dim=member_dim).astype(np.float64)
    n_exceed = ((da >= threshold) & valid).sum(dim=member_dim).astype(np.float64)

    # ゼロ割回避のため有効メンバー数 0 の格子は NaN 化してから Wilson 信頼区間を算出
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
