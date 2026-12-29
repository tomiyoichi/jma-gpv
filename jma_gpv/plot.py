# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""気象庁 GPV 地図重畳・時系列・アンサンブル可視化モジュール。"""

from __future__ import annotations

import platform
import warnings
from pathlib import Path
from typing import Any, Literal

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure

from .exceptions import JmaSpatialError
from .registry import resolve_param_by_short_name
from .spatial import extract_point, region_stats, resolve_bbox, subset_bbox
from .types import BBox

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    HAS_CARTOPY = True
except ImportError:
    ccrs = None  # type: ignore[assignment]
    cfeature = None  # type: ignore[assignment]
    HAS_CARTOPY = False

COASTLINE_RESOLUTION = "50m"

# Cartopy 未導入環境向け内蔵東アジア海岸線ポリゴン（Natural Earth 110m 由来）
_EMBEDDED_EAST_ASIA_LAND: list[list[list[float]]] = [
    [[121.32, 18.5], [121.94, 18.22], [122.25, 18.48], [122.34, 18.22], [122.25, 18.0], [120.53, 18.0], [120.72, 18.51], [121.32, 18.5]],
    [[120.69, 24.54], [121.5, 25.3], [121.95, 25.0], [121.78, 24.39], [121.18, 22.79], [120.75, 21.97], [120.22, 22.81], [120.11, 23.56], [120.69, 24.54]],
    [[134.64, 34.15], [134.77, 33.81], [134.2, 33.2], [133.79, 33.52], [133.28, 33.29], [133.01, 32.7], [132.36, 32.99], [132.37, 33.46], [132.92, 34.06], [133.49, 33.94], [133.9, 34.36], [134.64, 34.15]],
    [[140.25, 35.14], [138.98, 34.67], [137.22, 34.61], [135.79, 33.46], [135.12, 33.85], [135.08, 34.6], [133.34, 34.38], [132.16, 33.9], [130.99, 33.89], [132.0, 33.15], [131.33, 31.45], [130.69, 31.03], [130.2, 31.42], [130.45, 32.32], [129.81, 32.61], [129.41, 33.3], [130.35, 33.6], [130.88, 34.23], [131.88, 34.75], [132.62, 35.43], [134.61, 35.73], [135.68, 35.53], [136.72, 37.3], [137.39, 36.83], [138.86, 37.83], [139.43, 38.22], [140.05, 39.44], [139.88, 40.56], [140.31, 41.2], [141.37, 41.38], [141.91, 39.99], [141.88, 39.18], [140.96, 38.17], [140.98, 37.14], [140.6, 36.34], [140.77, 35.84], [140.25, 35.14]],
    [[141.61, 42.68], [141.07, 41.58], [139.96, 41.57], [139.82, 42.56], [140.31, 43.33], [141.38, 43.39], [141.67, 44.77], [141.97, 45.55], [143.14, 44.51], [143.91, 44.17], [144.61, 43.96], [145.32, 44.38], [145.54, 43.26], [144.06, 42.99], [143.18, 42.0], [141.61, 42.68]],
    [[127.65, 26.08], [127.85, 26.15], [128.05, 26.45], [128.3, 26.75], [128.25, 26.87], [128.05, 26.7], [127.85, 26.65], [127.75, 26.4], [127.65, 26.2], [127.65, 26.08]],
]


def setup_japanese_font() -> None:
    """OS 環境に応じた日本語フォントとマイナス記号設定を適用する。"""
    system = platform.system()
    if system == "Windows":
        plt.rcParams["font.sans-serif"] = ["Meiryo", "MS Gothic", "Yu Gothic", "Hiragino Sans"]
    elif system == "Darwin":
        plt.rcParams["font.sans-serif"] = ["Hiragino Sans", "HiraginoSans-W4"]
    else:
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "IPAGothic", "VL Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


setup_japanese_font()


def get_jma_precipitation_cmap(min_threshold: float = 0.5):
    """気象庁配色指針（令和2年7月改訂）に基づく8段階降水強度カラーマップを返す。"""
    bounds = [min_threshold, 1.0, 5.0, 10.0, 20.0, 30.0, 50.0, 80.0]
    colors_7 = ["#f2f2ff", "#a0d2ff", "#218cff", "#0041ff", "#faf500", "#ff9900", "#ff2800"]
    cmap = ListedColormap(colors_7).with_extremes(under=(0.0, 0.0, 0.0, 0.0), over="#b40068")
    norm = BoundaryNorm(bounds, cmap.N)
    return cmap, norm, bounds


def get_jma_kikikuru_cmap():
    """気象庁キキクル（危険度分布）の5段階カラーマップを返す。"""
    bounds = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    colors = ["#e0e0e0", "#f2e700", "#ff2800", "#aa00aa", "#0c000c"]
    cmap = ListedColormap(colors).with_extremes(under=(0.0, 0.0, 0.0, 0.0))
    norm = BoundaryNorm(bounds, cmap.N)
    return cmap, norm, [1, 2, 3, 4, 5]


def get_jma_weather_category_cmap():
    """気象庁ガイダンス天気カテゴリ（JMA4.9: 1=晴, 2=曇, 3=雨, 4=雨/雪, 5=雪）カラーマップを返す。"""
    bounds = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    colors = ["#ff9f1c", "#adb5bd", "#218cff", "#7b2cbf", "#caf0f8"]
    cmap = ListedColormap(colors).with_extremes(under=(0.0, 0.0, 0.0, 0.0), over=(0.0, 0.0, 0.0, 0.0))
    norm = BoundaryNorm(bounds, cmap.N)
    return cmap, norm, [1, 2, 3, 4, 5], ["晴れ", "曇り", "雨", "雨/雪", "雪"]


# 高分解能雲情報（HCAI）雲型コード (GRIB2 Code Table 4.203 / 仕様 No.13901) の表示順・ラベル・配色
_JMA_CLOUD_TYPE_ORDER: list[tuple[int, str, Any]] = [
    (0, "晴天域", (1.0, 1.0, 1.0, 0.0)),
    (204, "霧・層雲", "#94a3b8"),
    (3, "層積雲", "#60a5fa"),
    (4, "積雲", "#34d399"),
    (202, "中層雲", "#fbbf24"),
    (201, "上層雲", "#c084fc"),
    (200, "曇天域", "#cbd5e1"),
    (1, "積乱雲", "#ef4444"),
]


def get_jma_cloud_type_cmap():
    """高分解能雲情報（HCAI）雲型（GRIB2 Code Table 4.203）の8分類離散カラーマップを返す。"""
    codes = [c for c, _, _ in _JMA_CLOUD_TYPE_ORDER]
    labels = [lbl for _, lbl, _ in _JMA_CLOUD_TYPE_ORDER]
    colors = [col for _, _, col in _JMA_CLOUD_TYPE_ORDER]
    cmap = ListedColormap(colors).with_extremes(bad=(0.0, 0.0, 0.0, 0.0))
    bounds = [i - 0.5 for i in range(len(codes) + 1)]
    norm = BoundaryNorm(bounds, cmap.N)
    ticks = list(range(len(codes)))
    return cmap, norm, ticks, labels, codes


def _remap_discrete_codes(arr: np.ndarray, codes: list[int]) -> np.ndarray:
    """不連続なカテゴリコード配列を 0..N-1 の連続インデックスへ変換する（未知値は NaN）。"""
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return out
    rounded = np.rint(arr[finite]).astype(np.int64)
    mapped = np.full(rounded.shape, np.nan, dtype=np.float32)
    for idx, code in enumerate(codes):
        mapped[rounded == code] = float(idx)
    out[finite] = mapped
    return out


_DARK_CMAPS = frozenset({
    "plasma",
    "inferno",
    "magma",
    "cividis",
    "greys_r",
    "gray",
    "bone",
    "kikikuru",
})


def setup_map_axis(
    ax: Axes,
    extent: BBox,
    *,
    global_view: bool = False,
    ocean_color: str = "#eef6ff",
    coastline_halo: bool = False,
) -> dict[str, Any]:
    """地図座標軸と海岸線を設定する（Cartopy 優先、未導入時は内蔵ポリゴンへフォールバック）。"""
    if HAS_CARTOPY:
        ax.set_facecolor(ocean_color)
        if global_view:
            ax.set_global()
        else:
            ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND.with_scale(COASTLINE_RESOLUTION), facecolor="#f5f5f0", edgecolor="none", zorder=0)
        if coastline_halo:
            # 濃色カラーマップ（plasma/inferno/kikikuru等）上でも海岸線を視認できるよう薄い白縁取りを背面に敷く
            ax.coastlines(resolution=COASTLINE_RESOLUTION, linewidth=1.4, color="#ffffff", alpha=0.65, zorder=2.9)
        ax.coastlines(resolution=COASTLINE_RESOLUTION, linewidth=0.8, color="#222222", zorder=3)
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.4, color="gray", alpha=0.5, linestyle="--")
        gl.top_labels = False
        gl.right_labels = False
        return {"transform": ccrs.PlateCarree()}

    land_polys = [np.asarray(p, dtype=float) for p in _EMBEDDED_EAST_ASIA_LAND]
    ax.set_facecolor(ocean_color)
    ax.add_collection(PolyCollection(land_polys, facecolor="#f5f5f0", edgecolor="#222222", linewidth=0.7, zorder=1))
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.grid(True, linestyle="--", alpha=0.4)
    return {}


def _select_2d_slice(da: xr.DataArray) -> tuple[xr.DataArray, str]:
    """多次元 DataArray から代表の 2D (lat, lon) スライスを切り出し、ラベル文字列を返す。"""
    arr = da
    tags: list[str] = []
    for dim in list(arr.dims):
        if dim in ("lat", "lon"):
            continue
        val = arr.coords[dim].values[0] if dim in arr.coords else 0
        arr = arr.isel({dim: 0})
        if dim == "step":
            try:
                hrs = int(np.timedelta64(val, "ns") / np.timedelta64(1, "h"))
                tags.append(f"FH+{hrs}h")
            except Exception:
                tags.append(f"step={val}")
        elif dim == "level":
            tags.append(f"{float(val):.0f}hPa")
        elif dim == "number":
            tags.append(f"member={val}")
        else:
            tags.append(f"{dim}={val}")
    return arr, ", ".join(tags)


def _resolve_style(
    style: str,
    da_attrs: dict[str, Any],
    vals: np.ndarray,
    vmin: float | None,
    vmax: float | None,
) -> tuple[Any, Any, list[float] | None, list[str] | None, str, list[int] | None]:
    """style 指定と属性から (cmap, norm, ticks, tick_labels, extend, discrete_codes) を決定する。"""
    effective = da_attrs.get("recommended_cmap", "viridis") if style == "auto" else style
    if effective == "jma_rain":
        cmap, norm, bounds = get_jma_precipitation_cmap()
        return cmap, norm, bounds, None, "max", None
    if effective == "kikikuru":
        cmap, norm, ticks = get_jma_kikikuru_cmap()
        return cmap, norm, ticks, ["留意", "注意", "警戒", "危険", "切迫"], "neither", None
    if effective == "weather_cat":
        cmap, norm, ticks, labels = get_jma_weather_category_cmap()
        return cmap, norm, ticks, labels, "neither", None
    if effective == "cloud_type":
        cmap, norm, ticks, labels, codes = get_jma_cloud_type_cmap()
        return cmap, norm, ticks, labels, "neither", codes
    if effective == "diverging":
        finite = vals[np.isfinite(vals)]
        vlim = float(np.nanmax(np.abs(finite))) if finite.size else 1.0
        lo = -vlim if vmin is None else vmin
        hi = vlim if vmax is None else vmax
        return "RdBu_r", plt.Normalize(vmin=lo, vmax=hi), None, None, "neither", None
    norm = plt.Normalize(vmin=vmin, vmax=vmax) if (vmin is not None or vmax is not None) else None
    return effective, norm, None, None, "neither", None


def plot_map(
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
) -> tuple[Figure, Axes]:
    """指定エリアの地図上に気象データを重ね合わせて描画する。

    疎格子・沿岸データ（高潮ガイダンスや BUFR4 点群等）は自動的に海岸線手前 (zorder=4) の
    scatter モードへ切り替わり、視認性の低下を防止する。
    """
    setup_japanese_font()

    # 入力を DataFrame または 2D DataArray へ正規化
    if isinstance(data, pd.DataFrame):
        df = subset_bbox(data, bbox) if bbox is not None else data
        val_col = var or next((c for c in df.columns if c not in ("lat", "lon", "valid_time", "step", "time", "river_id", "mesh_code")), None)
        if val_col is None:
            raise JmaSpatialError("描画対象のデータ列を特定できません。var 引数で列名を指定してください。")
        lon_pts = df["lon"].to_numpy(dtype=float)
        lat_pts = df["lat"].to_numpy(dtype=float)
        val_pts = df[val_col].to_numpy(dtype=float)
        mask = np.isfinite(val_pts)
        lon_pts, lat_pts, val_pts = lon_pts[mask], lat_pts[mask], val_pts[mask]
        attrs: dict[str, Any] = {"jma_name_ja": val_col, "units": "", "is_sparse_coastal": True}
        slice_tag = ""
        use_scatter = True
        extent = resolve_bbox(bbox) if bbox is not None else (
            float(np.min(lon_pts)),
            float(np.max(lon_pts)),
            float(np.min(lat_pts)),
            float(np.max(lat_pts)),
        )
        lons_1d = lon_pts
        da2d = None
    else:
        if isinstance(data, xr.Dataset):
            vname = var or list(data.data_vars)[0]
            da = data[vname]
        else:
            da = data
        if bbox is not None:
            da = subset_bbox(da, bbox)
        da2d, slice_tag = _select_2d_slice(da)
        attrs = dict(da2d.attrs)
        lons_1d = da2d["lon"].values
        lats_1d = da2d["lat"].values
        vals = da2d.values
        finite_ratio = float(np.isfinite(vals).mean()) if vals.size else 0.0
        use_scatter = (mode == "scatter") or (
            mode == "auto" and (bool(attrs.get("is_sparse_coastal", False)) or (0.0 < finite_ratio < 0.015))
        )
        extent = resolve_bbox(bbox) if bbox is not None else (
            float(np.nanmin(lons_1d)),
            float(np.nanmax(lons_1d)),
            float(np.nanmin(lats_1d)),
            float(np.nanmax(lats_1d)),
        )
        lon2d, lat2d = np.meshgrid(lons_1d, lats_1d)
        mask = np.isfinite(vals)
        lon_pts, lat_pts, val_pts = lon2d[mask], lat2d[mask], vals[mask]

    cmap, norm, ticks, tick_labels, extend, discrete_codes = _resolve_style(style, attrs, val_pts, vmin, vmax)

    disp_name = attrs.get("jma_name_ja", var or (da2d.name if da2d is not None else "value"))
    unit_str = str(attrs.get("units", ""))
    if tick_labels is not None:
        auto_cbar = str(disp_name)
    else:
        auto_cbar = f"{disp_name} ({unit_str})" if unit_str else str(disp_name)
    auto_title = f"{disp_name} ({slice_tag})" if slice_tag else str(disp_name)

    if HAS_CARTOPY:
        central_lon = 180.0 if (lons_1d.size > 0 and float(np.nanmax(lons_1d)) > 180.0) else 0.0
        subplot_kw: dict[str, Any] = {"projection": ccrs.PlateCarree(central_longitude=central_lon)}
    else:
        subplot_kw = {}

    effective_style = attrs.get("recommended_cmap", "viridis") if style == "auto" else style
    use_coastline_halo = isinstance(effective_style, str) and effective_style.lower() in _DARK_CMAPS

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi, facecolor="white", subplot_kw=subplot_kw)
    t_kw = setup_map_axis(ax, extent, coastline_halo=use_coastline_halo)

    if use_scatter:
        plot_pts = _remap_discrete_codes(val_pts, discrete_codes) if discrete_codes is not None else val_pts
        order = np.argsort(np.abs(np.nan_to_num(plot_pts))) if plot_pts.size else np.array([], dtype=int)
        n_pts = int(plot_pts.size)
        if n_pts > 20000:
            scatter_s, scatter_zorder = 1.5, 2
        elif n_pts > 2000:
            scatter_s, scatter_zorder = 3.0, 2
        else:
            scatter_s, scatter_zorder = 8.0, 4
        mappable = ax.scatter(
            lon_pts[order],
            lat_pts[order],
            c=plot_pts[order],
            cmap=cmap,
            norm=norm,
            s=scatter_s,
            edgecolors="none",
            zorder=scatter_zorder,
            **t_kw,
        )
    elif mode == "contourf":
        assert da2d is not None
        plot_vals = _remap_discrete_codes(da2d.values, discrete_codes) if discrete_codes is not None else da2d.values
        mappable = ax.contourf(lons_1d, lats_1d, plot_vals, cmap=cmap, norm=norm, zorder=2, **t_kw)
    else:
        assert da2d is not None
        plot_vals = _remap_discrete_codes(da2d.values, discrete_codes) if discrete_codes is not None else da2d.values
        mappable = ax.pcolormesh(lons_1d, lats_1d, plot_vals, cmap=cmap, norm=norm, shading="auto", zorder=2, **t_kw)

    if contour_da is not None:
        c2d, _ = _select_2d_slice(subset_bbox(contour_da, bbox) if bbox is not None else contour_da)
        cs = ax.contour(c2d["lon"].values, c2d["lat"].values, c2d.values, colors="#1f2937", linewidths=0.9, zorder=4, **t_kw)
        ax.clabel(cs, fontsize=8, inline=True, fmt="%.0f")

    if wind_uv is not None:
        u2d, _ = _select_2d_slice(subset_bbox(wind_uv[0], bbox) if bbox is not None else wind_uv[0])
        v2d, _ = _select_2d_slice(subset_bbox(wind_uv[1], bbox) if bbox is not None else wind_uv[1])
        slon = max(1, u2d.sizes["lon"] // 18)
        slat = max(1, u2d.sizes["lat"] // 14)
        wlon, wlat = np.meshgrid(u2d["lon"].values[::slon], u2d["lat"].values[::slat])
        ax.barbs(
            wlon,
            wlat,
            u2d.values[::slat, ::slon] * 1.943844,
            v2d.values[::slat, ::slon] * 1.943844,
            length=5.0,
            linewidth=0.6,
            barbcolor="#333333",
            zorder=5,
            **t_kw,
        )

    max_lon = max_lat = max_val = np.nan
    if (mark_max or zoom_peak_pad is not None) and val_pts.size > 0:
        mi = int(np.argmax(val_pts))
        max_lon, max_lat, max_val = float(lon_pts[mi]), float(lat_pts[mi]), float(val_pts[mi])
        ax.scatter(
            [max_lon],
            [max_lat],
            marker="*",
            s=150,
            color="gold",
            edgecolor="black",
            linewidth=0.8,
            zorder=6,
            label=f"最大: {max_val:.2f} {unit_str}".strip(),
            **t_kw,
        )
        ax.legend(loc="upper left", framealpha=0.9)

    cax = ax.inset_axes([1.02, 0.0, 0.028, 1.0])
    cbar_kw: dict[str, Any] = {"cax": cax, "label": cbar_label or auto_cbar, "extend": extend}
    if ticks is not None:
        cbar_kw["ticks"] = ticks
    cbar = fig.colorbar(mappable, **cbar_kw)
    if tick_labels is not None:
        cbar.ax.set_yticklabels(tick_labels)

    ax.set_title(title or auto_title, fontsize=11.5, pad=10)
    fig.subplots_adjust(right=0.88)

    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    # 最高値周辺の拡大図オプション
    if zoom_peak_pad is not None and np.isfinite(max_lon):
        z_bbox = (max_lon - zoom_peak_pad, max_lon + zoom_peak_pad, max_lat - zoom_peak_pad, max_lat + zoom_peak_pad)
        z_save = None
        if save_path is not None:
            sp = Path(save_path)
            z_save = sp.with_name(f"{sp.stem}_zoom{sp.suffix}")
        plot_map(
            data,
            var=var,
            bbox=z_bbox,
            mode="scatter" if use_scatter else mode,
            style=style,
            title=f"{title or auto_title}（最大値周辺拡大）",
            cbar_label=cbar_label or auto_cbar,
            vmin=vmin,
            vmax=vmax,
            mark_max=True,
            zoom_peak_pad=None,
            figsize=(8.0, 6.0),
            dpi=dpi,
            save_path=z_save,
            show=show,
        )

    return fig, ax


def _extract_time_axis(da: xr.DataArray, tz: str | None) -> tuple[Any, str]:
    """時系列描画用の横軸配列とラベルを抽出する。"""
    if "valid_time" in da.coords and da.coords["valid_time"].ndim >= 1:
        ts = pd.to_datetime(da.coords["valid_time"].values, utc=True)
        if tz:
            ts = ts.tz_convert(tz)
        return ts, f"時刻 ({tz or 'UTC'})"
    if "step" in da.dims:
        hrs = pd.to_timedelta(da.coords["step"].values).total_seconds() / 3600.0
        return hrs, "予報時間 (FH, hours)"
    if "time" in da.dims:
        ts = pd.to_datetime(da.coords["time"].values, utc=True)
        if tz:
            ts = ts.tz_convert(tz)
        return ts, f"時刻 ({tz or 'UTC'})"
    return np.arange(da.size), "index"


def _resolve_categorical_labels(var_name: str | None, attrs: dict[str, Any] | None = None) -> dict[int, str] | None:
    """変数名や属性からカテゴリ変数（天気カテゴリ等）の {コード: ラベル} 辞書を取得する。"""
    if attrs and isinstance(attrs.get("jma_categories"), dict) and attrs["jma_categories"]:
        return {int(k): str(v) for k, v in attrs["jma_categories"].items()}
    if var_name:
        spec = resolve_param_by_short_name(var_name)
        if spec is not None and spec.is_categorical and spec.categories:
            return {int(k): str(v) for k, v in spec.categories.items()}
    return None


def _apply_categorical_yaxis(ax: Axes, categories: dict[int, str], plotted_values: list[np.ndarray]) -> None:
    """離散カテゴリ変数の縦軸を整数目盛り・日本語ラベルに設定する。"""
    finite_vals: set[int] = set()
    for arr in plotted_values:
        valid = arr[np.isfinite(arr)]
        if valid.size:
            finite_vals.update(int(round(float(v))) for v in valid)
    # 欠測センチネル（255 等）は実データに現れない限り縦軸目盛りから除外する
    tick_items = sorted(
        (k, v)
        for k, v in categories.items()
        if not (k >= 250 and "欠測" in v and k not in finite_vals)
    )
    if not tick_items:
        return
    ticks = [k for k, _ in tick_items]
    labels = [f"{k}: {v}" for k, v in tick_items]
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_ylim(min(ticks) - 0.4, max(ticks) + 0.4)


def plot_timeseries(
    data: xr.Dataset | xr.DataArray | pd.DataFrame,
    *,
    var: str | None = None,
    points: dict[str, tuple[float, float]] | None = None,
    bbox: BBox | str | None = None,
    agg: Literal["mean", "max", "min", "p90"] = "mean",
    kind: Literal["auto", "line", "bar", "step"] = "auto",
    tz: str | None = "Asia/Tokyo",
    thresholds: list[tuple[float, str, str]] | None = None,
    title: str | None = None,
    ylabel: str | None = None,
    figsize: tuple[float, float] = (9.0, 4.2),
    dpi: int = 110,
    save_path: str | Path | None = None,
    show: bool = True,
) -> tuple[Figure, Axes]:
    """指定地点（単一／複数）または矩形領域集計の時系列グラフを描画する。"""
    setup_japanese_font()
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi, facecolor="white")
    cat_labels: dict[int, str] | None = None
    plotted_arrays: list[np.ndarray] = []

    if isinstance(data, pd.DataFrame):
        time_col = "valid_time" if "valid_time" in data.columns else ("step_hours" if "step_hours" in data.columns else data.columns[0])
        val_col = var or next((c for c in data.columns if c != time_col), data.columns[-1])
        x = data[time_col]
        y = data[val_col]
        cat_labels = _resolve_categorical_labels(val_col)
        use_step = kind == "step" or (kind == "auto" and cat_labels is not None)
        use_bar = kind == "bar" or (
            kind == "auto" and not use_step and any(k in val_col.lower() for k in ("tp", "rain", "snow", "prate"))
        )
        plotted_arrays.append(np.asarray(y, dtype=float))
        if use_bar:
            ax.bar(x, y, width=0.03 if pd.api.types.is_datetime64_any_dtype(x) else 0.7, alpha=0.8, label=val_col)
        elif use_step:
            ax.plot(x, y, drawstyle="steps-post", marker="o", markersize=4, linewidth=1.8, alpha=0.9, label=val_col)
        else:
            ax.plot(x, y, marker="o", linewidth=1.8, label=val_col)
        xlabel = time_col
        auto_ylabel = val_col
        auto_title = f"{val_col} の時系列"
    else:
        da = data[var or list(data.data_vars)[0]] if isinstance(data, xr.Dataset) else data
        # level / number 等の非時間・非空間次元が残っている場合は先頭を選択
        for d in list(da.dims):
            if d not in ("lat", "lon", "step", "time", "valid_time"):
                da = da.isel({d: 0})

        disp_name = str(da.attrs.get("jma_name_ja", da.name or "value"))
        unit_str = str(da.attrs.get("units", ""))
        cat_labels = _resolve_categorical_labels(str(da.name or ""), da.attrs)
        auto_ylabel = disp_name if (cat_labels is not None or not unit_str) else f"{disp_name} ({unit_str})"
        use_step = kind == "step" or (kind == "auto" and cat_labels is not None)
        use_bar = kind == "bar" or (
            kind == "auto"
            and not use_step
            and (da.attrs.get("recommended_cmap") == "jma_rain" or any(k in str(da.name).lower() for k in ("tp", "rain", "snow", "prate")))
        )

        series_dict: dict[str, tuple[Any, np.ndarray]] = {}
        xlabel = "時刻"
        if points:
            for label, (plat, plon) in points.items():
                pt = extract_point(da, plat, plon)
                x_vals, xlabel = _extract_time_axis(pt, tz)
                series_dict[label] = (x_vals, np.asarray(pt.values, dtype=float))
            auto_title = f"{disp_name} の地点別時系列"
        elif bbox is not None or ("lat" in da.dims and "lon" in da.dims):
            stats_df = region_stats(da, bbox=bbox)
            x_col = "valid_time" if "valid_time" in stats_df.columns else ("step" if "step" in stats_df.columns else stats_df.columns[0])
            x_vals = pd.to_datetime(stats_df[x_col], utc=True).dt.tz_convert(tz) if (x_col == "valid_time" and tz) else stats_df[x_col]
            xlabel = f"時刻 ({tz or 'UTC'})" if x_col == "valid_time" else x_col
            series_dict[f"領域{agg} ({bbox or '全域'})"] = (x_vals, stats_df[agg].to_numpy(dtype=float))
            auto_title = f"{disp_name} の領域時系列（{agg}）"
        else:
            x_vals, xlabel = _extract_time_axis(da, tz)
            series_dict[disp_name] = (x_vals, np.asarray(da.values, dtype=float))
            auto_title = f"{disp_name} の時系列"

        for label, (x_vals, y_vals) in series_dict.items():
            plotted_arrays.append(y_vals)
            if use_bar and len(series_dict) == 1:
                width = 0.03 if isinstance(x_vals, (pd.DatetimeIndex, pd.Series)) and pd.api.types.is_datetime64_any_dtype(x_vals) else 0.7
                ax.bar(x_vals, y_vals, width=width, alpha=0.82, label=label)
            elif use_step:
                ax.plot(x_vals, y_vals, drawstyle="steps-post", marker="o", markersize=4, linewidth=1.8, alpha=0.9, label=label)
            else:
                ax.plot(x_vals, y_vals, marker="o", markersize=4, linewidth=1.8, label=label)

        if isinstance(next(iter(series_dict.values()))[0], pd.DatetimeIndex):
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M", tz=next(iter(series_dict.values()))[0].tz))
            fig.autofmt_xdate()

    if cat_labels is not None:
        _apply_categorical_yaxis(ax, cat_labels, plotted_arrays)

    if thresholds:
        for val, tlabel, color in thresholds:
            ax.axhline(val, color=color, linestyle="--", linewidth=1.2, label=tlabel)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel or auto_ylabel)
    ax.set_title(title or auto_title, fontsize=11.5)
    ax.grid(True, alpha=0.35)
    ax.legend(framealpha=0.9)
    plt.tight_layout()

    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, ax


def plot_ensemble_plume(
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
) -> tuple[Figure, Any]:
    """アンサンブル時系列のプルーム図（全メンバー＋平均＋10–90%帯、任意で超過確率下段）を描画する。"""
    setup_japanese_font()
    sub = da
    if point is not None:
        sub = extract_point(sub, point[0], point[1])
    elif bbox is not None:
        sub = subset_bbox(sub, bbox).mean(dim=[d for d in ("lat", "lon") if d in sub.dims])
    elif "lat" in sub.dims and "lon" in sub.dims:
        sub = sub.mean(dim=["lat", "lon"])

    for d in list(sub.dims):
        if d not in (member_dim, "step", "time", "valid_time"):
            sub = sub.isel({d: 0})

    if member_dim not in sub.dims:
        raise JmaSpatialError(f"アンサンブル次元 '{member_dim}' が見つかりません（dims={sub.dims}）。")

    time_dim = next((d for d in ("step", "time", "valid_time") if d in sub.dims), None)
    if time_dim is None:
        raise JmaSpatialError(f"時間次元が見つかりません（dims={sub.dims}）。")

    sub = sub.transpose(member_dim, time_dim)
    x_vals, xlabel = _extract_time_axis(sub.isel({member_dim: 0}), tz)
    mat = sub.values.astype(float)  # (n_members, n_times)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        mean_v = np.nanmean(mat, axis=0)
        p10 = np.nanpercentile(mat, 10, axis=0)
        p90 = np.nanpercentile(mat, 90, axis=0)

    disp_name = str(da.attrs.get("jma_name_ja", da.name or "value"))
    unit_str = str(da.attrs.get("units", ""))
    auto_ylabel = f"{disp_name} ({unit_str})" if unit_str else disp_name

    if threshold is not None:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, dpi=dpi, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    else:
        fig, ax1 = plt.subplots(figsize=(figsize[0], figsize[1] * 0.78), dpi=dpi)
        ax2 = None

    for row in mat:
        ax1.plot(x_vals, row, color="#64748b", alpha=0.25, linewidth=0.8)
    ax1.fill_between(x_vals, p10, p90, color="#3b82f6", alpha=0.22, label="10–90% 範囲")
    ax1.plot(x_vals, mean_v, color="#1d4ed8", linewidth=2.2, label=f"アンサンブル平均 (n={mat.shape[0]})")
    if threshold is not None:
        ax1.axhline(threshold, color="#dc2626", linestyle="--", linewidth=1.2, label=f"閾値 ({threshold})")

    ax1.set_ylabel(ylabel or auto_ylabel)
    ax1.set_title(title or f"{disp_name} アンサンブル時系列", fontsize=11.5)
    ax1.grid(True, alpha=0.35)
    ax1.legend(loc="best", framealpha=0.9)

    if ax2 is not None and threshold is not None:
        # Wilson 95% 信頼区間付き超過確率
        n_valid = np.sum(np.isfinite(mat), axis=0)
        k_exc = np.sum(mat >= threshold, axis=0)
        z = 1.959964
        p_hat = np.divide(k_exc, np.maximum(n_valid, 1))
        denom = 1.0 + (z**2) / np.maximum(n_valid, 1)
        center = (p_hat + (z**2) / (2.0 * np.maximum(n_valid, 1))) / denom
        half = (z * np.sqrt((p_hat * (1.0 - p_hat) + (z**2) / (4.0 * np.maximum(n_valid, 1))) / np.maximum(n_valid, 1))) / denom
        prob_pct = p_hat * 100.0
        err_lo = np.maximum(0.0, (p_hat - np.maximum(0.0, center - half)) * 100.0)
        err_hi = np.maximum(0.0, (np.minimum(1.0, center + half) - p_hat) * 100.0)
        ax2.bar(x_vals, prob_pct, width=0.03 if isinstance(x_vals, pd.DatetimeIndex) else 0.7, color="#ef4444", alpha=0.75)
        ax2.errorbar(x_vals, prob_pct, yerr=[err_lo, err_hi], fmt="none", ecolor="#7f1d1d", elinewidth=1.0, capsize=3)
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("超過確率 (%)")
        ax2.set_xlabel(xlabel)
        ax2.grid(True, alpha=0.35)
    else:
        ax1.set_xlabel(xlabel)

    if isinstance(x_vals, pd.DatetimeIndex):
        target_ax = ax2 if ax2 is not None else ax1
        target_ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M", tz=x_vals.tz))
        fig.autofmt_xdate()

    plt.tight_layout()
    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, (ax1, ax2) if ax2 is not None else ax1
