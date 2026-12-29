# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""気象庁 GPV 統一読込・メタデータ検査・DataFrame 変換モジュール。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import xarray as xr

try:
    xr.set_options(use_new_combine_kwarg_defaults=True)
except (ValueError, KeyError):
    pass

from .decoders.bufr4 import decode_jma_ryuiki_bufr4, inspect_bufr4_file
from .decoders.grib2_rle import decode_jma_rle_grib2, decode_jma_rle_grib2_all
from .decoders.grib2_scan import extract_grib2_subset, scan_grib_file
from .exceptions import (
    JmaDependencyError,
    JmaFormatError,
    JmaSpatialError,
    JmaVariableNotFoundError,
)
from .registry import identify_file, lookup_param_keys_by_name, resolve_param, resolve_param_by_short_name
from .session import JmaSession, filter_bufr_files, filter_grib_files, filter_shapefiles
from .types import BBOX_PRESETS, BBox, JmaFileInfo, ParamSpec


def standardize_grid_coords(ds: xr.Dataset, *, wrap_lon_180: bool = False) -> xr.Dataset:
    """Dataset の空間・気圧面座標を (lat, lon, level) に統一し、緯度昇順・気圧面降順に正規化する。"""
    rename_candidates = {
        "latitude": "lat",
        "longitude": "lon",
        "pressure_level": "level",
        "isobaricInhPa": "level",
    }
    rename_map = {old: new for old, new in rename_candidates.items() if old in ds.coords and new not in ds.coords}
    if rename_map:
        ds = ds.rename(rename_map)

    if "lon" in ds.dims and ds.sizes["lon"] > 1:
        if wrap_lon_180 and float(ds["lon"].max()) > 180.0:
            ds = ds.assign_coords(lon=(((ds["lon"] + 180.0) % 360.0) - 180.0))
            ds = ds.sortby("lon")
            lon_idx = ds.indexes["lon"]
            if lon_idx.has_duplicates:
                ds = ds.isel(lon=~lon_idx.duplicated())
        elif float(ds["lon"][0]) > float(ds["lon"][-1]):
            ds = ds.sortby("lon")

    if "lat" in ds.dims and ds.sizes["lat"] > 1:
        if float(ds["lat"][0]) > float(ds["lat"][-1]):
            ds = ds.sortby("lat")

    if "level" in ds.dims and ds.sizes["level"] > 1:
        if float(ds["level"][0]) < float(ds["level"][-1]):
            ds = ds.sortby("level", ascending=False)

    return ds


def _resolve_bbox(bbox: BBox | str) -> BBox:
    if isinstance(bbox, str):
        key = bbox.upper()
        if key not in BBOX_PRESETS:
            raise JmaSpatialError(f"未定義の領域プリセットです: {bbox}（利用可能: {list(BBOX_PRESETS)}）")
        return BBOX_PRESETS[key]
    return bbox


def _slice_dataset_bbox(ds: xr.Dataset, bbox: BBox | str) -> xr.Dataset:
    lon_min, lon_max, lat_min, lat_max = _resolve_bbox(bbox)
    if "lat" not in ds.coords or "lon" not in ds.coords:
        return ds
    lons = ds["lon"].values
    if float(np.nanmax(lons)) > 180.0 and lon_min < 0:
        lon_min = lon_min % 360.0
    if float(np.nanmax(lons)) > 180.0 and lon_max < 0:
        lon_max = lon_max % 360.0
    sub = ds.sel(lat=slice(lat_min, lat_max), lon=slice(lon_min, lon_max))
    if sub.sizes.get("lat", 0) == 0 or sub.sizes.get("lon", 0) == 0:
        raise JmaSpatialError(f"指定矩形 {bbox} に含まれる格子点がありません。")
    return sub


def _enrich_dataset_attrs(
    ds: xr.Dataset,
    info: JmaFileInfo,
    df_scan: pd.DataFrame | None = None,
) -> xr.Dataset:
    """Dataset および各変数に気象庁ローカル変数名・単位・種別メタデータを補完する。"""
    ds.attrs.setdefault("jma_product_code", info.product_code)
    ds.attrs.setdefault("jma_product_name_ja", info.product_name_ja)
    ds.attrs.setdefault("jma_format", info.format)
    ds.attrs.setdefault("is_sparse_coastal", info.is_sparse_coastal)

    first_disc = int(df_scan["discipline"].iloc[0]) if (df_scan is not None and len(df_scan)) else -1
    first_cat = int(df_scan["param_cat"].iloc[0]) if (df_scan is not None and len(df_scan)) else -1
    first_num = int(df_scan["param_num"].iloc[0]) if (df_scan is not None and len(df_scan)) else -1

    rename_vars: dict[str, str] = {}
    for vname, da in ds.data_vars.items():
        raw_sname = str(da.attrs.get("GRIB_shortName", vname))
        raw_units = str(da.attrs.get("units", da.attrs.get("GRIB_units", "")))
        has_grib_nums = (
            str(da.attrs.get("GRIB_parameterCategory", "")).lstrip("-").isdigit()
            and str(da.attrs.get("GRIB_parameterNumber", "")).lstrip("-").isdigit()
        )
        inferred_surf_type = (
            103
            if (str(da.attrs.get("GRIB_typeOfLevel", "")) == "heightAboveGround" or vname in ("t2m", "r2m", "u10", "v10"))
            else None
        )
        if has_grib_nums:
            disc = int(da.attrs.get("GRIB_discipline", first_disc)) if str(da.attrs.get("GRIB_discipline", "")).lstrip("-").isdigit() else 0
            pcat = int(da.attrs["GRIB_parameterCategory"])
            pnum = int(da.attrs["GRIB_parameterNumber"])
            spec = resolve_param(
                disc,
                pcat,
                pnum,
                product_code=info.product_code,
                surf_type=inferred_surf_type,
                eccodes_short_name=raw_sname,
                eccodes_units=raw_units,
            )
        elif vname != "unknown" and raw_sname != "unknown":
            by_name = resolve_param_by_short_name(
                raw_sname,
                surf_type=inferred_surf_type,
                eccodes_units=raw_units,
            )
            spec = by_name if by_name is not None else ParamSpec(raw_sname, str(da.attrs.get("long_name", raw_sname)), raw_units)
        else:
            spec = resolve_param(
                first_disc,
                first_cat,
                first_num,
                product_code=info.product_code,
                eccodes_short_name=raw_sname,
                eccodes_units=raw_units,
            )
        da.attrs["jma_name_ja"] = spec.name_ja
        da.attrs["recommended_cmap"] = spec.recommended_cmap
        da.attrs["is_sparse_coastal"] = info.is_sparse_coastal
        if spec.units and (not da.attrs.get("units") or da.attrs.get("units") == "unknown"):
            da.attrs["units"] = spec.units
        if spec.is_categorical and spec.categories:
            da.attrs["jma_categories"] = spec.categories
        # inspect_file() が返す変数名（t2m/r2m/u10/v10/dswrf/tide_pred 等）と Dataset の変数名を一致させる
        if (
            spec.short_name not in ("", "unknown")
            and not spec.short_name.startswith("p_")
            and vname != spec.short_name
            and spec.short_name not in ds.data_vars
            and spec.short_name not in rename_vars.values()
        ):
            rename_vars[vname] = spec.short_name

    if rename_vars:
        ds = ds.rename(rename_vars)
    return ds


def _open_cfgrib_datasets(path: Path, *, wrap_lon_180: bool = False) -> list[xr.Dataset]:
    try:
        import cfgrib
    except ImportError as exc:
        raise JmaDependencyError("標準 GRIB の読み込みには cfgrib / eccodes が必要です (`pip install cfgrib eccodes`)。") from exc

    datasets = cfgrib.open_datasets(str(path), backend_kwargs={"indexpath": "", "errors": "ignore"})
    loaded: list[xr.Dataset] = []
    for ds in datasets:
        try:
            ds_mem = ds.load()
            if "latitude" in ds_mem.coords or "lat" in ds_mem.coords:
                ds_mem = standardize_grid_coords(ds_mem, wrap_lon_180=wrap_lon_180)
            loaded.append(ds_mem)
        finally:
            ds.close()
    return loaded


def _summarize_grib_inspection(df_raw: pd.DataFrame) -> pd.DataFrame:
    """全メッセージ一覧から load_dataset() の引数にそのまま渡せる要約表を生成する。"""
    rows: list[dict[str, Any]] = []
    group_cols = ["file_index", "file_name", "variable", "name_ja", "units", "param_key"]
    for (fidx, fname, var, name_ja, units, pkey), g in df_raw.groupby(group_cols, sort=False, dropna=False):
        lev_vals = g["level_hpa"].dropna().unique().tolist()
        levels_hpa = sorted(
            (int(v) if float(v).is_integer() else round(float(v), 2) for v in lev_vals),
            reverse=True,
        )
        step_vals = sorted({int(s) for s in g["forecast_time"].dropna() if int(s) >= 0})
        member_vals = sorted({int(m) for m in g["pert_num"].dropna() if int(m) >= 0})
        rows.append(
            {
                "file_index": int(fidx),
                "file_name": str(fname),
                "variable": str(var),
                "name_ja": str(name_ja),
                "units": str(units),
                "param_key": pkey,
                "levels_hpa": levels_hpa,
                "steps": step_vals,
                "members": member_vals,
                "n_fields": int(len(g)),
                "lat_range": str(g["lat_range"].iloc[0]),
                "lon_range": str(g["lon_range"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def inspect_file(
    path: str | Path,
    *,
    summary: bool = True,
    max_messages: int | None = None,
) -> pd.DataFrame:
    """全データをデコードせずにファイル／アーカイブ内の格納要素メタデータを一覧化する。

    Args:
        path: 検査対象のファイルまたはアーカイブパス。
        summary: True（デフォルト）のとき、``load_dataset()`` の各引数
            （``file_index``, ``variables``, ``param_keys``, ``levels``, ``steps``, ``members``）
            にそのまま渡せる変数単位の要約表を返す。False のときは全メッセージ詳細行を返す。
        max_messages: 1 ファイルあたりの最大走査メッセージ数（None で全件）。
    """
    info = identify_file(path, inspect_archive=True)

    with JmaSession() as sess:
        files = sess.resolve_inputs(path)
        gribs = filter_grib_files(files)
        bufrs = filter_bufr_files(files)
        shps = filter_shapefiles(files)

        if gribs:
            parts: list[pd.DataFrame] = []
            for file_idx, gf in enumerate(gribs):
                df = scan_grib_file(gf, max_messages=max_messages)
                if df.empty:
                    continue
                df.insert(0, "file_name", gf.name)
                df.insert(0, "file_index", file_idx)
                specs = [
                    resolve_param(
                        int(r.discipline),
                        int(r.param_cat),
                        int(r.param_num),
                        product_code=info.product_code,
                        surf_type=int(r.surf_type) if int(r.surf_type) >= 0 else None,
                        surf_val=float(r.surf_val) if pd.notna(r.surf_val) else None,
                    )
                    for r in df.itertuples()
                ]
                df["variable"] = [s.short_name for s in specs]
                df["short_name"] = df["variable"]
                df["name_ja"] = [s.name_ja for s in specs]
                df["units"] = [s.units for s in specs]
                df["param_key"] = list(zip(df["discipline"].astype(int), df["param_cat"].astype(int), df["param_num"].astype(int)))
                df["level_hpa"] = np.where(df["surf_type"] == 100, df["surf_val"] / 100.0, np.nan)
                parts.append(df)
            if not parts:
                return pd.DataFrame()
            df_all = pd.concat(parts, ignore_index=True)
            return _summarize_grib_inspection(df_all) if summary else df_all

        if bufrs:
            parts = []
            for file_idx, bf in enumerate(bufrs):
                bdf = inspect_bufr4_file(bf)
                bdf.insert(0, "file_index", file_idx)
                parts.append(bdf)
            return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

        if shps:
            try:
                import geopandas as gpd
            except ImportError as exc:
                raise JmaDependencyError("Shapefile の検査には geopandas が必要です (`pip install geopandas`)。") from exc
            rows = []
            for file_idx, sf in enumerate(shps):
                gdf = gpd.read_file(sf, rows=5)
                rows.append(
                    {
                        "file_index": file_idx,
                        "file_name": sf.name,
                        "crs": str(gdf.crs),
                        "columns": ", ".join(c for c in gdf.columns if c != "geometry"),
                        "geom_types": ", ".join(sorted(set(gdf.geometry.geom_type.dropna()))),
                    }
                )
            return pd.DataFrame(rows)

    raise JmaFormatError(f"検査可能な気象データ（GRIB/BUFR/Shapefile）が見つかりません: {path}")


def _find_concat_dim(group: list[xr.Dataset]) -> str | None:
    """同一変数群が複数ハイパーキューブに分断された際の結合軸を推定する。"""
    for cand in ("step", "time", "valid_time", "level", "number"):
        if not all(cand in d.coords or cand in d.dims for d in group):
            continue
        if any(cand in d.dims for d in group):
            return cand
        vals: list[Any] = []
        for d in group:
            v = d.coords[cand].values
            vals.append(v.item() if v.ndim == 0 else tuple(v.ravel().tolist()))
        if len(set(vals)) > 1:
            return cand
    return None


def _combine_cfgrib_datasets(ds_list: list[xr.Dataset]) -> xr.Dataset:
    """cfgrib.open_datasets() が返した複数ハイパーキューブを、時刻・step 軸を落とさずに統合する。"""
    if len(ds_list) == 1:
        return ds_list[0]

    grouped: dict[tuple[str, ...], list[xr.Dataset]] = {}
    for d in ds_list:
        key = tuple(sorted(str(v) for v in d.data_vars))
        grouped.setdefault(key, []).append(d)

    combined_groups: list[xr.Dataset] = []
    for group in grouped.values():
        if len(group) == 1:
            combined_groups.append(group[0])
            continue
        concat_dim = _find_concat_dim(group)
        if concat_dim is not None:
            try:
                expanded = [
                    d if concat_dim in d.dims else d.expand_dims(concat_dim)
                    for d in group
                ]
                merged = xr.concat(
                    expanded,
                    dim=concat_dim,
                    coords="different",
                    compat="equals",
                    join="outer",
                    combine_attrs="override",
                )
                if concat_dim in merged.coords:
                    try:
                        merged = merged.sortby(concat_dim)
                    except Exception:
                        pass
                combined_groups.append(merged)
                continue
            except Exception:
                pass
        try:
            combined_groups.append(xr.merge(group, compat="override", join="outer"))
        except Exception:
            combined_groups.append(group[0])

    if len(combined_groups) == 1:
        return combined_groups[0]

    try:
        return xr.merge(combined_groups, compat="override", join="outer")
    except Exception:
        return max(
            combined_groups,
            key=lambda d: (
                int("number" in d.dims),
                int("step" in d.dims or "time" in d.dims),
                sum(d.sizes.values()),
            ),
        )


def _should_use_rle_decoder(
    df_scan: pd.DataFrame,
    resolved_keys: Sequence[tuple[int, int, int]] | None,
) -> bool:
    """テンプレート 5.200/7.200 ランレングスデコーダを使うべきか判定する。

    標準 GRIB2 (drt_num != 200) と RLE (drt_num == 200) が混在するファイル
    （例: MSM ガイダンス）では、指定された変数群がすべて RLE の場合のみ RLE
    デコーダを使い、標準 GRIB2 変数または変数未指定時は cfgrib 側へ流す。
    """
    if df_scan.empty or "drt_num" not in df_scan.columns:
        return False
    if resolved_keys:
        key_set = set(resolved_keys)
        mask = [
            (int(d), int(c), int(n)) in key_set
            for d, c, n in zip(df_scan["discipline"], df_scan["param_cat"], df_scan["param_num"])
        ]
        df_match = df_scan.loc[mask]
        if not df_match.empty:
            return bool((df_match["drt_num"] == 200).all())
    return bool((df_scan["drt_num"] == 200).all())


def load_dataset(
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
    field_index: int | None = None,
    file_index: int | None = None,
    missing_level: int | None = 0,
) -> xr.Dataset:
    """気象庁データ（GRIB2標準 / RLE / GRIB1 / BUFR4 / アーカイブ）を統一座標の xarray.Dataset として読み込む。"""
    info = identify_file(path, inspect_archive=True)

    with JmaSession() as sess:
        files = sess.resolve_inputs(path)
        gribs = filter_grib_files(files)
        bufrs = filter_bufr_files(files)

        if gribs:
            resolved_keys: list[tuple[int, int, int]] | None = list(param_keys) if param_keys else None
            if resolved_keys is None and variables:
                k_acc: list[tuple[int, int, int]] = []
                for v in variables:
                    k_acc.extend(lookup_param_keys_by_name(v))
                if k_acc:
                    resolved_keys = k_acc

            if file_index is not None:
                if file_index < 0 or file_index >= len(gribs):
                    raise JmaVariableNotFoundError(
                        f"file_index={file_index} が範囲外です（検出ファイル数: {len(gribs)}）"
                    )
                target = sess.ensure_ascii_path(gribs[file_index])
                df_scan = scan_grib_file(target)
            elif len(gribs) > 1 and resolved_keys:
                key_set = set(resolved_keys)
                target = None
                df_scan = pd.DataFrame()
                fallback_hit: tuple[Path, pd.DataFrame] | None = None
                want_pa = [float(lv) * 100.0 for lv in levels] if levels else None
                for gf in gribs:
                    cand = sess.ensure_ascii_path(gf)
                    cand_scan = scan_grib_file(cand)
                    if cand_scan.empty:
                        continue
                    key_mask = [
                        (int(d), int(c), int(n)) in key_set
                        for d, c, n in zip(cand_scan["discipline"], cand_scan["param_cat"], cand_scan["param_num"])
                    ]
                    if not any(key_mask):
                        continue
                    if fallback_hit is None:
                        fallback_hit = (cand, cand_scan)
                    if want_pa is not None:
                        sub = cand_scan.loc[key_mask]
                        has_lv = any(
                            int(st) == 100 and pd.notna(sv) and any(abs(float(sv) - p) <= 1.0 for p in want_pa)
                            for st, sv in zip(sub["surf_type"], sub["surf_val"])
                        )
                        if not has_lv:
                            continue
                    target = cand
                    df_scan = cand_scan
                    break
                if target is None and fallback_hit is not None:
                    target, df_scan = fallback_hit
                if target is None:
                    raise JmaVariableNotFoundError(
                        f"指定変数 ({variables or param_keys}) を含む GRIB ファイルが見つかりませんでした"
                        f"（検出ファイル: {[g.name for g in gribs]}）"
                    )
            else:
                target = sess.ensure_ascii_path(gribs[0])
                df_scan = scan_grib_file(target)

            # テンプレート 5.200 / 7.200 ランレングス圧縮
            if _should_use_rle_decoder(df_scan, resolved_keys):
                rle_scan = df_scan[df_scan["drt_num"] == 200] if not df_scan.empty else df_scan
                is_tiled_rle = not rle_scan.empty and (
                    int(rle_scan["lat_range"].replace("", np.nan).dropna().nunique()) > 1
                    or int(rle_scan["lon_range"].replace("", np.nan).dropna().nunique()) > 1
                )
                resolved_bbox = _resolve_bbox(bbox) if bbox is not None else None

                if is_tiled_rle and resolved_bbox is not None:
                    # 領域分割タイル型 GRIB2（高解像度降水ナウキャスト 250m 等）:
                    # bbox に重なるタイルだけを高速抽出してモザイク合成する（field_index は時刻ステップ番号として扱う）
                    rle_items = decode_jma_rle_grib2_all(
                        target,
                        param_keys=resolved_keys,
                        steps=steps,
                        missing_level=missing_level,
                        bbox=resolved_bbox,
                        step_index=field_index,
                    )
                elif field_index is not None:
                    rle_items = [
                        decode_jma_rle_grib2(
                            target,
                            field_index=field_index,
                            param_keys=resolved_keys,
                            missing_level=missing_level,
                        )
                    ]
                else:
                    rle_items = decode_jma_rle_grib2_all(
                        target,
                        param_keys=resolved_keys,
                        steps=steps,
                        missing_level=missing_level,
                        bbox=resolved_bbox,
                    )

                rle_ds_list: list[xr.Dataset] = []
                for da, meta in rle_items:
                    spec = resolve_param(
                        int(meta.get("discipline", 0)),
                        int(meta.get("param_cat", 1)),
                        int(meta.get("param_num", 200)),
                        product_code=info.product_code,
                    )
                    da = da.rename(spec.short_name)
                    da.attrs["jma_name_ja"] = spec.name_ja
                    da.attrs["units"] = spec.units
                    da.attrs["recommended_cmap"] = spec.recommended_cmap
                    rle_ds_list.append(da.to_dataset())

                ds = (
                    rle_ds_list[0]
                    if len(rle_ds_list) == 1
                    else xr.merge(rle_ds_list, compat="override", join="outer")
                )
                ds = _enrich_dataset_attrs(ds, info, df_scan)
                return _slice_dataset_bbox(ds, bbox) if bbox is not None else ds

            # 標準 GRIB2 / 大容量アンサンブル GRIB2
            size_mb = target.stat().st_size / (1024 * 1024)

            # 単一メッセージ内に多数フィールドを連結したマルチフィールド GRIB2 は
            # ecCodes/cfgrib で O(N^2) のシーク遅延が起きるため、単一メッセージ列へ事前分割する
            is_large_multifield = (
                not df_scan.empty
                and (df_scan["edition"] == 2).all()
                and len(df_scan) >= 64
                and int(df_scan["offset"].nunique()) < len(df_scan) // 2
            )

            need_subset = (
                (not df_scan.empty and (df_scan["edition"] == 2).all())
                and (
                    size_mb > memory_guard_mb
                    or is_large_multifield
                    or resolved_keys is not None
                    or levels is not None
                    or steps is not None
                    or members is not None
                )
            )

            open_target = target
            if need_subset:
                subset_path = sess.work_dir / "subset_extract.grib2"
                surf_vals_pa = [float(lv) * 100.0 for lv in levels] if levels is not None else None
                # 変数未指定の大容量ファイルは最頻出（代表）1要素のみ安全抽出
                sel_pdt: int | None = None
                sel_stype: int | None = None
                if resolved_keys is None and size_mb > memory_guard_mb:
                    top = (
                        df_scan.groupby(["discipline", "param_cat", "param_num", "surf_type", "pdt"], as_index=False)
                        .size()
                        .sort_values("size", ascending=False)
                        .iloc[0]
                    )
                    resolved_keys = [(int(top["discipline"]), int(top["param_cat"]), int(top["param_num"]))]
                    sel_pdt = int(top["pdt"])
                    sel_stype = int(top["surf_type"]) if int(top["surf_type"]) >= 0 else None

                n_written = extract_grib2_subset(
                    target,
                    subset_path,
                    param_keys=resolved_keys,
                    surf_type=sel_stype,
                    surf_vals=surf_vals_pa,
                    pdt=sel_pdt,
                    steps=steps,
                    members=members,
                )
                if n_written == 0:
                    raise JmaVariableNotFoundError(
                        f"指定条件（variables={variables}, levels={levels}, steps={steps}, members={members}）に一致するフィールドがありません。"
                    )
                open_target = subset_path

            ds_list = _open_cfgrib_datasets(open_target, wrap_lon_180=wrap_lon_180)
            if not ds_list:
                raise JmaFormatError(f"cfgrib でデータセットを開けませんでした: {target.name}")

            # 複数ハイパーキューブがある場合は同一変数の分断 step/time 軸を結合してから統合
            ds_out = _combine_cfgrib_datasets(ds_list)

            df_scan_attrs = scan_grib_file(open_target) if need_subset else df_scan
            ds_out = _enrich_dataset_attrs(ds_out, info, df_scan_attrs)
            if variables:
                keep = [v for v in variables if v in ds_out.data_vars]
                if keep:
                    ds_out = ds_out[keep]
            return _slice_dataset_bbox(ds_out, bbox) if bbox is not None else ds_out

        if bufrs:
            parts = [decode_jma_ryuiki_bufr4(bf)[0] for bf in bufrs]
            df_cat = pd.concat(parts, ignore_index=True)
            ds_out = xr.Dataset.from_dataframe(df_cat)
            ds_out = _enrich_dataset_attrs(ds_out, info)
            return ds_out

    raise JmaFormatError(f"xarray.Dataset として読み込めるデータが見つかりません: {path}")


def to_dataframe(
    source: xr.Dataset | xr.DataArray | str | Path,
    *,
    drop_na: bool = True,
    include_valid_time: bool = True,
    tz: str | None = "Asia/Tokyo",
    bbox: BBox | str | None = None,
    **load_kwargs: Any,
) -> pd.DataFrame:
    """xarray オブジェクトまたは気象庁ファイル（GRIB2 / BUFR4 / Shapefile / ZIP）を標準スキーマの DataFrame に変換する。"""
    if isinstance(source, (str, Path)):
        info = identify_file(source, inspect_archive=True)
        with JmaSession() as sess:
            files = sess.resolve_inputs(source)
            bufrs = filter_bufr_files(files)
            shps = filter_shapefiles(files)
            if info.format == "bufr4" or (bufrs and not filter_grib_files(files)):
                parts = [decode_jma_ryuiki_bufr4(bf)[0] for bf in bufrs]
                df = pd.concat(parts, ignore_index=True)
                if bbox is not None and not df.empty:
                    lon_min, lon_max, lat_min, lat_max = _resolve_bbox(bbox)
                    df = df[(df["lon"] >= lon_min) & (df["lon"] <= lon_max) & (df["lat"] >= lat_min) & (df["lat"] <= lat_max)].reset_index(drop=True)
                return df
            if info.format == "shapefile" or (shps and not filter_grib_files(files)):
                try:
                    import geopandas as gpd
                except ImportError as exc:
                    raise JmaDependencyError("Shapefile の読み込みには geopandas が必要です (`pip install geopandas`)。") from exc
                gdf = gpd.read_file(shps[0])
                if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
                    gdf = gdf.to_crs(epsg=4326)
                return pd.DataFrame(gdf)

        ds = load_dataset(source, bbox=bbox, **load_kwargs)
    elif isinstance(source, xr.DataArray):
        ds = source.to_dataset(name=source.name or "value")
        if bbox is not None:
            ds = _slice_dataset_bbox(ds, bbox)
    else:
        ds = _slice_dataset_bbox(source, bbox) if bbox is not None else source

    if not ds.dims:
        df = ds.expand_dims("__jma_scalar_idx__").to_dataframe().reset_index(drop=True)
    else:
        df = ds.to_dataframe().reset_index()
    if drop_na:
        data_cols = [c for c in ds.data_vars if c in df.columns]
        if data_cols:
            df = df.dropna(subset=data_cols, how="all").reset_index(drop=True)

    if include_valid_time and "valid_time" in df.columns and tz:
        try:
            vt = pd.to_datetime(df["valid_time"], utc=True)
            df["valid_time"] = vt.dt.tz_convert(tz)
        except Exception:
            pass

    if "step" in df.columns and "step_hours" not in df.columns:
        try:
            df["step_hours"] = pd.to_timedelta(df["step"]).dt.total_seconds() / 3600.0
        except Exception:
            pass

    # 標準列順へ並べ替え
    front = [c for c in ("valid_time", "step_hours", "lat", "lon", "level", "number") if c in df.columns]
    rest = [c for c in df.columns if c not in front]
    return df[front + rest]


def open_mf_dataset(
    paths: str | Path | Sequence[str | Path],
    *,
    pattern: str = "*",
    concat_dim: str = "file_idx",
    **load_kwargs: Any,
) -> xr.Dataset:
    """複数ファイルまたはディレクトリ配下の気象庁データを一括読み込みし、1つの xarray.Dataset に結合する。"""
    if isinstance(paths, (str, Path)):
        p = Path(paths)
        if p.is_dir():
            target_paths = sorted(f for f in p.glob(pattern) if f.is_file())
        else:
            target_paths = [p]
    else:
        target_paths = [Path(x) for x in paths]

    if not target_paths:
        raise JmaFormatError(f"結合対象ファイルが見つかりません: {paths}")

    datasets = [load_dataset(tp, **load_kwargs) for tp in target_paths]
    if len(datasets) == 1:
        return datasets[0]

    # 既存の時間次元（time / step / valid_time）で自動結合できる場合は優先
    if concat_dim in datasets[0].dims:
        combined = xr.concat(datasets, dim=concat_dim)
        return combined.sortby(concat_dim) if concat_dim in combined.coords else combined

    return xr.concat(datasets, dim=concat_dim)

