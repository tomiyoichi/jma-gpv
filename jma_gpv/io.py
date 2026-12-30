# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""気象庁 GPV 統一読込・メタデータ検査・DataFrame 変換モジュール。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import xarray as xr

# xarray の将来バージョンにおける結合挙動変更に伴う FutureWarning を抑制しつつ新デフォルトを有効化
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
    """Dataset の空間・気圧面座標を (lat, lon, level) に統一し、昇順・降順を正規化する。

    Args:
        ds (xr.Dataset): 座標名を正規化する対象の xarray.Dataset。
        wrap_lon_180 (bool): True の場合、0〜360 度表記の経度を -180〜180 度範囲へ折り返す。
            デフォルトは False。

    Returns:
        ds (xr.Dataset): 座標名および並び順が統一された xarray.Dataset。

    Note:
        - `latitude`→`lat`、`longitude`→`lon`、`pressure_level`/`isobaricInhPa`→`level`
          へリネームする（すでに変換先座標が存在する場合は上書きしない）。
        - 緯度 (`lat`) と経度 (`lon`) は昇順、気圧面 (`level`) は地表側（大きい hPa）から
          上空側（小さい hPa）への降順に並べ替える。
        - `wrap_lon_180=True` で折り返した際に重複経度（例: -180 と 180 の境界）が
          生じた場合は先頭を残して重複を除去する。
    """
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
            # 0..360 度系の経度を -180..180 度系へ折り返して昇順ソート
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
    """領域プリセット名または BBox タプルを数値タプル (lon_min, lon_max, lat_min, lat_max) へ解決する。

    Args:
        bbox (BBox | str): `(lon_min, lon_max, lat_min, lat_max)` 形式のタプル、
            または `BBOX_PRESETS` に登録された領域名（大小文字不問）。

    Returns:
        resolved (BBox): `(lon_min, lon_max, lat_min, lat_max)` の 4 要素タプル。

    Note:
        - 未定義のプリセット文字列が渡された場合は `JmaSpatialError` を送出する。
    """
    if isinstance(bbox, str):
        key = bbox.upper()
        if key not in BBOX_PRESETS:
            raise JmaSpatialError(f"未定義の領域プリセットです: {bbox}（利用可能: {list(BBOX_PRESETS)}）")
        return BBOX_PRESETS[key]
    return bbox


def _slice_dataset_bbox(ds: xr.Dataset, bbox: BBox | str) -> xr.Dataset:
    """Dataset を指定された緯度・経度矩形領域（BBox）で切り出す。

    Args:
        ds (xr.Dataset): 切り出し対象の xarray.Dataset。
        bbox (BBox | str): 切り出し範囲の `(lon_min, lon_max, lat_min, lat_max)` タプル
            または領域プリセット名。

    Returns:
        sub (xr.Dataset): 指定矩形内の格子点のみを含む xarray.Dataset。

    Note:
        - `lat` または `lon` 座標を持たない Dataset（点群テーブル等）はそのまま返す。
        - Dataset の経度が 0〜360 度表記で BBox に負の経度が指定された場合は、
          360 度系へ自動変換してからスライスする。
        - 切り出し結果の格子点数が 0 になる場合は `JmaSpatialError` を送出する。
    """
    lon_min, lon_max, lat_min, lat_max = _resolve_bbox(bbox)
    if "lat" not in ds.coords or "lon" not in ds.coords:
        return ds
    lons = ds["lon"].values
    # 0..360 度表記の全球格子に対し負の西経が指定された場合は 0..360 へ換算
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
    """Dataset および各変数に気象庁ローカル変数名・単位・推奨カラーマップ等のメタデータを補完する。

    Args:
        ds (xr.Dataset): メタデータを付与・補完する対象の xarray.Dataset。
        info (JmaFileInfo): `identify_file()` が推定したプロダクト識別情報。
        df_scan (pd.DataFrame | None): `scan_grib_file()` の走査結果。cfgrib 属性に
            パラメータ番号が欠落している場合のフォールバック参照に使用する。

    Returns:
        ds (xr.Dataset): 属性補完および標準短縮名へのリネームが反映された xarray.Dataset。

    Note:
        - 各 DataArray の `attrs` に `jma_name_ja`, `recommended_cmap`, `is_sparse_coastal`
          を追加し、離散カテゴリ変数には `jma_categories` も格納する。
        - `inspect_file()` が返す標準変数名（`t2m`, `r2m`, `u10`, `v10`, `dswrf`, `tide_pred` 等）と
          Dataset のデータ変数名を一致させるため、衝突がない場合に限り変数名をリネームする。
    """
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
        # 地上固定高度（2m 気温・10m 風など）の面種別コード 103 を推定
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
    """cfgrib を用いて標準 GRIB ファイルから全多次元データセットをメモリ上へ読み込む。

    Args:
        path (Path): 読み込み対象の GRIB ファイルパス（ASCII パス推奨）。
        wrap_lon_180 (bool): 経度を -180〜180 度範囲へ折り返すかどうか。デフォルトは False。

    Returns:
        loaded (list[xr.Dataset]): メモリへロードし座標正規化を適用した Dataset のリスト。

    Note:
        - `cfgrib` / `eccodes` が未導入の場合は `JmaDependencyError` を送出する。
        - 一時ファイル削除時のファイルロック競合（特に Windows）を防ぐため、
          `ds.load()` で全配列をメモリ展開した直後に元ファイルハンドルを `ds.close()` で閉じる。
        - `.idx` インデックスファイルをディスクに生成しないよう `indexpath=""` を指定する。
    """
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
    """全メッセージ走査結果から load_dataset() の引数にそのまま渡せる変数単位の要約表を生成する。

    Args:
        df_raw (pd.DataFrame): `inspect_file()` 内で生成された全メッセージ単位の詳細 DataFrame。

    Returns:
        df_summary (pd.DataFrame): 変数ごとに集約された要約 DataFrame（列: `file_index`,
            `file_name`, `variable`, `name_ja`, `units`, `param_key`, `levels_hpa`,
            `steps`, `members`, `n_fields`, `lat_range`, `lon_range`）。

    Note:
        - `levels_hpa` は降順（大きい hPa から小さい hPa）、`steps`・`members` は昇順に整理する。
        - 負値のダミー値（未設定を示す -1 等）は `steps`・`members` から除外する。
    """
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
        path (str | Path): 検査対象のファイルまたはアーカイブ（`.tar`, `.zip`, `.gz`, `.bin` 等）のパス。
        summary (bool): True（デフォルト）のとき、`load_dataset()` の各引数
            （`file_index`, `variables`, `param_keys`, `levels`, `steps`, `members`）
            にそのまま渡せる変数単位の要約表を返す。False のときは全メッセージ詳細行を返す。
        max_messages (int | None): 1 ファイルあたりの最大走査メッセージ数。None で全件走査する。

    Returns:
        df (pd.DataFrame): 格納要素のメタデータ一覧 DataFrame。

    Note:
        - GRIB1/GRIB2 はバイナリヘッダのみを軽量スキャンするため、大容量ファイルでも高速に動作する。
        - BUFR4 の場合は `inspect_bufr4_file()`、Shapefile の場合は `geopandas` で先頭 5 行の
          CRS・属性列・ジオメトリ種別を返す（Shapefile 検査には `geopandas` が必要）。
        - 対応する気象データが含まれない場合は `JmaFormatError` を送出する。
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
                # 気圧面（面種別 100）のサーフェス値は Pa 単位なので 100 で割って hPa へ変換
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
    """同一変数群が複数の多次元データセットに分断された際の結合軸を推定する。

    Args:
        group (list[xr.Dataset]): 同一データ変数セットを持つ複数 Dataset のリスト。

    Returns:
        dim_name (str | None): 結合軸として採用できる座標・次元名（`step`, `time`,
            `valid_time`, `level`, `number` の優先順）。該当しない場合は None。

    Note:
        - 候補軸が全 Dataset に座標または次元として存在し、かついずれかで次元化されているか、
          スカラー座標値が Dataset 間で異なる場合に結合軸と判定する。
    """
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
    """cfgrib.open_datasets() が返した複数の多次元データセットを、時刻・step 軸を保ったまま統合する。

    Args:
        ds_list (list[xr.Dataset]): `cfgrib.open_datasets()` から得られた 1 つ以上の Dataset。

    Returns:
        combined (xr.Dataset): 統合された単一の xarray.Dataset。

    Note:
        - 同一変数セットを持つグループは `_find_concat_dim()` で推定した軸に沿って
          `xr.concat(..., coords="different", compat="equals", join="outer", combine_attrs="override")`
          で連結し、時刻・step・気圧面・アンサンブル次元を保持する。
        - 異なる変数グループ間の統合は `xr.merge(..., compat="override", join="outer")` を試み、
          座標競合で失敗した場合はアンサンブル・時間次元・要素数が最も豊富な Dataset を返す。
    """
    if len(ds_list) == 1:
        return ds_list[0]

    # 同一データ変数集合を持つ多次元データセット同士をグルーピング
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
                # スカラー座標のままになっている Dataset は結合軸を 1 次元拡張してから連結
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
        # マージ不能時はアンサンブル次元・時間次元・データ規模を優先して代表データセットを選択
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

    標準 GRIB2 (`drt_num != 200`) と RLE (`drt_num == 200`) が混在するファイル
    （例: MSM ガイダンス）では、指定された変数群がすべて RLE の場合のみ RLE
    デコーダを使い、標準 GRIB2 変数または変数未指定時は cfgrib 側へ流す。

    Args:
        df_scan (pd.DataFrame): `scan_grib_file()` の走査結果。
        resolved_keys (Sequence[tuple[int, int, int]] | None): 指定された変数に対応する
            `(discipline, param_cat, param_num)` タプルの列。未指定時は None。

    Returns:
        use_rle (bool): RLE デコーダを使用すべき場合は True、cfgrib を使用すべき場合は False。

    Note:
        - `df_scan` が空、または `drt_num` 列が存在しない場合（GRIB1 等）は常に False を返す。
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
    """気象庁データ（GRIB2標準 / RLE / GRIB1 / BUFR4 / アーカイブ）を統一座標の xarray.Dataset として読み込む。

    Args:
        path (str | Path): 読み込むファイルまたはアーカイブ（`.tar`, `.zip`, `.gz`, `.bin` 等）のパス。
        variables (Sequence[str] | None): 抽出する標準変数名のリスト（例: `["t2m", "u10"]`）。
            `inspect_file()` の `variable` 列の値をそのまま指定できる。
        param_keys (Sequence[tuple[int, int, int]] | None): 抽出する GRIB2 パラメータキー
            `(discipline, param_cat, param_num)` のリスト。指定時は `variables` より優先される。
        levels (Sequence[float] | None): 抽出する気圧面（hPa 単位、例: `[850, 500]`）。
        steps (Sequence[int] | None): 抽出する予報時間ステップ（GRIB2 の forecast_time 値）。
        members (Sequence[int] | None): 抽出するアンサンブルメンバー番号のリスト。
        bbox (BBox | str | None): 切り出す緯度・経度範囲 `(lon_min, lon_max, lat_min, lat_max)`
            または領域プリセット名（例: `"KANTO"`, `"JAPAN"`）。
        wrap_lon_180 (bool): True のとき、0〜360 度表記の経度を -180〜180 度範囲へ折り返す。
        memory_guard_mb (float): このサイズ（MB）を超える GRIB2 ファイルを `variables` / `param_keys`
            未指定で開く場合、メモリ枯渇を防ぐため最頻出 1 要素のみを自動抽出する閾値。デフォルトは 80.0。
        field_index (int | None): RLE GRIB2 で単一フィールドのみデコードしたい場合の 0 始まりインデックス
            （タイル型 RLE で `bbox` 併用時は時刻ステップインデックスとして扱う）。
        file_index (int | None): アーカイブ内に複数 GRIB ファイルがある場合に明示選択する 0 始まりインデックス。
        missing_level (int | None): RLE GRIB2 デコード時に NaN として扱う欠測レベル値。デフォルトは 0。

    Returns:
        ds (xr.Dataset): 座標名 `(lat, lon, level)` と気象庁メタデータが正規化された xarray.Dataset。

    Note:
        - 標準 GRIB2 の読み込みには `cfgrib` / `eccodes` が必要（RLE GRIB2 および BUFR4 は外部ライブラリ不要の内蔵デコーダで動作）。
        - 64 フィールド以上を含むマルチフィールド GRIB2 は、ecCodes のシーク遅延を回避するため
          自動的に単一メッセージ列へ事前分割してから読み込む。
        - 条件に一致する変数・フィールドがない場合は `JmaVariableNotFoundError`、
          読み込み可能な形式が見つからない場合は `JmaFormatError` を送出する。
    """
    info = identify_file(path, inspect_archive=True)

    with JmaSession() as sess:
        files = sess.resolve_inputs(path)
        gribs = filter_grib_files(files)
        bufrs = filter_bufr_files(files)

        if gribs:
            # param_keys 未指定時は variables から GRIB2 パラメータキー候補を引く
            resolved_keys: list[tuple[int, int, int]] | None = list(param_keys) if param_keys else None
            if resolved_keys is None and variables:
                k_acc: list[tuple[int, int, int]] = []
                for v in variables:
                    k_acc.extend(lookup_param_keys_by_name(v))
                if k_acc:
                    resolved_keys = k_acc

            # アーカイブ内に複数 GRIB がある場合の読み込み対象ファイルを決定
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
                        # levels 指定時は気圧面（surf_type=100）も一致するファイルを優先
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

            # 複数の多次元データセットに分かれている場合は同一変数の分断 step/time 軸を結合してから統合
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
    """xarray オブジェクトまたは気象庁ファイル（GRIB2 / BUFR4 / Shapefile / ZIP）を標準スキーマの DataFrame に変換する。

    Args:
        source (xr.Dataset | xr.DataArray | str | Path): 変換元の Dataset / DataArray、
            またはファイル／アーカイブパス。
        drop_na (bool): True（デフォルト）のとき、全データ変数が NaN の行を除外する。
        include_valid_time (bool): True（デフォルト）かつ `valid_time` 列が存在する場合、
            `tz` へタイムゾーン変換する。
        tz (str | None): `valid_time` 列の変換先タイムゾーン名（例: `"Asia/Tokyo"`）。
            None の場合はタイムゾーン変換を行わない。
        bbox (BBox | str | None): 抽出する緯度・経度範囲またはプリセット名。
        **load_kwargs (Any): `source` にファイルパスを渡した際に `load_dataset()` へ転送する追加引数。

    Returns:
        df (pd.DataFrame): 主要列（`valid_time`, `step_hours`, `lat`, `lon`, `level`, `number`）を
            先頭に配置した DataFrame。

    Note:
        - BUFR4 や Shapefile を直接渡した場合は専用デコーダ／`geopandas` で読み込み、
          Shapefile は CRS を EPSG:4326（WGS84）へ統一する（`geopandas` 未導入時は `JmaDependencyError`）。
        - 0 次元（スカラー）Dataset を渡された場合も例外にならず 1 行の DataFrame へ変換する。
        - `step` 列が存在する場合は時間単位の `step_hours` 列を自動付与する。
    """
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

    # 0 次元（スカラー）Dataset は to_dataframe() が失敗するため仮次元を 1 つ追加して展開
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
    """複数ファイルまたはディレクトリ配下の気象庁データを一括読み込みし、1 つの xarray.Dataset に結合する。

    Args:
        paths (str | Path | Sequence[str | Path]): ファイルパスの列、単一ファイルパス、
            または対象ファイル群を含むディレクトリパス。
        pattern (str): `paths` にディレクトリを指定した場合の glob パターン。デフォルトは `"*"`。
        concat_dim (str): 複数 Dataset を連結する次元名（例: `"time"`, `"step"`, `"file_idx"`）。
            デフォルトは `"file_idx"`。
        **load_kwargs (Any): 各ファイルの読み込み時に `load_dataset()` へ転送するキーワード引数。

    Returns:
        combined (xr.Dataset): 全対象ファイルを `concat_dim` 軸で結合した xarray.Dataset。

    Note:
        - ディレクトリ指定時はファイル名昇順で走査する。
        - 結合対象ファイルが 1 件も見つからない場合は `JmaFormatError` を送出する。
        - `concat_dim` がすでに既存次元かつ座標として存在する場合は、結合後に座標値で昇順ソートする。
    """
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

    # 既存の時間次元（time / step / valid_time）で自動結合できる場合は優先し、結合後に昇順ソート
    if concat_dim in datasets[0].dims:
        combined = xr.concat(datasets, dim=concat_dim)
        return combined.sortby(concat_dim) if concat_dim in combined.coords else combined

    return xr.concat(datasets, dim=concat_dim)
