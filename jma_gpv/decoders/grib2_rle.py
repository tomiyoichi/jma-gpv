"""気象庁独自 GRIB2 ランレングス圧縮（テンプレート 5.200 / 7.200）デコーダ。

引用元: bonus_codes/ch05_gis_recipes.py (decode_jma_rle_codes, map_levels_to_physical_values)
        manuscripts/ch05_GIS変換と空間集計処理.md (5.2節)
"""

from __future__ import annotations

import struct
from collections import defaultdict
from pathlib import Path
from typing import Any, Collection

import numpy as np
import xarray as xr

from ..exceptions import JmaDecodeError, JmaSpatialError
from .grib2_scan import decode_grib2_signed_int8, decode_grib2_signed_int32


def _forecast_time_to_timedelta(ftime: int | None, time_unit: int) -> np.timedelta64 | None:
    """GRIB2 第4節の予報時間と単位コード (Code Table 4.4) を timedelta64[ns] に変換する。"""
    if ftime is None or time_unit == 255:
        return None
    try:
        if time_unit == 0:  # Minute
            return np.timedelta64(ftime, "m").astype("timedelta64[ns]")
        if time_unit == 1:  # Hour
            return np.timedelta64(ftime, "h").astype("timedelta64[ns]")
        if time_unit == 2:  # Day
            return np.timedelta64(ftime, "D").astype("timedelta64[ns]")
        if time_unit == 10:  # 3 hours
            return np.timedelta64(ftime * 3, "h").astype("timedelta64[ns]")
        if time_unit == 11:  # 6 hours
            return np.timedelta64(ftime * 6, "h").astype("timedelta64[ns]")
        if time_unit == 12:  # 12 hours
            return np.timedelta64(ftime * 12, "h").astype("timedelta64[ns]")
        if time_unit == 13:  # Second
            return np.timedelta64(ftime, "s").astype("timedelta64[ns]")
        return np.timedelta64(ftime, "h").astype("timedelta64[ns]")
    except (OverflowError, ValueError):
        return None


def _parse_grib2_datetime64(yr: int, mo: int, dy: int, hr: int, mn: int, sc: int) -> np.datetime64 | None:
    """GRIB2 の年月日時分秒を datetime64[ns] (UTC naive) へ変換する。"""
    if not (1900 <= yr <= 2200 and 1 <= mo <= 12 and 1 <= dy <= 31 and 0 <= hr <= 23 and 0 <= mn <= 59 and 0 <= sc <= 59):
        return None
    try:
        return np.datetime64(f"{yr:04d}-{mo:02d}-{dy:02d}T{hr:02d}:{mn:02d}:{sc:02d}", "ns")
    except ValueError:
        return None


def decode_jma_rle_codes(
    data_codes: np.ndarray,
    nbit: int,
    max_val_v: int,
    expected_size: int | None = None,
) -> np.ndarray:
    """気象庁 GRIB2（テンプレート 5.200 / 7.200）の第7節符号列からレベル番号列を展開する。"""
    lngu = (2**nbit) - 1 - max_val_v
    if lngu <= 0:
        raise JmaDecodeError(f"不正なランレングス基数です (nbit={nbit}, max_val_v={max_val_v}, lngu={lngu})。")

    decoded: list[int] = []
    current_level: int | None = None
    run_length = 0
    factor = 1

    def flush() -> None:
        nonlocal run_length
        if current_level is not None and run_length > 0:
            decoded.extend([current_level] * run_length)
        run_length = 0

    codes_iter = data_codes.tolist() if isinstance(data_codes, np.ndarray) else data_codes
    for raw_code in codes_iter:
        code = int(raw_code)
        if code <= max_val_v:
            flush()
            current_level = code
            run_length = 1
            factor = 1
        else:
            if current_level is None:
                raise JmaDecodeError("レベル値の前にランレングス符号が出現しました。")
            digit = code - (max_val_v + 1)
            run_length += digit * factor
            factor *= lngu

    flush()

    if expected_size is not None and len(decoded) != expected_size:
        raise JmaDecodeError(f"展開後の格子数が一致しません: {len(decoded)} != {expected_size}")
    return np.asarray(decoded, dtype=np.int32)


def map_levels_to_physical_values(
    levels: np.ndarray,
    level_table: np.ndarray,
    ny: int | None = None,
    nx: int | None = None,
    missing_level: int | None = 0,
) -> np.ndarray:
    """展開済みのレベル番号列を代表値テーブルで物理量（float32）に変換する。"""
    arr = levels.reshape(ny, nx) if (ny is not None and nx is not None) else levels
    safe_idx = np.clip(arr, 0, len(level_table) - 1)
    values = level_table[safe_idx].astype(np.float32)
    if missing_level is not None:
        values[arr == missing_level] = np.nan
    return values


def _unpack_nbits(payload: bytes, nbit: int) -> np.ndarray:
    """バイト列を nbit 幅の符号なし整数配列へ高速展開する。"""
    if nbit == 8:
        return np.frombuffer(payload, dtype=np.uint8)
    if nbit == 16:
        n = len(payload) // 2
        return np.frombuffer(payload[: n * 2], dtype=">u2")
    if nbit == 4:
        b = np.frombuffer(payload, dtype=np.uint8)
        out = np.empty(b.size * 2, dtype=np.uint8)
        out[0::2] = (b >> 4) & 0x0F
        out[1::2] = b & 0x0F
        return out
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    n_vals = len(bits) // nbit
    bits = bits[: n_vals * nbit].reshape(n_vals, nbit)
    weights = 1 << np.arange(nbit - 1, -1, -1, dtype=np.int64)
    return (bits @ weights).astype(np.int32)


def _iter_rle_fields(
    filepath: str | Path,
    *,
    param_keys: Collection[tuple[int, int, int]] | None = None,
    steps: Collection[int] | None = None,
    missing_level: int | None = 0,
    return_levels: bool = False,
    target_field_index: int | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    target_step_index: int | None = None,
) -> list[dict[str, Any]]:
    """GRIB2 ファイル内のテンプレート 5.200 / 7.200 フィールドを走査してデコードする内部ヘルパー。"""
    path = Path(filepath)
    raw = path.read_bytes()
    n_bytes = len(raw)
    pos = 0
    current_field = 0
    key_set = set(param_keys) if param_keys is not None else None
    step_set = {int(s) for s in steps} if steps is not None else None
    seen_time_keys: dict[tuple[int, int, int], list[tuple[Any, Any, Any]]] = defaultdict(list)
    results: list[dict[str, Any]] = []

    while pos < n_bytes:
        idx = raw.find(b"GRIB", pos)
        if idx < 0 or idx + 16 > n_bytes:
            break
        edition = raw[idx + 7]
        if edition != 2:
            pos = idx + 4
            continue
        discipline = raw[idx + 6]
        total_len = struct.unpack(">Q", raw[idx + 8 : idx + 16])[0]
        msg_end = min(idx + total_len, n_bytes)

        sec_pos = idx + 16
        ref_time_str = ""
        ref_time_np: np.datetime64 | None = None
        ni = nj = 0
        lat1 = lon1 = lat2 = lon2 = 0.0
        di = dj = 0.0
        scanning_mode = 0
        pcat = pnum = pdt = ftime = -1
        time_unit = 1
        end_time_np: np.datetime64 | None = None
        drt = nbit = maxv = maxm = scale_d = 0
        level_table = np.array([0.0], dtype=np.float32)

        while sec_pos + 5 <= msg_end:
            if raw[sec_pos : sec_pos + 4] == b"7777":
                break
            sec_len = struct.unpack(">I", raw[sec_pos : sec_pos + 4])[0]
            sec_num = raw[sec_pos + 4]
            if sec_len < 5 or sec_pos + sec_len > msg_end:
                break
            sec = raw[sec_pos : sec_pos + sec_len]

            if sec_num == 1 and sec_len >= 19:
                yr, mo, dy, hr, mn, sc = struct.unpack(">HBBBBB", sec[12:19])
                ref_time_str = f"{yr:04d}-{mo:02d}-{dy:02d} {hr:02d}:{mn:02d}:{sc:02d}Z"
                ref_time_np = _parse_grib2_datetime64(yr, mo, dy, hr, mn, sc)
            elif sec_num == 3 and sec_len >= 72:
                ni, nj = struct.unpack(">II", sec[30:38])
                la1_r, lo1_r = struct.unpack(">II", sec[46:54])
                la2_r, lo2_r = struct.unpack(">II", sec[55:63])
                di_r, dj_r = struct.unpack(">II", sec[63:71])
                scanning_mode = sec[71]
                lat1 = decode_grib2_signed_int32(la1_r) / 1e6
                lon1 = decode_grib2_signed_int32(lo1_r) / 1e6
                lat2 = decode_grib2_signed_int32(la2_r) / 1e6
                lon2 = decode_grib2_signed_int32(lo2_r) / 1e6
                di = (di_r / 1e6) if di_r != 0xFFFFFFFF else 0.0
                dj = (dj_r / 1e6) if dj_r != 0xFFFFFFFF else 0.0
            elif sec_num == 4 and sec_len >= 22:
                pdt = struct.unpack(">H", sec[7:9])[0]
                pcat = sec[9]
                pnum = sec[10]
                time_unit = sec[17]
                ftime_raw = struct.unpack(">I", sec[18:22])[0]
                ftime = None if ftime_raw == 0xFFFFFFFF else decode_grib2_signed_int32(ftime_raw)
                end_time_np = None
                if pdt in (8, 11) and sec_len >= 41:
                    eyr, emo, edy, ehr, emn, esc = struct.unpack(">HBBBBB", sec[34:41])
                    end_time_np = _parse_grib2_datetime64(eyr, emo, edy, ehr, emn, esc)
            elif sec_num == 5 and sec_len >= 17:
                drt = struct.unpack(">H", sec[9:11])[0]
                if drt == 200:
                    nbit = sec[11]
                    maxv, maxm = struct.unpack(">HH", sec[12:16])
                    scale_d = decode_grib2_signed_int8(sec[16])
                    table_bytes = sec[17 : 17 + 2 * maxm]
                    if len(table_bytes) == 2 * maxm and maxm > 0:
                        # GRIB2 テンプレート 5.200 の代表値は 16bit 符号付き絶対値表現（最上位ビットが符号）
                        raw_u2 = np.frombuffer(table_bytes, dtype=">u2")
                        raw_vals = np.where(
                            (raw_u2 & 0x8000) != 0,
                            -((raw_u2 & 0x7FFF).astype(np.float64)),
                            raw_u2.astype(np.float64),
                        )
                        scaled = raw_vals * (10.0 ** (-scale_d))
                        level_table = np.concatenate([[0.0], scaled]).astype(np.float32)
                    else:
                        level_table = np.arange(max(maxv, maxm) + 1, dtype=np.float32)
            elif sec_num == 7:
                if drt == 200:
                    key = (discipline, pcat, pnum)
                    if key_set is not None and key not in key_set:
                        sec_pos += sec_len
                        continue

                    if end_time_np is not None and ref_time_np is not None:
                        valid_time_np: np.datetime64 | None = end_time_np
                        step_td: np.timedelta64 | None = (end_time_np - ref_time_np).astype("timedelta64[ns]")
                    else:
                        step_td = _forecast_time_to_timedelta(ftime, time_unit)
                        if ref_time_np is not None and step_td is not None:
                            try:
                                valid_time_np = ref_time_np + step_td
                            except (OverflowError, ValueError):
                                valid_time_np = None
                        else:
                            valid_time_np = None

                    if step_set is not None:
                        step_hours = (
                            int(round(float(step_td / np.timedelta64(1, "h"))))
                            if step_td is not None
                            else ftime
                        )
                        if ftime not in step_set and step_hours not in step_set:
                            sec_pos += sec_len
                            continue

                    time_key = (ref_time_np, step_td, valid_time_np)
                    if target_step_index is not None:
                        tlist = seen_time_keys[key]
                        if time_key not in tlist:
                            tlist.append(time_key)
                        if tlist.index(time_key) != target_step_index:
                            sec_pos += sec_len
                            continue

                    if bbox is not None:
                        b_lon_min, b_lon_max, b_lat_min, b_lat_max = bbox
                        t_lat_min, t_lat_max = (lat1, lat2) if lat1 <= lat2 else (lat2, lat1)
                        t_lon_min, t_lon_max = (lon1, lon2) if lon1 <= lon2 else (lon2, lon1)
                        if (
                            t_lat_max < b_lat_min
                            or t_lat_min > b_lat_max
                            or t_lon_max < b_lon_min
                            or t_lon_min > b_lon_max
                        ):
                            sec_pos += sec_len
                            continue

                    should_decode = target_field_index is None or current_field == target_field_index
                    if should_decode:
                        codes = _unpack_nbits(sec[5:], nbit)
                        expected = ni * nj
                        levels = decode_jma_rle_codes(codes, nbit=nbit, max_val_v=maxv, expected_size=expected)
                        if return_levels:
                            values = levels.reshape(nj, ni).astype(np.float32)
                            if missing_level is not None:
                                values[levels.reshape(nj, ni) == missing_level] = np.nan
                        else:
                            values = map_levels_to_physical_values(
                                levels, level_table, ny=nj, nx=ni, missing_level=missing_level
                            )

                        lats = np.linspace(lat1, lat2, nj)
                        lons = np.linspace(lon1, lon2, ni)
                        if lats[0] > lats[-1]:
                            lats = lats[::-1]
                            values = values[::-1, :]
                        if lons[0] > lons[-1]:
                            lons = lons[::-1]
                            values = values[:, ::-1]

                        dlat_val = abs(lat2 - lat1) / (nj - 1) if nj > 1 else dj
                        dlon_val = abs(lon2 - lon1) / (ni - 1) if ni > 1 else di

                        meta = {
                            "ref_time_utc": ref_time_str,
                            "discipline": discipline,
                            "pdt": pdt,
                            "param_cat": pcat,
                            "param_num": pnum,
                            "forecast_time": ftime,
                            "drt_num": drt,
                            "nbit": nbit,
                            "maxv": maxv,
                            "maxm": maxm,
                            "scale_d": scale_d,
                            "ni": ni,
                            "nj": nj,
                            "scanning_mode": scanning_mode,
                            "has_level_table": bool(maxm > 0 and len(sec) > 5),
                            "level_table_sample": level_table[:10].tolist(),
                        }
                        results.append(
                            {
                                "key": key,
                                "values": values,
                                "lats": lats,
                                "lons": lons,
                                "dlat": dlat_val,
                                "dlon": dlon_val,
                                "ref_time": ref_time_np,
                                "step": step_td,
                                "valid_time": valid_time_np,
                                "meta": meta,
                            }
                        )
                        if target_field_index is not None:
                            return results
                    current_field += 1

            sec_pos += sec_len
        pos = msg_end

    return results


def decode_jma_rle_grib2(
    filepath: str | Path,
    *,
    field_index: int = 0,
    param_keys: Collection[tuple[int, int, int]] | None = None,
    missing_level: int | None = 0,
    return_levels: bool = False,
) -> tuple[xr.DataArray, dict[str, Any]]:
    """テンプレート 5.200 / 7.200 の指定フィールドをデコードし、2次元 DataArray (lat, lon) とメタデータを返す。"""
    path = Path(filepath)
    decoded = _iter_rle_fields(
        path,
        param_keys=param_keys,
        missing_level=missing_level,
        return_levels=return_levels,
        target_field_index=field_index,
    )
    if not decoded:
        raise JmaDecodeError(
            f"テンプレート 5.200/7.200 のフィールド index={field_index} が見つかりませんでした: {path.name}"
        )
    item = decoded[0]
    coords: dict[str, Any] = {"lat": item["lats"], "lon": item["lons"]}
    if item["ref_time"] is not None:
        coords["time"] = item["ref_time"]
    if item["step"] is not None:
        coords["step"] = item["step"]
    if item["valid_time"] is not None:
        coords["valid_time"] = item["valid_time"]
    da = xr.DataArray(
        item["values"],
        coords=coords,
        dims=("lat", "lon"),
        name="jma_rle_field",
        attrs=item["meta"],
    )
    return da, item["meta"]


def _build_mosaic_grid(
    tiles: list[dict[str, Any]],
    *,
    bbox: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """複数タイル（250m/1km 混在を含む）から最高解像度に合わせた共通規則格子 (lats, lons) を構築する。"""
    pos_dlats = [float(t["dlat"]) for t in tiles if t.get("dlat", 0.0) > 0]
    pos_dlons = [float(t["dlon"]) for t in tiles if t.get("dlon", 0.0) > 0]
    dlat = min(pos_dlats) if pos_dlats else 1e-3
    dlon = min(pos_dlons) if pos_dlons else 1e-3

    # 最高解像度タイルの格子位相に合わせて補間誤差をゼロにする
    ref = next((t for t in tiles if t.get("dlat", 0.0) > 0 and t["dlat"] <= dlat * 1.01), tiles[0])
    lat_origin = float(ref["lats"][0])
    lon_origin = float(ref["lons"][0])

    u_lat_min = min(float(t["lats"][0]) for t in tiles)
    u_lat_max = max(float(t["lats"][-1]) for t in tiles)
    u_lon_min = min(float(t["lons"][0]) for t in tiles)
    u_lon_max = max(float(t["lons"][-1]) for t in tiles)
    if bbox is not None:
        b_lon_min, b_lon_max, b_lat_min, b_lat_max = bbox
        u_lat_min = max(u_lat_min, b_lat_min)
        u_lat_max = min(u_lat_max, b_lat_max)
        u_lon_min = max(u_lon_min, b_lon_min)
        u_lon_max = min(u_lon_max, b_lon_max)

    j0 = int(np.floor((u_lat_min - lat_origin) / dlat + 1e-6))
    j1 = int(np.ceil((u_lat_max - lat_origin) / dlat - 1e-6))
    i0 = int(np.floor((u_lon_min - lon_origin) / dlon + 1e-6))
    i1 = int(np.ceil((u_lon_max - lon_origin) / dlon - 1e-6))
    if j1 < j0:
        j1 = j0
    if i1 < i0:
        i1 = i0

    target_lats = lat_origin + np.arange(j0, j1 + 1, dtype=np.float64) * dlat
    target_lons = lon_origin + np.arange(i0, i1 + 1, dtype=np.float64) * dlon
    return target_lats, target_lons


def _mosaic_rle_tiles(
    tiles: list[dict[str, Any]],
    target_lats: np.ndarray,
    target_lons: np.ndarray,
) -> np.ndarray:
    """同一時刻の複数領域タイルを粗格子→細格子の順に共通格子へモザイク合成する。"""
    canvas = np.full((len(target_lats), len(target_lons)), np.nan, dtype=np.float32)
    # 粗解像度（例: 1km海上）を先に敷き、高解像度（例: 250m陸上・沿岸）で上書きする
    ordered = sorted(
        tiles,
        key=lambda t: -(max(float(t.get("dlat", 0.0)), 1e-9) * max(float(t.get("dlon", 0.0)), 1e-9)),
    )
    for t in ordered:
        t_lats = t["lats"]
        t_lons = t["lons"]
        t_vals = t["values"]
        t_dlat = float(t.get("dlat", 0.0)) or 1e-6
        t_dlon = float(t.get("dlon", 0.0)) or 1e-6

        y_idx = np.where(
            (target_lats >= float(t_lats[0]) - 0.5 * t_dlat - 1e-7)
            & (target_lats <= float(t_lats[-1]) + 0.5 * t_dlat + 1e-7)
        )[0]
        x_idx = np.where(
            (target_lons >= float(t_lons[0]) - 0.5 * t_dlon - 1e-7)
            & (target_lons <= float(t_lons[-1]) + 0.5 * t_dlon + 1e-7)
        )[0]
        if y_idx.size == 0 or x_idx.size == 0:
            continue

        src_y = np.clip(np.rint((target_lats[y_idx] - float(t_lats[0])) / t_dlat).astype(np.intp), 0, len(t_lats) - 1)
        src_x = np.clip(np.rint((target_lons[x_idx] - float(t_lons[0])) / t_dlon).astype(np.intp), 0, len(t_lons) - 1)
        patch = t_vals[np.ix_(src_y, src_x)]
        valid = np.isfinite(patch)
        if np.any(valid):
            sub = canvas[np.ix_(y_idx, x_idx)]
            sub[valid] = patch[valid]
            canvas[np.ix_(y_idx, x_idx)] = sub
    return canvas


def decode_jma_rle_grib2_all(
    filepath: str | Path,
    *,
    param_keys: Collection[tuple[int, int, int]] | None = None,
    steps: Collection[int] | None = None,
    missing_level: int | None = 0,
    return_levels: bool = False,
    bbox: tuple[float, float, float, float] | None = None,
    step_index: int | None = None,
) -> list[tuple[xr.DataArray, dict[str, Any]]]:
    """テンプレート 5.200 / 7.200 の一致する全フィールドをデコードし、要素ごとに時系列結合（タイル分割時はモザイク合成）した DataArray 群を返す。"""
    path = Path(filepath)
    decoded = _iter_rle_fields(
        path,
        param_keys=param_keys,
        steps=steps,
        missing_level=missing_level,
        return_levels=return_levels,
        target_field_index=None,
        bbox=bbox,
        target_step_index=step_index,
    )
    if not decoded:
        if bbox is not None:
            raise JmaSpatialError(f"指定矩形 {bbox} に含まれる格子点がありません。")
        raise JmaDecodeError(
            f"テンプレート 5.200/7.200 の該当フィールドが見つかりませんでした: {path.name}"
        )

    grouped: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
    for item in decoded:
        grouped[item["key"]].append(item)

    out: list[tuple[xr.DataArray, dict[str, Any]]] = []
    for items in grouped.values():
        # 同一時刻に複数領域タイルが存在する場合（高解像度降水ナウキャスト等）は時刻ごとにモザイク合成する
        by_time: dict[tuple[Any, Any, Any], list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_time[(it["ref_time"], it["step"], it["valid_time"])].append(it)
        if any(len(t_items) > 1 for t_items in by_time.values()):
            common_lats, common_lons = _build_mosaic_grid(items, bbox=bbox)
            merged_items: list[dict[str, Any]] = []
            for t_items in by_time.values():
                canvas = _mosaic_rle_tiles(t_items, common_lats, common_lons)
                base = t_items[0]
                meta = dict(base["meta"])
                meta["ni"] = len(common_lons)
                meta["nj"] = len(common_lats)
                meta["n_tiles_mosaicked"] = len(t_items)
                merged_items.append(
                    {
                        "key": base["key"],
                        "values": canvas,
                        "lats": common_lats,
                        "lons": common_lons,
                        "ref_time": base["ref_time"],
                        "step": base["step"],
                        "valid_time": base["valid_time"],
                        "meta": meta,
                    }
                )
            items = merged_items

        if len(items) == 1:
            it = items[0]
            coords: dict[str, Any] = {"lat": it["lats"], "lon": it["lons"]}
            if it["ref_time"] is not None:
                coords["time"] = it["ref_time"]
            if it["step"] is not None:
                coords["step"] = it["step"]
            if it["valid_time"] is not None:
                coords["valid_time"] = it["valid_time"]
            da = xr.DataArray(
                it["values"],
                coords=coords,
                dims=("lat", "lon"),
                name="jma_rle_field",
                attrs=it["meta"],
            )
            out.append((da, it["meta"]))
            continue

        # 同一要素内で複数格子サイズが混在する場合は最頻出サイズを採用
        shape_counts: dict[tuple[int, int], int] = defaultdict(int)
        for it in items:
            shape_counts[it["values"].shape] += 1
        dominant_shape = max(shape_counts, key=lambda s: shape_counts[s])
        same_shape = [it for it in items if it["values"].shape == dominant_shape]

        if all(it["valid_time"] is not None for it in same_shape):
            same_shape.sort(key=lambda it: (it["valid_time"], it["step"]))
        elif all(it["step"] is not None for it in same_shape):
            same_shape.sort(key=lambda it: it["step"])

        ref0 = same_shape[0]
        stacked = np.stack([it["values"] for it in same_shape], axis=0)
        steps_list = [it["step"] for it in same_shape]
        vtimes_list = [it["valid_time"] for it in same_shape]
        rtimes_set = {it["ref_time"] for it in same_shape if it["ref_time"] is not None}

        if all(s is not None for s in steps_list) and len(set(steps_list)) == len(same_shape) and len(rtimes_set) <= 1:
            coords = {
                "step": np.array(steps_list, dtype="timedelta64[ns]"),
                "lat": ref0["lats"],
                "lon": ref0["lons"],
            }
            if ref0["ref_time"] is not None:
                coords["time"] = ref0["ref_time"]
            if all(vt is not None for vt in vtimes_list):
                coords["valid_time"] = ("step", np.array(vtimes_list, dtype="datetime64[ns]"))
            da = xr.DataArray(
                stacked,
                coords=coords,
                dims=("step", "lat", "lon"),
                name="jma_rle_field",
                attrs=ref0["meta"],
            )
        elif all(vt is not None for vt in vtimes_list) and len(set(vtimes_list)) == len(same_shape):
            coords = {
                "valid_time": np.array(vtimes_list, dtype="datetime64[ns]"),
                "lat": ref0["lats"],
                "lon": ref0["lons"],
            }
            da = xr.DataArray(
                stacked,
                coords=coords,
                dims=("valid_time", "lat", "lon"),
                name="jma_rle_field",
                attrs=ref0["meta"],
            )
        else:
            coords = {
                "step": np.arange(len(same_shape), dtype=np.int64),
                "lat": ref0["lats"],
                "lon": ref0["lons"],
            }
            if ref0["ref_time"] is not None:
                coords["time"] = ref0["ref_time"]
            da = xr.DataArray(
                stacked,
                coords=coords,
                dims=("step", "lat", "lon"),
                name="jma_rle_field",
                attrs=ref0["meta"],
            )
        out.append((da, ref0["meta"]))

    return out
