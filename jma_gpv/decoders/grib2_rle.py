"""気象庁独自 GRIB2 ランレングス圧縮（テンプレート 5.200 / 7.200）デコーダ。

引用元: bonus_codes/ch05_gis_recipes.py (decode_jma_rle_codes, map_levels_to_physical_values)
        manuscripts/ch05_GIS変換と空間集計処理.md (5.2節)
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from ..exceptions import JmaDecodeError
from .grib2_scan import decode_grib2_signed_int8, decode_grib2_signed_int32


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

    for raw_code in data_codes:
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


def decode_jma_rle_grib2(
    filepath: str | Path,
    *,
    field_index: int = 0,
    missing_level: int | None = 0,
    return_levels: bool = False,
) -> tuple[xr.DataArray, dict[str, Any]]:
    """テンプレート 5.200 / 7.200 の指定フィールドをデコードし、2次元 DataArray (lat, lon) とメタデータを返す。"""
    path = Path(filepath)
    raw = path.read_bytes()
    n_bytes = len(raw)
    pos = 0
    current_field = 0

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
        ni = nj = 0
        lat1 = lon1 = lat2 = lon2 = 0.0
        scanning_mode = 0
        pcat = pnum = pdt = ftime = -1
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
            elif sec_num == 3 and sec_len >= 72:
                ni, nj = struct.unpack(">II", sec[30:38])
                la1_r, lo1_r = struct.unpack(">II", sec[46:54])
                la2_r, lo2_r = struct.unpack(">II", sec[55:63])
                scanning_mode = sec[71]
                lat1 = decode_grib2_signed_int32(la1_r) / 1e6
                lon1 = decode_grib2_signed_int32(lo1_r) / 1e6
                lat2 = decode_grib2_signed_int32(la2_r) / 1e6
                lon2 = decode_grib2_signed_int32(lo2_r) / 1e6
            elif sec_num == 4 and sec_len >= 22:
                pdt = struct.unpack(">H", sec[7:9])[0]
                pcat = sec[9]
                pnum = sec[10]
                ftime = struct.unpack(">i", sec[18:22])[0]
            elif sec_num == 5 and sec_len >= 17:
                drt = struct.unpack(">H", sec[9:11])[0]
                if drt == 200:
                    nbit = sec[11]
                    maxv, maxm = struct.unpack(">HH", sec[12:16])
                    scale_d = decode_grib2_signed_int8(sec[16])
                    table_bytes = sec[17 : 17 + 2 * maxm]
                    if len(table_bytes) == 2 * maxm and maxm > 0:
                        raw_vals = np.frombuffer(table_bytes, dtype=">u2").astype(np.float64)
                        scaled = raw_vals * (10.0 ** (-scale_d))
                        level_table = np.concatenate([[0.0], scaled]).astype(np.float32)
                    else:
                        level_table = np.arange(max(maxv, maxm) + 1, dtype=np.float32)
            elif sec_num == 7:
                if drt == 200:
                    if current_field == field_index:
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
                        da = xr.DataArray(
                            values,
                            coords={"lat": lats, "lon": lons},
                            dims=("lat", "lon"),
                            name="jma_rle_field",
                            attrs=meta,
                        )
                        return da, meta
                    current_field += 1

            sec_pos += sec_len
        pos = msg_end

    raise JmaDecodeError(
        f"テンプレート 5.200/7.200 のフィールド index={field_index} が見つかりませんでした: {path.name}"
    )
