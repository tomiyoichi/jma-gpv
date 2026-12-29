# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""純Python GRIB1/GRIB2 高速バイナリスキャナおよびサブセット抽出器。

memoryview を用いて第7節（データ本体）のコピーを避け、200MB超の大容量GRIB2でも
ecCodes/cfgrib をフリーズさせずに高速スキャン・軽量サブセット切り出しを行う。
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Collection

import numpy as np
import pandas as pd


def decode_grib2_signed_int32(raw: int) -> int:
    """GRIB2 符号・絶対値表現の 32bit 整数を Python 整数へ変換する。"""
    if raw & 0x80000000:
        return -(raw & 0x7FFFFFFF)
    return raw


def decode_grib2_signed_int8(raw: int) -> int:
    """GRIB2 符号・絶対値表現の 8bit 整数（尺度因子等）を変換する。"""
    if raw & 0x80:
        return -(raw & 0x7F)
    return raw


def scan_grib_file(filepath: str | Path, *, max_messages: int | None = None) -> pd.DataFrame:
    """ecCodes に依存せず GRIB1/GRIB2 ファイルの全フィールドのヘッダ情報を一覧化する。"""
    path = Path(filepath)
    raw = path.read_bytes()
    mv = memoryview(raw)
    n_bytes = len(raw)
    pos = 0
    records: list[dict[str, Any]] = []
    msg_idx = 0

    while pos < n_bytes:
        if max_messages is not None and msg_idx >= max_messages:
            break
        idx = raw.find(b"GRIB", pos)
        if idx < 0 or idx + 16 > n_bytes:
            break
        edition = raw[idx + 7]
        if edition == 1:
            total_len = (raw[idx + 4] << 16) | (raw[idx + 5] << 8) | raw[idx + 6]
            records.append(
                {
                    "msg_idx": msg_idx,
                    "edition": 1,
                    "discipline": -1,
                    "total_length": total_len,
                    "ref_time_utc": "",
                    "ni": -1,
                    "nj": -1,
                    "lat_range": "",
                    "lon_range": "",
                    "pdt": -1,
                    "param_cat": -1,
                    "param_num": -1,
                    "surf_type": -1,
                    "surf_val": np.nan,
                    "pert_num": -1,
                    "forecast_time": -1,
                    "drt_num": -1,
                    "nbit": -1,
                    "maxv": -1,
                    "maxm": -1,
                    "scale_d": -1,
                    "offset": idx,
                }
            )
            msg_idx += 1
            pos = idx + max(total_len, 8)
            continue

        if edition != 2:
            pos = idx + 4
            continue

        discipline = raw[idx + 6]
        total_len = struct.unpack_from(">Q", mv, idx + 8)[0]
        msg_end = min(idx + total_len, n_bytes)

        sec_pos = idx + 16
        ref_time_str = ""
        ni = nj = 0
        lat1 = lon1 = lat2 = lon2 = np.nan
        pcat = pnum = pdt = ftime = -1
        surf_type = -1
        surf_val = np.nan
        pert_num = -1
        drt = nbit = maxv = maxm = scale_d = -1

        while sec_pos + 5 <= msg_end:
            if max_messages is not None and msg_idx >= max_messages:
                break
            if raw[sec_pos : sec_pos + 4] == b"7777":
                break
            sec_len = struct.unpack_from(">I", mv, sec_pos)[0]
            sec_num = raw[sec_pos + 4]
            if sec_len < 5 or sec_pos + sec_len > msg_end:
                break

            if sec_num == 1 and sec_len >= 19:
                yr, mo, dy, hr, mn, sc = struct.unpack_from(">HBBBBB", mv, sec_pos + 12)
                ref_time_str = f"{yr:04d}-{mo:02d}-{dy:02d} {hr:02d}:{mn:02d}:{sc:02d}Z"
            elif sec_num == 3 and sec_len >= 72:
                gdt = struct.unpack_from(">H", mv, sec_pos + 12)[0]
                if gdt == 0:
                    ni, nj = struct.unpack_from(">II", mv, sec_pos + 30)
                    la1_r, lo1_r = struct.unpack_from(">II", mv, sec_pos + 46)
                    la2_r, lo2_r = struct.unpack_from(">II", mv, sec_pos + 55)
                    lat1 = decode_grib2_signed_int32(la1_r) / 1e6
                    lon1 = decode_grib2_signed_int32(lo1_r) / 1e6
                    lat2 = decode_grib2_signed_int32(la2_r) / 1e6
                    lon2 = decode_grib2_signed_int32(lo2_r) / 1e6
            elif sec_num == 4 and sec_len >= 22:
                pdt = struct.unpack_from(">H", mv, sec_pos + 7)[0]
                pcat = raw[sec_pos + 9]
                pnum = raw[sec_pos + 10]
                ftime = struct.unpack_from(">i", mv, sec_pos + 18)[0]
                surf_type = -1
                surf_val = np.nan
                pert_num = -1
                if sec_len >= 28:
                    surf_type = raw[sec_pos + 22]
                    s_scale_raw = raw[sec_pos + 23]
                    s_val_raw = struct.unpack_from(">I", mv, sec_pos + 24)[0]
                    if surf_type != 255 and s_scale_raw != 255 and s_val_raw != 0xFFFFFFFF:
                        s_scale = decode_grib2_signed_int8(s_scale_raw)
                        s_val = decode_grib2_signed_int32(s_val_raw)
                        surf_val = float(s_val) * (10.0 ** (-s_scale))
                if pdt in (1, 11) and sec_len >= 36:
                    pert_num = raw[sec_pos + 35]
            elif sec_num == 5 and sec_len >= 11:
                drt = struct.unpack_from(">H", mv, sec_pos + 9)[0]
                if drt == 200 and sec_len >= 17:
                    nbit = raw[sec_pos + 11]
                    maxv, maxm = struct.unpack_from(">HH", mv, sec_pos + 12)
                    scale_d = decode_grib2_signed_int8(raw[sec_pos + 16])
                else:
                    nbit = maxv = maxm = scale_d = -1
                records.append(
                    {
                        "msg_idx": msg_idx,
                        "edition": 2,
                        "discipline": discipline,
                        "total_length": total_len,
                        "ref_time_utc": ref_time_str,
                        "ni": ni,
                        "nj": nj,
                        "lat_range": f"{min(lat1, lat2):.3f}..{max(lat1, lat2):.3f}" if np.isfinite(lat1) else "",
                        "lon_range": f"{min(lon1, lon2):.3f}..{max(lon1, lon2):.3f}" if np.isfinite(lon1) else "",
                        "pdt": pdt,
                        "param_cat": pcat,
                        "param_num": pnum,
                        "surf_type": surf_type,
                        "surf_val": surf_val,
                        "pert_num": pert_num,
                        "forecast_time": ftime,
                        "drt_num": drt,
                        "nbit": nbit,
                        "maxv": maxv,
                        "maxm": maxm,
                        "scale_d": scale_d,
                        "offset": idx,
                    }
                )
                msg_idx += 1

            sec_pos += sec_len
        pos = msg_end

    return pd.DataFrame(records)


def extract_grib2_subset(
    filepath: str | Path,
    output_path: str | Path,
    *,
    param_keys: Collection[tuple[int, int, int]] | None = None,
    discipline: int | None = None,
    param_cat: int | None = None,
    param_num: int | None = None,
    surf_type: int | None = None,
    surf_val: float | None = None,
    surf_vals: Collection[float] | None = None,
    pdt: int | None = None,
    steps: Collection[int] | None = None,
    members: Collection[int] | None = None,
    pert_num_min: int | None = None,
    max_fields: int | None = None,
) -> int:
    """大容量 GRIB2 から純 Python 走査で条件一致フィールドのみを軽量サブセット GRIB2 に書き出す。

    単一フィールド・複数フィールド連結メッセージおよび共有ビットマップ (sec6[5]==254) の両方に対応。
    """
    src = Path(filepath)
    dst = Path(output_path)
    raw = src.read_bytes()
    mv = memoryview(raw)
    n_bytes = len(raw)
    pos = 0
    written = 0

    key_set = set(param_keys) if param_keys is not None else None
    step_set = set(steps) if steps is not None else None
    member_set = set(members) if members is not None else None
    sval_list = [float(v) for v in surf_vals] if surf_vals is not None else ([float(surf_val)] if surf_val is not None else None)

    with dst.open("wb") as out_f:
        while pos < n_bytes:
            idx = raw.find(b"GRIB", pos)
            if idx < 0 or idx + 16 > n_bytes:
                break
            edition = raw[idx + 7]
            if edition != 2:
                pos = idx + 4
                continue
            f_disc = raw[idx + 6]
            total_len = struct.unpack_from(">Q", mv, idx + 8)[0]
            msg_end = min(idx + total_len, n_bytes)

            sec0_prefix = mv[idx : idx + 8]
            sec1: memoryview | None = None
            sec2: memoryview | None = None
            sec3: memoryview | None = None
            sec4: memoryview | None = None
            sec5: memoryview | None = None
            sec6: memoryview | None = None
            last_bitmap_sec6: memoryview | None = None
            cur_match = False

            sec_pos = idx + 16
            while sec_pos + 5 <= msg_end:
                if raw[sec_pos : sec_pos + 4] == b"7777":
                    break
                sec_len = struct.unpack_from(">I", mv, sec_pos)[0]
                sec_num = raw[sec_pos + 4]
                if sec_len < 5 or sec_pos + sec_len > msg_end:
                    break
                sec_view = mv[sec_pos : sec_pos + sec_len]

                if sec_num == 1:
                    sec1 = sec_view
                    sec2 = None
                elif sec_num == 2:
                    sec2 = sec_view
                elif sec_num == 3:
                    sec3 = sec_view
                    sec6 = None
                    last_bitmap_sec6 = None
                elif sec_num == 4 and sec_len >= 22:
                    sec4 = sec_view
                    f_pdt = struct.unpack_from(">H", mv, sec_pos + 7)[0]
                    f_cat = raw[sec_pos + 9]
                    f_num = raw[sec_pos + 10]
                    f_time = struct.unpack_from(">i", mv, sec_pos + 18)[0]

                    cur_match = True
                    if key_set is not None:
                        cur_match = (f_disc, f_cat, f_num) in key_set
                    else:
                        if discipline is not None:
                            cur_match = cur_match and (f_disc == discipline)
                        if param_cat is not None:
                            cur_match = cur_match and (f_cat == param_cat)
                        if param_num is not None:
                            cur_match = cur_match and (f_num == param_num)

                    if cur_match and pdt is not None:
                        cur_match = f_pdt == pdt
                    if cur_match and step_set is not None:
                        cur_match = f_time in step_set
                    if cur_match and surf_type is not None:
                        cur_match = sec_len >= 23 and raw[sec_pos + 22] == surf_type
                    if cur_match and sval_list is not None:
                        if sec_len >= 28:
                            s_scale_raw = raw[sec_pos + 23]
                            s_val_raw = struct.unpack_from(">I", mv, sec_pos + 24)[0]
                            if s_scale_raw != 255 and s_val_raw != 0xFFFFFFFF:
                                f_sval = float(decode_grib2_signed_int32(s_val_raw)) * (
                                    10.0 ** (-decode_grib2_signed_int8(s_scale_raw))
                                )
                                cur_match = any(abs(f_sval - target) <= 1e-3 * max(1.0, abs(target)) for target in sval_list)
                            else:
                                cur_match = False
                        else:
                            cur_match = False
                    if cur_match and (pert_num_min is not None or member_set is not None):
                        if f_pdt in (1, 11) and sec_len >= 36:
                            f_pert = raw[sec_pos + 35]
                            if pert_num_min is not None and f_pert < pert_num_min:
                                cur_match = False
                            if member_set is not None and f_pert not in member_set:
                                cur_match = False
                        else:
                            cur_match = False
                elif sec_num == 5:
                    sec5 = sec_view
                elif sec_num == 6:
                    sec6 = sec_view
                    if sec_len >= 6 and raw[sec_pos + 5] == 0:
                        last_bitmap_sec6 = sec_view
                elif sec_num == 7:
                    if (
                        cur_match
                        and sec1 is not None
                        and sec3 is not None
                        and sec4 is not None
                        and sec5 is not None
                        and sec6 is not None
                    ):
                        use_sec6 = (
                            last_bitmap_sec6
                            if (len(sec6) >= 6 and sec6[5] == 254 and last_bitmap_sec6 is not None)
                            else sec6
                        )
                        body_len = (
                            len(sec1)
                            + (len(sec2) if sec2 is not None else 0)
                            + len(sec3)
                            + len(sec4)
                            + len(sec5)
                            + len(use_sec6)
                            + len(sec_view)
                        )
                        new_total_len = 16 + body_len + 4
                        out_f.write(sec0_prefix)
                        out_f.write(struct.pack(">Q", new_total_len))
                        out_f.write(sec1)
                        if sec2 is not None:
                            out_f.write(sec2)
                        out_f.write(sec3)
                        out_f.write(sec4)
                        out_f.write(sec5)
                        out_f.write(use_sec6)
                        out_f.write(sec_view)
                        out_f.write(b"7777")
                        written += 1
                        if max_fields is not None and written >= max_fields:
                            return written

                sec_pos += sec_len
            pos = msg_end

    return written
