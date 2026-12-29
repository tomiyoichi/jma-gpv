# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""気象庁 FM94 BUFR 第4版（流域雨量指数等・配信資料に関する仕様 No.10501）デコーダ。"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..exceptions import JmaDecodeError

# 気象庁 流域雨量指数 BUFR4 要素記述子・集約記述子表（仕様 No.10501 / WMO Table B）
_JMA_BUFR_TABLE_B: dict[tuple[int, int], tuple[str, int, int, int]] = {
    (8, 21): ("time_sig", 0, 0, 5),
    (4, 1): ("year", 0, 0, 12),
    (4, 2): ("month", 0, 0, 4),
    (4, 3): ("day", 0, 0, 6),
    (4, 4): ("hour", 0, 0, 5),
    (4, 5): ("minute", 0, 0, 6),
    (4, 14): ("hour_inc", 0, -1024, 11),
    (4, 15): ("min_inc", 0, -2048, 12),
    (1, 210): ("river_id", 0, 80000000, 24),
    (5, 240): ("mesh1_lat", 0, 0, 7),
    (6, 240): ("mesh1_lon", 0, 0, 7),
    (5, 241): ("mesh2_lat", 0, 0, 4),
    (6, 241): ("mesh2_lon", 0, 0, 4),
    (5, 242): ("mesh3_lat", 0, 0, 4),
    (6, 242): ("mesh3_lon", 0, 0, 4),
    (13, 212): ("ryuiki_index", 1, 0, 12),
    (13, 210): ("ryuiki_index", 0, 0, 12),
    (13, 211): ("ryuiki_index", 1, 0, 12),
}

_JMA_BUFR_TABLE_D: dict[tuple[int, int], list[tuple[int, int, int]]] = {
    (1, 11): [(0, 4, 1), (0, 4, 2), (0, 4, 3)],
    (1, 12): [(0, 4, 4), (0, 4, 5)],
    (1, 200): [(0, 5, 240), (0, 6, 240), (0, 5, 241), (0, 6, 241), (0, 5, 242), (0, 6, 242)],
}


def _expand_bufr_descriptors(descs: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    i = 0
    while i < len(descs):
        f, x, y = descs[i]
        if f == 3:
            seq = _JMA_BUFR_TABLE_D.get((x, y))
            if seq is None:
                raise JmaDecodeError(f"未対応の BUFR 集約記述子です: 3 {x:02d} {y:03d}")
            out.extend(_expand_bufr_descriptors(seq))
            i += 1
        elif f == 1:
            if y == 0:
                raise JmaDecodeError(f"遅延反復記述子 (1 {x:02d} 000) は未対応です。")
            sub = _expand_bufr_descriptors(descs[i + 1 : i + 1 + x])
            for _ in range(y):
                out.extend(sub)
            i += 1 + x
        else:
            out.append((f, x, y))
            i += 1
    return out


def inspect_bufr4_file(filepath: str | Path) -> pd.DataFrame:
    """BUFR4 ファイルの第4節を展開せずにメッセージ数・基準時刻・サブセット数・記述子一覧を取得する。"""
    path = Path(filepath)
    raw = path.read_bytes()
    n_bytes = len(raw)
    pos = 0
    rows: list[dict[str, Any]] = []
    msg_idx = 0

    while pos < n_bytes:
        idx = raw.find(b"BUFR", pos)
        if idx < 0 or idx + 8 > n_bytes:
            break
        total_len = (raw[idx + 4] << 16) | (raw[idx + 5] << 8) | raw[idx + 6]
        edition = raw[idx + 7]
        if edition != 4 or total_len < 12 or idx + total_len > n_bytes:
            pos = idx + 4
            continue

        p = idx + 8
        s1_len = (raw[p] << 16) | (raw[p + 1] << 8) | raw[p + 2]
        opt_flag = raw[p + 9]
        ref_time_utc = ""
        if s1_len >= 22:
            yr = struct.unpack(">H", raw[p + 15 : p + 17])[0]
            mo, dy, hr, mn, sc = raw[p + 17], raw[p + 18], raw[p + 19], raw[p + 20], raw[p + 21]
            ref_time_utc = f"{yr:04d}-{mo:02d}-{dy:02d} {hr:02d}:{mn:02d}:{sc:02d}Z"
        p += s1_len

        if opt_flag & 0x80:
            s2_len = (raw[p] << 16) | (raw[p + 1] << 8) | raw[p + 2]
            p += s2_len

        s3_len = (raw[p] << 16) | (raw[p + 1] << 8) | raw[p + 2]
        n_subsets = struct.unpack(">H", raw[p + 4 : p + 6])[0]
        is_compressed = bool(raw[p + 6] & 0x40)
        descs: list[str] = []
        for off in range(p + 7, p + s3_len - 1, 2):
            word = struct.unpack(">H", raw[off : off + 2])[0]
            descs.append(f"{(word >> 14) & 3} {(word >> 8) & 0x3F:02d} {word & 0xFF:03d}")

        rows.append(
            {
                "file_name": path.name,
                "msg_idx": msg_idx,
                "edition": 4,
                "ref_time_utc": ref_time_utc,
                "n_subsets": n_subsets,
                "compressed": is_compressed,
                "descriptors": ", ".join(descs),
                "total_length": total_len,
            }
        )
        msg_idx += 1
        pos = idx + total_len

    return pd.DataFrame(rows)


def decode_jma_ryuiki_bufr4(filepath: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """気象庁 流域雨量指数（FM94 BUFR 第4版）を純 Python＋NumPy ビット展開で高速デコードする。"""
    path = Path(filepath)
    raw = path.read_bytes()
    n_bytes = len(raw)
    pos = 0
    dfs: list[pd.DataFrame] = []
    ref_time_utc = ""
    n_messages = 0
    last_descs: list[str] = []
    index_steps: list[np.ndarray] = []

    while pos < n_bytes:
        idx = raw.find(b"BUFR", pos)
        if idx < 0 or idx + 8 > n_bytes:
            break
        total_len = (raw[idx + 4] << 16) | (raw[idx + 5] << 8) | raw[idx + 6]
        edition = raw[idx + 7]
        if edition != 4 or total_len < 12 or idx + total_len > n_bytes:
            pos = idx + 4
            continue

        msg_end = idx + total_len
        p = idx + 8

        s1_len = (raw[p] << 16) | (raw[p + 1] << 8) | raw[p + 2]
        opt_flag = raw[p + 9]
        if s1_len >= 22:
            yr = struct.unpack(">H", raw[p + 15 : p + 17])[0]
            mo, dy, hr, mn, sc = raw[p + 17], raw[p + 18], raw[p + 19], raw[p + 20], raw[p + 21]
            ref_time_utc = f"{yr:04d}-{mo:02d}-{dy:02d} {hr:02d}:{mn:02d}:{sc:02d}Z"
        p += s1_len

        if opt_flag & 0x80:
            s2_len = (raw[p] << 16) | (raw[p + 1] << 8) | raw[p + 2]
            p += s2_len

        s3_len = (raw[p] << 16) | (raw[p + 1] << 8) | raw[p + 2]
        n_subsets = struct.unpack(">H", raw[p + 4 : p + 6])[0]
        is_compressed = bool(raw[p + 6] & 0x40)
        raw_descs: list[tuple[int, int, int]] = []
        for off in range(p + 7, p + s3_len - 1, 2):
            word = struct.unpack(">H", raw[off : off + 2])[0]
            raw_descs.append(((word >> 14) & 3, (word >> 8) & 0x3F, word & 0xFF))
        last_descs = [f"{f} {x:02d} {y:03d}" for f, x, y in raw_descs]
        expanded = _expand_bufr_descriptors(raw_descs)
        p += s3_len

        s4_len = (raw[p] << 16) | (raw[p + 1] << 8) | raw[p + 2]
        bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8, count=max(0, s4_len - 4), offset=p + 4))
        bpos = 0

        def _read_int(nbits: int) -> int:
            nonlocal bpos
            if nbits <= 0:
                return 0
            w = 1 << np.arange(nbits - 1, -1, -1, dtype=np.int64)
            v = int(bits[bpos : bpos + nbits].dot(w))
            bpos += nbits
            return v

        def _read_vec(count: int, nbits: int) -> np.ndarray:
            nonlocal bpos
            if nbits <= 0:
                return np.zeros(count, dtype=np.int64)
            chunk = bits[bpos : bpos + count * nbits].reshape(count, nbits)
            bpos += count * nbits
            w = 1 << np.arange(nbits - 1, -1, -1, dtype=np.int64)
            return chunk @ w

        cols: dict[str, np.ndarray] = {}
        index_steps = []
        width_add = 0
        scale_add = 0

        if is_compressed:
            for f, x, y in expanded:
                if f == 2:
                    if x == 1:
                        width_add = 0 if y == 0 else (y - 128)
                    elif x == 2:
                        scale_add = 0 if y == 0 else (y - 128)
                    continue
                entry = _JMA_BUFR_TABLE_B.get((x, y))
                if entry is None:
                    raise JmaDecodeError(f"未対応の BUFR 要素記述子です: {f} {x:02d} {y:03d}")
                name, scale, ref, width = entry
                eff_w = width + width_add
                eff_s = scale + scale_add
                local_ref = _read_int(eff_w)
                n_inc = _read_int(6)
                missing_ref = (1 << eff_w) - 1
                if n_inc == 0:
                    if local_ref == missing_ref:
                        vals = np.full(n_subsets, np.nan, dtype=np.float64)
                    else:
                        vals = np.full(n_subsets, (ref + local_ref) * (10.0 ** (-eff_s)), dtype=np.float64)
                else:
                    incs = _read_vec(n_subsets, n_inc)
                    missing_inc = (1 << n_inc) - 1
                    vals = (ref + local_ref + incs).astype(np.float64) * (10.0 ** (-eff_s))
                    vals[incs == missing_inc] = np.nan
                    if local_ref == missing_ref:
                        vals[:] = np.nan
                if name == "ryuiki_index":
                    index_steps.append(vals)
                else:
                    cols[name] = vals
        else:
            elem_specs = []
            for f, x, y in expanded:
                if f == 2:
                    if x == 1:
                        width_add = 0 if y == 0 else (y - 128)
                    elif x == 2:
                        scale_add = 0 if y == 0 else (y - 128)
                    continue
                entry = _JMA_BUFR_TABLE_B.get((x, y))
                if entry is None:
                    raise JmaDecodeError(f"未対応の BUFR 要素記述子です: {f} {x:02d} {y:03d}")
                name, scale, ref, width = entry
                elem_specs.append((name, scale + scale_add, ref, width + width_add))
            step_bufs: list[list[float]] = [[] for _ in range(sum(1 for e in elem_specs if e[0] == "ryuiki_index"))]
            col_bufs: dict[str, list[float]] = {e[0]: [] for e in elem_specs if e[0] != "ryuiki_index"}
            for _ in range(n_subsets):
                s_idx = 0
                for name, eff_s, ref, eff_w in elem_specs:
                    v_raw = _read_int(eff_w)
                    val = np.nan if v_raw == (1 << eff_w) - 1 else (ref + v_raw) * (10.0 ** (-eff_s))
                    if name == "ryuiki_index":
                        step_bufs[s_idx].append(val)
                        s_idx += 1
                    else:
                        col_bufs[name].append(val)
            cols = {k: np.asarray(v, dtype=np.float64) for k, v in col_bufs.items()}
            index_steps = [np.asarray(v, dtype=np.float64) for v in step_bufs]

        if n_subsets > 0 and index_steps:
            m1_lat = cols.get("mesh1_lat", np.full(n_subsets, np.nan))
            m1_lon = cols.get("mesh1_lon", np.full(n_subsets, np.nan))
            m2_lat = cols.get("mesh2_lat", np.zeros(n_subsets))
            m2_lon = cols.get("mesh2_lon", np.zeros(n_subsets))
            m3_lat = cols.get("mesh3_lat", np.zeros(n_subsets))
            m3_lon = cols.get("mesh3_lon", np.zeros(n_subsets))

            lat = m1_lat / 1.5 + m2_lat * (5.0 / 60.0) + (m3_lat + 0.5) * (30.0 / 3600.0)
            lon = (m1_lon + 100.0) + m2_lon * (7.5 / 60.0) + (m3_lon + 0.5) * (45.0 / 3600.0)
            mesh_code = (
                np.nan_to_num(m1_lat, nan=0).astype(np.int64) * 1_000_000
                + np.nan_to_num(m1_lon, nan=0).astype(np.int64) * 10_000
                + np.nan_to_num(m2_lat, nan=0).astype(np.int64) * 1_000
                + np.nan_to_num(m2_lon, nan=0).astype(np.int64) * 100
                + np.nan_to_num(m3_lat, nan=0).astype(np.int64) * 10
                + np.nan_to_num(m3_lon, nan=0).astype(np.int64)
            )
            step_mat = np.vstack(index_steps)
            with np.errstate(all="ignore"):
                idx_max = np.nanmax(step_mat, axis=0)
            df_part = pd.DataFrame(
                {
                    "river_id": np.nan_to_num(cols.get("river_id", np.zeros(n_subsets)), nan=0).astype(np.int64),
                    "mesh_code": mesh_code,
                    "lat": lat.astype(np.float32),
                    "lon": lon.astype(np.float32),
                    "index_val": index_steps[0].astype(np.float32),
                    "index_max": idx_max.astype(np.float32),
                }
            )
            dfs.append(df_part)

        n_messages += 1
        pos = msg_end

    df_all = (
        pd.concat(dfs, ignore_index=True)
        if dfs
        else pd.DataFrame(columns=["river_id", "mesh_code", "lat", "lon", "index_val", "index_max"])
    )
    meta = {
        "ref_time_utc": ref_time_utc,
        "n_messages": n_messages,
        "n_subsets": int(len(df_all)),
        "n_steps": len(index_steps) if dfs else 0,
        "descriptors": last_descs,
    }
    return df_all, meta
