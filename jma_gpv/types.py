# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""jma_gpv 共通データモデル・型定義・プリセット定数。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

FormatType = Literal[
    "grib2_std",
    "grib2_rle",
    "grib1",
    "bufr4",
    "shapefile",
    "archive",
    "unknown",
]

# (lon_min, lon_max, lat_min, lat_max)
BBox = tuple[float, float, float, float]

BBOX_PRESETS: dict[str, BBox] = {
    "JAPAN": (122.0, 148.0, 24.0, 46.0),
    "HOKKAIDO": (139.0, 146.5, 41.0, 45.8),
    "TOHOKU": (138.5, 143.0, 36.8, 41.6),
    "KANTO": (137.5, 141.5, 34.5, 37.5),
    "KANSAI": (134.0, 137.0, 33.4, 35.9),
    "KYUSHU": (128.5, 132.5, 30.8, 34.2),
    "OKINAWA": (122.5, 131.5, 23.8, 28.5),
    "N_PACIFIC": (100.0, 260.0, 0.0, 65.0),
}


@dataclass(frozen=True)
class JmaFileInfo:
    """ファイル名および先頭バイナリから判読した気象庁データ種別情報。"""

    path: Path
    product_code: str
    product_name_ja: str
    format: FormatType
    area: str | None = None
    grid_spec: str | None = None
    level_type: str | None = None
    basetime_utc: datetime | None = None
    forecast_range: str | None = None
    is_ensemble: bool = False
    is_sparse_coastal: bool = False
    source_rule: str = ""
    raw_tokens: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ParamSpec:
    """GRIB2/BUFRパラメータ番号から解決された物理要素メタデータ。"""

    short_name: str
    name_ja: str
    units: str
    recommended_cmap: str = "viridis"
    is_categorical: bool = False
    categories: dict[int, str] | None = None
    spec_ref: str | None = None
