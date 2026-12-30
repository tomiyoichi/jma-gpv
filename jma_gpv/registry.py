# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""気象庁 GPV ファイル名・バイナリ種別判読およびローカルパラメータ辞書。"""

from __future__ import annotations

import re
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .session import (
    JmaSession,
    filter_bufr_files,
    filter_grib_files,
    filter_shapefiles,
    is_archive_path,
)
from .types import FormatType, JmaFileInfo, ParamSpec

# 気象庁配信ファイル命名規則:
# 例: Z__C_RJTD_20200108060000_EPST_GPV_Rjp_Gll0p375deg_Lsurf_FD0000-0512_grib2.bin
# 例: Z__C_RJTD_20240329000000_GSM_GPV_Rjp_Lsurf_FH00-15_grib2.bin
# 例: Z__C_RJTD_20171022180000_MET_INF_Jfloodriskmap_shape.shp
_JMA_HEADER_RE = re.compile(
    r"Z__C_RJTD_(?P<dt>\d{14})_(?P<prod>[A-Za-z0-9\-]+?)_(?:GPV|INF)_(?P<rest>.+?)(?:_(?P<ext>grib2|grib1|bufr4|shape))?(?:\.[A-Za-z0-9]+)?$",
    re.IGNORECASE,
)

# プロダクトコード -> (日本語名, is_ensemble, is_sparse_coastal)
PRODUCT_CATALOG: dict[str, tuple[str, bool, bool]] = {
    "GSM": ("全球数値予報モデルGPV (GSM)", False, False),
    "MSM": ("メソ数値予報モデルGPV (MSM)", False, False),
    "LFM": ("局地数値予報モデルGPV (LFM)", False, False),
    "EPSG": ("週間アンサンブル数値予報モデルGPV (EPSG)", True, False),
    "EPST": ("台風アンサンブル数値予報モデルGPV (EPST)", True, False),
    "MEPS": ("メソアンサンブル予報システムGPV (MEPS)", True, False),
    "LEPS": ("局地アンサンブル予報システムGPV (LEPS)", True, False),
    "EPSC": ("6か月アンサンブル数値予報モデルGPV (EPSC)", True, False),
    "GSMGUID": ("GSMガイダンス (格子形式)", False, False),
    "MSMGUID": ("MSMガイダンス (格子形式)", False, False),
    "MEPSGUID": ("メソアンサンブルガイダンス (格子形式)", True, False),
    "RANAL": ("解析雨量／降水短時間予報GPV", False, False),
    "NOWC": ("降水ナウキャスト", False, False),
    "HIGHNOWC": ("高解像度降水ナウキャスト", False, False),
    "TORNADO": ("竜巻発生確度ナウキャスト", False, False),
    "THUNDER": ("雷ナウキャスト", False, False),
    "SNOW": ("解析積雪深・解析降雪量", False, False),
    "DOJO": ("土壌雨量指数", False, False),
    "DOSHA": ("大雨警報（土砂災害）の危険度分布", False, False),
    "HYOMEN": ("表面雨量指数", False, False),
    "SHINSUI": ("大雨警報（浸水害）の危険度分布", False, False),
    "RYUIKI": ("流域雨量指数", False, True),
    "KOZUI": ("洪水警報の危険度分布", False, True),
    "WFM": ("波浪モデルGPV", False, False),
    "WEM": ("波浪アンサンブル数値予報モデルGPV", True, False),
    "JPN": ("日本沿岸海況監視予測システムGPV", False, False),
    "JPNICE": ("日本沿岸海況監視予測システム海氷GPV", False, False),
    "TAKASHIO": ("高潮モデル格子点値", False, True),
    "TAKASHIOGUID": ("高潮ガイダンス格子点値", False, True),
    "KOUSA": ("黄砂解析予測GPV", False, False),
    "UV": ("紫外線解析・予測／オゾン全量予測GPV", False, False),
    "SUIKEI": ("推計気象分布", False, False),
    "HCAI": ("高分解能雲情報", False, False),
    "JRA55": ("JRA-55 長期再解析データGPV", False, False),
    "TAIKI30M": ("三十分大気解析", False, False),
}

# サンプルZIP名・ファイル名キーワード -> product_code（長い/具体的なキーワードを先に評価）
_SAMPLE_KEYWORD_RULES: list[tuple[str, str]] = [
    ("takashioguid", "TAKASHIOGUID"),
    ("takashio", "TAKASHIO"),
    ("mepsguid", "MEPSGUID"),
    ("msmguid", "MSMGUID"),
    ("gsmguid", "GSMGUID"),
    ("highnowc", "HIGHNOWC"),
    ("kosui_nowc", "NOWC"),
    ("kosui_15hour", "RANAL"),
    ("sokuhokotan", "RANAL"),
    ("kotan_kaiseki", "RANAL"),
    ("ryuikishisu", "RYUIKI"),
    ("rjsuikei", "RYUIKI"),
    ("kozuimesh", "KOZUI"),
    ("jfloodriskmap", "KOZUI"),
    ("shinsui_kozuimesh", "SHINSUI"),
    ("shinsuimesh", "SHINSUI"),
    ("doshameshu", "DOSHA"),
    ("dojoshisu", "DOJO"),
    ("hyomenuryoshisu", "HYOMEN"),
    ("snowkaiseki", "SNOW"),
    ("tournado", "TORNADO"),
    ("tornado", "TORNADO"),
    ("thunder", "THUNDER"),
    ("typh_ensemble", "EPST"),
    ("epst", "EPST"),
    ("epsg", "EPSG"),
    ("epsc", "EPSC"),
    ("meps", "MEPS"),
    ("leps", "LEPS"),
    ("mesmodel", "MSM"),
    ("msm", "MSM"),
    ("lfm", "LFM"),
    ("gsm", "GSM"),
    ("harouen", "WEM"),
    ("harou", "WFM"),
    ("jpn_ice", "JPNICE"),
    ("jpn-npa", "JPN"),
    ("jpn-jp", "JPN"),
    ("jpn_", "JPN"),
    ("kousa", "KOUSA"),
    ("shigaisen", "UV"),
    ("suikei", "SUIKEI"),
    ("hcai", "HCAI"),
    ("jra55", "JRA55"),
    ("taiki30m", "TAIKI30M"),
]

# 気象庁ローカルパラメータおよび主要WMO標準パラメータ辞書
# キー: (discipline, param_cat, param_num)
_BASE_PARAM_MAP: dict[tuple[int, int, int], ParamSpec] = {
    (0, 0, 0): ParamSpec("t", "気温", "K", "RdYlBu_r"),
    (0, 0, 6): ParamSpec("dpt", "露点温度", "K", "YlGnBu"),
    (0, 1, 0): ParamSpec("q", "比湿", "kg/kg", "YlGnBu"),
    (0, 1, 1): ParamSpec("r", "相対湿度", "%", "YlGnBu"),
    (0, 1, 8): ParamSpec("tp", "降水量", "mm", "jma_rain", spec_ref="気象庁配色指針"),
    (0, 1, 11): ParamSpec("sde", "積雪深", "m", "PuBu"),
    (0, 1, 13): ParamSpec("sdwe", "降雪量水当量", "kg/m^2", "PuBu"),
    (0, 1, 52): ParamSpec("prate", "降水強度", "mm/h", "jma_rain"),
    (0, 1, 200): ParamSpec("rain_rate", "降水強度 (RLE)", "mm/h", "jma_rain", spec_ref="テンプレート 5.200/7.200"),
    (0, 1, 208): ParamSpec("dosha_risk", "土砂災害警戒判定値", "", "kikikuru", spec_ref="配信資料に関する仕様 No.10701"),
    (0, 1, 232): ParamSpec("snow_depth", "積雪の深さ", "m", "Blues", spec_ref="配信資料に関する仕様 No.12301 / No.12302"),
    (0, 2, 2): ParamSpec("u", "東西風", "m/s", "RdBu_r"),
    (0, 2, 3): ParamSpec("v", "南北風", "m/s", "RdBu_r"),
    (0, 2, 8): ParamSpec("w", "鉛直p速度", "Pa/s", "RdBu_r"),
    (0, 3, 0): ParamSpec("sp", "地上気圧", "Pa", "viridis"),
    (0, 3, 1): ParamSpec("prmsl", "海面更正気圧", "Pa", "viridis"),
    (0, 3, 5): ParamSpec("gh", "ジオポテンシャル高度", "gpm", "viridis"),
    (0, 4, 7): ParamSpec("dswrf", "下向き短波放射フラックス", "W/m^2", "inferno"),
    (0, 6, 1): ParamSpec("tcc", "全雲量", "%", "Greys_r"),
    (0, 6, 3): ParamSpec("lcc", "下層雲量", "%", "Greys_r"),
    (0, 6, 4): ParamSpec("mcc", "中層雲量", "%", "Greys_r"),
    (0, 6, 5): ParamSpec("hcc", "上層雲量", "%", "Greys_r"),
    (0, 6, 8): ParamSpec(
        "cdct",
        "雲型",
        "category",
        "cloud_type",
        is_categorical=True,
        categories={
            0: "晴天域",
            1: "積乱雲",
            3: "層積雲",
            4: "積雲",
            200: "曇天域",
            201: "上層雲",
            202: "中層雲",
            204: "霧・層雲",
        },
        spec_ref="配信資料に関する技術情報 第504号 / 仕様 No.13901",
    ),
    (0, 19, 0): ParamSpec("vis", "視程", "m", "YlOrBr_r"),
    (0, 191, 192): ParamSpec(
        "wx_cat",
        "天気カテゴリ",
        "category",
        "weather_cat",
        is_categorical=True,
        categories={1: "晴れ", 2: "曇り", 3: "雨", 4: "雨または雪", 5: "雪", 255: "欠測"},
        spec_ref="配信資料に関する仕様 No.12502 / No.12602 / JMA4.9",
    ),
    (10, 0, 3): ParamSpec("swh", "有義波高", "m", "YlGnBu"),
    (10, 3, 0): ParamSpec("sst", "海面水温", "K", "turbo"),
    (10, 3, 1): ParamSpec("zos", "海面高度", "m", "turbo"),
    (10, 3, 201): ParamSpec(
        "tide_pred",
        "予測潮位",
        "m, T.P.基準",
        "diverging",
        spec_ref="配信資料に関する仕様 No.30701（別紙2-2）",
    ),
}

# 地上高度面 (surf_type=103: heightAboveGround) での変数名上書き辞書
# キー: ((discipline, param_cat, param_num), surf_type)
_SURFACE_PARAM_OVERRIDES: dict[tuple[tuple[int, int, int], int], ParamSpec] = {
    ((0, 0, 0), 103): ParamSpec("t2m", "地上気温", "K", "RdYlBu_r"),
    ((0, 1, 1), 103): ParamSpec("r2m", "地上相対湿度", "%", "YlGnBu"),
    ((0, 2, 2), 103): ParamSpec("u10", "地上東西風", "m/s", "RdBu_r"),
    ((0, 2, 3), 103): ParamSpec("v10", "地上南北風", "m/s", "RdBu_r"),
}

# プロダクト固有の上書き辞書: (product_code, discipline, param_cat, param_num) -> ParamSpec
_PRODUCT_PARAM_OVERRIDES: dict[tuple[str, int, int, int], ParamSpec] = {}

_FALLBACK_PARAM_RE = re.compile(r"^p_(\d+)_(\d+)_(\d+)$", re.IGNORECASE)


def register_local_param(
    key: tuple[int, int, int],
    spec: ParamSpec,
    *,
    product_code: str | None = None,
) -> None:
    """気象庁ローカルパラメータ辞書にカスタム定義を追加または上書きする。

    Args:
        key (tuple[int, int, int]): GRIB2 パラメータ識別子 ``(discipline, param_cat, param_num)``。
        spec (ParamSpec): 登録するパラメータ仕様（短縮変数名・日本語名・単位・推奨カラーマップ等）。
        product_code (str | None): 特定のプロダクト（例: ``"TAKASHIO"``）に限定して上書きする場合の
            プロダクトコード。``None`` の場合は共通辞書 ``_BASE_PARAM_MAP`` に登録する（既定: ``None``）。

    Returns:
        None: 戻り値なし。

    Note:
        - モジュールグローバル辞書を直接更新するため、同一 Python プロセス内の後続読み込みすべてに影響する。
        - ``product_code`` は内部で大文字正規化される。
    """
    if product_code:
        _PRODUCT_PARAM_OVERRIDES[(product_code.upper(), *key)] = spec
    else:
        _BASE_PARAM_MAP[key] = spec


def resolve_param(
    discipline: int,
    param_cat: int,
    param_num: int,
    *,
    product_code: str | None = None,
    surf_type: int | None = None,
    surf_val: float | None = None,
    eccodes_short_name: str | None = None,
    eccodes_units: str | None = None,
) -> ParamSpec:
    """GRIB2 のパラメータ番号と面種別から変数名・日本語名・単位・推奨カラーマップを解決する。

    Args:
        discipline (int): GRIB2 第0節の分野コード (discipline)。
        param_cat (int): GRIB2 第4節のパラメータカテゴリー (parameterCategory)。
        param_num (int): GRIB2 第4節のパラメータ番号 (parameterNumber)。
        product_code (str | None): プロダクトコード。プロダクト固有の上書き辞書を最優先参照する（既定: ``None``）。
        surf_type (int | None): 第1固定面種別コード（例: 103=地上高度面、既定: ``None``）。
        surf_val (float | None): 第1固定面値（将来の詳細解決向け予約引数、既定: ``None``）。
        eccodes_short_name (str | None): 辞書未登録時にフォールバック採用する ecCodes 側の shortName（既定: ``None``）。
        eccodes_units (str | None): 辞書未登録時にフォールバック採用する ecCodes 側の単位文字列（既定: ``None``）。

    Returns:
        ParamSpec: 解決されたパラメータ仕様。

    Note:
        - 解決の優先順位は「プロダクト固有辞書 > 地上高度面などの面種別上書き辞書 > 基本辞書 > ecCodes フォールバック > ``p_{d}_{c}_{n}``」。
        - ``surf_val`` は現在の実装では分岐に未使用だが、API 互換性のため受け取る。
    """
    if product_code:
        ov = _PRODUCT_PARAM_OVERRIDES.get((product_code.upper(), discipline, param_cat, param_num))
        if ov is not None:
            return ov

    if surf_type is not None:
        surf_ov = _SURFACE_PARAM_OVERRIDES.get(((discipline, param_cat, param_num), int(surf_type)))
        if surf_ov is not None:
            return surf_ov

    spec = _BASE_PARAM_MAP.get((discipline, param_cat, param_num))
    if spec is not None:
        return spec

    sname = eccodes_short_name if (eccodes_short_name and eccodes_short_name != "unknown") else f"p_{discipline}_{param_cat}_{param_num}"
    units = eccodes_units if (eccodes_units and eccodes_units != "unknown") else ""
    return ParamSpec(short_name=sname, name_ja=sname, units=units)


def resolve_param_by_short_name(
    short_name: str,
    *,
    surf_type: int | None = None,
    eccodes_units: str | None = None,
) -> ParamSpec | None:
    """ecCodes/cfgrib が解決済みの shortName から対応する ``ParamSpec`` を検索する。

    Args:
        short_name (str): 変数短縮名（例: ``"t"``, ``"t2m"``, ``"gh"``, ``"prmsl"``）。
        surf_type (int | None): 固定面種別コード。``103``（地上高度面）の場合、``t/r/u/v`` を
            ``t2m/r2m/u10/v10`` に読み替える（既定: ``None``）。
        eccodes_units (str | None): 地上変数 (``t2m/r2m/u10/v10``) 生成時に優先採用する単位（既定: ``None``）。

    Returns:
        ParamSpec | None: 一致したパラメータ仕様。該当なしまたは ``"unknown"`` の場合は ``None``。

    Note:
        - ``msl`` / ``pmsl`` → ``prmsl``、``z`` → ``gh`` などの代表的な別名 (alias) 変換を内包している。
        - ``_PRODUCT_PARAM_OVERRIDES`` のみで登録されたプロダクト固有変数は本関数の検索対象外。
    """
    if not short_name or short_name == "unknown":
        return None
    low = short_name.lower()
    if surf_type == 103:
        surf_map = {"t": "t2m", "r": "r2m", "u": "u10", "v": "v10"}
        low = surf_map.get(low, low)
    # ecCodes / cfgrib で出力され得る別名を基本辞書の代表 short_name へ寄せる
    aliases: dict[str, str] = {
        "t2m": "t",
        "r2m": "r",
        "u10": "u",
        "v10": "v",
        "msl": "prmsl",
        "pmsl": "prmsl",
        "z": "gh",
        "avg_zos": "zos",
        "sdswrf": "dswrf",
    }
    target = aliases.get(low, low)
    for spec in _BASE_PARAM_MAP.values():
        if spec.short_name.lower() == target:
            if low == "t2m":
                return ParamSpec("t2m", "地上気温", eccodes_units or spec.units, spec.recommended_cmap)
            if low == "r2m":
                return ParamSpec("r2m", "地上相対湿度", eccodes_units or spec.units, spec.recommended_cmap)
            if low == "u10":
                return ParamSpec("u10", "地上東西風", eccodes_units or spec.units, spec.recommended_cmap)
            if low == "v10":
                return ParamSpec("v10", "地上南北風", eccodes_units or spec.units, spec.recommended_cmap)
            return spec
    return None


def lookup_param_keys_by_name(var_name: str) -> list[tuple[int, int, int]]:
    """短縮変数名から対応する GRIB2 パラメータキー ``(discipline, param_cat, param_num)`` の候補一覧を返す。

    Args:
        var_name (str): 変数名（例: ``"t2m"``, ``"tp"``, ``"prmsl"``, ``"tide_pred"``, ``"p_0_6_4"``）。

    Returns:
        keys (list[tuple[int, int, int]]): 一致する ``(discipline, param_cat, param_num)`` のリスト。
            該当なしの場合は空リスト。

    Note:
        - ``p_{d}_{c}_{n}`` 形式のフォールバック変数名が渡された場合は、辞書を参照せず直接 3 整数タプルを返す。
        - 大容量 GRIB2 のサブセット抽出時に、変数名から第0・第4節のバイナリフィルタ条件を作る用途で用いられる。
    """
    m = _FALLBACK_PARAM_RE.match(var_name.strip())
    if m:
        return [(int(m.group(1)), int(m.group(2)), int(m.group(3)))]

    low = var_name.lower()
    aliases: dict[str, str] = {
        "t2m": "t",
        "r2m": "r",
        "u10": "u",
        "v10": "v",
        "msl": "prmsl",
        "pmsl": "prmsl",
        "z": "gh",
        "rain": "tp",
        "sdswrf": "dswrf",
    }
    target = aliases.get(low, low)
    keys = [k for k, v in _BASE_PARAM_MAP.items() if v.short_name.lower() == target]
    for (_, d, c, n), v in _PRODUCT_PARAM_OVERRIDES.items():
        if v.short_name.lower() == target and (d, c, n) not in keys:
            keys.append((d, c, n))
    return keys


def _detect_binary_format(path: Path) -> FormatType:
    """ファイル拡張子と先頭 64 KiB のバイナリから実データフォーマットを判定する。

    Args:
        path (Path): 判定対象のファイルパス。

    Returns:
        FormatType: ``"grib2_std"`` / ``"grib2_rle"`` / ``"grib1"`` / ``"bufr4"`` /
            ``"shapefile"`` / ``"archive"`` / ``"unknown"`` のいずれか。

    Note:
        - GRIB2 の場合は先頭メッセージの第5節を走査し、データ表現テンプレート番号 ``drt == 200`` なら
          気象庁ランレングス圧縮 (``"grib2_rle"``) と判定する。
        - 先頭 64 KiB 以内に ``GRIB`` / ``BUFR`` マジックバイトや第5節が収まらない異常ファイルでは
          正確に判定できない場合がある。
        - ファイル読込に失敗 (``OSError``) した場合は ``"unknown"`` を返す。
    """
    if path.suffix.lower() == ".shp":
        return "shapefile"
    if is_archive_path(path):
        return "archive"
    try:
        with path.open("rb") as f:
            head = f.read(65536)
    except OSError:
        return "unknown"

    g_idx = head.find(b"GRIB")
    if g_idx >= 0 and g_idx + 16 <= len(head):
        ed = head[g_idx + 7]
        if ed == 1:
            return "grib1"
        if ed == 2:
            # 最初のメッセージの Section 5 を覗いて drt == 200 (RLE) か判定
            sec_pos = g_idx + 16
            while sec_pos + 11 <= len(head):
                if head[sec_pos : sec_pos + 4] == b"7777":
                    break
                sec_len = struct.unpack_from(">I", head, sec_pos)[0]
                sec_num = head[sec_pos + 4]
                if sec_len < 5:
                    break
                if sec_num == 5:
                    drt = struct.unpack_from(">H", head, sec_pos + 9)[0]
                    return "grib2_rle" if drt == 200 else "grib2_std"
                sec_pos += sec_len
            return "grib2_std"

    if b"BUFR" in head:
        return "bufr4"
    return "unknown"


def parse_jma_filename(name: str) -> dict[str, Any]:
    """気象庁配信ファイル名（``Z__C_RJTD_...``）またはサンプルファイル名からメタトークンを抽出する。

    Args:
        name (str): ファイル名（ディレクトリを含まないベース名推奨）。

    Returns:
        tokens (dict[str, Any]): 抽出できたメタ情報の辞書。代表的なキーは
            ``product_code``, ``basetime_utc``, ``area``, ``grid_spec``, ``level_type``,
            ``forecast_range``, ``source_rule`` など。

    Note:
        - 標準配信命名規則に一致しない場合は ``_SAMPLE_KEYWORD_RULES`` の部分一致でフォールバック推定する。
        - どの規則にも一致しない場合は空辞書 ``{}`` を返す。
    """
    tokens: dict[str, Any] = {}
    m = _JMA_HEADER_RE.match(name)
    if m:
        dt_str = m.group("dt")
        try:
            tokens["basetime_utc"] = datetime.strptime(dt_str, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        except ValueError:
            pass
        prod_raw = m.group("prod").upper()
        rest_parts = m.group("rest").split("_")
        tokens["raw_prod"] = prod_raw
        tokens["source_rule"] = "jma_header_name"
        # アンダースコア区切りの各トークンから領域(R*)・格子(G*)・面(L*)・予報時間(FD/FH*)を分類
        for part in rest_parts:
            if re.match(r"^R[a-z]{2,}", part):
                tokens["area"] = part
            elif part.startswith("G"):
                tokens["grid_spec"] = part
            elif part.startswith("L"):
                tokens["level_type"] = part
            elif re.match(r"^F[DH]\d+", part):
                tokens["forecast_range"] = part
        if prod_raw in PRODUCT_CATALOG:
            tokens["product_code"] = prod_raw
        else:
            low_full = name.lower()
            for kw, code in _SAMPLE_KEYWORD_RULES:
                if kw in low_full:
                    tokens["product_code"] = code
                    break
        return tokens

    # 標準ヘッダを持たないサンプル ZIP / ファイル名向けのキーワード推定
    low = name.lower()
    for kw, code in _SAMPLE_KEYWORD_RULES:
        if kw in low:
            tokens["product_code"] = code
            tokens["source_rule"] = "sample_zip"
            if "_gl" in low or "rgl" in low:
                tokens["area"] = "Rgl"
            elif "_jp" in low or "rjp" in low:
                tokens["area"] = "Rjp"
            elif "npa" in low:
                tokens["area"] = "Rnpa"
            if "-lm" in low:
                tokens["level_type"] = "L-mlev"
            break
    return tokens


def identify_file(path: str | Path, *, inspect_archive: bool = True) -> JmaFileInfo:
    """ファイル名と先頭バイナリから気象庁データ種別と実フォーマットを自動判読する。

    Args:
        path (str | Path): 判読対象のファイルパス（GRIB / BUFR / Shapefile / ZIP / TAR 等）。
        inspect_archive (bool): 入力がアーカイブの場合に一時展開して内部の実データファイルから
            フォーマットと詳細トークンを精密化するか（既定: ``True``）。

    Returns:
        JmaFileInfo: プロダクトコード・日本語名・実フォーマット・領域・基準時刻・アンサンブル有無等を
            まとめたメタデータオブジェクト。

    Note:
        - ``path`` が存在しない場合でも例外は送出せず、ファイル名解析のみを行い ``format="unknown"`` で返す。
        - ``inspect_archive=True`` の場合、内部で一時ディレクトリ展開（``JmaSession``）を行うため、
          大容量アーカイブでは展開分の I/O コストが発生する。
        - 親 ZIP 名から具体的な ``product_code``（例: ``TAKASHIOGUID``）が取得できている場合は、
          内部ファイル名による上書きを避けつつ不足トークンのみ補完する。
    """
    src = Path(path)
    tokens = parse_jma_filename(src.name)
    fmt: FormatType = _detect_binary_format(src) if src.exists() and src.is_file() else "unknown"

    # アーカイブの場合は内部の代表実データファイルを覗いて種別・フォーマットを精密化
    if fmt == "archive" and inspect_archive and src.exists():
        with JmaSession() as sess:
            extracted = sess.resolve_inputs(src)
            gribs = filter_grib_files(extracted)
            bufrs = filter_bufr_files(extracted)
            shps = filter_shapefiles(extracted)
            rep: Path | None = gribs[0] if gribs else (bufrs[0] if bufrs else (shps[0] if shps else None))
            if rep is not None:
                fmt = _detect_binary_format(rep)
                inner_tokens = parse_jma_filename(rep.name)
                # 親ZIP名の具体的なproduct_code（例: takashioguid）がある場合は優先しつつ詳細トークンを補完
                for k, v in inner_tokens.items():
                    if k not in tokens or (k == "product_code" and tokens.get("product_code") in (None, "UNKNOWN")):
                        tokens[k] = v
                tokens["inner_sample_file"] = rep.name

    product_code = str(tokens.get("product_code", "UNKNOWN"))
    name_ja, is_ens, is_sparse = PRODUCT_CATALOG.get(product_code, (f"気象庁データ ({product_code})", False, False))

    return JmaFileInfo(
        path=src,
        product_code=product_code,
        product_name_ja=name_ja,
        format=fmt,
        area=tokens.get("area"),
        grid_spec=tokens.get("grid_spec"),
        level_type=tokens.get("level_type"),
        basetime_utc=tokens.get("basetime_utc"),
        forecast_range=tokens.get("forecast_range"),
        is_ensemble=is_ens,
        is_sparse_coastal=is_sparse,
        source_rule=str(tokens.get("source_rule", "magic_bytes")),
        raw_tokens=tokens,
    )
