# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""jma_gpv 固有の例外階層。"""

from __future__ import annotations


class JmaGpvError(Exception):
    """jma_gpv ライブラリの基底例外。"""


class JmaFormatError(JmaGpvError):
    """未対応フォーマット・アーカイブ破損・対象ファイル未検出エラー。"""


class JmaDecodeError(JmaGpvError):
    """GRIB2 / RLE / BUFR4 バイナリデコード失敗エラー。"""


class JmaVariableNotFoundError(JmaGpvError):
    """指定された変数・高度・ステップ・メンバーが存在しないエラー。"""


class JmaSpatialError(JmaGpvError):
    """矩形範囲外・有効格子点なしなどの空間抽出エラー。"""


class JmaDependencyError(JmaGpvError):
    """任意依存パッケージ未導入エラー。"""
