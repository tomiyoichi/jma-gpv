# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""セッション管理・Windows非ASCIIパス回避・ネストアーカイブ展開。"""

from __future__ import annotations

import gzip
import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path

from .exceptions import JmaFormatError

_ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".gz")
_NON_DATA_SUFFIXES = {
    ".txt",
    ".md",
    ".pdf",
    ".xml",
    ".html",
    ".htm",
    ".csv",
    ".json",
    ".yml",
    ".yaml",
    ".png",
    ".jpg",
    ".jpeg",
}


def make_ascii_temp_dir(prefix: str = "jma_gpv_") -> tempfile.TemporaryDirectory:
    """ecCodes/cfgrib の非ASCIIパス不具合を回避するため、ASCII文字のみのパスに一時ディレクトリを作成する。"""
    base_tmp = Path(tempfile.gettempdir())
    if str(base_tmp.resolve()).isascii():
        return tempfile.TemporaryDirectory(prefix=prefix)
    for candidate in (Path("C:/Temp"), Path("D:/Temp")):
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            return tempfile.TemporaryDirectory(prefix=prefix, dir=str(candidate))
        except OSError:
            continue
    return tempfile.TemporaryDirectory(prefix=prefix)


def is_archive_path(path: Path) -> bool:
    """拡張子からアーカイブ／圧縮ファイルかどうかを判定する。"""
    name_low = path.name.lower()
    return name_low.endswith(_ARCHIVE_SUFFIXES)


def unpack_nested_archives(root_dir: Path, max_depth: int = 2) -> None:
    """ディレクトリ配下のネストされた .tar / .tar.gz / .tgz / .gz / .zip を最大 max_depth 階層まで自動展開する。"""
    processed: set[Path] = set()
    for _ in range(max_depth):
        changed = False
        for p in sorted(root_dir.rglob("*")):
            if not p.is_file() or p in processed:
                continue
            name_low = p.name.lower()
            try:
                if name_low.endswith((".tar.gz", ".tgz", ".tar", ".tar.bz2", ".tar.xz")):
                    out_sub = p.parent / f"{p.stem}_untar"
                    out_sub.mkdir(exist_ok=True)
                    with tarfile.open(p, "r:*") as tf:
                        tf.extractall(out_sub)
                    processed.add(p)
                    changed = True
                elif name_low.endswith(".zip"):
                    out_sub = p.parent / f"{p.stem}_unzip"
                    out_sub.mkdir(exist_ok=True)
                    with zipfile.ZipFile(p, "r") as zf:
                        zf.extractall(out_sub)
                    processed.add(p)
                    changed = True
                elif name_low.endswith(".gz"):
                    out_file = p.with_suffix("")
                    if not out_file.exists():
                        with gzip.open(p, "rb") as fin, out_file.open("wb") as fout:
                            shutil.copyfileobj(fin, fout)
                    processed.add(p)
                    changed = True
            except Exception:
                processed.add(p)
        if not changed:
            break


def filter_grib_files(files: list[Path]) -> list[Path]:
    """ファイル一覧から先頭 64 KB 以内に b'GRIB' を含む候補を抽出する。"""
    result: list[Path] = []
    for p in files:
        name_low = p.name.lower()
        if p.suffix.lower() in _NON_DATA_SUFFIXES or name_low.endswith(_ARCHIVE_SUFFIXES):
            continue
        if p.suffix.lower() in {".shp", ".dbf", ".shx", ".prj", ".cpg"}:
            continue
        try:
            with p.open("rb") as f:
                head = f.read(65536)
            if b"GRIB" in head:
                result.append(p)
        except OSError:
            continue
    return result


def filter_bufr_files(files: list[Path]) -> list[Path]:
    """ファイル一覧から先頭 64 KB 以内に b'BUFR' を含む候補を抽出する。"""
    result: list[Path] = []
    for p in files:
        name_low = p.name.lower()
        if p.suffix.lower() in _NON_DATA_SUFFIXES or name_low.endswith(_ARCHIVE_SUFFIXES):
            continue
        if p.suffix.lower() in {".shp", ".dbf", ".shx", ".prj", ".cpg"}:
            continue
        try:
            with p.open("rb") as f:
                head = f.read(65536)
            if b"BUFR" in head:
                result.append(p)
        except OSError:
            continue
    return result


def filter_shapefiles(files: list[Path]) -> list[Path]:
    """ファイル一覧から .shp ファイルを抽出する。"""
    return [p for p in files if p.suffix.lower() == ".shp"]


class JmaSession:
    """アーカイブ展開と ASCII 一時ディレクトリを安全に管理するコンテキストマネージャ。"""

    def __init__(
        self,
        *,
        unpack_nested: bool = True,
        max_archive_depth: int = 2,
        prefix: str = "jma_gpv_",
    ) -> None:
        self.unpack_nested = unpack_nested
        self.max_archive_depth = max_archive_depth
        self._tmp_ctx: tempfile.TemporaryDirectory | None = make_ascii_temp_dir(prefix=prefix)
        self.work_dir = Path(self._tmp_ctx.name)
        self._extract_counter = 0

    def ensure_ascii_path(self, path: Path) -> Path:
        """パスに非ASCII文字が含まれる場合、作業用ASCIIディレクトリへコピーしたパスを返す。"""
        resolved = path.resolve()
        if str(resolved).isascii():
            return resolved
        self._extract_counter += 1
        safe_name = f"input_{self._extract_counter}{path.suffix if path.suffix.isascii() else '.bin'}"
        dst = self.work_dir / safe_name
        shutil.copy2(resolved, dst)
        return dst

    def resolve_inputs(self, path: str | Path) -> list[Path]:
        """単一ファイル・アーカイブ(.zip/.tar/.gz)・ディレクトリを実データファイル一覧へ解決する。"""
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"入力パスが見つかりません: {src}")

        if src.is_dir():
            return sorted(p for p in src.rglob("*") if p.is_file())

        if is_archive_path(src):
            self._extract_counter += 1
            dest = self.work_dir / f"extract_{self._extract_counter}"
            dest.mkdir(parents=True, exist_ok=True)
            name_low = src.name.lower()
            try:
                if name_low.endswith(".zip"):
                    with zipfile.ZipFile(src, "r") as zf:
                        zf.extractall(dest)
                elif name_low.endswith((".tar.gz", ".tgz", ".tar", ".tar.bz2", ".tar.xz")):
                    with tarfile.open(src, "r:*") as tf:
                        tf.extractall(dest)
                elif name_low.endswith(".gz"):
                    out_file = dest / src.stem
                    with gzip.open(src, "rb") as fin, out_file.open("wb") as fout:
                        shutil.copyfileobj(fin, fout)
            except Exception as exc:
                raise JmaFormatError(f"アーカイブの展開に失敗しました ({src.name}): {exc}") from exc

            if self.unpack_nested:
                unpack_nested_archives(dest, max_depth=self.max_archive_depth)
            return sorted(p for p in dest.rglob("*") if p.is_file())

        return [src]

    def cleanup(self) -> None:
        if self._tmp_ctx is not None:
            self._tmp_ctx.cleanup()
            self._tmp_ctx = None

    def __enter__(self) -> "JmaSession":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.cleanup()
