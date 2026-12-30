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

# アーカイブ／単体圧縮ファイルとして展開対象にする拡張子
_ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".gz")
# バイナリ気象データ探索時に無条件でスキップするドキュメント・画像系拡張子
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
    """ecCodes / cfgrib の非ASCIIパス不具合を回避するため、ASCII文字のみのパスに一時ディレクトリを作成する。

    Args:
        prefix (str): 作成する一時ディレクトリ名の接頭辞（デフォルト `"jma_gpv_"`）。

    Returns:
        tmp_dir (tempfile.TemporaryDirectory): 作成された一時ディレクトリ管理オブジェクト。

    Note:
        - Windows のユーザー名に日本語等が含まれる場合、既定の一時フォルダ配下では ecCodes がファイルを開けないことがある。
        - その場合は `C:/Temp` または `D:/Temp` にフォールバックし、いずれも作成不可のときのみ標準の一時ディレクトリを返す。
        - 呼び出し側で `with` 文または `cleanup()` により確実に削除すること。
    """
    base_tmp = Path(tempfile.gettempdir())
    if str(base_tmp.resolve()).isascii():
        return tempfile.TemporaryDirectory(prefix=prefix)
    # 既定の TEMP に非ASCII文字が含まれる場合、ASCII 固定パスの候補を順に試す
    for candidate in (Path("C:/Temp"), Path("D:/Temp")):
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            return tempfile.TemporaryDirectory(prefix=prefix, dir=str(candidate))
        except OSError:
            continue
    return tempfile.TemporaryDirectory(prefix=prefix)


def is_archive_path(path: Path) -> bool:
    """ファイル名の拡張子からアーカイブまたは圧縮ファイルかどうかを判定する。

    Args:
        path (Path): 判定対象のファイルパス。

    Returns:
        is_archive (bool): 対応アーカイブ拡張子（`.zip`, `.tar`, `.tar.gz`, `.tgz`, `.tar.bz2`, `.tar.xz`, `.gz`）に一致すれば True。

    Note:
        - ファイル内容のマジックバイトではなく拡張子（大文字・小文字を区別しない）のみで判定する。
    """
    name_low = path.name.lower()
    return name_low.endswith(_ARCHIVE_SUFFIXES)


def unpack_nested_archives(root_dir: Path, max_depth: int = 2) -> None:
    """ディレクトリ配下の入れ子アーカイブ（.tar / .tar.gz / .tgz / .gz / .zip）を最大 max_depth 階層まで自動展開する。

    Args:
        root_dir (Path): 展開対象を走査するルートディレクトリ。
        max_depth (int): 入れ子アーカイブを再帰的に展開する最大段数（デフォルト 2）。

    Returns:
        None: 戻り値なし（`root_dir` 配下に展開ファイル・サブディレクトリを生成する）。

    Note:
        - 破損アーカイブや未対応形式に遭遇しても全体処理を中断せず、該当ファイルのみスキップする。
        - 展開後のファイル数やディスク容量が増大し得るため、大きなアーカイブを扱う際は一時領域の空き容量に注意する。
    """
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
                    # 単体 gzip（.bin.gz 等）は末尾の .gz を除いたファイル名で展開する
                    out_file = p.with_suffix("")
                    if not out_file.exists():
                        with gzip.open(p, "rb") as fin, out_file.open("wb") as fout:
                            shutil.copyfileobj(fin, fout)
                    processed.add(p)
                    changed = True
            except Exception:
                # 展開失敗時は再試行ループを防ぐため処理済みとしてマーク
                processed.add(p)
        if not changed:
            break


def filter_grib_files(files: list[Path]) -> list[Path]:
    """ファイル一覧から先頭 64 KB 以内に GRIB マジックバイト（`b"GRIB"`）を含む候補を抽出する。

    Args:
        files (list[Path]): 検査対象のファイルパス一覧。

    Returns:
        grib_files (list[Path]): GRIB1 / GRIB2 データと判定されたファイルパス一覧。

    Note:
        - テキスト・画像・アーカイブ・Shapefile 関連拡張子はバイナリ読込前に除外する。
        - 気象庁配信ファイルは WMO 電文ヘッダが先頭に付くことがあるため、先頭 64 KB の範囲内を検索している。
    """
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
    """ファイル一覧から先頭 64 KB 以内に BUFR マジックバイト（`b"BUFR"`）を含む候補を抽出する。

    Args:
        files (list[Path]): 検査対象のファイルパス一覧。

    Returns:
        bufr_files (list[Path]): FM94 BUFR データと判定されたファイルパス一覧。

    Note:
        - テキスト・画像・アーカイブ・Shapefile 関連拡張子は事前に除外する。
        - 読み取り不可（`OSError`）のファイルはスキップされる。
    """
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
    """ファイル一覧から ESRI Shapefile 本体（`.shp`）のみを抽出する。

    Args:
        files (list[Path]): 検査対象のファイルパス一覧。

    Returns:
        shapefiles (list[Path]): 拡張子が `.shp`（大文字・小文字不問）のファイルパス一覧。

    Note:
        - 実際に読み込む際は同一ディレクトリに付随ファイル（`.dbf`, `.shx`, `.prj` 等）が揃っている必要がある。
    """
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
        """作業用 ASCII 一時ディレクトリを確保してセッションを初期化する。

        Args:
            unpack_nested (bool): アーカイブ内のネスト圧縮ファイルを自動展開するか（デフォルト True）。
            max_archive_depth (int): ネスト展開の最大深さ（デフォルト 2）。
            prefix (str): 一時ディレクトリ名の接頭辞（デフォルト `"jma_gpv_"`）。

        Returns:
            None: 戻り値なし。

        Note:
            - インスタンス生成時点で一時ディレクトリが確保されるため、`with JmaSession() as sess:` で使用することを推奨する。
        """
        self.unpack_nested = unpack_nested
        self.max_archive_depth = max_archive_depth
        self._tmp_ctx: tempfile.TemporaryDirectory | None = make_ascii_temp_dir(prefix=prefix)
        self.work_dir = Path(self._tmp_ctx.name)
        self._extract_counter = 0

    def ensure_ascii_path(self, path: Path) -> Path:
        """パスに非ASCII文字が含まれる場合、作業用ASCIIディレクトリへコピーして安全なパスを返す。

        Args:
            path (Path): 入力ファイルパス。

        Returns:
            safe_path (Path): ASCII 文字のみで構成されたファイルパス（既に ASCII の場合は元の絶対パス）。

        Note:
            - 非ASCIIパス時は一時ディレクトリへファイルコピーが発生するため、大容量ファイルでは I/O 時間と一時容量を消費する。
            - 返却されたコピーファイルはセッション終了（`cleanup()`）時に自動削除される。
        """
        resolved = path.resolve()
        if str(resolved).isascii():
            return resolved
        self._extract_counter += 1
        # 拡張子にも非ASCII文字が含まれる場合は .bin に正規化
        safe_name = f"input_{self._extract_counter}{path.suffix if path.suffix.isascii() else '.bin'}"
        dst = self.work_dir / safe_name
        shutil.copy2(resolved, dst)
        return dst

    def resolve_inputs(self, path: str | Path) -> list[Path]:
        """単一ファイル・アーカイブ（.zip / .tar / .gz）・ディレクトリを実データファイル一覧へ解決する。

        Args:
            path (str | Path): 入力ファイル、アーカイブ、またはディレクトリのパス。

        Returns:
            resolved_files (list[Path]): 解決された実ファイルパスのソート済み一覧。

        Note:
            - 入力パスが存在しない場合は `FileNotFoundError`、アーカイブ展開失敗時は `JmaFormatError` を送出する。
            - 展開されたファイルは `self.work_dir` 配下に一時保存され、セッション終了時に削除される。
        """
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

            # ZIP 内に .tar.gz や .gz が含まれる気象庁サンプル形式に対応するためネスト展開を実行
            if self.unpack_nested:
                unpack_nested_archives(dest, max_depth=self.max_archive_depth)
            return sorted(p for p in dest.rglob("*") if p.is_file())

        return [src]

    def cleanup(self) -> None:
        """セッションが確保した一時ディレクトリと展開済みファイルを削除する。

        Args:
            なし。

        Returns:
            None: 戻り値なし。

        Note:
            - 複数回呼び出しても安全（冪等）である。
        """
        if self._tmp_ctx is not None:
            self._tmp_ctx.cleanup()
            self._tmp_ctx = None

    def __enter__(self) -> "JmaSession":
        """コンテキストマネージャ開始時に自身のセッションインスタンスを返す。

        Args:
            なし。

        Returns:
            session (JmaSession): 現在のセッションインスタンス。

        Note:
            - `with` ブロックを抜けると自動的に `__exit__()` から `cleanup()` が呼ばれる。
        """
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """コンテキストマネージャ終了時に一時ディレクトリを確実にクリーンアップする。

        Args:
            exc_type (type[BaseException] | None): 例外型（正常終了時は None）。
            exc_val (BaseException | None): 例外インスタンス（正常終了時は None）。
            exc_tb (TracebackType | None): トレースバック（正常終了時は None）。

        Returns:
            None: 戻り値なし（発生した例外は抑制せずそのまま伝播させる）。

        Note:
            - 例外発生時でも一時ファイルのリークを防ぐため必ず `cleanup()` を実行する。
        """
        self.cleanup()
