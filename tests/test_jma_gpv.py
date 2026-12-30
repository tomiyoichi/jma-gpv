"""jma_gpv 単体テストおよび実データ回帰テストスイート。

実行方法:
    pytest -v
    または
    python tests/test_jma_gpv.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# リポジトリルートを sys.path 先頭へ追加し、ローカルの jma_gpv パッケージを確実に参照する
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import xarray as xr

# pytest 未導入環境でも単体スクリプトとして実行できるようオプショナルインポートにする
try:
    import pytest
except ImportError:
    pytest = None  # type: ignore[assignment]

import jma_gpv as jg

DATA_DIR = ROOT / "data"


def _skipif(cond: bool, reason: str):
    """pytest 有無の両環境で動作する条件付きスキップデコレータを返す。

    Args:
        cond (bool): True のときテストをスキップする条件。
        reason (str): スキップ理由の説明文字列。

    Returns:
        decorator (Callable): テスト関数にスキップ属性または `pytest.mark.skipif` を付与するデコレータ。

    Note:
        - `pytest` 未導入時は関数オブジェクトに `_skip_reason` 属性を付与し、
          `__main__` のフォールバックランナー側でスキップ判定を行う。
    """
    if pytest is not None:
        return pytest.mark.skipif(cond, reason=reason)

    def _dec(fn):
        """テスト関数へ `_skip_reason` 属性を付与する内部デコレータ。

        Args:
            fn (Callable): デコレート対象のテスト関数。

        Returns:
            fn (Callable): `_skip_reason` 属性を設定済みのテスト関数。

        Note:
            - `cond` が False の場合は `_skip_reason` に None を設定する。
        """
        fn._skip_reason = reason if cond else None
        return fn

    return _dec


# ==============================================================================
# 1. 単体テスト（外部サンプルファイル不要）
# ==============================================================================
def test_parse_jma_header_filename() -> None:
    """気象庁国際交換用ヘッダ付きファイル名のトークン解析を検証する。

    Check:
        - `jg.parse_jma_filename()` が `Z__C_RJTD_..._grib2.bin` 形式のファイル名から
          プロダクトコード、領域、格子仕様、層種別、予報範囲、初期時刻を正しく抽出できるか。

    Criteria:
        - `product_code == "EPST"`、`area == "Rjp"`、`grid_spec == "Gll0p375deg"`、
          `level_type == "Lsurf"`、`forecast_range == "FD0000-0512"` であること。
        - `basetime_utc.year == 2020` であること。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - 外部サンプルファイルは不要。
    """
    tokens = jg.parse_jma_filename("Z__C_RJTD_20200108060000_EPST_GPV_Rjp_Gll0p375deg_Lsurf_FD0000-0512_grib2.bin")
    assert tokens["product_code"] == "EPST"
    assert tokens["area"] == "Rjp"
    assert tokens["grid_spec"] == "Gll0p375deg"
    assert tokens["level_type"] == "Lsurf"
    assert tokens["forecast_range"] == "FD0000-0512"
    assert tokens["basetime_utc"].year == 2020


def test_resolve_local_params() -> None:
    """気象庁ローカルパラメータおよび標準 GRIB2 パラメータの変数名・属性解決を検証する。

    Check:
        - プロダクト固有パラメータ（高潮ガイダンス予測潮位、MSM ガイダンス天気カテゴリ）の解決。
        - 面種別 (`surf_type=100` 気圧面 / `103` 地上固定高度) に応じた `t`/`t2m`, `u10`, `v10`, `r2m` の出し分け。
        - 雲量 (`lcc`, `mcc`, `hcc`)・短波放射 (`dswrf`)・比湿 (`q`) の解決と `p_d_c_n` 形式の逆引き。

    Criteria:
        - `(10, 3, 201, product_code="TAKASHIOGUID")` が `short_name == "tide_pred"`, `name_ja == "予測潮位"`,
          `units` に `"T.P."` を含むこと。
        - `(0, 191, 192, product_code="MSMGUID")` が `short_name == "wx_cat"`, `is_categorical is True`,
          `categories[1] == "晴れ"` であること。
        - 面種別別の短縮名（`t`, `t2m`, `u10`, `v10`, `r2m`）および標準パラメータ短縮名（`lcc`, `mcc`, `hcc`, `dswrf`, `q`）
          がすべて期待どおり解決され、`lookup_param_keys_by_name("p_0_6_4") == [(0, 6, 4)]` であること。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - 外部サンプルファイルは不要。
    """
    tide = jg.resolve_param(10, 3, 201, product_code="TAKASHIOGUID")
    assert tide.short_name == "tide_pred"
    assert tide.name_ja == "予測潮位"
    assert "T.P." in tide.units

    wx = jg.resolve_param(0, 191, 192, product_code="MSMGUID")
    assert wx.short_name == "wx_cat"
    assert wx.is_categorical is True
    assert wx.categories is not None and wx.categories[1] == "晴れ"

    # 面種別 (surf_type) による t / t2m, u / u10 等の解決
    assert jg.resolve_param(0, 0, 0, surf_type=100).short_name == "t"
    t2m = jg.resolve_param(0, 0, 0, surf_type=103)
    assert t2m.short_name == "t2m" and t2m.name_ja == "地上気温"
    assert jg.resolve_param(0, 2, 2, surf_type=103).short_name == "u10"
    assert jg.resolve_param(0, 2, 3, surf_type=103).short_name == "v10"
    assert jg.resolve_param(0, 1, 1, surf_type=103).short_name == "r2m"

    # 追加された標準パラメータ（雲量・短波放射・比湿）および p_d_c_n 逆引き
    assert jg.resolve_param(0, 6, 3).short_name == "lcc"
    assert jg.resolve_param(0, 6, 4).short_name == "mcc"
    assert jg.resolve_param(0, 6, 5).short_name == "hcc"
    assert jg.resolve_param(0, 4, 7).short_name == "dswrf"
    assert jg.resolve_param(0, 1, 0).short_name == "q"
    assert jg.registry.lookup_param_keys_by_name("p_0_6_4") == [(0, 6, 4)]


def test_jis_mesh_roundtrip() -> None:
    """JIS 3 次地域メッシュ（約 1 km 四方）の緯度経度⇔メッシュコード往復変換を検証する。

    Check:
        - 東京駅付近の緯度経度 `(35.6812, 139.7671)` を 3 次メッシュコードへ変換し、
          さらにメッシュ中心座標へ逆変換した際の整合性。

    Criteria:
        - 生成された 3 次メッシュコードが 8 桁の文字列であること。
        - 逆変換後の緯度誤差が `0.01°` 未満、経度誤差が `0.015°` 未満（1 メッシュ幅以内）であること。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - 外部サンプルファイルは不要。
    """
    lat0, lon0 = 35.6812, 139.7671
    m3 = jg.latlon_to_mesh(lat0, lon0, level=3)
    assert isinstance(m3, str) and len(m3) == 8
    lat1, lon1 = jg.mesh_to_latlon(m3, pos="center")
    assert abs(lat1 - lat0) < 0.01
    assert abs(lon1 - lon0) < 0.015


def test_metrics_unit_and_wind_and_ensemble() -> None:
    """単位変換・風向風速・相当温位・アンサンブル統計・超過確率の計算精度を検証する。

    Check:
        - `to_celsius()` (K→℃) および `to_hpa()` (Pa→hPa) の数値変換と単位属性更新。
        - `calc_wind()` による北風 `(u=0, v=-10)`・東風 `(u=-10, v=0)` の風速・気象学的風向変換。
        - `calc_ept()` による Bolton 式相当温位の妥当範囲。
        - `ensemble_stats()` の平均値および `exceedance_prob()` の超過確率と Wilson 95% 信頼区間。

    Criteria:
        - `273.15 K -> 0.0℃`, `293.15 K -> 20.0℃`, `units == "℃"`、および `101325 Pa -> 1013.25 hPa` であること。
        - 風速が `[10.0, 10.0]`、風向が `[0.0, 90.0]`（北風 0°・東風 90°）と一致すること。
        - 300 K / 80% / 1000 hPa の相当温位が `345.0 < ept < 365.0` K の範囲にあること。
        - 1..20 の一様アンサンブルで `mean == 10.5`、`threshold=11.0` の超過確率 `prob == 0.5`、
          信頼区間が `0.25 < ci_low < 0.5 < ci_high < 0.75` を満たすこと。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - 外部サンプルファイルは不要。
    """
    t_k = xr.DataArray([273.15, 293.15], dims=("x",), attrs={"units": "K"})
    t_c = jg.to_celsius(t_k)
    assert np.allclose(t_c.values, [0.0, 20.0])
    assert t_c.attrs["units"] == "℃"

    p_pa = xr.DataArray([101325.0], dims=("x",), attrs={"units": "Pa"})
    p_hpa = jg.to_hpa(p_pa)
    assert np.allclose(p_hpa.values, [1013.25])

    # 北風 10 m/s (u=0, v=-10) -> speed=10, dir=0° / 東風 (u=-10, v=0) -> dir=90°
    u = xr.DataArray([0.0, -10.0], dims=("x",))
    v = xr.DataArray([-10.0, 0.0], dims=("x",))
    spd, wdir = jg.calc_wind(u, v)
    assert np.allclose(spd.values, [10.0, 10.0])
    assert np.allclose(wdir.values, [0.0, 90.0])

    # 相当温位 (300 K, 80%, 1000 hPa)
    ept = jg.calc_ept(xr.DataArray([300.0], dims=("x",)), xr.DataArray([80.0], dims=("x",)), 1000.0)
    assert 345.0 < float(ept.values[0]) < 365.0

    # アンサンブル統計 & 超過確率
    ens = xr.DataArray(np.arange(1, 21, dtype=float), dims=("number",), name="t")
    st = jg.ensemble_stats(ens)
    assert np.isclose(float(st["mean"]), 10.5)
    ep = jg.exceedance_prob(ens, threshold=11.0)
    assert np.isclose(float(ep["prob"]), 0.5)
    assert 0.25 < float(ep["ci_low"]) < 0.5 < float(ep["ci_high"]) < 0.75


def test_export_csv_and_netcdf(tmp_path: Path) -> None:
    """Dataset の NetCDF および CSV エクスポートと再読み込み整合性を検証する。

    Check:
        - `jg.export_netcdf()` で 2×2 格子の Dataset を `.nc` ファイルへ書き出せるか。
        - `jg.export_table()` で CSV を出力し、`pd.read_csv()` で全格子点と必須列が復元できるか。

    Criteria:
        - 出力された `.nc` ファイルが存在し、ファイルサイズが 0 バイトより大きいこと。
        - 再読み込みした CSV の行数が `4`（2×2 格子）であり、`lat`, `lon`, `temp` 列をすべて含むこと。

    Args:
        tmp_path (Path): pytest が提供する一時作業ディレクトリ（単体実行時は `TemporaryDirectory` を渡す）。

    Returns:
        None: 戻り値なし。

    Note:
        - 外部サンプルファイルは不要。
    """
    ds = xr.Dataset(
        {"temp": (("lat", "lon"), np.array([[280.0, 281.0], [282.0, 283.0]], dtype=np.float32))},
        coords={"lat": [35.0, 36.0], "lon": [139.0, 140.0]},
    )
    nc_path = jg.export_netcdf(ds, tmp_path / "sample.nc")
    assert nc_path.exists() and nc_path.stat().st_size > 0

    csv_path = jg.export_table(ds, tmp_path / "sample.csv")
    df_back = pd.read_csv(csv_path)
    assert len(df_back) == 4
    assert {"lat", "lon", "temp"}.issubset(df_back.columns)


# ==============================================================================
# 2. 実サンプルデータ回帰テスト（data/ 存在時のみ実行）
# ==============================================================================
@_skipif(not (DATA_DIR / "mesmodel_171205.zip").exists(), reason="MSM sample not found")
def test_integration_msm_and_metrics() -> None:
    """MSM 実サンプル（ZIP）の変数抽出・単位変換・地点抽出の一連フローを検証する。

    Check:
        - `mesmodel_171205.zip` から `file_index=1`, `variables=["sp", "t2m"]`, `bbox="KANTO"` で
          標準 GRIB2 を読み込み、日本語メタデータ付与・摂氏変換・東京地点抽出まで実行できるか。

    Criteria:
        - `sp`, `t2m` が `ds.data_vars` に含まれ、`ds["t2m"].attrs["jma_name_ja"] == "地上気温"` であること。
        - `to_celsius()` 後の単位が `"℃"` であり、東京付近 `(35.68, 139.77)` の抽出値に有限値が含まれること。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - `data/mesmodel_171205.zip` が存在しない場合は自動スキップされる。
        - 標準 GRIB2 読み込みのため `cfgrib` / `eccodes` が必要。
    """
    ds = jg.load_dataset(DATA_DIR / "mesmodel_171205.zip", file_index=1, variables=["sp", "t2m"], bbox="KANTO")
    assert {"sp", "t2m"}.issubset(set(ds.data_vars))
    assert ds["t2m"].attrs["jma_name_ja"] == "地上気温"
    t_c = jg.to_celsius(ds["t2m"])
    assert t_c.attrs["units"] == "℃"
    pt = jg.extract_point(t_c, 35.68, 139.77)
    assert np.isfinite(pt.values).any()


@_skipif(not (DATA_DIR / "takashioguid_240329.zip").exists(), reason="takashioguid sample not found")
def test_integration_takashioguid_sparse_point() -> None:
    """高潮ガイダンス（沿岸疎格子）の実データ識別・読み込み・NaN 回避地点抽出を検証する。

    Check:
        - `takashioguid_240329.zip` が沿岸疎格子プロダクト `TAKASHIOGUID` として識別されるか。
        - `tide_pred` 変数を読み込み、`skip_nan=True, max_dist_km=30.0` で東京湾岸の有効格子点を抽出できるか。

    Criteria:
        - `info.product_code == "TAKASHIOGUID"` かつ `info.is_sparse_coastal is True` であること。
        - `"tide_pred"` が `ds.data_vars` に存在し、抽出結果に有限値が含まれること。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - `data/takashioguid_240329.zip` が存在しない場合は自動スキップされる。
    """
    info = jg.identify_file(DATA_DIR / "takashioguid_240329.zip")
    assert info.product_code == "TAKASHIOGUID"
    assert info.is_sparse_coastal is True
    ds = jg.load_dataset(DATA_DIR / "takashioguid_240329.zip")
    assert "tide_pred" in ds.data_vars
    pt = jg.extract_point(ds["tide_pred"], 35.65, 139.77, skip_nan=True, max_dist_km=30.0)
    assert np.isfinite(pt.values).any()


@_skipif(not (DATA_DIR / "kotan_kaiseki.zip").exists(), reason="RLE sample not found")
def test_integration_rle_kotan() -> None:
    """降水短時間予報・解析雨量（RLE テンプレート 5.200/7.200）の実データ読み込みを検証する。

    Check:
        - `kotan_kaiseki.zip` を内蔵 RLE デコーダで読み込み、`bbox="KANTO"` で切り出せるか。

    Criteria:
        - `"rain_rate"` が `ds.data_vars` に存在すること。
        - 切り出し後の `lat`, `lon` 次元サイズがともに 1 以上であること。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - `data/kotan_kaiseki.zip` が存在しない場合は自動スキップされる。
    """
    ds = jg.load_dataset(DATA_DIR / "kotan_kaiseki.zip", bbox="KANTO")
    assert "rain_rate" in ds.data_vars
    assert ds.sizes["lat"] > 0 and ds.sizes["lon"] > 0


@_skipif(not (DATA_DIR / "ryuikishisu_zikyo_170920.zip").exists(), reason="BUFR4 sample not found")
def test_integration_bufr4_ryuiki() -> None:
    """流域雨量指数（BUFR4 形式）の実データデコードと BBox フィルタを検証する。

    Check:
        - `ryuikishisu_zikyo_170920.zip` を `jg.to_dataframe(..., bbox="KANTO")` で
          標準スキーマの DataFrame へ変換できるか。

    Criteria:
        - 返却された DataFrame が空でないこと。
        - `river_id`, `mesh_code`, `lat`, `lon`, `index_val` 列がすべて含まれていること。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - `data/ryuikishisu_zikyo_170920.zip` が存在しない場合は自動スキップされる。
    """
    df = jg.to_dataframe(DATA_DIR / "ryuikishisu_zikyo_170920.zip", bbox="KANTO")
    assert not df.empty
    assert {"river_id", "mesh_code", "lat", "lon", "index_val"}.issubset(df.columns)


def test_to_dataframe_scalar_point():
    """0 次元（スカラー）に縮約された地点抽出 DataArray の DataFrame 変換を検証する。

    Check:
        - 2D 格子から `extract_point()` で得た 0 次元 DataArray を `to_dataframe()` に渡した際、
          xarray の次元不足エラーにならず 1 行の DataFrame へ変換されるか。

    Criteria:
        - 返却 DataFrame の行数が `1` であること。
        - `lat`, `lon`, `prmsl` 列を含み、`prmsl` の値が最近傍格子点 `(36.0, 140.0)` の値 `1015.0` と一致すること。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - 外部サンプルファイルは不要。
    """
    da = xr.DataArray(
        np.array([[1013.2, 1014.5], [1012.8, 1015.0]], dtype=np.float32),
        coords={"lat": [35.0, 36.0], "lon": [139.0, 140.0]},
        dims=("lat", "lon"),
        name="prmsl",
    )
    pt = jg.extract_point(da, 35.68, 139.77)
    df = jg.to_dataframe(pt)
    assert len(df) == 1
    assert {"lat", "lon", "prmsl"}.issubset(df.columns)
    assert np.isclose(df["prmsl"].iloc[0], 1015.0)


def test_combine_cfgrib_datasets_concats_split_steps():
    """cfgrib が複数の多次元データセットに分断した step 軸を落とさず結合できることを検証する。

    Check:
        - 同一変数 `"unknown"` を持ち `step` が 3h / 6h / 9h のスカラー座標に分かれた 3 つの Dataset を
          `_combine_cfgrib_datasets()` で 1 つの `(step, lat, lon)` Dataset へ連結できるか。

    Criteria:
        - `"step"` が `merged["unknown"].dims` に含まれ、サイズが `3` であること。
        - `"valid_time"` 座標が保持され、サイズが `{"step": 3}` であること。
        - `(lat=0, lon=0)` の値が step 昇順に `[1.0, 2.0, 3.0]` と一致すること。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - `xarray` の新 combine デフォルト（`coords="different"`）下での回帰テストも兼ねる。
    """
    from jma_gpv.io import _combine_cfgrib_datasets

    t0 = np.datetime64("2022-06-24T00:00:00")
    parts = []
    for h, val in [(3, 1.0), (6, 2.0), (9, 3.0)]:
        step = np.timedelta64(h, "h")
        parts.append(
            xr.Dataset(
                {"unknown": (("lat", "lon"), np.full((2, 2), val, dtype=np.float32))},
                coords={
                    "lat": [35.0, 36.0],
                    "lon": [139.0, 140.0],
                    "time": t0,
                    "step": step,
                    "valid_time": t0 + step,
                },
            )
        )
    merged = _combine_cfgrib_datasets(parts)
    assert "step" in merged["unknown"].dims
    assert merged["unknown"].sizes["step"] == 3
    assert "valid_time" in merged.coords
    assert merged["valid_time"].sizes == {"step": 3}
    assert np.allclose(merged["unknown"].isel(lat=0, lon=0).values, [1.0, 2.0, 3.0])


def test_enrich_dataset_attrs_uses_subset_scan():
    """cfgrib が変数名 'unknown' として読み込んだ変数へ走査メタデータから正しい変数名を補完できるか検証する。

    Check:
        - データ変数名が `"unknown"` の Dataset に対し、`_enrich_dataset_attrs()` が
          `df_subset` の `(discipline=0, param_cat=191, param_num=192)` を参照して
          `"wx_cat"` へリネームしつつ `step` 次元を保持できるか。

    Criteria:
        - `"wx_cat"` が `enriched.data_vars` に存在すること。
        - `enriched["wx_cat"].sizes["step"] == 2` であること。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - 外部サンプルファイルは不要。
    """
    from jma_gpv.io import _enrich_dataset_attrs
    from jma_gpv.types import JmaFileInfo

    ds = xr.Dataset(
        {"unknown": (("step", "lat", "lon"), np.ones((2, 2, 2), dtype=np.float32))},
        coords={"step": [np.timedelta64(3, "h"), np.timedelta64(6, "h")], "lat": [35.0, 36.0], "lon": [139.0, 140.0]},
    )
    info = JmaFileInfo(
        path=Path("msmguid_220624.zip"),
        product_code="MSM_GUID",
        product_name_ja="MSMガイダンス",
        format="grib2_std",
    )
    df_subset = pd.DataFrame(
        [{"discipline": 0, "param_cat": 191, "param_num": 192, "surf_type": 1, "surf_val": 0.0}]
    )
    enriched = _enrich_dataset_attrs(ds, info, df_subset)
    assert "wx_cat" in enriched.data_vars
    assert enriched["wx_cat"].sizes["step"] == 2


def test_should_use_rle_decoder_mixed_file():
    """標準 GRIB2 と RLE が混在するファイルでのデコーダ自動選択ロジックを検証する。

    Check:
        - `_should_use_rle_decoder()` が全フィールド RLE のファイルと混在ファイル（`drt_num=0` と `200`）
          および変数指定有無の 4 パターンで適切なデコーダ判定を返すか。

    Criteria:
        - 純 RLE・変数未指定: `True`
        - 混在・変数未指定: `False`（cfgrib 優先）
        - 混在・標準 GRIB2 変数 `(0, 191, 192)` 指定: `False`
        - 混在・RLE 変数 `(0, 1, 200)` 指定: `True`

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - 外部サンプルファイルは不要。
    """
    from jma_gpv.io import _should_use_rle_decoder

    df_mixed = pd.DataFrame(
        [
            {"discipline": 0, "param_cat": 191, "param_num": 192, "drt_num": 0},
            {"discipline": 0, "param_cat": 1, "param_num": 200, "drt_num": 200},
        ]
    )
    df_pure_rle = pd.DataFrame(
        [
            {"discipline": 0, "param_cat": 1, "param_num": 200, "drt_num": 200},
            {"discipline": 0, "param_cat": 1, "param_num": 200, "drt_num": 200},
        ]
    )
    assert _should_use_rle_decoder(df_pure_rle, None) is True
    assert _should_use_rle_decoder(df_mixed, None) is False
    assert _should_use_rle_decoder(df_mixed, [(0, 191, 192)]) is False
    assert _should_use_rle_decoder(df_mixed, [(0, 1, 200)]) is True


def test_decode_jma_rle_grib2_all_multistep():
    """複数予報時刻を含むテンプレート 5.200/7.200 ファイルが (step, lat, lon) に結合されることを検証する。

    Check:
        - 予報時間 3h（値=1）と 6h（値=3）の 2 つの合成 RLE GRIB2 メッセージを連結したファイルに対し、
          `decode_jma_rle_grib2_all()` が 1 つの 3D DataArray へ正しくデコード・結合できるか。

    Criteria:
        - 返却要素数が `1` で、`da.dims == ("step", "lat", "lon")`、`da.sizes == {"step": 2, "lat": 2, "lon": 2}` であること。
        - `"valid_time"` 座標が存在し、`step=0` の値が `1.0`、`step=1` の値が `3.0` であること。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - 外部サンプルファイル不要（テスト内で最小構成の GRIB2 バイナリを動的生成）。
    """
    import struct
    from jma_gpv.decoders.grib2_rle import decode_jma_rle_grib2_all

    def _build_rle_msg(ftime_hr: int, val_level: int) -> bytes:
        """2×2 格子・テンプレート 5.200/7.200 の合成 GRIB2 メッセージを生成する。

        Args:
            ftime_hr (int): 予報時間（時間単位）。
            val_level (int): 全 4 格子点に設定する離散レベル値。

        Returns:
            msg (bytes): Section 0〜8（末尾 `7777`）を備えた GRIB2 バイナリ列。

        Note:
            - パラメータは `(discipline=0, param_cat=191, param_num=192)` 固定。
        """
        # Section 1 (len=21)
        sec1 = struct.pack(">IB", 21, 1) + b"\x00" * 7 + struct.pack(">HBBBBB", 2022, 6, 24, 0, 0, 0) + b"\x00\x00"
        # Section 3 (len=72, ni=2, nj=2, lat 35..36, lon 139..140)
        sec3 = bytearray(72)
        struct.pack_into(">IB", sec3, 0, 72, 3)
        struct.pack_into(">H", sec3, 12, 0)
        struct.pack_into(">II", sec3, 30, 2, 2)
        struct.pack_into(">II", sec3, 46, 36_000_000, 139_000_000)
        struct.pack_into(">II", sec3, 55, 35_000_000, 140_000_000)
        sec3[71] = 0
        # Section 4 (len=28, pdt=0, cat=191, num=192, unit=1(hour), ftime=ftime_hr)
        sec4 = bytearray(28)
        struct.pack_into(">IB", sec4, 0, 28, 4)
        struct.pack_into(">H", sec4, 7, 0)
        sec4[9] = 191
        sec4[10] = 192
        sec4[17] = 1
        struct.pack_into(">i", sec4, 18, ftime_hr)
        # Section 5 (len=17, drt=200, nbit=8, maxv=5, maxm=0, scale_d=0)
        sec5 = struct.pack(">IBIHBHHB", 17, 5, 4, 200, 8, 5, 0, 0)
        # Section 6 (len=6, bitmap=255)
        sec6 = struct.pack(">IBB", 6, 6, 255)
        # Section 7 (len=5+4, 4 grid points with level=val_level)
        payload = bytes([val_level, val_level, val_level, val_level])
        sec7 = struct.pack(">IB", 5 + len(payload), 7) + payload
        body = bytes(sec1) + bytes(sec3) + bytes(sec4) + bytes(sec5) + bytes(sec6) + bytes(sec7)
        total_len = 16 + len(body) + 4
        sec0 = b"GRIB" + bytes([0, 0, 0, 2]) + struct.pack(">Q", total_len)
        return sec0 + body + b"7777"

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "wx_cat_rle.bin"
        p.write_bytes(_build_rle_msg(3, 1) + _build_rle_msg(6, 3))
        items = decode_jma_rle_grib2_all(p, param_keys=[(0, 191, 192)])
        assert len(items) == 1
        da, _ = items[0]
        assert da.dims == ("step", "lat", "lon")
        assert da.sizes == {"step": 2, "lat": 2, "lon": 2}
        assert "valid_time" in da.coords
        assert float(da.isel(step=0, lat=0, lon=0).values) == 1.0
        assert float(da.isel(step=1, lat=0, lon=0).values) == 3.0


def test_load_dataset_auto_selects_matching_file_in_multi_grib_zip():
    """複数 GRIB を含む ZIP で file_index 未指定時に、指定変数を含むファイルを自動選択することを検証する。

    Check:
        - 1 本目に `(1, 200)`（降水強度）、2 本目に `(191, 192)`（天気カテゴリ `wx_cat`, 2 ステップ）を格納した ZIP を
          `jg.load_dataset(zp, variables=["wx_cat"])` で開いた際、2 本目が自動選択されるか。

    Criteria:
        - `"wx_cat"` が `ds.data_vars` に存在し、`ds["wx_cat"].sizes["step"] == 2` であること。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - 外部サンプルファイル不要（テスト内で一時 ZIP アーカイブを動的生成）。
    """
    import struct
    import zipfile

    def _build_rle_msg(pcat: int, pnum: int, ftime_hr: int, val_level: int) -> bytes:
        """任意のパラメータ番号を持つ 2×2 格子の合成 RLE GRIB2 メッセージを生成する。

        Args:
            pcat (int): GRIB2 パラメータカテゴリ番号。
            pnum (int): GRIB2 パラメータ番号。
            ftime_hr (int): 予報時間（時間単位）。
            val_level (int): 全 4 格子点に設定する離散レベル値。

        Returns:
            msg (bytes): Section 0〜8 を備えた GRIB2 バイナリ列。

        Note:
            - `discipline` は 0（気象プロダクト）固定。
        """
        sec1 = struct.pack(">IB", 21, 1) + b"\x00" * 7 + struct.pack(">HBBBBB", 2022, 6, 24, 0, 0, 0) + b"\x00\x00"
        sec3 = bytearray(72)
        struct.pack_into(">IB", sec3, 0, 72, 3)
        struct.pack_into(">H", sec3, 12, 0)
        struct.pack_into(">II", sec3, 30, 2, 2)
        struct.pack_into(">II", sec3, 46, 36_000_000, 139_000_000)
        struct.pack_into(">II", sec3, 55, 35_000_000, 140_000_000)
        sec3[71] = 0
        sec4 = bytearray(28)
        struct.pack_into(">IB", sec4, 0, 28, 4)
        struct.pack_into(">H", sec4, 7, 0)
        sec4[9] = pcat
        sec4[10] = pnum
        sec4[17] = 1
        struct.pack_into(">i", sec4, 18, ftime_hr)
        sec5 = struct.pack(">IBIHBHHB", 17, 5, 4, 200, 8, 5, 0, 0)
        sec6 = struct.pack(">IBB", 6, 6, 255)
        payload = bytes([val_level, val_level, val_level, val_level])
        sec7 = struct.pack(">IB", 5 + len(payload), 7) + payload
        body = bytes(sec1) + bytes(sec3) + bytes(sec4) + bytes(sec5) + bytes(sec6) + bytes(sec7)
        total_len = 16 + len(body) + 4
        sec0 = b"GRIB" + bytes([0, 0, 0, 2]) + struct.pack(">Q", total_len)
        return sec0 + body + b"7777"

    with tempfile.TemporaryDirectory() as td:
        zp = Path(td) / "mixed_multi.zip"
        with zipfile.ZipFile(zp, "w") as zf:
            zf.writestr("01_srf_rle.bin", _build_rle_msg(1, 200, 7, 2))
            zf.writestr("02_msm_guid.bin", _build_rle_msg(191, 192, 3, 1) + _build_rle_msg(191, 192, 6, 3))
        ds = jg.load_dataset(zp, variables=["wx_cat"])
        assert "wx_cat" in ds.data_vars
        assert ds["wx_cat"].sizes["step"] == 2


def test_plot_timeseries_categorical_wx_cat():
    """天気カテゴリ (wx_cat) の時系列プロットが整数目盛り・日本語ラベル・階段グラフになることを検証する。

    Check:
        - `wx_cat`（値 2→1→3）の 3 ステップ DataArray を `jg.plot_timeseries(..., show=False)` で描画した際、
          カテゴリ変数向けの縦軸書式と階段グラフ (`steps-post`) が自動適用されるか。

    Criteria:
        - 縦軸目盛りが `[1, 2, 3, 4, 5]` であること（欠測コード 255 等が含まれないこと）。
        - 縦軸ラベルが `["1: 晴れ", "2: 曇り", "3: 雨", "4: 雨または雪", "5: 雪"]` であること。
        - 描画ラインの `drawstyle == "steps-post"` かつ `ax.get_ylabel() == "天気カテゴリ"` であること。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - ヘッドレス環境でも動作するよう Matplotlib バックエンドに `"Agg"` を指定する。
    """
    import matplotlib

    matplotlib.use("Agg")
    steps = pd.to_timedelta([3, 6, 9], unit="h")
    da = xr.DataArray(
        np.array([[[2.0]], [[1.0]], [[3.0]]], dtype=np.float32),
        coords={
            "step": steps,
            "lat": [35.68],
            "lon": [139.77],
            "time": np.datetime64("2022-06-24T00:00:00", "ns"),
            "valid_time": ("step", np.datetime64("2022-06-24T00:00:00", "ns") + steps.to_numpy()),
        },
        dims=("step", "lat", "lon"),
        name="wx_cat",
        attrs={"jma_name_ja": "天気カテゴリ", "units": "category"},
    )
    fig, ax = jg.plot_timeseries(da, points={"東京": (35.68, 139.77)}, show=False)
    assert list(ax.get_yticks()) == [1, 2, 3, 4, 5]
    assert [t.get_text() for t in ax.get_yticklabels()] == [
        "1: 晴れ",
        "2: 曇り",
        "3: 雨",
        "4: 雨または雪",
        "5: 雪",
    ]
    assert ax.lines[0].get_drawstyle() == "steps-post"
    assert ax.get_ylabel() == "天気カテゴリ"


def test_ensemble_stats_fast_nanquantiles():
    """全欠測・一部欠測を含むアンサンブル配列で分位点が np.nanquantile と一致し無警告で算出されることを検証する。

    Check:
        - 列 0 が全 NaN、列 1〜3 が一部 NaN／全有効値のアンサンブル DataArray に対して
          `jg.ensemble_stats(..., quantiles=(0.1, 0.5, 0.9))` を実行した際の警告有無と分位点精度。

    Criteria:
        - `warnings.catch_warnings(record=True)` で警告が 1 件も発生しないこと（`not caught`）。
        - 全欠測列（列 0）の中央値が NaN、有効値 1 点のみの列（列 1）の中央値が `1.0`（誤差 `1e-6` 未満）であること。
        - 列 1〜3 の `q10`, `q50`, `q90` が `np.nanquantile(..., axis=0)` の結果と `atol=1e-6` で一致すること。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - 外部サンプルファイルは不要。
    """
    import warnings

    arr = np.array(
        [
            [np.nan, 1.0, 10.0, 2.0],
            [np.nan, np.nan, 20.0, 4.0],
            [np.nan, np.nan, 30.0, 6.0],
            [np.nan, np.nan, np.nan, 8.0],
        ],
        dtype=np.float32,
    )
    da = xr.DataArray(arr, dims=("number", "x"), coords={"number": [0, 1, 2, 3], "x": [0, 1, 2, 3]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stats = jg.ensemble_stats(da, quantiles=(0.1, 0.5, 0.9))
    assert not caught
    assert np.isnan(stats["q50"].values[0])
    assert abs(float(stats["q50"].values[1]) - 1.0) < 1e-6
    for q, key in [(0.1, "q10"), (0.5, "q50"), (0.9, "q90")]:
        expected = np.nanquantile(arr[:, 1:], q, axis=0)
        assert np.allclose(stats[key].values[1:], expected, atol=1e-6)


def test_tiled_rle_grib2_bbox_mosaic():
    """領域分割タイル型テンプレート 5.200/7.200（高解像度降水ナウキャスト等）で bbox 一致タイルがモザイク合成されることを検証する。

    Check:
        - 北海道（KANTO 外）・関東西部（値=2）・関東東部（値=4）の 3 タイルを含む単一メッセージに対し、
          `jg.load_dataset(p, field_index=0, bbox="KANTO", missing_level=0)` で
          KANTO と重なる 2 タイルのみを抽出して 1 枚の 2D 格子へモザイク合成できるか。

    Criteria:
        - 出力 DataArray の次元が `("lat", "lon")` であること。
        - `(lat=35.5, lon=138.5)` の最近傍値が `2.0`、`(lat=35.5, lon=140.0)` の最近傍値が `4.0` であること。
        - `da.attrs["n_tiles_mosaicked"] == 2`（北海道タイルが除外されていること）。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - 外部サンプルファイル不要（3 タイル連結 GRIB2 バイナリをテスト内で合成）。
    """
    import struct

    def _build_tile_sections(lat_n: float, lat_s: float, lon_w: float, lon_e: float, val_level: int) -> bytes:
        """指定緯度経度範囲を持つ 3×3 格子のタイルセクション群（Section 3〜7）を生成する。

        Args:
            lat_n (float): タイル北端緯度（度）。
            lat_s (float): タイル南端緯度（度）。
            lon_w (float): タイル西端経度（度）。
            lon_e (float): タイル東端経度（度）。
            val_level (int): 全 9 格子点に設定する離散レベル値。

        Returns:
            sections (bytes): Section 3〜7 を連結したバイナリ列。

        Note:
            - 高解像度降水ナウキャスト等のマルチセクション繰り返し構造を模している。
        """
        sec3 = bytearray(72)
        struct.pack_into(">IB", sec3, 0, 72, 3)
        struct.pack_into(">H", sec3, 12, 0)
        struct.pack_into(">II", sec3, 30, 3, 3)
        struct.pack_into(">II", sec3, 46, int(round(lat_n * 1e6)), int(round(lon_w * 1e6)))
        struct.pack_into(">II", sec3, 55, int(round(lat_s * 1e6)), int(round(lon_e * 1e6)))
        struct.pack_into(">II", sec3, 63, int(round((lon_e - lon_w) / 2 * 1e6)), int(round((lat_n - lat_s) / 2 * 1e6)))
        sec3[71] = 0
        sec4 = bytearray(28)
        struct.pack_into(">IB", sec4, 0, 28, 4)
        struct.pack_into(">H", sec4, 7, 0)
        sec4[9] = 1
        sec4[10] = 200
        sec4[17] = 0
        struct.pack_into(">I", sec4, 18, 5)
        sec5 = struct.pack(">IBIHBHHB", 17, 5, 9, 200, 8, 5, 0, 0)
        sec6 = struct.pack(">IBB", 6, 6, 255)
        payload = bytes([val_level] * 9)
        sec7 = struct.pack(">IB", 5 + len(payload), 7) + payload
        return bytes(sec3) + bytes(sec4) + bytes(sec5) + bytes(sec6) + bytes(sec7)

    sec1 = struct.pack(">IB", 21, 1) + b"\x00" * 7 + struct.pack(">HBBBBB", 2021, 8, 17, 9, 0, 0) + b"\x00\x00"
    # Tile 0: 北海道（KANTO外）、Tile 1: 関東西部、Tile 2: 関東東部
    body = (
        sec1
        + _build_tile_sections(43.0, 42.0, 141.0, 142.0, 1)
        + _build_tile_sections(36.0, 35.0, 138.0, 139.0, 2)
        + _build_tile_sections(36.0, 35.0, 139.5, 140.5, 4)
    )
    total_len = 16 + len(body) + 4
    msg = b"GRIB" + bytes([0, 0, 0, 2]) + struct.pack(">Q", total_len) + body + b"7777"

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "Z__C_RJTD_20210817090000_NOWC_GPV_Ggis0p25km_Pri60lv_Aper5min_FH0000-0030_grib2.bin"
        p.write_bytes(msg)
        ds = jg.load_dataset(p, field_index=0, bbox="KANTO", missing_level=0)
        var = list(ds.data_vars)[0]
        da = ds[var]
        assert da.dims == ("lat", "lon")
        assert float(da.sel(lat=35.5, lon=138.5, method="nearest").values) == 2.0
        assert float(da.sel(lat=35.5, lon=140.0, method="nearest").values) == 4.0
        assert da.attrs.get("n_tiles_mosaicked") == 2


def test_rle_grib2_signed_level_table():
    """テンプレート 5.200 の代表値テーブルに含まれる負の値（符号付き絶対値表現）が正しくデコードされることを検証する。

    Check:
        - GRIB2 仕様の符号付き絶対値（MSB=1 が負号: `0x8002=-2`, `0x8001=-1`, `0x0000=0`, `0x0001=1`）を持つ
          土砂キキクル相当の合成 RLE GRIB2 ファイルを `jg.load_dataset()` でデコードした際の数値復元と緯度昇順化。

    Criteria:
        - `"dosha_risk"` が `ds.data_vars` に存在すること。
        - 緯度昇順（南側行→北側行）に並べ替えられた配列が `[[0.0, 1.0], [-2.0, -1.0]]` と一致すること。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - 外部サンプルファイル不要（テスト内で最小構成の GRIB2 バイナリを動的生成）。
    """
    import struct

    sec1 = struct.pack(">IB", 21, 1) + b"\x00" * 7 + struct.pack(">HBBBBB", 2021, 8, 17, 9, 0, 0) + b"\x00\x00"
    sec3 = bytearray(72)
    struct.pack_into(">IB", sec3, 0, 72, 3)
    struct.pack_into(">II", sec3, 30, 2, 2)
    struct.pack_into(">II", sec3, 46, 36_000_000, 139_000_000)
    struct.pack_into(">II", sec3, 55, 35_000_000, 140_000_000)
    struct.pack_into(">II", sec3, 63, 1_000_000, 1_000_000)
    sec3[71] = 0
    sec4 = bytearray(28)
    struct.pack_into(">IB", sec4, 0, 28, 4)
    struct.pack_into(">H", sec4, 7, 0)
    sec4[9] = 1
    sec4[10] = 208
    sec4[17] = 0
    struct.pack_into(">I", sec4, 18, 0)
    # レベル 1=-2 (0x8002), 2=-1 (0x8001), 3=0 (0x0000), 4=1 (0x0001)
    rep_table = struct.pack(">HHHH", 0x8002, 0x8001, 0x0000, 0x0001)
    sec5 = struct.pack(">IBIHBHHB", 17 + len(rep_table), 5, 4, 200, 8, 4, 4, 0) + rep_table
    sec6 = struct.pack(">IBB", 6, 6, 255)
    payload = bytes([1, 2, 3, 4])
    sec7 = struct.pack(">IB", 5 + len(payload), 7) + payload
    body = sec1 + bytes(sec3) + bytes(sec4) + sec5 + sec6 + sec7
    total_len = 16 + len(body) + 4
    msg = b"GRIB" + bytes([0, 0, 0, 2]) + struct.pack(">Q", total_len) + body + b"7777"

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "Z__C_RJTD_20210817090000_DOSHA_GPV_grib2.bin"
        p.write_bytes(msg)
        ds = jg.load_dataset(p, field_index=0, missing_level=0)
        assert "dosha_risk" in ds.data_vars
        vals = ds["dosha_risk"].values
        # lat は昇順ソートされるため北側行 [1, 2] が後ろ、南側行 [3, 4] が前になる
        assert np.allclose(vals, np.array([[0.0, 1.0], [-2.0, -1.0]], dtype=np.float32))


def test_plot_map_hcai_cloud_type_categorical():
    """高分解能雲情報（HCAI）の雲型コードが 8 分類離散カラーマップで描画されることを検証する。

    Check:
        - パラメータ `(0, 6, 8)` が短縮名 `cdct`・推奨カラーマップ `cloud_type` に解決されるか。
        - 不連続コード `(0, 1, 3, 4, 200, 201, 202, 204)` を含む DataArray を `jg.plot_map(..., show=False)` で
          描画した際、カラーバーに 8 分類の日本語雲型ラベルが正しい順序で設定されるか。

    Criteria:
        - `spec.short_name == "cdct"` かつ `spec.recommended_cmap == "cloud_type"` であること。
        - カラーバーの目盛りラベルが
          `["晴天域", "霧・層雲", "層積雲", "積雲", "中層雲", "上層雲", "曇天域", "積乱雲"]` であること。
        - カラーバーの軸ラベルが `"雲型"` であること。

    Args:
        なし。

    Returns:
        None: 戻り値なし。

    Note:
        - ヘッドレス環境でも動作するよう Matplotlib バックエンドに `"Agg"` を指定する。
    """
    import matplotlib

    matplotlib.use("Agg")
    spec = jg.registry.resolve_param(0, 6, 8)
    assert spec.short_name == "cdct"
    assert spec.recommended_cmap == "cloud_type"
    da = xr.DataArray(
        np.array([[0.0, 1.0, 3.0, 4.0], [200.0, 201.0, 202.0, 204.0]], dtype=np.float32),
        coords={"lat": [34.0, 36.0], "lon": [135.0, 136.0, 137.0, 138.0]},
        dims=("lat", "lon"),
        name="cdct",
        attrs={"jma_name_ja": spec.name_ja, "units": "(Code table 4.203)", "recommended_cmap": spec.recommended_cmap},
    )
    fig, ax = jg.plot_map(da, show=False)
    # plot_map() はカラーバーを ax.inset_axes() として追加するため child_axes の末尾を参照
    cbar_ax = ax.child_axes[-1] if ax.child_axes else fig.axes[-1]
    labels = [t.get_text() for t in cbar_ax.get_yticklabels()]
    assert labels == ["晴天域", "霧・層雲", "層積雲", "積雲", "中層雲", "上層雲", "曇天域", "積乱雲"]
    assert cbar_ax.get_ylabel() == "雲型"
    matplotlib.pyplot.close(fig)


if __name__ == "__main__":
    if pytest is not None:
        raise SystemExit(pytest.main([__file__, "-v"]))

    # pytest 未導入環境向けフォールバックランナー
    tests = [
        test_parse_jma_header_filename,
        test_resolve_local_params,
        test_jis_mesh_roundtrip,
        test_metrics_unit_and_wind_and_ensemble,
        test_export_csv_and_netcdf,
        test_to_dataframe_scalar_point,
        test_combine_cfgrib_datasets_concats_split_steps,
        test_enrich_dataset_attrs_uses_subset_scan,
        test_should_use_rle_decoder_mixed_file,
        test_decode_jma_rle_grib2_all_multistep,
        test_load_dataset_auto_selects_matching_file_in_multi_grib_zip,
        test_plot_timeseries_categorical_wx_cat,
        test_ensemble_stats_fast_nanquantiles,
        test_tiled_rle_grib2_bbox_mosaic,
        test_rle_grib2_signed_level_table,
        test_plot_map_hcai_cloud_type_categorical,
        test_integration_msm_and_metrics,
        test_integration_takashioguid_sparse_point,
        test_integration_rle_kotan,
        test_integration_bufr4_ryuiki,
    ]
    passed = skipped = 0
    for fn in tests:
        reason = getattr(fn, "_skip_reason", None)
        if reason:
            print(f"[SKIP] {fn.__name__}: {reason}")
            skipped += 1
            continue
        if fn is test_export_csv_and_netcdf:
            with tempfile.TemporaryDirectory() as td:
                fn(Path(td))
        else:
            fn()
        print(f"[PASS] {fn.__name__}")
        passed += 1
    print(f"\n完了: {passed} passed, {skipped} skipped")
