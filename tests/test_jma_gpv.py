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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import xarray as xr

try:
    import pytest
except ImportError:
    pytest = None  # type: ignore[assignment]

import jma_gpv as jg

DATA_DIR = ROOT / "data"


def _skipif(cond: bool, reason: str):
    if pytest is not None:
        return pytest.mark.skipif(cond, reason=reason)
    def _dec(fn):
        fn._skip_reason = reason if cond else None
        return fn
    return _dec


# ==============================================================================
# 1. 単体テスト（外部サンプルファイル不要）
# ==============================================================================
def test_parse_jma_header_filename() -> None:
    tokens = jg.parse_jma_filename("Z__C_RJTD_20200108060000_EPST_GPV_Rjp_Gll0p375deg_Lsurf_FD0000-0512_grib2.bin")
    assert tokens["product_code"] == "EPST"
    assert tokens["area"] == "Rjp"
    assert tokens["grid_spec"] == "Gll0p375deg"
    assert tokens["level_type"] == "Lsurf"
    assert tokens["forecast_range"] == "FD0000-0512"
    assert tokens["basetime_utc"].year == 2020


def test_resolve_local_params() -> None:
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
    lat0, lon0 = 35.6812, 139.7671
    m3 = jg.latlon_to_mesh(lat0, lon0, level=3)
    assert isinstance(m3, str) and len(m3) == 8
    lat1, lon1 = jg.mesh_to_latlon(m3, pos="center")
    assert abs(lat1 - lat0) < 0.01
    assert abs(lon1 - lon0) < 0.015


def test_metrics_unit_and_wind_and_ensemble() -> None:
    t_k = xr.DataArray([273.15, 293.15], dims=("x",), attrs={"units": "K"})
    t_c = jg.to_celsius(t_k)
    assert np.allclose(t_c.values, [0.0, 20.0])
    assert t_c.attrs["units"] == "℃"

    p_pa = xr.DataArray([101325.0], dims=("x",), attrs={"units": "Pa"})
    p_hpa = jg.to_hpa(p_pa)
    assert np.allclose(p_hpa.values, [1013.25])

    # 北風 10 m/s (u=0, v=-10) -> speed=10, dir=0°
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
    ds = jg.load_dataset(DATA_DIR / "mesmodel_171205.zip", file_index=1, variables=["sp", "t2m"], bbox="KANTO")
    assert {"sp", "t2m"}.issubset(set(ds.data_vars))
    assert ds["t2m"].attrs["jma_name_ja"] == "地上気温"
    t_c = jg.to_celsius(ds["t2m"])
    assert t_c.attrs["units"] == "℃"
    pt = jg.extract_point(t_c, 35.68, 139.77)
    assert np.isfinite(pt.values).any()


@_skipif(not (DATA_DIR / "takashioguid_240329.zip").exists(), reason="takashioguid sample not found")
def test_integration_takashioguid_sparse_point() -> None:
    info = jg.identify_file(DATA_DIR / "takashioguid_240329.zip")
    assert info.product_code == "TAKASHIOGUID"
    assert info.is_sparse_coastal is True
    ds = jg.load_dataset(DATA_DIR / "takashioguid_240329.zip")
    assert "tide_pred" in ds.data_vars
    pt = jg.extract_point(ds["tide_pred"], 35.65, 139.77, skip_nan=True, max_dist_km=30.0)
    assert np.isfinite(pt.values).any()


@_skipif(not (DATA_DIR / "kotan_kaiseki.zip").exists(), reason="RLE sample not found")
def test_integration_rle_kotan() -> None:
    ds = jg.load_dataset(DATA_DIR / "kotan_kaiseki.zip", bbox="KANTO")
    assert "rain_rate" in ds.data_vars
    assert ds.sizes["lat"] > 0 and ds.sizes["lon"] > 0


@_skipif(not (DATA_DIR / "ryuikishisu_zikyo_170920.zip").exists(), reason="BUFR4 sample not found")
def test_integration_bufr4_ryuiki() -> None:
    df = jg.to_dataframe(DATA_DIR / "ryuikishisu_zikyo_170920.zip", bbox="KANTO")
    assert not df.empty
    assert {"river_id", "mesh_code", "lat", "lon", "index_val"}.issubset(df.columns)


def test_to_dataframe_scalar_point():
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
    """複数予報時刻を含むテンプレート5.200/7.200ファイルが (step, lat, lon) に結合されること。"""
    import struct
    from jma_gpv.decoders.grib2_rle import decode_jma_rle_grib2_all

    def _build_rle_msg(ftime_hr: int, val_level: int) -> bytes:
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
    """複数GRIBを含むZIPでfile_index未指定時に、指定変数を含むファイルを自動選択すること。"""
    import struct
    import zipfile

    def _build_rle_msg(pcat: int, pnum: int, ftime_hr: int, val_level: int) -> bytes:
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
    """天気カテゴリ(wx_cat)の時系列プロットが整数目盛り・日本語ラベル・階段グラフになること。"""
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
    """全欠測・一部欠測を含むアンサンブル配列で分位点がnp.nanquantileと一致し高速・無警告で算出されること。"""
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
    """領域分割タイル型テンプレート5.200/7.200（高解像度降水ナウキャスト等）でbbox一致タイルがモザイク合成されること。"""
    import struct

    def _build_tile_sections(lat_n: float, lat_s: float, lon_w: float, lon_e: float, val_level: int) -> bytes:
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
    """テンプレート5.200の代表値テーブルに含まれる負の値（符号付き絶対値表現: -2, -1 等）が正しくデコードされること。"""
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
    """高分解能雲情報（HCAI）の雲型コード（0,1,3,4,200,201,202,204）が8分類離散カラーマップで描画されること。"""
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
