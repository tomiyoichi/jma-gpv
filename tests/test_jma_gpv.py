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
