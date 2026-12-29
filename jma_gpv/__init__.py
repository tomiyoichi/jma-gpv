# Copyright (c) 2026 TOMI Yoichi
# SPDX-License-Identifier: MIT

"""気象庁 GPV 汎用処理ライブラリ (jma_gpv)。"""

from .exceptions import (
    JmaDecodeError,
    JmaDependencyError,
    JmaFormatError,
    JmaGpvError,
    JmaSpatialError,
    JmaVariableNotFoundError,
)
from .export import export_geotiff, export_netcdf, export_table
from .io import (
    inspect_file,
    load_dataset,
    open_mf_dataset,
    standardize_grid_coords,
    to_dataframe,
)
from .metrics import (
    accum_to_rate,
    calc_ept,
    calc_wind,
    ensemble_stats,
    exceedance_prob,
    to_celsius,
    to_hpa,
)
from .plot import (
    get_jma_kikikuru_cmap,
    get_jma_precipitation_cmap,
    get_jma_weather_category_cmap,
    plot_ensemble_plume,
    plot_map,
    plot_timeseries,
    setup_japanese_font,
    setup_map_axis,
)
from .registry import (
    PRODUCT_CATALOG,
    identify_file,
    parse_jma_filename,
    register_local_param,
    resolve_param,
    resolve_param_by_short_name,
)
from .session import JmaSession
from .spatial import (
    extract_point,
    latlon_to_mesh,
    mesh_to_latlon,
    region_stats,
    resolve_bbox,
    subset_bbox,
)
from .types import BBOX_PRESETS, BBox, FormatType, JmaFileInfo, ParamSpec

__version__ = "0.1.4"

__all__ = [
    "__version__",
    # Types & Presets
    "FormatType",
    "BBox",
    "BBOX_PRESETS",
    "JmaFileInfo",
    "ParamSpec",
    # Exceptions
    "JmaGpvError",
    "JmaFormatError",
    "JmaDecodeError",
    "JmaVariableNotFoundError",
    "JmaSpatialError",
    "JmaDependencyError",
    # Registry
    "PRODUCT_CATALOG",
    "identify_file",
    "parse_jma_filename",
    "resolve_param",
    "resolve_param_by_short_name",
    "register_local_param",
    # Session
    "JmaSession",
    # IO
    "standardize_grid_coords",
    "inspect_file",
    "load_dataset",
    "open_mf_dataset",
    "to_dataframe",
    # Spatial
    "resolve_bbox",
    "subset_bbox",
    "extract_point",
    "region_stats",
    "mesh_to_latlon",
    "latlon_to_mesh",
    # Metrics
    "to_celsius",
    "to_hpa",
    "calc_wind",
    "calc_ept",
    "accum_to_rate",
    "ensemble_stats",
    "exceedance_prob",
    # Plot
    "setup_japanese_font",
    "setup_map_axis",
    "get_jma_precipitation_cmap",
    "get_jma_kikikuru_cmap",
    "get_jma_weather_category_cmap",
    "plot_map",
    "plot_timeseries",
    "plot_ensemble_plume",
    # Export
    "export_netcdf",
    "export_table",
    "export_geotiff",
]
