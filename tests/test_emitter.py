import numpy as np
import xarray as xr

from radarwow.qc import RadialLines


def test_thin_line_flagged_wide_rain_kept():
    az, rng = np.arange(0.5, 360, 1.0), np.arange(250, 150000, 500.0)
    z = np.full((360, rng.size), np.nan)
    z[100, 40:280] = 25.0          # emitter: one ray, 120 km long
    z[200:240, 60:120] = 30.0      # rain: 40 degrees wide
    ds = xr.Dataset({"DBZH": (("azimuth", "range"), z)}, coords={"azimuth": az, "range": rng})
    out = RadialLines()(ds, band="C")
    assert np.isnan(out["DBZH"].values[100, 40:280]).all()
    assert np.isfinite(out["DBZH"].values[200:240, 60:120]).all()
