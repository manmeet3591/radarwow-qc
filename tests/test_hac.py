import numpy as np
import xarray as xr

from radarwow.qc import ClutterMap


def _volume(z):
    az, rng = np.arange(0.5, 360, 1.0), np.arange(250, 100000, 500.0)
    ds = xr.Dataset({"DBZH": (("azimuth", "range"), z)}, coords={"azimuth": az, "range": rng, "elevation": ("azimuth", np.full(az.size, 0.5))})
    ds["sweep_fixed_angle"] = 0.5
    return xr.DataTree.from_dict({"/": xr.Dataset(), "sweep_0": ds})


def test_persistent_echo_is_mapped_and_masked_moving_echo_is_not(tmp_path):
    rng = np.random.default_rng(0)
    vols = []
    for k in range(8):
        z = np.full((360, 200), np.nan)
        z[40:45, 60:70] = 50.0  # clutter: same place every scan
        z[(100 + 20 * k):(105 + 20 * k), 100:110] = 35.0  # rain: moves
        vols.append(_volume(z))
    cm = ClutterMap.from_volumes(vols, min_frac=0.5)
    cm.save(tmp_path / "c.npz")
    cm = ClutterMap.load(tmp_path / "c.npz")
    out = cm(vols[0]["sweep_0"].to_dataset())
    assert np.isnan(out["DBZH"].values[40:45, 60:70]).all()
    assert np.isfinite(out["DBZH"].values[100:105, 100:110]).all()
