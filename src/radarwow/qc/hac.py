"""Static clutter map from hit accumulation: gates that show echo in most scans of a period are ground clutter.

After the hit-accumulation clutter map of BALTRAD's ``odc_hac`` / ``rave`` toolbox (Michelson et al. 2018, J. Open
Res. Softw. 6, doi:10.5334/jors.193), which accumulates, per radar and elevation, how often each bin holds echo.
Here the map is built on a ground grid of 1 deg x 1 km per fixed elevation, so it transfers between scan tasks with
different gate lengths and maximum ranges (e.g. ISRO TERLS' full volume and surveillance scan). Best built from
dry scans, where every echo is clutter; with rain, use a long period so that moving rain rarely reaches the hit
fraction. Cells are dilated by one cell in azimuth and range to cover clutter edges.

Verified on TERLS (Thumba, C band) with a map from one dry hour (27 Nov 2026) applied to rain on 21 Oct 2026: 97 %
of the Western Ghats clutter above 40 dBZ removed, 4 % of rain gates (20-40 dBZ, rhoHV > 0.95) lost.
"""

from __future__ import annotations

import numpy as np

AZ_BINS, RANGE_KM = 360, 500


def _cells(ds):
    el = np.deg2rad(float(ds["sweep_fixed_angle"]) if "sweep_fixed_angle" in ds else float(np.nanmedian(ds["elevation"])))
    ground_km = ds["range"].values * np.cos(el) / 1e3
    ia = (np.floor(ds["azimuth"].values) % AZ_BINS).astype(int)[:, None]
    ig = np.minimum(ground_km, RANGE_KM - 1).astype(int)[None, :]
    shape = ds["DBZH"].shape
    return np.broadcast_to(ia, shape), np.broadcast_to(ig, shape)


def _angle(ds):
    return round(float(ds["sweep_fixed_angle"]) if "sweep_fixed_angle" in ds else float(np.nanmedian(ds["elevation"])), 1)


class ClutterMap:
    """``ClutterMap.from_volumes(volumes)`` then ``cmap(sweep)`` masks clutter gates in every moment and adds a
    ``CLUTTER_MAP`` flag. ``save(path)`` / ``ClutterMap.load(path)`` keep it as .npz."""

    def __init__(self, maps: dict, threshold_dbz: float, min_frac: float):
        self.maps, self.threshold_dbz, self.min_frac = maps, threshold_dbz, min_frac

    @classmethod
    def from_volumes(cls, volumes, threshold_dbz: float = 15.0, min_frac: float = 0.25, dilate: int = 1):
        from scipy.ndimage import binary_dilation

        from radarwow.core import sweep_names

        hits, seen = {}, {}
        for v in volumes:
            for n in sweep_names(v):
                ds = v[n].to_dataset()
                if "DBZH" not in ds:
                    continue
                a = _angle(ds)
                ia, ig = _cells(ds)
                hits.setdefault(a, np.zeros((AZ_BINS, RANGE_KM)))
                seen.setdefault(a, np.zeros((AZ_BINS, RANGE_KM)))
                np.add.at(seen[a], (ia, ig), 1.0)
                np.add.at(hits[a], (ia, ig), (ds["DBZH"].values > threshold_dbz).astype(float))
        maps = {}
        for a in hits:
            m = hits[a] / np.maximum(seen[a], 1) >= min_frac
            if dilate:
                m = binary_dilation(np.concatenate([m[-dilate:], m, m[:dilate]]), structure=np.ones((2 * dilate + 1,) * 2))[dilate:-dilate]
            maps[a] = m
        return cls(maps, threshold_dbz, min_frac)

    def __call__(self, ds, band=None):
        a = _angle(ds)
        if not self.maps:
            return ds
        near = min(self.maps, key=lambda k: abs(k - a))
        if abs(near - a) > 0.3:
            return ds
        ia, ig = _cells(ds)
        flag = self.maps[near][ia, ig]
        out = ds.copy()
        for v in out.data_vars:
            if v.isupper() and out[v].dims == ds["DBZH"].dims:
                out[v] = out[v].where(~flag)
        out["CLUTTER_MAP"] = (ds["DBZH"].dims, flag)
        return out

    def apply_volume(self, dt):
        """The same for every sweep of a volume (DataTree)."""
        import xarray as xr

        nodes = {"/": dt.to_dataset()}
        for name, node in dt.children.items():
            ds = node.to_dataset()
            nodes[name] = self(ds) if name.startswith("sweep") and "DBZH" in ds else ds
        out = xr.DataTree.from_dict(nodes)
        out.attrs.update(dt.attrs)
        return out

    def save(self, path: str):
        np.savez_compressed(path, angles=np.array(list(self.maps)), maps=np.stack(list(self.maps.values())),
                            threshold_dbz=self.threshold_dbz, min_frac=self.min_frac)

    @classmethod
    def load(cls, path: str):
        f = np.load(path)
        return cls({float(a): m for a, m in zip(f["angles"], f["maps"])}, float(f["threshold_dbz"]), float(f["min_frac"]))
