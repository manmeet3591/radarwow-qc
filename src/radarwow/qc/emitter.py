"""Thin radial lines (external emitters, sun spikes) from reflectivity alone.

In the spirit of the emitter and sun detectors of FMI's ropo / BALTRAD's bropo (Peura 2002, ERAD): a line from an
external emitter or the sun is one or two degrees wide in azimuth and long in range, with empty sky beside it,
whereas precipitation is wide in azimuth. Needs only DBZH, so it works on OPERA volumes that carry no rhoHV.

Per gate: echo whose neighbours ``gap_deg`` to both sides in azimuth have no echo (or are ``contrast_db`` weaker)
is "thin". A run of thin gates at least ``min_run_km`` long along the ray is a line; a ray where lines cover more
than ``ray_frac`` of the gates with echo beyond ``r_start_km`` is flagged whole.
"""

from __future__ import annotations

import numpy as np

from radarwow.core import Algorithm, Reference, register


def _runs(mask_1d, min_len):
    """Boolean array marking runs of True of at least ``min_len`` along the last axis."""
    out = np.zeros_like(mask_1d)
    for i, row in enumerate(mask_1d):
        d = np.diff(np.concatenate([[0], row.astype(int), [0]]))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        for s, e in zip(starts, ends):
            if e - s >= min_len:
                out[i, s:e] = True
    return out


@register
class RadialLines(Algorithm):
    name = "radial_lines"
    stage = "qc"
    reference = Reference("M. Peura", 2002, "Computer vision methods for anomaly removal",
                          "Proc. 2nd European Conference on Radar Meteorology (ERAD), 312-317", "")
    requires = ("DBZH",)
    provides = ("RADIAL_LINE_FLAG",)
    notes = "Reflectivity-only thin-line test in the spirit of ropo/bropo; thresholds are radar-wow's."
    params = dict(gap_deg=2.0, contrast_db=10.0, min_run_km=10.0, r_start_km=20.0, ray_frac=0.5, mask_output=True)

    def run_sweep(self, ds, cfg):
        p = self.params
        z = ds["DBZH"].values
        echo = np.isfinite(z)
        az = ds["azimuth"].values
        step = float(np.median(np.diff(np.sort(az)))) if az.size > 1 else 1.0
        k = max(1, int(round(p["gap_deg"] / max(step, 1e-3))))
        order = np.argsort(az)
        zs, es = z[order], echo[order]
        zf = np.where(es, zs, -99.0)
        thin = es.copy()
        for side in (k, -k):
            nb = np.roll(zf, side, axis=0)
            thin &= nb < zf - p["contrast_db"]
        r_km = ds["range"].values / 1e3
        dr = float(np.median(np.diff(r_km))) if r_km.size > 1 else 1.0
        line = _runs(thin, max(2, int(round(p["min_run_km"] / dr))))
        far = r_km > p["r_start_km"]
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = line[:, far].sum(1) / np.maximum(es[:, far].sum(1), 1)
        whole = (frac > p["ray_frac"]) & (es[:, far].sum(1) > 0)
        flag_s = line | (whole[:, None] & es)
        flag = np.empty_like(flag_s)
        flag[order] = flag_s
        out = ds.copy()
        out["RADIAL_LINE_FLAG"] = (ds["DBZH"].dims, flag)
        if p["mask_output"]:
            for m in [v for v in out.data_vars if v.isupper() and out[v].dims == ds["DBZH"].dims and v != "RADIAL_LINE_FLAG"]:
                out[m] = out[m].where(~flag)
        return out
