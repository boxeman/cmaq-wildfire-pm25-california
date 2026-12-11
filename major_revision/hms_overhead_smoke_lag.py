"""Evaluate CMAQ–AQS timing on independently identified overhead-smoke site-days."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import importlib.util
import json
import logging
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import shapefile
from shapely import intersects_xy, make_valid, union_all
from shapely.geometry import shape


ARCHIVE = "https://satepsanone.nesdis.noaa.gov/pub/FIRE/web/HMS/Smoke_Polygons/Shapefile/Annual_Bundles/"
PACIFIC = ZoneInfo("America/Los_Angeles")
LAGS = range(-3, 4)
KEYS = ["site_id", "date"]


def polygon_parts(geometry):
    if geometry.geom_type == "Polygon":
        return [geometry] if not geometry.is_empty else []
    if geometry.geom_type in {"MultiPolygon", "GeometryCollection"}:
        return [polygon for part in geometry.geoms for polygon in polygon_parts(part)]
    return []


def coverage(pairs, cache):
    flags = pairs[KEYS + ["longitude", "latitude"]].copy()
    flags["hms_pacific"] = False
    flags["hms_utc"] = False
    by_day = flags.groupby("date").indices
    x, y = flags.longitude.to_numpy(), flags.latitude.to_numpy()
    bounds = (x.min(), y.min(), x.max(), y.max())
    local_flags = np.zeros(len(flags), dtype=bool)
    utc_flags = local_flags.copy()
    sources = []
    for year in sorted(pairs.year.unique()):
        stem = f"hms_smoke{year}"
        archive = cache / (stem + ".zip")
        url = ARCHIVE + archive.name
        if not archive.exists():
            with urlopen(url, timeout=60) as response:
                payload = response.read()
            archive.write_bytes(payload)
        with ZipFile(archive) as bundle:
            prj = bundle.read(stem + ".prj").decode("ascii")
        assert 'GEOGCS["GCS_WGS_1984"' in prj, prj
        repaired = 0
        with shapefile.Reader(archive) as reader:
            for item in reader.iterShapeRecords(bbox=bounds):
                start = datetime.strptime(item.record["Start"], "%Y%j %H%M").replace(tzinfo=timezone.utc)
                local = by_day.get(pd.Timestamp(start.astimezone(PACIFIC).date()))
                utc = by_day.get(pd.Timestamp(start.date()))
                if local is None and utc is None:
                    continue
                geometry = shape(item.shape.__geo_interface__)
                if not geometry.is_valid:
                    geometry = union_all(polygon_parts(make_valid(geometry)))
                    repaired += 1
                for indices, flagged in ((local, local_flags), (utc, utc_flags)):
                    if indices is not None:
                        flagged[indices] |= intersects_xy(geometry, x[indices], y[indices])
            sources.append({"year": int(year), "url": url, "sha256": sha256(archive.read_bytes()).hexdigest(),
                            "features_in_bundle": len(reader), "intersecting_extent_repairs": repaired})
    flags["hms_pacific"] = local_flags
    flags["hms_utc"] = utc_flags
    return flags, sources


def evaluate(data, coverage_flags, treatment):
    values = data.set_index(KEYS).cmaq_total_pm25
    data = data.merge(coverage_flags, on=KEYS, validate="one_to_one")
    candidates = data.loc[data.hms_pacific | data.hms_utc].copy()
    for lag in LAGS:
        key = pd.MultiIndex.from_arrays([candidates.site_id, candidates.date - pd.Timedelta(days=lag)])
        candidates[lag] = values.reindex(key).to_numpy()
    rows = []
    for basis in ("pacific", "utc"):
        flagged = candidates.loc[candidates[f"hms_{basis}"]]
        common = flagged.dropna(subset=list(LAGS))
        observed = common.observed_pm25
        for lag in LAGS:
            modeled = common[lag]
            error = modeled - observed
            row = dict(analysis=treatment, date_basis=basis, lag=lag, n=len(common),
                       sites=common.site_id.nunique(), candidate_n=len(flagged),
                       candidate_sites=flagged.site_id.nunique(), r=observed.corr(modeled),
                       mb=error.mean(), mae=error.abs().mean(), rmse=np.sqrt((error**2).mean()))
            for cutoff in (12, 35):
                obs, model = observed >= cutoff, modeled >= cutoff
                matches = (obs & model).sum()
                row[f"observed_{cutoff}"] = obs.sum()
                row[f"matches_{cutoff}"] = matches
                row[f"sensitivity_{cutoff}"] = matches / obs.sum()
                row[f"f1_{cutoff}"] = 2 * matches / (obs.sum() + model.sum())
            rows.append(row)
    candidates[treatment + "_all_shifts"] = candidates[list(LAGS)].notna().all(axis=1)
    return rows, candidates[KEYS + [treatment + "_all_shifts"]]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use the frozen release's pandas and NumPy environment plus the shapely, pyshp and tzdata versions in HMS_lag_manifest.json.",
    )
    parser.add_argument("--repo", type=Path, required=True, help="Extracted frozen GitHub/Zenodo reproducibility release")
    parser.add_argument("--cache", type=Path, required=True, help="Local NOAA ZIP cache (missing archives are downloaded)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("original_stats", args.repo.resolve() /
                                                 "descriptive_threshold_tables/recalculate_descriptive_threshold_tables.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    all_pairs, restricted = original.prepare()
    assert (len(all_pairs), len(restricted)) == (187069, 187051)
    assert not all_pairs.duplicated(KEYS).any()
    labels, sources = coverage(all_pairs.reset_index(drop=True), args.cache)
    positive = labels.loc[labels.hms_pacific | labels.hms_utc].copy()
    results = []
    for treatment, data in (("all_eligible", all_pairs), ("restricted_557", restricted)):
        rows, availability = evaluate(data, labels[KEYS + ["hms_pacific", "hms_utc"]], treatment)
        results.extend(rows)
        positive = positive.merge(availability, on=KEYS, how="left", validate="one_to_one")
    positive["restricted_557_all_shifts"] = positive["restricted_557_all_shifts"].eq(True)
    positive.sort_values(["date", "site_id"]).to_csv(args.output / "HMS_overhead_smoke_site_days.csv", index=False)
    pd.DataFrame(results).to_csv(args.output / "Table_S12_HMS_overhead_smoke_lag.csv", index=False)
    manifest = dict(archive=ARCHIVE, input_sha256=sha256(original.DATA.read_bytes()).hexdigest(),
                    packages={name: version(name) for name in ("numpy", "pandas", "shapely", "pyshp", "tzdata")},
                    date_rule="Polygon Start UTC converted to America/Los_Angeles; UTC start date checked separately.",
                    coverage_rule="Point intersects polygon including boundary, any density, binary positive labels only.",
                    lag_rule="CMAQ date equals observation date minus lag. Fixed site-days with all seven model values.",
                    source_bundles=sources)
    (args.output / "HMS_lag_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR)
    main()
