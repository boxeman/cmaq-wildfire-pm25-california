"""Cross-check a frozen CMAQ/AQS export against the publicly archived inputs."""

import argparse
from calendar import isleap
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd


AQS = "https://aqs.epa.gov/aqsweb/airdata/"
DRYAD = "https://datadryad.org/api/v2/versions/293166/files?per_page=100"
KEYS = ["site_id", "date"]
COLUMNS = {
    "POC": "aqs_poc", "Parameter Code": "aqs_parameter", "Sample Duration": "aqs_duration",
    "Date Local": "date", "Arithmetic Mean": "aqs_mean", "Observation Count": "aqs_count",
    "Method Code": "aqs_method", "Event Type": "aqs_event_type",
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def daily_aqs(path):
    codes = ["State Code", "County Code", "Site Num"]
    frame = pd.read_csv(path, usecols=[*codes, *COLUMNS, "Units of Measure"], keep_default_na=False)
    ca = frame.loc[frame["State Code"].eq(6) & frame["Units of Measure"].eq("Micrograms/cubic meter (LC)")
                   & frame["Event Type"].isin(["Included", "None", "No Events", ""])].copy()
    site_code = ca["State Code"] * 10_000_000 + ca["County Code"] * 10_000 + ca["Site Num"]
    ca["site_id"] = (site_code.astype(str) + ca.POC.astype(str)).astype("int64")
    ca = ca.rename(columns=COLUMNS)[["site_id", *COLUMNS.values()]].drop_duplicates()
    ca["date"] = pd.to_datetime(ca.date)
    ca["aqs_mean"] = pd.to_numeric(ca.aqs_mean, errors="coerce")
    return ca.dropna(subset=["aqs_mean"])


def compare_aqs(frozen, cache):
    comparisons = []
    sources = []
    for year, cohort in frozen.groupby("year"):
        candidates = []
        for parameter in (88101, 88502):
            name = f"daily_{parameter}_{year}.zip"
            path = cache / name
            sources.append({"url": AQS + name, "sha256": digest(path)})
            candidates.append(daily_aqs(path))
        pairs = cohort.merge(pd.concat(candidates, ignore_index=True), on=KEYS, how="left")
        pairs["aqs_minus_frozen"] = pairs.aqs_mean - pairs.observed_pm25
        pairs["abs_error"] = pairs.aqs_minus_frozen.abs()
        pairs["count_agrees"] = pairs.aqs_count.eq(pairs.n_obs_records)
        pairs["match_precision"] = pairs.abs_error.le(0.0001)
        pairs["match_0_05"] = pairs.abs_error.le(0.05 + 1e-9)
        scores = pairs.assign(match_88101=pairs.match_precision & pairs.aqs_parameter.eq(88101),
                              match_88502=pairs.match_precision & pairs.aqs_parameter.eq(88502),
                              match_with_count=pairs.match_precision & pairs.count_agrees)
        indicators = scores.groupby(KEYS)[["match_88101", "match_88502", "match_with_count"]].any()
        pairs["candidate_count"] = pairs.groupby(KEYS).aqs_mean.transform("count")
        best = (pairs.sort_values(["abs_error", "count_agrees", "aqs_parameter", "aqs_poc", "aqs_duration"],
                                  ascending=[True, False, True, True, True])
                .drop_duplicates(KEYS).merge(indicators, on=KEYS, validate="one_to_one"))
        comparisons.append(best)
    return pd.concat(comparisons, ignore_index=True), sources


def aqs_metrics(frame):
    return dict(n=len(frame), with_candidate=int(frame.aqs_mean.notna().sum()),
                precision_match=int(frame.match_precision.sum()),
                match_within_0_05=int(frame.match_0_05.sum()),
                precision_match_88101=int(frame.match_88101.sum()), precision_match_88502=int(frame.match_88502.sum()),
                precision_match_both=int((frame.match_88101 & frame.match_88502).sum()),
                precision_match_with_count=int(frame.match_with_count.sum()),
                median_abs_nearest_difference=frame.abs_error.median())


def audit_grouping(frozen, assignments, output):
    folds = pd.read_csv(assignments, parse_dates=["date"])
    columns = KEYS + ["aqs_location_id", "cmaq_total_pm25", "cmaq_fire_pm25"]
    pairs = frozen[columns].merge(folds, on=KEYS, validate="one_to_one")
    assert len(pairs) == len(frozen)
    data = pairs.loc[pairs.qc_status.eq("primary_included")]
    location_year = ["aqs_location_id", "year"]
    location_day = ["aqs_location_id", "date"]
    groups = (data.groupby(location_year)
              .agg(identifiers=("site_id", "nunique"), split_roles=("split_role", "nunique"),
                   development_folds=("cv_fold", "nunique"), records=("site_id", "size")))
    groups.to_csv(output / "AQS_location_split_crosscheck.csv")
    development = data.loc[data.split_role.eq("train")]
    test = data.loc[data.split_role.eq("test")]
    same_date_and_model = location_day + ["cmaq_total_pm25", "cmaq_fire_pm25"]
    site_days = (frozen.groupby(location_day)
                 .agg(instruments=("site_id", "size"), totals=("cmaq_total_pm25", "nunique"),
                      components=("cmaq_fire_pm25", "nunique")))
    return dict(fold_assignments_sha256=digest(assignments), frozen_monitor_ids=int(frozen.site_id.nunique()),
                physical_aqs_locations=int(frozen.aqs_location_id.nunique()), physical_site_days=len(site_days),
                site_days_with_multiple_pocs=int(site_days.instruments.gt(1).sum()),
                multi_poc_site_days_with_identical_modeled_total_and_fire=int((site_days.instruments.gt(1) &
                    site_days.totals.eq(1) & site_days.components.eq(1)).sum()),
                restricted_location_years=len(groups), location_years_in_both_train_and_test=int(groups.split_roles.gt(1).sum()),
                location_years_in_multiple_development_folds=int(groups.development_folds.gt(1).sum()),
                restricted_test_rows=len(test), test_rows_sharing_location_year=len(test.merge(development[location_year].drop_duplicates())),
                test_rows_sharing_location_date_and_model_values=len(test.merge(development[same_date_and_model].drop_duplicates())))


def raster_pairs(path, cohort):
    import rasterio
    from rasterio.transform import rowcol
    from rasterio.warp import transform
    from rasterio.windows import Window

    year = int(cohort.year.iloc[0])
    with rasterio.open(path) as raster:
        if raster.count != 365 + isleap(year):
            raise ValueError(f"Expected one band per calendar day in {path.name}, found {raster.count}")
        if raster.crs is None:
            raise ValueError(f"Missing CRS in {path.name}")
        bands = cohort.date.dt.dayofyear.to_numpy()
        # Read each day once. Sampling is by the pixel containing the transformed monitor coordinate.
        xx, yy = transform("EPSG:4326", raster.crs, cohort.longitude.tolist(), cohort.latitude.tolist())
        rr, cc = (np.array(indices) for indices in rowcol(raster.transform, xx, yy))
        valid = (rr >= 0) & (rr < raster.height) & (cc >= 0) & (cc < raster.width)
        samples = [np.full(len(cohort), np.nan) for _ in range(3)]
        if valid.any():
            row, col = int(rr[valid].min()), int(cc[valid].min())
            window = Window(col, row, int(cc[valid].max()) - col + 1, int(rr[valid].max()) - row + 1)
            first, last = int(bands.min()) - 1, int(bands.max()) + 1
            grid = raster.read(list(range(first, last + 1)), window=window, masked=True)
            for shift, target in zip((-1, 0, 1), samples):
                target[valid] = grid[bands[valid] + shift - first, rr[valid] - row, cc[valid] - col].astype(float).filled(np.nan)
        early, sampled, late = samples
        details = dict(crs=raster.crs.to_string(), bands=raster.count, shape=[raster.height, raster.width],
                       transform=list(raster.transform), descriptions=[x for x in raster.descriptions[:4] if x],
                       first_band_tags=raster.tags(1), last_band_tags=raster.tags(raster.count))
    return cohort.assign(dryad_daily_band=bands, dryad_row=rr, dryad_col=cc,
                         dryad_fire_pm25=sampled, dryad_fire_pm25_day_before=early, dryad_fire_pm25_day_after=late,
                         dryad_minus_frozen=sampled-cohort.cmaq_fire_pm25.to_numpy()), details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--aqs", type=Path, required=True, help="Directory containing daily_88101 and daily_88502 archives")
    parser.add_argument("--dryad", type=Path, help="Directory with Dryad annual fire-only TIFFs and files.json checksum metadata")
    parser.add_argument("--folds", type=Path, help="Frozen fold assignments for the site/POC grouping cross-check")
    parser.add_argument("--reuse-aqs", action="store_true", help="Use this output directory's existing verified AQS comparison for the same frozen input")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = pd.read_csv(args.paired, parse_dates=["date"], low_memory=False)
    frozen = frozen.loc[frozen.observed_pm25.ge(0) & frozen.month.between(6, 10)].dropna(
        subset=KEYS + ["longitude", "latitude", "cmaq_total_pm25", "cmaq_fire_pm25", "cmaq_nofire_pm25", "n_obs_records"])
    assert len(frozen) == 187069 and not frozen.duplicated(KEYS).any()
    identifier = frozen.site_id.astype(str)
    frozen["aqs_location_id"] = ("0" + identifier.str[:8])
    frozen["frozen_poc"] = identifier.str[8:].astype(int)
    aqs_output = args.output / "AQS_site_day_comparison.csv.gz"
    previous_manifest = args.output / "public_input_manifest.json"
    if args.reuse_aqs:
        prior = json.loads(previous_manifest.read_text(encoding="utf-8"))
        if digest(args.paired) != prior["frozen_sha256"]:
            raise ValueError("Existing AQS comparison used a different frozen input")
        matched = pd.read_csv(aqs_output, low_memory=False, dtype={"aqs_location_id": str})
        sources = prior["aqs_sources"]
    else:
        matched, sources = compare_aqs(frozen, args.aqs)
        matched.to_csv(aqs_output, index=False, compression={"method": "gzip", "mtime": 0})
    matched.loc[~matched.match_0_05].sort_values("abs_error", ascending=False).to_csv(
        args.output / "AQS_observation_discrepancies.csv", index=False)
    extreme = matched.loc[matched.cmaq_total_pm25.gt(557)]
    groups = [("all_eligible", matched), ("flagged_CMAQ_total_gt_557", extreme)]
    groups.extend((str(year), frame) for year, frame in matched.groupby("year"))
    pd.DataFrame([dict(scope=key, **aqs_metrics(frame)) for key, frame in groups]).to_csv(
        args.output / "AQS_match_summary.csv", index=False)

    raster_sources = []
    if args.dryad is not None:
        metadata = json.loads((args.dryad / "files.json").read_text(encoding="utf-8-sig"))["_embedded"]["stash:files"]
        rasters = {entry["path"]: entry for entry in metadata}
        samples = []
        for year, cohort in frozen.groupby("year"):
            path = args.dryad / f"{year}_fireonly.tif"
            if not path.is_file():
                continue
            found = digest(path)
            if found != rasters[path.name]["digest"]:
                raise ValueError(f"Dryad SHA-256 mismatch for {path.name}")
            frame, details = raster_pairs(path, cohort)
            samples.append(frame)
            raster_sources.append(dict(file=path.name, sha256=found, **details))
            print(f"Sampled {year}: {frame.dryad_fire_pm25.notna().sum():,} paired records", flush=True)
        if samples:
            combined = pd.concat(samples, ignore_index=True)
            combined.to_csv(args.output / "Dryad_site_day_comparison.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
            flagged = combined.loc[combined.cmaq_total_pm25.gt(557)]
            flagged.to_csv(args.output / "Dryad_flagged_CMAQ_site_days.csv", index=False)
            out = []
            for label, subset in [("available_years", combined), ("flagged_CMAQ_total_gt_557", flagged), *combined.groupby("year")]:
                paired = subset.dropna(subset=["dryad_fire_pm25"])
                delta = paired.dryad_minus_frozen
                out.append(dict(scope=label, n=len(subset), n_sampled=len(paired),
                                within_0_001=int(delta.abs().le(0.001).sum()), within_0_01=int(delta.abs().le(0.01).sum()),
                                mean_difference=delta.mean(), mean_abs_difference=delta.abs().mean(),
                                rmse=np.sqrt(delta.pow(2).mean()), pearson_r=paired.cmaq_fire_pm25.corr(paired.dryad_fire_pm25),
                                previous_day_r=paired.cmaq_fire_pm25.corr(paired.dryad_fire_pm25_day_before),
                                following_day_r=paired.cmaq_fire_pm25.corr(paired.dryad_fire_pm25_day_after)))
            pd.DataFrame(out).to_csv(args.output / "Dryad_match_summary.csv", index=False)
    manifest = dict(frozen_sha256=digest(args.paired), aqs_sources=sources, dryad_catalog=DRYAD,
                    dryad_sampled_sources=raster_sources,
                    aqs_method="Match Date Local plus AQS state/county/site code with unpadded POC appended. All eligible summaries for that site and POC are considered. Nearest agreement is not inference of exact original method or selection.",
                    raster_method="Annual bands indexed by calendar day, subject to documented verification of band dates. WGS84 site coordinates transformed into the archive CRS and sampled by containing pixel.")
    if args.folds is not None:
        manifest["grouping_crosscheck"] = audit_grouping(frozen, args.folds, args.output)
    previous_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    extreme.to_csv(args.output / "AQS_flagged_CMAQ_site_days.csv", index=False)


if __name__ == "__main__":
    main()
