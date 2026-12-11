# Reproducing the major revision

This directory archives the analysis scripts and supporting outputs for the revised manuscript. The scripts use the frozen paired CSV from [v1.0.0](https://doi.org/10.5281/zenodo.22677978), included at `data/paired_cmaq_aqs_fireseason_2008_2018.csv`. Its SHA-256 is `f2e278ad52373f3a1a6f3d5b01f20f38d9c948d261ea34fe7e4941a33265070d`.

| Analysis | Archived outputs |
| --- | --- |
| Pooled and high-concentration lag sensitivity | Tables S9 and S10 |
| NOAA Hazard Mapping System (HMS) overhead smoke lag sensitivity | Table S12, overlap flags, source manifest |
| Physical site-day detection and fire-radius sensitivity | Tables S13 and S14 |
| Random Forest grouped by physical AQS site-year | `rf_physical_site_year/` |
| EPA AQS, Dryad and supplied CMAQ grid audits | `source_audit/` and the 18-record QC trace |

Run the following from the repository root in a Python 3.12 environment. Output paths are separate from the archived results.

```sh
python -m pip install -r major_revision/requirements.txt
python major_revision/major_revision_analysis.py rerun/lag_and_figures --repo .
python major_revision/hms_overhead_smoke_lag.py --repo . --cache rerun/hms_cache --output rerun/hms
python major_revision/physical_site_day_sensitivities.py . rerun/site_day
python major_revision/rf_physical_site_year/physical_aqs_site_year_rf.py data/paired_cmaq_aqs_fireseason_2008_2018.csv rerun/rf --archived-predictions leakage_resistant_rerun/untouched_test_predictions.csv
```

The Random Forest model comparison labels the 557-restricted fit `primary` and the uncapped fit `raw_extreme_sensitivity`. The revised manuscript reports the uncapped fit first. Comparisons between the split designs use the same held-out rows where specified.

For the public-source audit, download EPA AQS daily ZIP files and the Dryad fire-only rasters using the URLs and checksums in `source_audit/public_input_manifest.json`. Place the corresponding Dryad `files.json` in the directory with the rasters. With those inputs staged, run:

```sh
python major_revision/source_audit/audit_public_cmaq_aqs.py --paired data/paired_cmaq_aqs_fireseason_2008_2018.csv --aqs path/to/aqs --dryad path/to/dryad --folds leakage_resistant_rerun/fold_assignments.csv --output rerun/public_audit
```

The source archive supplied by the simulation team contains daily all-source, no-fire and fire-only grids. The release includes the raster audit code, checksums and comparison outputs. Running that audit from scratch requires the supplied `CMAQ.zip`:

```sh
python major_revision/source_audit/audit_cmaq_archive.py path/to/CMAQ.zip data/paired_cmaq_aqs_fireseason_2008_2018.csv rerun/cmaq_archive --dryad-catalog major_revision/source_audit/files.json
```

The direct raster audit corroborates the archived fields. The original run identifiers, model-day time zone, contributing hours, hourly completeness rules, and AMET monitor selection, grid-cell assignment and spatial sampling settings remain undocumented.
