Physical AQS site-year Random Forest rerun

The frozen input used for the revision is the paired CSV in version 1.0.0 of the reproducibility archive (https://doi.org/10.5281/zenodo.22677978). This folder supplies the new assignments, held-out and out-of-fold predictions, metrics, permutation importance, and accumulated local effects. The original public archive continues to identify its original instrument-year results.

To rerun, install the pinned packages from the frozen release's leakage_resistant_rerun/requirements.txt. Run:

python physical_aqs_site_year_rf.py PATH_TO_PAIRED_CSV PATH_TO_OUTPUT --archived-predictions PATH_TO_ARCHIVED_UNTOUCHED_TEST_PREDICTIONS_CSV

The comparison is against the frozen 557-restricted instrument-year predictions. It uses source_row_id to identify the 9,553 records present in both holdouts. Scores for the full original and new holdouts use different test populations. Under the new split, both concentration treatments have the same 37,752 test records. The 18 flagged modeled totals all occur in development.

The unit of the source rows is the instrument-day. The archived site_id token identifies an AQS location and parameter occurrence code (POC). The aqs_location_id column in the new assignments is the physical AQS site code with its leading zero. A site-year keeps all POCs at one physical location and calendar year together. The split permits the same location in different years across partitions.
