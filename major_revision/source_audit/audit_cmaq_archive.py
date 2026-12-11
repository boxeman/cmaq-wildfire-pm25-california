"""Compare the supplied CMAQ archive's annual raster stacks with frozen monitor pairs."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from audit_public_cmaq_aqs import raster_pairs


FIELDS = {'fire': 'total', 'nofire': 'nofire', 'fireonly': 'fire'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'paired', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--dryad-catalog', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    files = json.loads(args.dryad_catalog.read_text(encoding='utf-8-sig'))['_embedded']['stash:files']
    dryad = {entry['path']: entry['digest'] for entry in files}
    paired = pd.read_csv(args.paired, parse_dates=['date'], low_memory=False)
    assert len(paired) == 187069 and not paired.duplicated(['site_id', 'date']).any()
    comparisons = []
    manifest = []
    with ZipFile(args.archive) as archive, TemporaryDirectory(dir=args.output.parent) as temporary:
        for year, data in paired.groupby('year'):
            combined = data.copy()
            for suffix, component in FIELDS.items():
                name = f'{year}_{suffix}.tif'
                path = Path(temporary) / name
                with archive.open(f'CMAQ/{name}') as source, path.open('wb') as target:
                    copyfileobj(source, target, length=4 * 1024 * 1024)
                with path.open('rb') as stream:
                    digest = file_digest(stream, 'sha256').hexdigest()
                sampled, meta = raster_pairs(path, data)
                for source_col, output_col in [('dryad_fire_pm25', ''), ('dryad_fire_pm25_day_before', '_previous_day'), ('dryad_fire_pm25_day_after', '_following_day')]:
                    combined[f'archive_{component}_pm25{output_col}'] = sampled[source_col]
                combined[f'{component}_pixel_row'] = sampled['dryad_row']
                combined[f'{component}_pixel_col'] = sampled['dryad_col']
                combined['calendar_band'] = sampled['dryad_daily_band']
                manifest.append(dict(file=f'CMAQ/{name}', sha256=digest, dryad_hash_match=(digest == dryad[name] if name in dryad else None), **meta))
                path.unlink()
            comparisons.append(combined)
            print(f'Sampled {year}: {len(combined):,} rows, three fields', flush=True)
    pairs = pd.concat(comparisons, ignore_index=True)
    for field in FIELDS.values():
        pairs[f'{field}_difference'] = pairs[f'archive_{field}_pm25'] - pairs[f'cmaq_{field}_pm25']
    pairs['archive_component_closure'] = pairs.archive_total_pm25 - pairs.archive_nofire_pm25 - pairs.archive_fire_pm25
    flagged = pairs[pairs.cmaq_total_pm25.gt(557)]
    assert len(flagged) == 18
    summaries = []
    for scope, data in [('all', pairs), ('flagged', flagged), *pairs.groupby('year')]:
        for field in FIELDS.values():
            delta = data[f'{field}_difference']
            actual = data[f'cmaq_{field}_pm25']
            summaries.append(dict(scope=scope, field=field, n=len(data), sampled=delta.notna().sum(),
                                  within_0_01=delta.abs().le(.01).sum(), within_1=delta.abs().le(1).sum(),
                                  median_absolute_difference=delta.abs().median(), mae=delta.abs().mean(),
                                  rmse=np.sqrt(delta.pow(2).mean()),
                                  same_day_r=actual.corr(data[f'archive_{field}_pm25']),
                                  previous_day_r=actual.corr(data[f'archive_{field}_pm25_previous_day']),
                                  following_day_r=actual.corr(data[f'archive_{field}_pm25_following_day'])))
    pairs.to_csv(args.output / 'CMAQ_archive_paired_comparison.csv.gz', index=False)
    flagged.to_csv(args.output / 'CMAQ_archive_flagged_18_comparison.csv', index=False)
    pd.DataFrame(summaries).to_csv(args.output / 'CMAQ_archive_match_summary.csv', index=False)
    detection = []
    for column in ('cmaq_total_pm25', 'archive_total_pm25'):
        for threshold in (12, 35):
            observed = pairs.observed_pm25.ge(threshold)
            modeled = pairs[column].ge(threshold)
            matched = (modeled & observed).sum()
            detection.append(dict(field=column, threshold=threshold, observed=observed.sum(),
                                  modeled=modeled.sum(), matched=matched, sensitivity=matched / observed.sum()))
    pd.DataFrame(detection).to_csv(args.output / 'CMAQ_archive_threshold_comparison.csv', index=False)
    (args.output / 'CMAQ_archive_raster_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
