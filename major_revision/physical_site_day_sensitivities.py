"""Calculate physical site-day detection and nested fire-radius sensitivity tables."""

import argparse
import importlib.util
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frozen_release', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    path = args.frozen_release / 'descriptive_threshold_tables/recalculate_descriptive_threshold_tables.py'
    spec = importlib.util.spec_from_file_location('frozen_stats', path)
    stats = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stats)
    all_pairs, restricted = [d.assign(aqs_location_id='0' + d.site_id.astype(str).str[:8])
                             for d in stats.prepare()]
    assert (len(all_pairs), len(restricted)) == (187069, 187051)
    rows = []
    for label, sample in [('all_eligible', all_pairs), ('restricted_557', restricted)]:
        keys = ['aqs_location_id', 'date']
        grouped = sample.groupby(keys, sort=False)
        if not grouped['cmaq_total_pm25'].nunique().eq(1).all():
            raise ValueError('One physical site-day has more than one modeled CMAQ total')
        sites = grouped.agg(observed_pm25=('observed_pm25', 'mean'),
                            cmaq_total_pm25=('cmaq_total_pm25', 'first')).reset_index()
        for threshold in (12, 35):
            result = stats.detection_record(label, '2008–2018', threshold, sites)
            # The shared helper's row-wise Wilson intervals are unsuitable for temporally dependent site-days.
            rows.append({k: v for k, v in result.items() if '_ci95_' not in k})
    radius_rows = []
    for fire in ('Klamath', 'Rim'):
        tagged = all_pairs.loc[(all_pairs.fire_name == fire) & all_pairs.fire_window_tag]
        assert tagged.distance_to_fire_km.notna().all()
        assert tagged.distance_to_fire_km.le(200).all()
        for radius in (100, 150, 200):
            sample = tagged.loc[tagged.distance_to_fire_km.le(radius)]
            record = stats.descriptive_record('all_eligible', 'case', fire, sample)
            radius_rows.append(dict(fire=fire, radius_km=radius, instrument_days=len(sample),
                                    instrument_ids=sample.site_id.nunique(), physical_sites=sample.aqs_location_id.nunique(),
                                    physical_site_days=len(sample[['aqs_location_id', 'date']].drop_duplicates()),
                                    mean_bias_ug_m3=record['mean_bias_ug_m3'], rmse_ug_m3=record['rmse_ug_m3'],
                                    mae_ug_m3=record['mae_ug_m3'], pearson_r_squared=record['r_squared']))
    args.output.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(args.output / 'Table_S13_physical_site_day_detection.csv', index=False)
    pd.DataFrame(radius_rows).to_csv(args.output / 'Table_S14_case_radius_sensitivity.csv', index=False)


if __name__ == '__main__':
    main()
