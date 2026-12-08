#!/usr/bin/env python3
"""Summarize frozen GTS predictions; no fitting, selection, plots or private metadata."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze import paired_bootstrap
from compare_recommenders import per_query_metrics, validate_predictions, csv_write


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/recsys_ml32m'))
    p.add_argument('--results', type=Path, default=Path('results/final_gts'))
    p.add_argument('--resamples', type=int, default=2000)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args(argv)
    if args.resamples < 1:
        p.error('resamples must be positive')
    reference, values = None, {}
    for label, dirname in [('SASRec-4', 'gts_sasrec4'), ('Two-tower large', 'gts_twotower_large')]:
        folder = args.data / dirname
        arrays = {key: np.load(folder / f'{key}.npy', allow_pickle=False)
                  for key in ['query_ids', 'splits', 'targets', 'item_ids', 'exact_filtered_top100']}
        seen = json.loads((folder / 'seen.json').read_text())
        qrels = json.loads((folder / 'qrels.json').read_text())
        if len(set(arrays['query_ids'].tolist())) != len(arrays['query_ids']):
            raise ValueError('Duplicate query IDs')
        if len(arrays['targets']) != len(arrays['query_ids']) or len(arrays['splits']) != len(arrays['targets']):
            raise ValueError('Query/target/split shape mismatch')
        if reference is None:
            reference = {**arrays, 'seen': seen, 'qrels': qrels}
        else:
            for key in ['query_ids', 'splits', 'targets', 'item_ids']:
                if not np.array_equal(arrays[key], reference[key]):
                    raise ValueError(f'GTS models disagree on {key}')
            if seen != reference['seen'] or qrels != reference['qrels']:
                raise ValueError('GTS seen/qrels differ between models')
        pred = arrays['exact_filtered_top100']
        if pred.shape != (len(arrays['targets']), min(100, len(arrays['item_ids']))):
            raise ValueError('Unexpected recommendation output shape')
        validate_predictions(pred, seen, len(arrays['item_ids']))
        for row, target in enumerate(arrays['targets']):
            if qrels.get(str(row)) != {str(int(target)): 1.0} or int(target) in seen[str(row)]:
                raise ValueError('Invalid target/qrels/seen')
        values[label] = per_query_metrics(pred, arrays['targets'])
    folder = args.results / 'baselines'
    report = json.loads((folder / 'baseline_reference.json').read_text())
    if int(report['source_audit']['catalog_items']) != len(reference['item_ids']):
        raise ValueError('Baseline catalog size differs from neural models')
    for key in ['query_ids', 'targets', 'splits']:
        if not np.array_equal(np.load(folder / f'{key}.npy', allow_pickle=False), reference[key]):
            raise ValueError(f'GTS baseline alignment mismatch: {key}')
    for name, label in [('popularity', 'Popularity'), ('decay_popularity', 'DecayPop'), ('als', 'ALS')]:
        if name not in report['metrics']:
            continue
        pred = np.load(folder / f'{name}_top100.npy', allow_pickle=False)
        if pred.shape != reference['exact_filtered_top100'].shape:
            raise ValueError('GTS baseline prediction shape mismatch')
        validate_predictions(pred, reference['seen'], len(reference['item_ids']))
        values[label] = per_query_metrics(pred, reference['targets'])
        for split in ['validation', 'test']:
            mask = reference['splits'] == split
            for metric, array in values[label].items():
                if not np.isclose(array[mask].mean(), report['metrics'][name][split][metric], atol=1e-8, rtol=0):
                    raise ValueError(f'Baseline metrics disagree: {label}/{split}/{metric}')
    rows, paired = [], []
    for split in ['validation', 'test']:
        mask = reference['splits'] == split
        if not mask.any():
            raise ValueError(f'Missing {split} queries')
        for label, metrics in values.items():
            rows.append({'split': split, 'model': label, 'n_queries': int(mask.sum()),
                         **{key: float(array[mask].mean()) for key, array in metrics.items()},
                         **{f'hits_at_{k}': int(metrics[f'recall_at_{k}'][mask].sum()) for k in [1, 10, 100]}})
        for candidate in ['SASRec-4', 'Two-tower large']:
            for metric in ['recall_at_10', 'recall_at_100', 'ndcg_at_10']:
                paired.append({'split': split, 'candidate': candidate, 'reference': 'Popularity', 'metric': metric,
                    **paired_bootstrap(values[candidate][metric][mask], values['Popularity'][metric][mask], args.resamples, args.seed)})
    out = args.results / 'models'
    out.mkdir(parents=True, exist_ok=True)
    csv_write(out / 'model_quality.csv', rows)
    csv_write(out / 'paired_bootstrap.csv', paired)
    np.savez_compressed(out / 'per_query_metrics.npz', query_ids=reference['query_ids'], splits=reference['splits'],
        **{f"{label.replace(' ', '_')}__{metric}": array for label, metrics in values.items() for metric, array in metrics.items()})
    print('Saved GTS model-quality table, per-query metrics and paired comparisons against Popularity.')


if __name__ == '__main__':
    main()
