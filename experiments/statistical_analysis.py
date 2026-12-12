"""Recompute paired accuracy intervals from anonymous, aligned family totals."""
import csv
from pathlib import Path
import numpy as np


def paired(counts, baseline, candidate):
    counts, baseline, candidate = map(np.asarray, (counts, baseline, candidate))
    if (not len(counts) or not counts.shape == baseline.shape == candidate.shape
            or np.any(counts <= 0) or any(np.any((a < 0) | (a > counts))
                                         for a in (baseline, candidate))):
        raise ValueError('Expected aligned, nonempty family-level counts')
    n = len(counts)
    # Each resampled family carries every one of its questions in both arms.
    weights = np.random.default_rng(73).multinomial(n, np.ones(n)/n, 5000)
    diffs = candidate - baseline
    samples = (weights @ diffs) / (weights @ counts)
    return float(diffs.sum()/counts.sum()), np.percentile(samples, [2.5, 97.5]).tolist()


def verify(folder=Path('results')):
    def rows(name):
        with (folder / (name+'.csv')).open(encoding='utf8') as f:
            return list(csv.DictReader(f))

    families = rows('family_counts')
    tasks = rows('question_type_results')
    main = rows('main_results')
    counts = lambda key: [int(row[key]) for row in families]
    if len(families) != 48 or sum(counts('total')) != 1522:
        raise ValueError('Test population changed')
    if {row['key'] for row in main} != set(families[0]) - {'total'}:
        raise ValueError('Inconsistent policy list')
    for row in main:
        key = row['key']
        group = [g for g in tasks if g['key'] == key]
        correct = sum(counts(key))
        if (correct != int(row['correct']) or int(row['total']) != 1522
                or len({g['task'] for g in group}) != 9
                or sum(int(g['correct']) for g in group) != correct
                or sum(int(g['total']) for g in group) != 1522
                or abs(float(row['accuracy_pct'])-100*correct/1522) > 1e-6):
            raise ValueError('Cross-table mismatch for '+key)
        print(f'{key:12} {correct:4}/1522  {correct/1522:7.2%}')
    diff, (lo, hi) = paired(counts('total'), counts('U'), counts('B2'))
    print(f'Paired B2 minus U = {100*diff:+.2f} pp (95% CI {100*lo:+.2f}, {100*hi:+.2f})')
    for key in ['U','B2']:
        item = next(g for g in tasks if g['key']==key and g['task']=='Q7')
        n,c = int(item['total']),int(item['correct'])
        print(f'{key} Q7 {c}/{n}, remaining {sum(counts(key))-c}/{1522-n}')
    for row in rows('depth_transfer_results'):
        rate=int(row['correct_pairs'])/int(row['total_pairs'])
        print(f"Historical NYU {row['method']} {rate:.2%}")


if __name__ == '__main__':
    verify()
