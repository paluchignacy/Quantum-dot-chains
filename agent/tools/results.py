#!/usr/bin/env python3
"""Zwięzłe podsumowanie przebiegów dla Reflectora (dowolny model): runs/*/metrics*.json -> tabela.

    python agent/tools/results.py runs [--filter N3_] [--json]

Kolumny: błąd θ (theta_mse_norm, MSE w jednostkach zakresu) na train/test/OOD, po refine (jeśli jest),
luka test/train, błąd mapy, czas treningu. Bez numpy — działa w każdym pythonie (także na klastrze).
"""
import argparse
import json
from pathlib import Path


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def summarize(path):
    m = json.loads(path.read_text())
    c = m.get('config', {})
    row = dict(run=path.parent.name, file=path.name, N=c.get('N'), encoder=c.get('encoder'),
               alpha=c.get('alpha'), n_train=c.get('n_train'), seed=c.get('seed'), noise=c.get('noise') or 0,
               train=_get(m, 'train', 'theta_mse_norm'), test=_get(m, 'test', 'theta_mse_norm'),
               ood=_get(m, 'ood0', 'theta_mse_norm'),
               test_ref=_get(m, 'test', 'refined', 'theta_mse_norm'),
               ood_ref=_get(m, 'ood0', 'refined', 'theta_mse_norm'),
               test_map=_get(m, 'test', 'map_mse_rel') or _get(m, 'test', 'map_mse'),
               train_time_s=m.get('train_time_s'))
    if row['train'] and row['test']:
        row['gap'] = row['test'] / row['train']
    return row


def fmt(v):
    if v is None:
        return '-'
    if isinstance(v, float) and v == int(v) and abs(v) < 1e6:
        return str(int(v)) if v else '0'
    if isinstance(v, float):
        return f'{v:.2e}' if abs(v) < 0.01 or abs(v) >= 1000 else f'{v:.3g}'
    return str(v)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', nargs='+', help='katalog(i) z przebiegami')
    p.add_argument('--filter', default='', help='tylko przebiegi z tym fragmentem nazwy')
    p.add_argument('--json', action='store_true')
    a = p.parse_args(argv)
    rows = [summarize(f) for d in a.runs for f in sorted(Path(d).glob('*/metrics*.json'))
            if a.filter in f.parent.name]
    if a.json:
        print(json.dumps(rows, indent=1))
        return
    cols = ['run', 'file', 'alpha', 'n_train', 'noise', 'train', 'test', 'ood', 'test_ref', 'ood_ref', 'gap',
            'test_map', 'train_time_s']
    print('| ' + ' | '.join(cols) + ' |')
    print('|' + '---|' * len(cols))
    for r in rows:
        print('| ' + ' | '.join(fmt(r.get(k)) for k in cols) + ' |')


if __name__ == '__main__':
    main()
