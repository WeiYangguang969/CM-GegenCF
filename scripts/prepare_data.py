"""Convert existing benchmark splits; this is not a raw-rating split generator."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.preprocess import build_all_npz_from_raw
from scripts.check_data import check_datasets, digest

INPUT_GROUPS = {
    'gowalla': ['gowalla/train.txt', 'gowalla/test.txt'],
    'yelp2018': ['yelp2018/train.txt', 'yelp2018/test.txt'],
    'amazon-book': ['amazon-book/train.txt', 'amazon-book/test.txt'],
    'lastfm': ['lastfm/data1.txt', 'lastfm/test1.txt'],
    'ml20m': ['processed_data/ML20M/' + name for name in
              ('train.csv', 'validation_tr.csv', 'validation_te.csv',
               'test_tr.csv', 'test_te.csv', 'unique_sid.txt')],
}


def validate_movielens(folder):
    """Prevent silent dropping/remapping of targets from the supplied user split."""
    items = (folder / 'unique_sid.txt').read_text(encoding='utf-8').splitlines()
    if not items or any(not item.strip() for item in items) or len(items) != len(set(items)):
        raise ValueError('unique_sid.txt must contain distinct nonempty item identifiers')
    tables = {}
    for name in ('train', 'validation_tr', 'validation_te', 'test_tr', 'test_te'):
        table = pd.read_csv(folder / (name + '.csv'))
        if not {'uid', 'sid'} <= set(table.columns) or table.empty:
            raise ValueError(name + '.csv must contain nonempty uid,sid columns')
        for column in ('uid', 'sid'):
            values = pd.to_numeric(table[column], errors='raise').to_numpy()
            if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.floor(values)).all():
                raise ValueError(name + '.csv has invalid nonnegative integer identifiers')
        if table['sid'].max() >= len(items) or table.duplicated(['uid', 'sid']).any():
            raise ValueError(name + '.csv has out-of-range item IDs or duplicate edges')
        tables[name] = table
    populations = {'train': set(tables['train']['uid']),
                   'validation': set(tables['validation_tr']['uid']),
                   'test': set(tables['test_tr']['uid'])}
    for split in ('validation', 'test'):
        if not set(tables[split + '_te']['uid']) <= populations[split]:
            raise ValueError(split + ' target users are missing observed-history rows')
    if (populations['train'] & populations['validation'] or
            populations['train'] & populations['test'] or
            populations['validation'] & populations['test']):
        raise ValueError('MovieLens train/validation/test original user IDs must be disjoint')
    return {'original_user_populations_disjoint': True,
            'user_counts': {name: len(users) for name, users in populations.items()},
            'item_count': len(items)}


def prepare(raw_dir, npz_dir):
    raw_dir, npz_dir = Path(raw_dir).resolve(), Path(npz_dir).resolve()
    if not raw_dir.is_dir():
        raise ValueError('Raw split directory does not exist: ' + str(raw_dir))
    groups = {}
    for dataset, files in INPUT_GROUPS.items():
        present = [(raw_dir / name).is_file() for name in files]
        if any(present) and not all(present):
            missing = [name for name, ok in zip(files, present) if not ok]
            raise ValueError('Incomplete ' + dataset + ' split: ' + ', '.join(missing))
        if all(present):
            groups[dataset] = files
    if not groups:
        raise ValueError('No complete supported splits found. See docs/DATA.md; ratings.csv alone is insufficient.')
    original_ids = (validate_movielens(raw_dir / 'processed_data/ML20M')
                    if 'ml20m' in groups else None)
    manifest_name = 'prepared_data_manifest.json'
    if (npz_dir / manifest_name).exists():
        raise ValueError('Output already contains a conversion manifest; use a new directory')
    # Validate every generated matrix before installing any output files.
    with tempfile.TemporaryDirectory(prefix='cm_gegencf_prepare_') as temporary:
        staged = Path(temporary)
        build_all_npz_from_raw(str(raw_dir), str(staged))
        checked = check_datasets(staged, list(groups))
        generated = sorted(staged.glob('*.npz'))
        if any((npz_dir / path.name).exists() for path in generated):
            raise ValueError('An output matrix already exists; use a new --npz-dir instead of overwriting')
        record = {'status': 'converted_and_structurally_checked',
                  'source_scope': 'Existing benchmark splits, not a newly generated raw-data split',
                  'raw_file_sha256': {name: digest(raw_dir / name)
                                      for files in groups.values() for name in files},
                  'movie_lens_original_ids': original_ids,
                  'datasets': checked}
        npz_dir.mkdir(parents=True, exist_ok=True)
        for path in generated:
            with path.open('rb') as source, (npz_dir / path.name).open('xb') as target:
                shutil.copyfileobj(source, target)
        with (npz_dir / manifest_name).open('x', encoding='utf-8') as stream:
            json.dump(record, stream, indent=2)
            stream.write('\n')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--npz-dir', type=Path, default=ROOT / 'data/npz')
    args = parser.parse_args()
    try:
        record = prepare(args.raw_dir, args.npz_dir)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, str(exc) + '\n')
    print(json.dumps({'status': record['status'], 'datasets': list(record['datasets']),
                      'manifest': str(args.npz_dir / 'prepared_data_manifest.json')}, indent=2))


if __name__ == '__main__':
    main()
