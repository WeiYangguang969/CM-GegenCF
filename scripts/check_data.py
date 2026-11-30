"""Check prepared matrices, without importing the model or loading native code."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('lastfm', 'gowalla', 'yelp2018', 'amazon-book', 'ml20m')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def matrix(path):
    if not path.is_file():
        raise ValueError('Required input is missing: ' + str(path))
    value = sp.load_npz(path)
    if hasattr(value, 'check_format'):
        value.check_format(full_check=True)
    if not sp.isspmatrix_csr(value) or not value.has_canonical_format or not value.has_sorted_indices:
        raise ValueError('Expected sorted canonical CSR: ' + str(path))
    if value.dtype != np.float32 or min(value.shape) < 1:
        raise ValueError('Expected nonempty dimensions and float32 values: ' + str(path))
    if not np.isfinite(value.data).all() or not np.all(value.data == 1):
        raise ValueError('Expected finite binary interactions without explicit zeros: ' + str(path))
    structural = hashlib.sha256()
    structural.update(np.asarray(value.shape, dtype='<i8').tobytes())
    structural.update(value.indptr.astype('<i8').tobytes())
    structural.update(value.indices.astype('<i8').tobytes())
    return value, {'shape': list(value.shape), 'nnz': int(value.nnz),
                   'sha256': digest(path), 'edge_sha256': structural.hexdigest()}


def expected_hashes(path):
    """Accept flat filename hashes or the historical nested verified_files format."""
    result = {}
    def visit(value):
        if not isinstance(value, dict):
            return
        for key, record in value.items():
            if key.endswith('.npz'):
                h = record.get('sha256') if isinstance(record, dict) else record
                if isinstance(h, str) and len(h) == 64:
                    name = Path(key.replace('\\', '/')).name
                    if name in result and result[name] != h:
                        raise ValueError('Conflicting fingerprints for ' + name)
                    result[name] = h
            visit(record)
    visit(json.loads(Path(path).read_text(encoding='utf-8-sig')))
    if not result:
        raise ValueError('No NPZ SHA-256 records found in ' + str(path))
    return result


def check_datasets(folder, datasets=None, expected=None):
    folder = Path(folder)
    if datasets is None:
        datasets = [ds for ds in DATASETS if any(folder.glob(ds + '_*.npz'))]
    if not datasets:
        raise ValueError('No supported dataset matrices found in ' + str(folder))
    report = {}
    for ds in datasets:
        names = ([f'{ds}_fit_train.npz', f'{ds}_eval_in.npz', f'{ds}_eval_gt.npz']
                 if ds == 'ml20m' else [f'{ds}_train.npz', f'{ds}_test.npz'])
        matrices, files = {}, {}
        for name in names:
            matrices[name], files[name] = matrix(folder / name)
        fit = matrices[names[0]]
        history = matrices[names[1]] if ds == 'ml20m' else fit
        target = matrices[names[-1]]
        if fit.nnz == 0 or history.shape != target.shape or fit.shape[1] != history.shape[1]:
            raise ValueError('Invalid fitting graph or incompatible history/target dimensions: ' + ds)
        if history.multiply(target).nnz:
            raise ValueError('History and target interactions overlap: ' + ds)
        if ds == 'ml20m':
            optional = ['ml20m_val_in.npz', 'ml20m_val_gt.npz']
            if any((folder / name).exists() for name in optional):
                val_h, files[optional[0]] = matrix(folder / optional[0])
                val_t, files[optional[1]] = matrix(folder / optional[1])
                if val_h.shape != val_t.shape or val_h.shape[1] != fit.shape[1] or val_h.multiply(val_t).nnz:
                    raise ValueError('Invalid MovieLens validation history/target matrices')
        if expected is not None:
            for name, detail in files.items():
                if name not in expected:
                    raise ValueError('No expected fingerprint supplied for ' + name)
                if detail['sha256'] != expected[name]:
                    raise ValueError('NPZ byte fingerprint differs: ' + name)
        report[ds] = {'files': files, 'history_target_overlap': 0,
                      'evaluated_users_with_targets': int(np.count_nonzero(np.diff(target.indptr))),
                      'empty_history_users': int(np.count_nonzero(np.diff(history.indptr) == 0)),
                      'user_protocol': ('Disjoint-user provenance is not recoverable from compact NPZ row '
                                        'numbers; raw conversion must check original user IDs.'
                                        if ds == 'ml20m' else 'Fitting and history use the same shared-user matrix.')}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--npz-dir', type=Path, default=ROOT / 'data/npz')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS)
    parser.add_argument('--sha256-manifest', type=Path,
                        help='Optional exact NPZ byte fingerprints; a mismatch is an error')
    args = parser.parse_args()
    try:
        result = check_datasets(args.npz_dir, args.datasets,
                                expected_hashes(args.sha256_manifest) if args.sha256_manifest else None)
    except (ValueError, OSError) as exc:
        parser.exit(1, str(exc) + '\n')
    print(json.dumps({'status': 'passed', 'datasets': result}, indent=2))


if __name__ == '__main__':
    main()
