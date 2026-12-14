"""Orchestrate old-versus-new reader runs, each in its own -B -P subprocess.

Usage:
    python -B -P run_differential.py <cases.json> <work-parent> <result.json> [--adapter-dir=<directory>] <label>=<tree-root> [...]

Each label/tree/case is bound and read in fresh processes from its own root. With
two labels, records, raw bytes and LRU counters are compared; the raw files are
compared byte for byte and then removed with the work directories.
"""

import filecmp
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PYTHON = [sys.executable, '-B', '-P']
LRU_COUNTERS = ('arrays_mapped', 'cache_hits', 'evictions', 'peak_open_pairs', 'peak_mapped_bytes',
                'copied_window_bytes', 'peak_identity_records')
# The cache counters are compared only for a case with its own mapping limits (the
# eviction logic is the same in both trees there). A case with null limits runs each
# tree's production limits, which differ by design (the newer reader keeps every opened
# pair mapped), so its counters are reported, not compared.
# peak_receipt_bytes is not compared: the newer reader retains no receipt body.
# peak_identity_bytes is excluded: it measures the JSON length of physical file
# identities (inode/dev/mtime digits), which differ between the two bound copies.
# hash_bytes and receipt_read_bytes are expected to drop (verify-once) and are reported.


def run(command, cwd):
    result = subprocess.run(command, cwd=cwd, capture_output=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(f'{command[3]} exit {result.returncode}: {result.stderr.decode()[-4000:]}')
    return json.loads(result.stdout.decode().strip().splitlines()[-1])


def main():
    cases_path, work_parent, result_path = (Path(value).resolve() for value in sys.argv[1:4])
    arguments = sys.argv[4:]
    adapters = [item.split('=', 1)[1] for item in arguments if item.startswith('--adapter-dir=')]
    if len(adapters) > 1:
        raise ValueError('only one adapter directory may be supplied')
    tool_dir = Path(adapters[0]).resolve() if adapters else HERE
    trees = dict(argument.split('=', 1) for argument in arguments if not argument.startswith('--adapter-dir='))
    trees = {label: str(Path(path).resolve()) for label, path in trees.items()}
    if not trees or any(not label.replace('-', '').replace('_', '').isalnum() for label in trees):
        raise ValueError('tree labels must be nonempty alphanumeric names')
    if len(trees) > 2:
        raise ValueError('supply at most two trees')
    cases = json.loads(cases_path.read_bytes())
    runs_dir = result_path.parent
    summary = {'version': 1, 'cases_fixture': str(cases_path), 'trees': trees, 'python': sys.version,
               'cases': []}
    for case in cases['cases']:
        reports, raws = {}, {}
        for label, tree in trees.items():
            work = work_parent / f"{case['name']}-{label}"
            work.mkdir(parents=True, exist_ok=False)
            bound = run([*PYTHON, str(tool_dir / 'bind_case.py'), tree, str(cases_path), case['name'], str(work)], work)
            out = runs_dir / f"{case['name']}-{label}.json"
            if out.exists():
                raise FileExistsError(out)
            raws[label] = work / 'raw.bin'
            run([*PYTHON, str(tool_dir / 'run_reader.py'), bound['config'], str(cases_path), case['name'],
                 str(out), str(raws[label])], work)
            reports[label] = json.loads(out.read_bytes())
            sizes = [row['size'] for row in reports[label]['records']]
            if sizes != case['expected_batch_sizes']:
                raise RuntimeError(f"{case['name']}/{label}: batch sizes {sizes}")
        entry = {'case': case['name'], 'batches': len(case['expected_batch_sizes']),
                 'batch_sizes': case['expected_batch_sizes'],
                 'per_tree': {label: {'reader_module': report['reader_module'],
                                      'distinct_records': report['distinct_records'],
                                      'raw_sha256': report['raw_sha256'], 'raw_bytes': report['raw_bytes'],
                                      'io': report['io']} for label, report in reports.items()}}
        if len(trees) == 2:
            old, new = list(trees)
            keys = ('epoch', 'index', 'size', 'draws', 'features_shape', 'features_dtype',
                    'features_sha256', 'labels_sha256', 'weights_sha256', 'groups_sha256')
            stable = lambda report: [{key: row[key] for key in keys} for row in report['records']]
            entry['records_identical'] = stable(reports[old]) == stable(reports[new])
            entry['raw_bytes_identical'] = filecmp.cmp(raws[old], raws[new], shallow=False)
            entry['lru_counters_identical'] = (None if case['mapping_cache'] is None else all(
                reports[old]['io'][key] == reports[new]['io'][key] for key in LRU_COUNTERS))
            entry['first_differing_batch'] = next(
                (index for index, (left, right) in enumerate(zip(stable(reports[old]), stable(reports[new])))
                 if left != right), None)
        summary['cases'].append(entry)
        for label in trees:
            shutil.rmtree(work_parent / f"{case['name']}-{label}")
    result_path.write_text(json.dumps(summary, indent=1, sort_keys=True), encoding='utf-8')
    if len(trees) == 2 and any(not all(case[key] is not False for key in (
            'records_identical', 'raw_bytes_identical', 'lru_counters_identical')) for case in summary['cases']):
        raise SystemExit('reader differential mismatch; see result')
    print(json.dumps({case['case']: {key: case.get(key) for key in (
        'records_identical', 'raw_bytes_identical', 'lru_counters_identical')} for case in summary['cases']}))


if __name__ == '__main__':
    main()
