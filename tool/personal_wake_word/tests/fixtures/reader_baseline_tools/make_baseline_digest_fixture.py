"""Rebuild digest fields from differential output while preserving reviewed provenance.

Usage: python -B make_baseline_digest_fixture.py <golden.json> <runs-dir> <label> <out.json>
Run run_differential.py with the golden as its cases argument first. Compare the
result to the reviewed golden before accepting any change.
"""

import json
from pathlib import Path
import sys


def main():
    template, runs, label, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    document = json.loads(template.read_bytes())
    for case in document['cases']:
        report = json.loads((runs / f"{case['name']}-{label}.json").read_bytes())
        case['expected_distinct_records'] = report['distinct_records']
        case['batches'] = [{key: row[key] for key in ('epoch', 'size', 'draws', 'features_sha256',
                                                       'labels_sha256', 'weights_sha256', 'groups_sha256')}
                           for row in report['records']]
    out.write_text(json.dumps(document, indent=1, sort_keys=True) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
