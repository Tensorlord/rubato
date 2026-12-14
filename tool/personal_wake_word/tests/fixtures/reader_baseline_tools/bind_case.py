"""Bind a reader case from a specified current tree.

Usage: python -B -P bind_case.py <tree-root> <golden.json> <case-name> <work>
"""

import json
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    tree, cases_path, name, work = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    sys.path.insert(0, str(tree.resolve()))
    from tool.personal_wake_word.tests.issued_reader_cases import digest_scenario
    from tool.personal_wake_word.tests import test_issued_training as infrastructure

    cases = json.loads(cases_path.read_bytes())
    case = next(row for row in cases['cases'] if row['name'] == name)
    scenario = digest_scenario(case['scenario_fixture'], case['producer_fixture'])
    root = work / 'r'
    root.mkdir(parents=True)
    with patch.object(infrastructure, 'CASE', scenario):
        path, config, source = infrastructure.bind_training(root, scenario[cases['selection']])
    from tool.personal_wake_word.tests.test_training_sample import write_json
    write_json(path, config)
    print(json.dumps({'config': str(path), 'source_root': str(source)}))


if __name__ == '__main__':
    main()
