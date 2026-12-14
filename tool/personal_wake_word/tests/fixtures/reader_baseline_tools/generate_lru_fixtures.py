"""Export the current tree's generated LRU scenario for inspection.

Usage: python -B -P generate_lru_fixtures.py <tree-root> <scenario.json>
"""

import json
from pathlib import Path
import sys


def main():
    tree, output = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path.insert(0, str(tree.resolve()))
    from tool.personal_wake_word.tests.issued_reader_cases import digest_scenario
    scenario = digest_scenario('lru-scenario', 'lru-producer')
    output.write_text(json.dumps(scenario, indent=1, sort_keys=True) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
