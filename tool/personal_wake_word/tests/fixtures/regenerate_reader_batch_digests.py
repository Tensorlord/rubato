"""Regenerate the reader batch digest golden by running the reader on the synthetic scenarios.

Each case of `reader-batch-digests.json` names a scenario (built by
`tests/issued_reader_cases.py`) and a mapping-cache profile. This binds the case in
a temporary directory from the given source tree, drives the tree's issued reader
through the prefetcher, and rebuilds the digest fields (`batches`,
`expected_distinct_records`) from the delivered batches. The digests are of the
computed batch arrays in memory, not of any file. Case definitions, prefetch policy
and provenance are kept from the committed golden.

Usage: python -B -P regenerate_reader_batch_digests.py <candidate.json> [<tree-root>]

The candidate is written only to the given path, which must not be the committed
golden: review the difference against the contract, then copy it over by hand.
The tree defaults to this repository. Takes under a minute.
"""

from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / 'reader-batch-digests.json'
TOOLS = HERE / 'reader_baseline_tools'
RUN_LABEL = 'current'
PYTHON = [sys.executable, '-B', '-P']


def regenerate(tree, candidate):
    """Write the candidate golden rebuilt from `tree`; refuse to overwrite the committed golden."""
    candidate = Path(candidate).resolve()
    if candidate == GOLDEN.resolve():
        raise ValueError('write the candidate elsewhere, review it, then replace the golden by hand')
    with tempfile.TemporaryDirectory() as directory:
        runs, work = Path(directory) / 'runs', Path(directory) / 'work'
        runs.mkdir()
        work.mkdir()
        subprocess.run([*PYTHON, str(TOOLS / 'run_differential.py'), str(GOLDEN), str(work),
                        str(runs / 'result.json'), f'{RUN_LABEL}={Path(tree).resolve()}'],
                       check=True, capture_output=True, timeout=1800)
        subprocess.run([*PYTHON, str(TOOLS / 'make_baseline_digest_fixture.py'), str(GOLDEN), str(runs),
                        RUN_LABEL, str(candidate)], check=True, capture_output=True, timeout=600)


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    regenerate(sys.argv[2] if len(sys.argv) == 3 else HERE.parents[3], sys.argv[1])


if __name__ == '__main__':
    main()
