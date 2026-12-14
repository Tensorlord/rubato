"""The JSON files of the renderer are classified in CONFIGURATION_FILES.md and follow the naming rules."""
from pathlib import Path
import json
import re
import subprocess
import unittest

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]
PAGE = PACKAGE / "CONFIGURATION_FILES.md"
ROW = re.compile(r"^\| `([^`]+)`(?:, `([^`]+)`)? \| ([a-z]+) \|", re.M)
FIXTURE_GLOBS = {"tests/fixtures/*.json", "tests/fixtures/*/*.json"}
VERSIONED = re.compile(r"(?:[._-]v[0-9]+|_(?:final|new|old|copy)|20[0-9]{2}(?:[-_][0-9]{2}[-_][0-9]{2}|[0-9]{4}))(?=[._-]|$)", re.I)
HEX = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")


def structured_files():
    output = subprocess.check_output(
        ["git", "-c", "core.autocrlf=false", "ls-files", "--cached", "--others", "--exclude-standard", "-z",
         "--", PACKAGE.relative_to(ROOT).as_posix()], cwd=ROOT)
    names = [Path(name).relative_to(PACKAGE.relative_to(ROOT)).as_posix()
             for name in output.decode("utf-8").split("\0") if name]
    return sorted(name for name in names if name.lower().endswith((".json", ".yaml", ".yml"))
                  and (PACKAGE / name).is_file())


def table_rows():
    page = PAGE.read_text(encoding="utf-8").replace("\r\n", "\n")
    return [(name, match.group(3)) for match in ROW.finditer(page)
            for name in match.groups()[:2] if name is not None]


class RendererConfigurationFilesTest(unittest.TestCase):
    def test_every_json_file_is_classified_and_every_classified_name_exists(self):
        files = structured_files()
        fixtures = [name for name in files if name.startswith("tests/fixtures/")]
        others = sorted(name for name in files if name not in fixtures)
        listed = [name for name, _ in table_rows() if name not in FIXTURE_GLOBS]
        self.assertEqual(sorted(listed), others)
        self.assertTrue(fixtures)
        self.assertEqual({name for name, _ in table_rows() if name in FIXTURE_GLOBS}, FIXTURE_GLOBS)
        for name in fixtures:  # a fixture sits at a depth the glob rows cover
            self.assertIn(name.count("/"), (2, 3), name)

    def test_no_file_name_carries_a_version(self):
        self.assertEqual([name for name in structured_files() if VERSIONED.search(name)], [])

    def test_fixtures_hold_no_digest_except_placeholders_and_the_policy_revocations(self):
        policy = json.loads((PACKAGE / "selection-policy.json").read_text(encoding="utf-8"))
        allowed = {value for entry in policy["revocations"] for value in entry["hashes"]}
        found = []
        for name in structured_files():
            if name.startswith("tests/fixtures/"):
                for digest in HEX.findall((PACKAGE / name).read_text(encoding="utf-8")):
                    if len(set(digest)) > 1 and digest not in allowed:
                        found.append((name, digest[:8]))
        self.assertEqual(found, [])
