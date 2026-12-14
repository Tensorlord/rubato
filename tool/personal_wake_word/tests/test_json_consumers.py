"""Keep packaged JSON files connected to a reader or test scenario."""
from pathlib import Path
import unittest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
TEST_DATA_ROOTS = (PACKAGE_ROOT / "tests", PACKAGE_ROOT / "intake" / "tests")
DYNAMIC_JSON_LOADERS = {
    "manifests/dataset-selection-all.json": ("dataset_selection.py", "load_dataset_selection"),
    "manifests/shared-negative-policy.json": ("shared_negatives.py", "validate_policy"),
}


class JsonConsumerTest(unittest.TestCase):
    def test_each_json_has_a_loader_reference_or_is_test_data(self):
        python_sources = tuple(
            path for path in PACKAGE_ROOT.rglob("*.py")
            if path != Path(__file__).resolve()
        )
        source_text = tuple(path.read_text(encoding="utf-8") for path in python_sources)
        unconsumed = []

        for path in PACKAGE_ROOT.rglob("*.json"):
            if any(path == root or root in path.parents for root in TEST_DATA_ROOTS):
                continue
            relative_path = path.relative_to(PACKAGE_ROOT).as_posix()
            loader = DYNAMIC_JSON_LOADERS.get(relative_path)
            if loader is None and not any(path.name in text for text in source_text):
                unconsumed.append(relative_path)
            elif loader is not None:
                module_name, function_name = loader
                loader_path = PACKAGE_ROOT / module_name
                loader_text = loader_path.read_text(encoding="utf-8")
                if function_name not in loader_text:
                    unconsumed.append(relative_path)

        self.assertEqual(unconsumed, [])


if __name__ == "__main__":
    unittest.main()
