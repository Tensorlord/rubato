"""The seed sequence on the guest: runs in turn, records each verdict, continues after a failure, stops on a short disk.

Expected outcomes are: the seeds run one after
another, a failed seed is recorded as incomplete and the sequence continues with the next seed, and the record lists
each seed's verdict, exit status and run record. The training command is a stub (a Python one-liner that behaves as
the launcher plus trainer would); no TensorFlow, no PRoot.
"""

import ast
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest

from .local_import_closure import local_import_closure
from .training_artifact_test_config import CHECKPOINT_FILENAME, REPORT_FILENAME
from .. import training_run_sequence as sequence

PACKAGE = Path(__file__).resolve().parents[1]
RESULT = {"fit_executed": True, "optimizer_updates": 7}
RESERVE = 1000 + 24  # storage.free_reserve_bytes plus limits.maximum_output_bytes of `build_config`

# The stub stands for guest_proot.sh plus the trainer. argv: config path, status file, behaviour of each seed
# as JSON {seed: mode}, the two file names, a shared log. Like the trainer it creates its output directory with
# exist_ok=False; it records its own start and end so a test can see that no two runs overlap.
STUB = """
import json, sys, time
from pathlib import Path
config = json.load(open(sys.argv[1]))
status_file, modes, report, weights, log = sys.argv[2], json.loads(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]
seed = config["sampler"]["draw"]["seed"]
mode = modes[str(seed)]
def note(word):
    with open(log, "a") as stream:
        stream.write(f"{word} {seed}\\n")
note("start")
time.sleep(0.05)
output = Path(config["paths"]["output"])
output.mkdir()
status = 0
if mode == "succeed":
    (output / report).write_text(json.dumps({"fit_executed": True, "optimizer_updates": 7}))
    (output / weights).write_bytes(b"weights")
    print(json.dumps({"optimizer_updates": 7, "fit_executed": True}))
elif mode == "fail":
    status = 1
elif mode == "no_status":
    status = None
note("end")
if status is not None:
    Path(status_file).write_text(f"{status}\\n")
sys.exit(status or 0)
"""


def build_config(root, seed, run="trial", **changes):
    """The members of a run configuration the sequence reads, at host paths under `root`."""
    parent = Path(root) / "runs" / f"{run}-seed-{seed}"
    config = {"sampler": {"draw": {"seed": seed}}, "storage": {"free_reserve_bytes": 1000},
              "limits": {"maximum_output_bytes": 24},
              "paths": {"private_parent": str(parent), "output": str(parent / "train-output")}}
    config.update(changes)
    return config


class SequenceTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "sequence"
        self.directory.mkdir()
        self.log = self.root / "log.txt"

    def configs(self, seeds, **changes):
        paths = []
        for seed in seeds:
            path = self.root / f"trial-seed-{seed}.json"
            path.write_text(json.dumps(build_config(self.root, seed, **changes)), encoding="utf-8")
            paths.append(path)
        return paths

    def command(self, modes):
        return [sys.executable, "-B", "-c", STUB, "{config}", "{status_file}", json.dumps({str(k): v for k, v in modes.items()}),
                REPORT_FILENAME, CHECKPOINT_FILENAME, str(self.log)]

    def run_all(self, modes, **more):
        runs = [sequence.read_run(path) for path in self.configs(list(modes))]
        return sequence.run_sequence(runs, self.command(modes), self.directory, **more)

    def started(self):
        return [line.split()[1] for line in self.log.read_text().splitlines() if line.startswith("start")] \
            if self.log.exists() else []


class SequenceVerdictTest(SequenceTestCase):
    def test_a_failing_seed_is_incomplete_and_the_sequence_continues_with_the_succeeding_one(self):
        record = self.run_all({1: "fail", 2: "succeed"})
        self.assertEqual([(entry["seed"], entry["run"], entry["verdict"], entry["exit_status"])
                          for entry in record["seeds"]],
                         [(1, "trial-seed-1", "incomplete", 1), (2, "trial-seed-2", "complete", 0)])
        self.assertEqual((record["kind"], record["version"], record["stopped"], record["finished"]),
                         ("training-run-sequence", 1, None, True))
        self.assertEqual(json.loads((self.directory / sequence.RECORD_FILENAME).read_text()), record)

    def test_each_seed_has_its_own_run_completion_record_in_its_own_output_directory(self):
        record = self.run_all({1: "fail", 2: "succeed"})
        outputs = [Path(entry["output"]) for entry in record["seeds"]]
        self.assertEqual(len({str(path) for path in outputs}), 2)
        for entry, output in zip(record["seeds"], outputs):
            written = json.loads((output / "run-completion.json").read_text())
            self.assertEqual((written["verdict"], written["exit_status"]), (entry["verdict"], entry["exit_status"]))
            self.assertEqual(entry["run_completion"], str(output / "run-completion.json"))

    def test_a_run_record_is_listed_only_when_the_run_wrote_one(self):
        runs = [sequence.read_run(path) for path in self.configs([1, 2])]
        modes = {1: "succeed", 2: "succeed"}
        original = sequence._launch

        def launch_and_record(run, command, run_directory, child):
            original(run, command, run_directory, child)
            if run["seed"] == 1:
                (run["output"] / sequence.RUN_RECORD_FILENAME).write_text("{}")
        sequence._launch = launch_and_record
        try:
            record = sequence.run_sequence(runs, self.command(modes), self.directory)
        finally:
            sequence._launch = original
        self.assertEqual([entry["run_record"] for entry in record["seeds"]],
                         [str(runs[0]["output"] / sequence.RUN_RECORD_FILENAME), None])

    def test_a_run_whose_status_was_never_recorded_is_incomplete_with_no_exit_status(self):
        record = self.run_all({1: "no_status", 2: "succeed"})
        self.assertEqual([(entry["verdict"], entry["exit_status"]) for entry in record["seeds"]],
                         [("incomplete", None), ("complete", 0)])

    def test_a_command_that_cannot_start_is_incomplete_and_the_next_seed_still_runs(self):
        runs = [sequence.read_run(path) for path in self.configs([1, 2])]
        record = sequence.run_sequence(runs, [str(self.root / "no-such-launcher"), "{config}"], self.directory)
        self.assertEqual([(entry["verdict"], entry["exit_status"], entry["run_completion"])
                          for entry in record["seeds"]], [("incomplete", None, None)] * 2)

    def test_seeds_run_one_after_another_in_the_given_order(self):
        self.run_all({3: "succeed", 1: "succeed", 2: "fail"})
        words = [line for line in self.log.read_text().splitlines()]
        self.assertEqual(words, ["start 3", "end 3", "start 1", "end 1", "start 2", "end 2"])

    def test_the_streams_of_each_seed_are_kept_in_its_own_directory(self):
        self.run_all({1: "succeed"})
        printed = (self.directory / "trial-seed-1" / sequence.PRINTED_RESULT_FILENAME).read_bytes()
        self.assertEqual(json.loads(printed), RESULT)
        self.assertTrue((self.directory / "trial-seed-1" / sequence.STDERR_FILENAME).is_file())


class SequenceStopTest(SequenceTestCase):
    def test_a_short_disk_stops_the_sequence_cleanly_and_records_the_seeds_that_did_not_run(self):
        free = iter([RESERVE, RESERVE - 1])
        record = self.run_all({1: "succeed", 2: "succeed", 3: "succeed"}, free_bytes=lambda path: next(free))
        self.assertEqual([(entry["seed"], entry["verdict"], entry["reason"]) for entry in record["seeds"]],
                         [(1, "complete", None), (2, "not_run", "disk_reserve"), (3, "not_run", "disk_reserve")])
        self.assertEqual(record["stopped"], {"reason": "disk_reserve", "before_run": "trial-seed-2",
                                             "free_bytes": RESERVE - 1, "required_bytes": RESERVE})
        self.assertTrue(record["finished"])
        self.assertEqual(self.started(), ["1"])
        self.assertFalse((self.directory / "trial-seed-2").exists())
        self.assertFalse((self.root / "runs" / "trial-seed-2").exists())

    def test_the_disk_is_probed_at_the_run_s_private_parent_or_its_nearest_existing_ancestor(self):
        probed = []
        self.run_all({1: "succeed", 2: "succeed"}, free_bytes=lambda path: probed.append(path) or RESERVE)
        # Nothing exists below the root before seed 1; seed 1 then created `runs`, which is seed 2's nearest ancestor.
        self.assertEqual(probed, [self.root, self.root / "runs"])

    def test_exactly_the_reserve_is_enough(self):
        record = self.run_all({1: "succeed"}, free_bytes=lambda path: RESERVE)
        self.assertEqual(record["seeds"][0]["verdict"], "complete")

    def test_a_requested_stop_ends_the_sequence_after_the_running_seed(self):
        record = self.run_all({1: "succeed", 2: "succeed"}, stop_requested=lambda: bool(self.started()))
        self.assertEqual([(entry["seed"], entry["verdict"]) for entry in record["seeds"]],
                         [(1, "complete"), (2, "not_run")])
        self.assertEqual(record["stopped"], {"reason": "interrupted", "before_run": "trial-seed-2"})
        self.assertEqual(self.started(), ["1"])


class SequenceRefusalTest(SequenceTestCase):
    """An output directory is never reused: these are refused before anything runs."""

    def refused(self, runs, message):
        with self.assertRaisesRegex(sequence.SequenceRefused, message):
            sequence.run_sequence(runs, self.command({1: "succeed", 2: "succeed"}), self.directory)
        self.assertEqual(self.started(), [])
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_two_configurations_with_one_output_directory_are_refused(self):
        first, second = (sequence.read_run(path) for path in self.configs([1, 2]))
        second["output"] = first["output"]
        self.refused([first, second], "same output")

    def test_two_configurations_with_one_private_parent_one_run_name_or_one_seed_are_refused(self):
        for member, message in (("private_parent", "private_parent"), ("run", "run"), ("seed", "seed")):
            with self.subTest(member):
                first, second = (sequence.read_run(path) for path in self.configs([1, 2]))
                second[member] = first[member]
                self.refused([first, second], f"same {message}")

    def test_an_existing_output_directory_is_refused_and_nothing_runs(self):
        first, second = (sequence.read_run(path) for path in self.configs([1, 2]))
        second["output"].mkdir(parents=True)
        self.refused([first, second], "already exists")

    def test_a_directory_that_already_holds_a_run_or_the_record_is_refused(self):
        first, second = (sequence.read_run(path) for path in self.configs([1, 2]))
        (self.directory / "trial-seed-2").mkdir()
        with self.assertRaisesRegex(sequence.SequenceRefused, "already holds"):
            sequence.run_sequence([first, second], self.command({1: "succeed", 2: "succeed"}), self.directory)
        self.assertEqual(self.started(), [])
        (self.directory / "trial-seed-2").rmdir()
        (self.directory / sequence.RECORD_FILENAME).write_text("earlier")
        with self.assertRaisesRegex(sequence.SequenceRefused, "record already exists"):
            sequence.run_sequence([first, second], self.command({1: "succeed", 2: "succeed"}), self.directory)
        self.assertEqual((self.directory / sequence.RECORD_FILENAME).read_text(), "earlier")

    def test_a_configuration_that_cannot_be_read_is_refused(self):
        broken = self.root / "broken.json"
        broken.write_text("{", encoding="utf-8")
        with self.assertRaises(sequence.SequenceRefused):
            sequence.read_run(broken)
        for change in ({"storage": {}}, {"sampler": {"draw": {"seed": "3"}}}, {"paths": {"private_parent": "x"}}):
            with self.subTest(change=change):
                path = self.root / "changed.json"
                path.write_text(json.dumps(build_config(self.root, 1, **change)), encoding="utf-8")
                with self.assertRaises(sequence.SequenceRefused):
                    sequence.read_run(path)


class SequenceCommandLineTest(SequenceTestCase):
    def main(self, modes, *extra):
        configs = [str(path) for path in self.configs(list(modes))]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = sequence.main(["--directory", str(self.directory), *configs, "--", *self.command(modes), *extra])
        return code, out.getvalue(), err.getvalue()

    def test_exit_0_when_every_seed_is_complete_and_the_record_is_printed(self):
        code, out, err = self.main({1: "succeed", 2: "succeed"})
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out), json.loads((self.directory / sequence.RECORD_FILENAME).read_text()))

    def test_exit_1_when_any_seed_is_incomplete(self):
        code, out, err = self.main({1: "fail", 2: "succeed"})
        self.assertEqual(code, 1, err)
        self.assertEqual([entry["verdict"] for entry in json.loads(out)["seeds"]], ["incomplete", "complete"])

    def test_a_command_without_the_config_placeholder_is_refused_with_exit_2_and_nothing_runs(self):
        configs = [str(path) for path in self.configs([1])]
        err = io.StringIO()
        with redirect_stderr(err):
            code = sequence.main(["--directory", str(self.directory), *configs, "--", sys.executable, "-c", "pass"])
        self.assertEqual(code, 2)
        self.assertIn("refused", err.getvalue())
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_a_directory_that_does_not_exist_is_refused_with_exit_2(self):
        configs = [str(path) for path in self.configs([1])]
        with redirect_stderr(io.StringIO()):
            code = sequence.main(["--directory", str(self.root / "absent"), *configs, "--", "{config}"])
        self.assertEqual(code, 2)


class SequenceImportsTest(unittest.TestCase):
    def test_the_sequence_and_everything_it_imports_are_standard_library_only(self):
        """The guest's system Python has no NumPy: no third-party import, directly or through a package module."""
        closure = local_import_closure(PACKAGE / "training_run_sequence.py", PACKAGE.parents[1])
        self.assertEqual({path.name for path in closure},
                         {"training_run_sequence.py", "training_run_completion.py", "document_kinds.py"})
        for path in closure:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    modules = [node.module]
                else:
                    modules = []
                for module in modules:
                    with self.subTest(path.name, module=module):
                        self.assertIn(module.split(".")[0], sys.stdlib_module_names)


if __name__ == "__main__":
    unittest.main()
