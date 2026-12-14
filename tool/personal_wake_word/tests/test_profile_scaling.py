"""A selection profile edited while a run is in flight is refused by its meaning."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from .. import training_config as configuration
from ..intake.profile import IntakeError
from .training_support import write_json
from .profile_custody_test_config import PROFILE_AUDIT_READS, WORKLOAD
from . import test_cache_progress_scaling as scaling
from .cache_scaling_cases import scaling_workload

# Each edit begins with the same admitted selection profile.
PROFILE_EDITS = (
    {'name': 'whitespace_only_edit', 'append_utf8': ' \n', 'refused': False},
    {'name': 'semantic_membership_drift',
     'patch': {'include_negatives': False}, 'refused': True},
)


class ProfileCustodyTest(unittest.TestCase):
    setUp = scaling.PublicCacheScalingTest.setUp
    bind = scaling.PublicCacheScalingTest.bind
    bind_scaling_workload = scaling.PublicCacheScalingTest.bind_scaling_workload
    frontend = scaling.PublicCacheScalingTest.frontend
    receipt_bytes = scaling.PublicCacheScalingTest.receipt_bytes

    def bind_profile(self):
        self.bind_scaling_workload(scaling_workload(WORKLOAD), profiled=True)
        return Path(self.plan.config['dataset_selection']['path'])

    def drift(self, path, case):
        if 'append_utf8' in case:
            with path.open('ab') as stream:
                stream.write(case['append_utf8'].encode())
        else:
            document = json.loads(path.read_bytes())
            document.update(case['patch'])
            write_json(path, document)

    def test_standalone_run_input_audit_reauthenticates_the_profile_by_meaning(self):
        # The profile is repository configuration, not dataset data and not byte-pinned:
        # the run is bound to what the profile resolved to when the plan was built.
        for drift in PROFILE_EDITS:
            with self.subTest(drift=drift['name']):
                profile_path = self.bind_profile()
                configuration.verify_run_inputs(self.plan)
                self.drift(profile_path, drift)
                reads = []
                read_binding = configuration.read_binding

                def binding(spec, *args, **kwargs):
                    if Path(spec['path']) == profile_path:
                        reads.append(spec)
                    return read_binding(spec, *args, **kwargs)

                with patch.object(configuration, 'read_binding', side_effect=binding):
                    if drift['refused']:
                        with self.assertRaisesRegex(IntakeError, 'start_selection_drift'):
                            configuration.verify_run_inputs(self.plan)
                    else:
                        configuration.verify_run_inputs(self.plan)
                self.assertEqual(len(reads), PROFILE_AUDIT_READS)


if __name__ == '__main__':
    unittest.main()
