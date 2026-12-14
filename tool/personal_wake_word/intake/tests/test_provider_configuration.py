"""The supported provider set is configuration: the boundary does not enumerate it."""

from copy import deepcopy
import dataclasses
import json
import unittest

from ..admission import validate_metadata
from ..boundary import validate_document
from ..profile import IntakeError
from .metadata_builders import (AUTHORITY, bind, provider_row, registry_from_rows,
                                selection_profile)
from .profile_config import INPUT_PROFILE
from .support import profile

NEWLY_CONFIGURED_PROVIDER = "newly-configured-provider"
VOICE = "any-voice"


def sampler_group(providers):
    return {"name": "group", "sources": list(providers), "variants": ["clean"],
            "backgrounds": ["gym"], "relative_weight": 1}


def selection_for(providers):
    return selection_profile(
        sources=list(providers),
        exclude_voices=[{"provider": name, "voice": VOICE} for name in providers],
        sampler_groups=[sampler_group(providers)])


def configured_with(selected, providers):
    document = selected.document
    document["policy"]["providers"] = list(providers)
    return dataclasses.replace(selected, document_json=json.dumps(document))


class ProviderConfigurationTest(unittest.TestCase):
    def setUp(self):
        self.selected = profile(INPUT_PROFILE)

    def admit(self, selected, provider):
        row = provider_row(provider)
        partitions = registry_from_rows(row)
        bind(partitions, row)
        return validate_metadata([row], selection_for([provider]), deepcopy(partitions),
                                 AUTHORITY, AUTHORITY, selected)

    def test_boundary_accepts_every_configured_provider(self):
        for provider in self.selected.document["policy"]["providers"]:
            with self.subTest(provider=provider):
                validate_document(selection_for([provider]), "selection")

    def test_boundary_does_not_decide_which_providers_are_supported(self):
        validate_document(selection_for([NEWLY_CONFIGURED_PROVIDER]), "selection")

    def test_boundary_refuses_a_blank_provider_and_a_repeated_one(self):
        for case, document, reason in (
                ("blank source", selection_profile(sources=[" "]), "sources.0"),
                ("repeated source", selection_profile(sources=["a", "a"]), "sources.1"),
                ("blank excluded provider", selection_profile(
                    exclude_voices=[{"provider": "", "voice": VOICE}]), "exclude_voices.0.provider")):
            with self.subTest(case=case), self.assertRaisesRegex(
                    IntakeError, "^metadata_schema:selection:" + reason + "$"):
                validate_document(document, "selection")

    def test_admission_accepts_a_provider_once_it_is_configured(self):
        selected = configured_with(
            self.selected, [*self.selected.document["policy"]["providers"], NEWLY_CONFIGURED_PROVIDER])
        row = provider_row(NEWLY_CONFIGURED_PROVIDER)
        self.assertEqual(self.admit(selected, NEWLY_CONFIGURED_PROVIDER), [row])

    def test_admission_refuses_a_provider_that_is_not_configured(self):
        with self.assertRaisesRegex(IntakeError, "^selection_sources$"):
            self.admit(self.selected, NEWLY_CONFIGURED_PROVIDER)


if __name__ == "__main__":
    unittest.main()
