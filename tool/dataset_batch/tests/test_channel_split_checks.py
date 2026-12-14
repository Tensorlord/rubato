"""The splits a channel takes, asked of a rendered set again and of the response material it names before any row is.

Expectations: a channel with `splits` takes the rows of those splits only, and a held-out response never meets a row
of another split. Once development and final rows are planned, a set rendered under another configuration is checked against the channels'
splits by verification, the profile view and the preparation documents, and a channel naming a response one of its
splits may not use is refused before a row of that split reaches it.
"""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

from tool.dataset_batch import cli
from tool.dataset_batch.channel_step import catalog_material, check_material_custody
from tool.dataset_batch.preparation_documents import write_preparation_documents
from tool.dataset_batch.tests.test_channel_holdout import HoldoutSetTestCase
from tool.dataset_batch.tests.test_channel_rows import headset, phone
from tool.dataset_batch.tests.test_channel_splits import channel, configuration, impulse

REFUSAL = r"^channel_split_not_listed: \S+__phone: train$"


class RenderedUnderOtherSplitsTests(HoldoutSetTestCase):
    """A train set through a channel that took every row when it was rendered and now takes development rows only."""

    def setUp(self):
        super().setUp()
        self.configure([phone(), headset()])
        self.run_command("render")
        self.assertEqual(self.run_command("verify")["status"], "verified_resume")
        self.view_profile = self.root / "view-profile.json"
        self.view_profile.write_bytes(Path(self.config["selection_profile"]).read_bytes())
        self.configure([{**phone(), "splits": ["development"]}, headset()])

    def test_verification_refuses_it(self):
        with self.assertRaisesRegex(ValueError, REFUSAL):
            self.run_command("verify")

    def test_the_profile_view_refuses_it(self):
        with self.assertRaisesRegex(ValueError, REFUSAL):
            cli.create_profile_view(self.config_path, self.view_profile)

    def test_the_preparation_documents_are_refused_and_not_written(self):
        with self.assertRaisesRegex(ValueError, REFUSAL):
            write_preparation_documents(self.config_path, self.write_settings(), self.root / "prepared")
        self.assertFalse((self.root / "prepared").exists())

    def test_a_channel_that_takes_the_split_of_the_rows_accepts_it(self):
        self.configure([{**phone(), "splits": ["train"]}, headset()])
        write_preparation_documents(self.config_path, self.write_settings(), self.root / "prepared")


class MaterialOfListedSplitsTests(TestCase):
    RESPONSES = {"ir-train": "train", "ir-development": "development", "ir-final": "final"}

    def check(self, splits, response):
        config = configuration(channel("learning", ["train"]), channel("checking", splits, [impulse((response,))]))
        material = catalog_material([{"id": name, "split": split} for name, split in self.RESPONSES.items()],
                                    lambda row: SimpleNamespace(samples=None))
        check_material_custody([], config, material)

    def test_a_response_a_listed_split_may_not_use_is_refused_before_any_row(self):
        for splits, response in ((["development"], "ir-final"), (["final"], "ir-development"),
                                 (["train"], "ir-development"), (["development", "final"], "ir-development")):
            with self.subTest(splits=splits, response=response), self.assertRaisesRegex(
                    ValueError, "^channel_material_split: %s: %s$" % (response, self.RESPONSES[response])):
                self.check(splits, response)

    def test_a_response_every_listed_split_may_use_passes(self):
        for splits, response in ((["development"], "ir-development"), (["final"], "ir-final"),
                                 (["development", "final"], "ir-train")):
            with self.subTest(splits=splits, response=response):
                self.check(splits, response)
