"""Fictional complete-metadata rows and registry, generated from sizes and builders.

Row ids follow the producer handoff's naming; every identity token is a
namespaced hash of its own name, so rows never share content tokens. Nothing
here calls a production validator, row-identity collector or plan output.
"""

import hashlib

from .full_metadata_config import HUMAN_PROVIDER, VOICES, WHOLE_CLIP_FRAMES, WHOLE_CLIP_PROVIDERS
from .metadata_builders import (NATIVE_RATE_HZ, RATE_HZ, background_row, clean_row, mixed_receipt_row,
                                negative_receipt_row, negative_row, nested_rows, provider_row,
                                registry_from_rows, whole_clip_interval)

NAMESPACE = "fictional-complete-metadata/"


def token(name):
    return hashlib.sha256((NAMESPACE + name).encode()).hexdigest()


def base_id(provider, index):
    return f"synthetic-{provider}-{index:03d}"


def clean_id(provider, index):
    return base_id(provider, index) + "-clean"


def background_id(kind, index):
    return f"synthetic-background-{kind}-{index:03d}"


def negative_id(kind, index):
    return f"synthetic-negative-{kind}-{index:03d}"


def mixed_id(provider, index, kind, background_index):
    return f"{clean_id(provider, index)}-mixed-{background_id(kind, background_index)}"


def retained_occasion(kind):
    return {"id": f"fictional-{kind}-occasion", "authority": "retained_source_occasion",
            "recording_date": None}


def provider_occasion(provider):
    human = provider == HUMAN_PROVIDER
    return {"id": f"fictional-{provider}-single-session" if human else f"fictional-{provider}-session",
            "authority": ("owner_confirmed_single_occasion_date_unknown" if human
                          else "source_manifest_synthetic_session"), "recording_date": None}


class Workload:
    def __init__(self, sizes):
        self.sizes = sizes

    def clean(self, provider, index):
        base, occasion = base_id(provider, index), provider_occasion(provider)
        row = clean_row(clean_id(provider, index), base, provider, VOICES[provider], occasion=occasion,
                        lineage=[f"{base}-origin", occasion["id"]], source_token=token(base + "/source"))
        row["aliases"] = [f"{base}-alias"]
        row["canonical"]["pcm_sha256"] = token(base + "/pcm")
        if provider == HUMAN_PROVIDER:
            row["target_interval"] = provider_row(provider)["target_interval"]
        elif provider in WHOLE_CLIP_PROVIDERS:
            row["canonical"]["frames"] = WHOLE_CLIP_FRAMES
            row["target_interval"] = whole_clip_interval(WHOLE_CLIP_FRAMES)
            row["original"]["frames"] = WHOLE_CLIP_FRAMES * NATIVE_RATE_HZ // RATE_HZ
        return row

    def background(self, kind, index):
        identity = background_id(kind, index)
        row = background_row()
        row.update({"id": identity, "base_id": identity, "background": kind,
                    "occasion": retained_occasion(kind), "lineage": [f"{identity}-origin"],
                    "aliases": [f"{identity}-alias"]})
        row["source"]["sha256"] = token(identity + "/source")
        row["canonical"]["float_sha256"] = token(identity + "/float")
        return row

    def mixed(self, provider, index, kind, background_index):
        foreground, background = self.clean(provider, index), self.background(kind, background_index)
        identity = mixed_id(provider, index, kind, background_index)
        row = mixed_receipt_row(foreground, background, identity,
                                [foreground["id"], background["id"], foreground["occasion"]["id"]],
                                prepared_token=token(identity + "/prepared"))
        row["canonical"]["pcm_sha256"] = token(identity + "/mixed-pcm")
        row["aliases"] = []
        return row

    def negative(self, kind, index):
        identity = negative_id(kind, index)
        row = negative_row()
        row.update({"id": identity, "base_id": identity, "background": kind,
                    "occasion": retained_occasion(kind), "lineage": [f"{identity}-origin"],
                    "aliases": [f"{identity}-alias"]})
        row["source"]["sha256"] = token(identity + "/source")
        row["canonical"]["pcm_sha256"] = token(identity + "/pcm")
        return negative_receipt_row(row, token(identity + "/prepared"))

    def bases(self):
        return [(provider, index) for provider, count in self.sizes["bases"].items()
                for index in range(count)]

    def backgrounds(self):
        return [(kind, index) for kind, count in self.sizes["backgrounds"].items()
                for index in range(count)]

    def rows(self):
        """Clean rows, then every clean-by-background mixed row, then the negatives."""
        rows = [self.clean(provider, index) for provider, index in self.bases()]
        rows += [self.mixed(provider, index, kind, background_index)
                 for provider, index in self.bases() for kind, background_index in self.backgrounds()]
        rows += [self.negative(kind, index) for kind, count in self.sizes["negatives"].items()
                 for index in range(count)]
        return rows

    def entries(self):
        """The registry naming every row, its nested sources and their origin and alias tokens."""
        rows = self.rows()
        entries = registry_from_rows(*rows)
        for row in (nested for top in rows for nested in nested_rows(top)):
            if row["variant"] == "mixed":
                continue
            occasions = {row["occasion"]["id"]}
            for entry in entries:
                if row["id"] in entry["identities"]:
                    entry["identities"].extend(value for value in (*row["aliases"], *row["lineage"])
                                               if value not in occasions and value not in entry["identities"])
        return entries
