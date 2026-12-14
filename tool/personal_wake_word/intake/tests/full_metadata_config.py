"""Sizes of the fictional complete-metadata workload and the profile limits it must fit.

The full sizes describe the producer's complete handoff; the calibration sizes
are the one-of-each subset the unit tests actually generate. Counts are derived
from these sizes, never restated.
"""

MIB = 1024 * 1024
# The packaged profile's own limit, and the larger limit a run with the complete envelope sets.
PACKAGED_METADATA_BYTES = 64 * MIB
RUN_METADATA_BYTES = 512 * MIB
MAXIMUM_ITEMS = 65536

FULL_SIZES = {
    "bases": {"redmi": 169, "azure": 75, "openai": 101, "elevenlabs": 6, "piper": 92},
    "backgrounds": {"gym": 35, "street6": 15},
    "negatives": {"gym": 113, "street6": 60}}
CALIBRATION_SIZES = {
    "bases": {"redmi": 1, "azure": 1, "openai": 1, "elevenlabs": 1, "piper": 1},
    "backgrounds": {"gym": 1, "street6": 1},
    "negatives": {"gym": 1, "street6": 1}}

VOICES = {"redmi": "fictional-redmi-speaker", "azure": "fictional-azure-voice",
          "openai": "fictional-openai-voice", "elevenlabs": "fictional-elevenlabs-voice",
          "piper": "fictional-piper-voice"}
# Providers whose targets are the weak whole-clip authority; only `HUMAN_PROVIDER` carries human authority.
WHOLE_CLIP_PROVIDERS = ("azure", "elevenlabs", "piper")
HUMAN_PROVIDER = "redmi"
WHOLE_CLIP_FRAMES = 32000


def counts(sizes):
    clean = sum(sizes["bases"].values())
    mixed = clean * sum(sizes["backgrounds"].values())
    negative = sum(sizes["negatives"].values())
    return {"clean": clean, "mixed": mixed, "negative": negative, "total": clean + mixed + negative}


def group_count(sizes):
    """Distinct (role, provider, voice, variant, background) groups: one clean group per source,
    one mixed group per source and background kind, one negative group per background kind."""
    sources, kinds = len(sizes["bases"]), len(sizes["backgrounds"])
    return sources * (1 + kinds) + len(sizes["negatives"])
