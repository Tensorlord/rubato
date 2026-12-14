"""Synthetic smoke fixture parameters and their preflight validation.

The generator parameters, the file name templates and the smoke profiles are named constants
below (they were `manifests/synthetic-fixtures.json`; nobody sets them differently between runs,
so they are code, see `CONFIGURATION_FILES.md`). Selecting
a profile is the only choice a caller makes. This module validates the complete document built
from the constants before the smoke runner can create output or generate a source waveform.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import PureWindowsPath
import string

from .contract import ContractError
from .dataset import FORMAT, NEGATIVE_ROLES, POSITIVE_MACHINE_ROLE, verified_intervals
from .document_schema import SYNTHETIC_FIXTURES
from .machine_labels import LABEL_ORIGIN


MONO_CHANNEL_COUNT = 1
PCM16_SAMPLE_WIDTH_BYTES = 2
POSITIVE_CLASS = "positive"
NEGATIVE_CLASS = "negative"
REQUIRED_SPLIT_ROLES = frozenset(("train", "development", "held_out"))
SYNTHETIC_SOURCE_KIND = "synthetic_fixture"
POSITIVE_ROLE = "positive_verified"
PHRASE_LABEL = "hey_spotify_full_phrase"
PROFILE_KEYS = frozenset(
    (
        "positive_noise_std",
        "negative_noise_std",
        "phrase_amplitude",
        "frequency_base_hz",
        "frequency_step_hz",
    )
)
SELECTION_KEYS = frozenset(("default_profile", "profile_aliases"))
SCENARIO_KEYS = frozenset(("split_count", "cold_run_seeds"))
HARNESS_COLD_RUN_SEEDS = ("0", "random")
# Longest accepted file name template of the synthetic fixtures; nobody sets it differently.
MAXIMUM_TEMPLATE_LENGTH = 256
# Win32 forbids NUL and control code points 1 through 31 in ordinary leaves.
WINDOWS_CONTROL_CODEPOINT_STOP = 32
WINDOWS_FORBIDDEN_LEAF_CHARACTERS = frozenset('<>:"/\\|?*')
WINDOWS_RESERVED_LEAF_NAMES = frozenset(
    (
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "COM1",
        "COM2",
        "COM3",
        "COM4",
        "COM5",
        "COM6",
        "COM7",
        "COM8",
        "COM9",
        "LPT1",
        "LPT2",
        "LPT3",
        "LPT4",
        "LPT5",
        "LPT6",
        "LPT7",
        "LPT8",
        "LPT9",
    )
)
TEMPLATE_FIELDS = {
    "filename_template": frozenset(("split_index", "class_name")),
    "session_template": frozenset(("split_index", "positive")),
}

# Generator parameters of the synthetic smoke data. Nobody sets them differently between runs; they are
# the values `synthetic_smoke.generate_fixtures` writes the fixtures with.
FIXTURE_DURATION_SECONDS = 28
SEED_BASE = 420
SPLIT_SEED_STEP = 2
POSITIVE_SEED_OFFSET = 1
PHRASE_ATTEMPT_COUNT = 8
PHRASE_START_OFFSET_SECONDS = 1
PHRASE_SPACING_SECONDS = 3
PHRASE_DURATION_SECONDS = 0.6
# Names, roles and labels written into the synthetic manifest rows.
MICROPHONE_ROUTE = "synthetic_no_microphone"
CONDITION = "oscillation_and_noise_fixture"
NEGATIVE_TRANSCRIPT_SCREEN_STATUS = "target_phrase_absent"
SPLIT_NAMES = ("train", "development", "held_out")
NEGATIVE_ROLES_BY_SPLIT = ("ambient_negative", "speech_negative", "speech_negative")
POSITIVE_VERIFICATION_METHOD = "synthetic_generator_exact_bounds"
MACHINE_ANNOTATION_FILENAME = "synthetic-machine-annotation.json"
SESSION_TEMPLATE = "synthetic-group-{split_index}-{positive}"
FILENAME_TEMPLATE = "synthetic-{split_index}-{class_name}.wav"
# Selectable smoke profiles: tone and noise levels per profile, the default and the aliases. The
# caller selects a profile by name, as before; the smoke runner uses the default.
SMOKE_PROFILES = {
    "standard": {
        "positive_noise_std": 20,
        "negative_noise_std": 180,
        "phrase_amplitude": 2500,
        "frequency_base_hz": 260,
        "frequency_step_hz": 20,
    },
    "stable_diagnostics_positive": {
        "positive_noise_std": 1,
        "negative_noise_std": 1,
        "phrase_amplitude": 9000,
        "frequency_base_hz": 300,
        "frequency_step_hz": 0,
    },
}
DEFAULT_PROFILE = "standard"
PROFILE_ALIASES = {"stable_diagnostics": "stable_diagnostics_positive"}


def fixture_document() -> dict[str, object]:
    """Build the fixture document from the constants (a fresh copy on every call)."""
    return copy.deepcopy(
        {
            "selection": {"default_profile": DEFAULT_PROFILE, "profile_aliases": PROFILE_ALIASES},
            "scenario": {"split_count": len(SPLIT_NAMES), "cold_run_seeds": list(HARNESS_COLD_RUN_SEEDS)},
            "audio": {
                "sample_rate": FORMAT["sample_rate"],
                "channels": FORMAT["channels"],
                "sample_width_bytes": FORMAT["sample_width_bytes"],
                "duration_seconds": FIXTURE_DURATION_SECONDS,
            },
            "randomness": {
                "seed_base": SEED_BASE,
                "split_seed_step": SPLIT_SEED_STEP,
                "positive_seed_offset": POSITIVE_SEED_OFFSET,
            },
            "phrase": {
                "attempt_count": PHRASE_ATTEMPT_COUNT,
                "start_offset_seconds": PHRASE_START_OFFSET_SECONDS,
                "spacing_seconds": PHRASE_SPACING_SECONDS,
                "duration_seconds": PHRASE_DURATION_SECONDS,
                "label": PHRASE_LABEL,
            },
            "metadata": {
                "manifest_schema": SYNTHETIC_FIXTURES.name,
                "source_kind": SYNTHETIC_SOURCE_KIND,
                "microphone_route": MICROPHONE_ROUTE,
                "condition": CONDITION,
                "negative_transcript_screen_status": NEGATIVE_TRANSCRIPT_SCREEN_STATUS,
                "positive_class": POSITIVE_CLASS,
                "negative_class": NEGATIVE_CLASS,
                "split_names": list(SPLIT_NAMES),
                "positive_role": POSITIVE_ROLE,
                "negative_roles_by_split": list(NEGATIVE_ROLES_BY_SPLIT),
                "positive_verification_method": POSITIVE_VERIFICATION_METHOD,
                "positive_machine_role": POSITIVE_MACHINE_ROLE,
                "machine_label_origin": LABEL_ORIGIN,
                "machine_annotation_filename": MACHINE_ANNOTATION_FILENAME,
                "session_template": SESSION_TEMPLATE,
                "filename_template": FILENAME_TEMPLATE,
            },
            "profiles": SMOKE_PROFILES,
        }
    )



def _canonical_digest(value: object) -> str:
    """Return the stable digest used for tracked fixture configuration identity."""
    serialized = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _require_keys(value: object, expected: frozenset[str], label: str) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ContractError(f"{label} has an invalid schema")
    return value


def _require_nonempty_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{label} must be a non-empty string")
    return value


def _require_positive_integer(value: object, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ContractError(f"{label} must be a positive integer")
    return value


def _require_finite_number(value: object, label: str, *, minimum: float = 0.0) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)) or float(value) < minimum:
        raise ContractError(f"{label} is outside its configured range")
    return float(value)


def _render_template(template: str, label: str, fields: frozenset[str], values: dict[str, object]) -> str:
    """Validate and render one finite scalar format template."""
    if len(template) > MAXIMUM_TEMPLATE_LENGTH:
        raise ContractError(f"synthetic fixture {label} exceeds the template length limit")
    formatter = string.Formatter()
    seen_fields: set[str] = set()
    try:
        parsed = list(formatter.parse(template))
    except (TypeError, ValueError) as error:
        raise ContractError(f"synthetic fixture {label} has invalid format syntax") from error
    for _, field_name, format_spec, conversion in parsed:
        if field_name is None:
            continue
        if field_name not in fields:
            raise ContractError(f"synthetic fixture {label} uses an unknown expansion field")
        if format_spec or conversion is not None:
            raise ContractError(f"synthetic fixture {label} does not permit conversions or format specs")
        seen_fields.add(field_name)
    if seen_fields != fields:
        raise ContractError(f"synthetic fixture {label} must use all permitted expansion fields")
    try:
        rendered = template.format(**values)
    except (IndexError, KeyError, ValueError) as error:
        raise ContractError(f"synthetic fixture {label} could not be rendered safely") from error
    if not rendered or "\x00" in rendered or any(character in rendered for character in "\r\n"):
        raise ContractError(f"synthetic fixture {label} rendered an invalid name")
    return rendered


def _render_leaf_name(template: str, label: str, fields: frozenset[str], values: dict[str, object]) -> str:
    rendered = _render_template(template, label, fields, values)
    path = PureWindowsPath(rendered)
    reserved_stem = rendered.partition(".")[0].upper()
    if (
        rendered in {".", ".."}
        or path.is_absolute()
        or path.drive
        or path.root
        or len(path.parts) != 1
        or any(character in WINDOWS_FORBIDDEN_LEAF_CHARACTERS for character in rendered)
        or any(ord(character) < WINDOWS_CONTROL_CODEPOINT_STOP for character in rendered)
        or rendered[-1] in {".", " "}
        or reserved_stem in WINDOWS_RESERVED_LEAF_NAMES
    ):
        raise ContractError(f"synthetic fixture {label} must render a safe leaf name")
    return rendered


def validate_safe_leaf_name(name: object, label: str) -> str:
    """Validate one configured output leaf name that is valid on Windows."""
    if not isinstance(name, str):
        raise ContractError(f"{label} must be a string")
    return _render_leaf_name(name, label, frozenset(), {})


def _validate_templates(metadata: dict[str, object], split_names: list[str]) -> None:
    filename_template = _require_nonempty_string(metadata["filename_template"], "synthetic fixture filename template")
    session_template = _require_nonempty_string(metadata["session_template"], "synthetic fixture session template")
    filenames: list[str] = []
    sessions: list[str] = []
    for index, split in enumerate(split_names):
        del split
        for positive in (True, False):
            class_name = POSITIVE_CLASS if positive else NEGATIVE_CLASS
            filenames.append(
                _render_leaf_name(
                    filename_template,
                    "filename template",
                    TEMPLATE_FIELDS["filename_template"],
                    {"split_index": index, "class_name": class_name},
                )
            )
            sessions.append(
                _render_leaf_name(
                    session_template,
                    "session template",
                    TEMPLATE_FIELDS["session_template"],
                    {"split_index": index, "positive": positive},
                )
            )
    if len(set(filenames)) != len(filenames):
        raise ContractError("synthetic fixture filename template produces collisions")
    annotation_name = _render_leaf_name(
        metadata["machine_annotation_filename"], "machine annotation filename", frozenset(), {}
    )
    casefolded_files = [name.casefold() for name in filenames]
    if annotation_name.casefold() in casefolded_files or len(set(casefolded_files)) != len(casefolded_files):
        raise ContractError("synthetic fixture filenames collide case-insensitively")
    if len(set(sessions)) != len(sessions):
        raise ContractError("synthetic fixture session template produces source collisions")


def validate_phrase_intervals(phrase: dict[str, object], sample_rate: int, sample_count: int) -> None:
    """Run the generated phrase rows through the dataset's verified-interval contract."""
    duration = float(phrase["duration_seconds"])
    spacing = float(phrase["spacing_seconds"])
    offset = float(phrase["start_offset_seconds"])
    attempt_count = int(phrase["attempt_count"])
    phrase_samples = int(duration * sample_rate)
    for split in REQUIRED_SPLIT_ROLES:
        intervals = []
        for attempt in range(attempt_count):
            start_value = (offset + attempt * spacing) * sample_rate
            if not start_value.is_integer():
                raise ContractError("synthetic fixture phrase timing must map to whole samples")
            start = int(start_value)
            intervals.append({"start_sample": start, "end_sample": start + phrase_samples, "label": phrase["label"]})
        entry = {
            "role": POSITIVE_ROLE,
            "source_kind": SYNTHETIC_SOURCE_KIND,
            "split": split,
            "phrase_boundaries_verified": True,
            "phrases": intervals,
        }
        try:
            verified_intervals(entry, sample_count)
        except ContractError as error:
            raise ContractError("synthetic fixture phrase intervals violate the dataset contract") from error


def validate_fixture_configuration(document: dict[str, object]) -> dict[str, object]:
    """Validate all generator inputs."""
    root = _require_keys(
        document,
        frozenset(("audio", "randomness", "phrase", "metadata", "profiles", "selection", "scenario")),
        "synthetic fixture configuration",
    )

    selection = _require_keys(root["selection"], SELECTION_KEYS, "synthetic fixture profile selection")
    profiles = root["profiles"]
    if not isinstance(profiles, dict) or not profiles or any(not isinstance(name, str) or not name for name in profiles):
        raise ContractError("synthetic fixture profiles are incomplete")
    _require_nonempty_string(selection["default_profile"], "synthetic fixture default profile")
    if selection["default_profile"] not in profiles:
        raise ContractError("synthetic fixture default profile is not configured")
    aliases = selection["profile_aliases"]
    if not isinstance(aliases, dict) or any(
        not isinstance(alias, str) or not alias or not isinstance(target, str) or target not in profiles
        for alias, target in aliases.items()
    ):
        raise ContractError("synthetic fixture profile aliases are invalid")

    scenario = _require_keys(root["scenario"], SCENARIO_KEYS, "synthetic fixture scenario")
    split_count = _require_positive_integer(scenario["split_count"], "synthetic fixture split count")
    cold_run_seeds = scenario["cold_run_seeds"]
    if (
        not isinstance(cold_run_seeds, list)
        or not cold_run_seeds
        or any(not isinstance(seed, str) or not seed for seed in cold_run_seeds)
        or tuple(cold_run_seeds) != HARNESS_COLD_RUN_SEEDS
    ):
        raise ContractError("synthetic fixture cold-run seeds must preserve the 0/random harness pair")

    audio = _require_keys(
        root["audio"],
        frozenset(("sample_rate", "channels", "sample_width_bytes", "duration_seconds")),
        "synthetic fixture audio configuration",
    )
    sample_rate = _require_positive_integer(audio["sample_rate"], "synthetic fixture sample rate")
    if (
        audio["sample_rate"] != FORMAT["sample_rate"]
        or audio["channels"] != FORMAT["channels"]
        or audio["sample_width_bytes"] != FORMAT["sample_width_bytes"]
    ):
        raise ContractError("synthetic fixture audio must match the dataset PCM16 mono 16k format")
    duration_seconds = _require_positive_integer(audio["duration_seconds"], "synthetic fixture duration")

    randomness = _require_keys(
        root["randomness"],
        frozenset(("seed_base", "split_seed_step", "positive_seed_offset")),
        "synthetic fixture randomness",
    )
    for key in randomness:
        _require_positive_integer(randomness[key], f"synthetic fixture randomness {key}")
    if randomness["positive_seed_offset"] <= 0:
        raise ContractError("synthetic fixture positive seed offset must be positive")

    phrase = _require_keys(
        root["phrase"],
        frozenset(("attempt_count", "start_offset_seconds", "spacing_seconds", "duration_seconds", "label")),
        "synthetic fixture phrase configuration",
    )
    attempt_count = _require_positive_integer(phrase["attempt_count"], "synthetic fixture attempt count")
    start_offset_seconds = _require_finite_number(
        phrase["start_offset_seconds"], "synthetic fixture phrase start offset", minimum=0.0
    )
    spacing_seconds = _require_finite_number(phrase["spacing_seconds"], "synthetic fixture phrase spacing", minimum=0.0)
    phrase_duration_seconds = _require_finite_number(
        phrase["duration_seconds"], "synthetic fixture phrase duration", minimum=0.0
    )
    _require_nonempty_string(phrase["label"], "synthetic fixture phrase label")
    phrase_samples = phrase_duration_seconds * sample_rate
    if not phrase_samples.is_integer() or phrase_samples <= 0:
        raise ContractError("synthetic fixture phrase duration must map to whole samples")
    final_phrase_end = start_offset_seconds + spacing_seconds * (attempt_count - 1) + phrase_duration_seconds
    if final_phrase_end > duration_seconds:
        raise ContractError("synthetic fixture phrase attempts exceed recording duration")

    metadata = _require_keys(
        root["metadata"],
        frozenset(
            (
                "manifest_schema", "source_kind", "microphone_route", "condition", "negative_transcript_screen_status",
                "positive_class", "negative_class", "split_names", "positive_role", "negative_roles_by_split",
                "positive_verification_method", "positive_machine_role", "machine_label_origin",
                "machine_annotation_filename", "session_template", "filename_template",
            )
        ),
        "synthetic fixture metadata",
    )
    for key, value in metadata.items():
        if key not in {"split_names", "negative_roles_by_split"}:
            _require_nonempty_string(value, f"synthetic fixture metadata {key}")
    split_names = metadata["split_names"]
    negative_roles = metadata["negative_roles_by_split"]
    if (
        not isinstance(split_names, list)
        or len(split_names) != split_count
        or any(not isinstance(value, str) or not value for value in split_names)
        or set(split_names) != REQUIRED_SPLIT_ROLES
        or not isinstance(negative_roles, list)
        or len(negative_roles) != split_count
        or any(not isinstance(value, str) or not value for value in negative_roles)
    ):
        raise ContractError("synthetic fixture split metadata is invalid")
    if metadata["positive_class"] != POSITIVE_CLASS or metadata["negative_class"] != NEGATIVE_CLASS:
        raise ContractError("synthetic fixture class metadata is invalid")
    if metadata["source_kind"] != SYNTHETIC_SOURCE_KIND or metadata["positive_role"] != POSITIVE_ROLE:
        raise ContractError("synthetic fixture source authority metadata is invalid")
    if metadata["manifest_schema"] != SYNTHETIC_FIXTURES.name:
        raise ContractError("synthetic fixture manifest schema is unsupported")
    if metadata["positive_machine_role"] != POSITIVE_MACHINE_ROLE:
        raise ContractError("synthetic fixture positive machine role is unsupported")
    if metadata["machine_label_origin"] != LABEL_ORIGIN:
        raise ContractError("synthetic fixture machine label origin is unsupported")
    if any(role not in NEGATIVE_ROLES for role in negative_roles):
        raise ContractError("synthetic fixture negative roles are unsupported")
    if phrase["label"] != PHRASE_LABEL:
        raise ContractError("synthetic fixture phrase label is unsupported")
    validate_phrase_intervals(phrase, sample_rate, int(duration_seconds * sample_rate))
    _validate_templates(metadata, split_names)

    for profile_name, profile in profiles.items():
        values = _require_keys(profile, PROFILE_KEYS, f"synthetic fixture profile {profile_name}")
        positive_noise = _require_finite_number(values["positive_noise_std"], f"{profile_name} positive noise")
        negative_noise = _require_finite_number(values["negative_noise_std"], f"{profile_name} negative noise")
        amplitude = _require_finite_number(values["phrase_amplitude"], f"{profile_name} phrase amplitude", minimum=1.0)
        base_frequency = _require_finite_number(values["frequency_base_hz"], f"{profile_name} base frequency")
        frequency_step = _require_finite_number(values["frequency_step_hz"], f"{profile_name} frequency step")
        pcm16_maximum = float(2 ** (PCM16_SAMPLE_WIDTH_BYTES * 8 - 1) - 1)
        nyquist = sample_rate / 2.0
        if max(positive_noise, negative_noise, amplitude) > pcm16_maximum:
            raise ContractError(f"synthetic fixture profile {profile_name} exceeds PCM16 range")
        if base_frequency + frequency_step * (split_count - 1) > nyquist:
            raise ContractError(f"synthetic fixture profile {profile_name} exceeds Nyquist frequency")

    return json.loads(json.dumps(root, sort_keys=True))


def select_fixture_configuration(document: dict[str, object], profile: str | None = None, *, alias: str | None = None) -> dict[str, object]:
    """Select one profile after the full document has been validated."""
    profiles = document["profiles"]
    selection = document["selection"]
    scenario = document["scenario"]
    if not isinstance(profiles, dict) or not isinstance(selection, dict) or not isinstance(scenario, dict):
        raise ContractError("synthetic fixture configuration selection is incomplete")
    if profile is not None and alias is not None:
        raise ContractError("synthetic fixture profile selection is ambiguous")
    if alias is not None:
        aliases = selection["profile_aliases"]
        if not isinstance(aliases, dict) or alias not in aliases:
            raise ContractError("synthetic fixture profile alias is not configured")
        profile = aliases[alias]
    if profile is None:
        profile = selection["default_profile"]
    if not isinstance(profile, str) or profile not in profiles:
        raise ContractError(f"unknown synthetic fixture profile: {profile}")
    generation = {key: document[key] for key in ("audio", "randomness", "phrase", "metadata")}
    profile_inputs = {"profile": profile, "generation": generation, "parameters": profiles[profile]}
    return {
        "document": document,
        "profile": profile,
        "generation": generation,
        "parameters": profiles[profile],
        "scenario": scenario,
        "profile_config_sha256": _canonical_digest(profile_inputs),
        "configuration_sha256": _canonical_digest(document),
    }


def fixture_configuration(*, profile: str | None = None, alias: str | None = None) -> dict[str, object]:
    """Validate the fixture constants and select one named synthetic profile before any run output exists."""
    document = validate_fixture_configuration(fixture_document())
    return select_fixture_configuration(document, profile, alias=alias)
