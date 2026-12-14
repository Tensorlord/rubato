"""Generate, and check, the synthetic sets: text-to-speech clips (near-miss, speech, positive), digital silence.

    python -B -m tool.personal_wake_word.negative_sources.synthetic_negatives speech \\
        [--piper-python PYTHON --models-root DIR] --output SET_DIR --profile PROFILE
    python -B -m tool.personal_wake_word.negative_sources.synthetic_negatives ledger --settings FILE [--create]
    python -B -m tool.personal_wake_word.negative_sources.synthetic_negatives silence --output SET_DIR --profile PROFILE
    python -B -m tool.personal_wake_word.negative_sources.synthetic_negatives verify --set SET_DIR --profile PROFILE \\
        [--texts FILE]
    python -B -m tool.personal_wake_word.negative_sources.synthetic_negatives restrict --set SET_DIR \\
        --output NEW_SET_DIR --profile PROFILE [--texts FILE]
    python -B -m tool.personal_wake_word.negative_sources.synthetic_negatives check-texts [--texts FILE]

The lists and the voice-to-split assignments are the two JSON files next to this module (override with
``--texts`` and ``--settings``). The output directory must be new and outside every repository: generated
audio is private data. ``speech`` refuses a list without the owner's approval. The Piper runtime is needed when the
settings plan a Piper voice. A paid voice needs its provider's key in the environment (``ELEVENLABS_API_KEY``,
``OPENAI_API_KEY``, ``AZURE_SPEECH_KEY``) and the spend ledger in the settings' spend store, which ``ledger --create`` starts once; audio
that was paid for is kept in the store and reused. A near-silent answer of any engine makes no clip and is listed
under ``rejected_clips`` of the split report (in the output and in ``split_report.json``). ``verify`` refuses a speech set with
a clip rendered from a text that is not on the approved list; ``restrict`` writes the set again without those clips.
The result is JSON on stdout; a refusal prints ``generation refused: <reason>`` to stderr and exits 2.
"""

import argparse
import json
import os
from pathlib import Path
import sys

from ..intake.profile import IntakeError, load_profile
from ..prepared_runtime import private_destination
from ..prepared_runtime.geometry import PROFILES_PATH
from .digital_silence import generate_silence_clips
from .generated_set import REJECTED_CLIPS, frontend_format, verify_set, write_set
from .generation_config import PIPER, SETTINGS_PATH, load_settings
from .provider_speech import HttpTransport, open_provider_synthesizers
from .refusal import GenerationRefused, require
from .speech_texts import TEXTS_PATH, entries_digest, load_texts, positive_texts, require_approved, text_entries
from .speech_takes import TAKES_DIRECTORY
from .spend_ledger import LEDGER_FILE, SpendLedger
from .synthetic_speech import PiperSynthesizer, generate_speech_clips, plan_clips
from .text_restriction import require_texts_in_list, restrict_set

REFUSED_EXIT_CODE = 2
SPEECH_SET = "synthetic-speech"
SILENCE_SET = "digital-silence"
# Reasons for which a destination outside every repository is acceptable: the data is private by location.
OUTSIDE_REASONS = (private_destination.NO_REPOSITORY, private_destination.OUTSIDE_REPOSITORY)


def private_output(path):
    """The resolved output directory, which must not lie in a tracked or unignored place of a repository."""
    try:
        return private_destination.require_private_destination(Path(path), require_absolute=True)
    except private_destination.PrivateDestinationRefused as refusal:
        if refusal.reason in OUTSIDE_REASONS:
            return Path(path).resolve()
        raise GenerationRefused("output_not_private", refusal.reason) from None


def _counts(values):
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _arguments(argv):
    parser = argparse.ArgumentParser(prog="synthetic_negatives", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("speech", "silence"):
        command = commands.add_parser(name)
        command.add_argument("--output", required=True, help="new directory for the set, outside every repository")
        command.add_argument("--profile", required=True, help="intake profile the set is built and checked for")
        command.add_argument("--settings", default=str(SETTINGS_PATH))
        command.add_argument("--profiles", default=str(PROFILES_PATH))
    speech = commands.choices["speech"]
    speech.add_argument("--texts", default=str(TEXTS_PATH))
    speech.add_argument("--piper-python", help="interpreter of the Piper runtime")
    speech.add_argument("--models-root", help="directory with one folder per Piper voice model")
    ledger = commands.add_parser("ledger")
    ledger.add_argument("--settings", required=True, help="settings with the paid providers' spend member")
    ledger.add_argument("--create", action="store_true",
                        help="start the ledger; refused when it exists or the store already holds paid audio")
    verify = commands.add_parser("verify")
    verify.add_argument("--set", required=True, dest="set_directory")
    verify.add_argument("--profile", required=True)
    verify.add_argument("--profiles", default=str(PROFILES_PATH))
    verify.add_argument("--texts", default=str(TEXTS_PATH))
    restrict = commands.add_parser("restrict")
    restrict.add_argument("--set", required=True, dest="set_directory")
    restrict.add_argument("--output", required=True, help="new directory, outside every repository")
    restrict.add_argument("--profile", required=True)
    restrict.add_argument("--profiles", default=str(PROFILES_PATH))
    restrict.add_argument("--texts", default=str(TEXTS_PATH))
    check = commands.add_parser("check-texts")
    check.add_argument("--texts", default=str(TEXTS_PATH))
    return parser.parse_args(argv)


def _ledger_path(speech):
    """The ledger of the settings' spend store, which holds paid audio and therefore must be private."""
    return private_output(speech.spend.store) / LEDGER_FILE


def _spend_facts(speech, ledger):
    return {"ledger": str(ledger.path), "budget_usd": speech.spend.budget_usd, **ledger.summary()}


def _ledger(args):
    speech = load_settings(args.settings).speech
    require(speech.spend is not None, "settings_without_spend")
    path = _ledger_path(speech)
    if args.create:
        # Kept takes were paid for: a new total beside them would forget that spend.
        require(path.exists() or not (path.parent / TAKES_DIRECTORY).exists(), "spend_ledger_lost", str(path.parent))
    return _spend_facts(speech, SpendLedger.create(path) if args.create else SpendLedger.open(path))


def _synthesizers(args, texts, speech, environment, transport):
    """The engines the plan asks for; a missing runtime, key or ledger is refused before any of them runs."""
    planned = {plan.voice.provider for plan in plan_clips(text_entries(texts), speech)}
    synthesizers = {}
    if PIPER in planned:
        require(args.piper_python is not None and args.models_root is not None, "piper_runtime_missing",
                "--piper-python and --models-root")
        synthesizers[PIPER] = PiperSynthesizer(args.piper_python, args.models_root)
    paid = planned - {PIPER}
    if paid:
        _ledger_path(speech)
        synthesizers.update(open_provider_synthesizers(speech, paid, environment, transport))
    return synthesizers


def _generate(args, environment, transport):
    profile = load_profile(args.profiles, args.profile)
    frontend = frontend_format(profile)
    settings = load_settings(args.settings)
    output = private_output(args.output)
    spend = {}
    if args.command == "speech":
        texts = require_approved(load_texts(args.texts))
        synthesizers = _synthesizers(args, texts, settings.speech, environment, transport)
        clips, rejected = generate_speech_clips(texts, settings, synthesizers, frontend)
        name, provenance = SPEECH_SET, {"entries_sha256": entries_digest(texts), "approval": texts["approval"],
                                        REJECTED_CLIPS: rejected}
        if set(synthesizers) - {PIPER}:
            ledger = SpendLedger.open(_ledger_path(settings.speech))
            spend = {"spend": _spend_facts(settings.speech, ledger)}
    else:
        clips = generate_silence_clips(settings, frontend)
        name, provenance = SILENCE_SET, {"seed": settings.silence.seed}
    report = write_set(output, name, clips, frontend, provenance)
    checked = verify_set(output, args.profile, args.profiles)
    return {"set": str(output), "split_report": report, "intake": checked, **spend}


def main(argv=None, *, environment=None, transport=None):
    """``environment`` and ``transport`` stand for the process environment and HTTP; tests pass their own."""
    args = _arguments(argv)
    try:
        if args.command == "verify":
            result = verify_set(args.set_directory, args.profile, args.profiles)
            require_texts_in_list(args.set_directory, load_texts(args.texts))
        elif args.command == "restrict":
            result = restrict_set(args.set_directory, private_output(args.output), load_texts(args.texts),
                                  args.profile, args.profiles)
        elif args.command == "check-texts":
            texts = load_texts(args.texts)
            result = {"near_miss": len(texts["near_miss"]), "speech": len(texts["speech"]),
                      "positive": len(positive_texts(texts)),
                      "groups": _counts(entry["group"] for entry in texts["near_miss"]),
                      "families": _counts(entry["family"] for entry in texts["near_miss"]),
                      "approved": texts["approval"] is not None, "entries_sha256": entries_digest(texts)}
        elif args.command == "ledger":
            result = _ledger(args)
        else:
            result = _generate(args, os.environ if environment is None else environment,
                               HttpTransport() if transport is None else transport)
    except GenerationRefused as refusal:
        print(f"generation refused: {refusal}", file=sys.stderr)
        return REFUSED_EXIT_CODE
    except IntakeError as refusal:
        print(f"intake refused: {refusal}", file=sys.stderr)
        return REFUSED_EXIT_CODE
    print(json.dumps(result, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
