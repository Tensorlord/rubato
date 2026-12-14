"""Sizes and values the synthetic negative tests share, so inputs and expectations cannot drift."""

NATIVE_RATE_HZ = 22050
FRONTEND_RATE_HZ = 16000
WAKE_PHRASE = "Hey Spotify"
INTAKE_PROFILE = "continuous_history_train"

# Speech builder: voices per split, renditions per kind and split, levels and variants.
SINGLE_SPEAKER_MODEL = "voice-single"
MULTI_SPEAKER_MODEL = "voice-multi"
TRAIN_MULTI_SPEAKERS = [3, 8]
DEVELOPMENT_SPEAKERS = [13]
FINAL_SPEAKERS = [21]
RENDITIONS = {"speech": {"train": 2, "development": 1, "final": 1},
              "positive": {"train": 0, "development": 0, "final": 0},
              "near_miss": {"train": {"train": 3, "development": 0, "final": 0},
                            "control": {"train": 3, "development": 1, "final": 1},
                            "heldout": {"train": 0, "development": 1, "final": 1}}}
FAMILIES = [{"id": "greeting_other", "description": "a greeting followed by another word"},
            {"id": "phonetic_neighbour", "description": "words that sound like part of the phrase"}]
LEVELS_DBFS = [-24.0, -36.0]
VARIANT_PARAMETERS = [{"length_scale": 1.0, "noise_scale": 0.667, "noise_w_scale": 0.8},
                      {"length_scale": 1.2, "noise_scale": 0.5, "noise_w_scale": 0.6}]
LEADING_SECONDS = 0.25
MINIMUM_SECONDS = 2.0
# The fake engine speaks 0.05 s per character at the native rate.
SECONDS_PER_CHARACTER = 0.05
LEVEL_TOLERANCE_DB = 0.1

# Paid providers: one model per provider, a price per 1000 characters, voices with their accent and split.
ELEVENLABS_ENDPOINT = "https://api.elevenlabs.test/v1/text-to-speech"
OPENAI_ENDPOINT = "https://api.openai.test/v1/audio/speech"
AZURE_ENDPOINT = "https://region.tts.azure.test/cognitiveservices/v1"
ELEVENLABS_MODEL = "eleven-model-under-test"
OPENAI_MODEL = "openai-model-under-test"
AZURE_MODEL = "azure-neural-under-test"
ELEVENLABS_USD_PER_1000 = 0.10
OPENAI_USD_PER_1000 = 0.015
AZURE_USD_PER_1000 = 0.016
# The same prices in millionths of a dollar per character, for expected ledger totals.
MICROUSD_PER_CHARACTER = {"elevenlabs": 100, "openai": 15, "azure": 16}
ELEVENLABS_VOICES = (("ElevenTrainVoice", "polish", "train"), ("ElevenHeldVoice", "american", "development"))
OPENAI_VOICES = (("openai-held-dev", "american", "development"), ("openai-held-final", "british", "final"))
BUDGET_USD = 5.0
API_KEYS = {"ELEVENLABS_API_KEY": "elevenlabs-test-key-0123456789", "OPENAI_API_KEY": "sk-openai-test-key-9876543210",
            "AZURE_SPEECH_KEY": "azure-test-key-5555555555"}
# The rate each provider's raw audio comes at (their API documentation).
PROVIDER_RATE_HZ = {"elevenlabs": 16000, "openai": 24000, "azure": 24000}

# Positive texts: spellings the owner declares to be the phrase, and their renditions.
POSITIVE_TEXTS = ("Hey Spotify", "Hej Spotify", "Hay Spotify")
POSITIVE_RENDITIONS = {"train": 2, "development": 1, "final": 1}

# The expected content of the shipped list, written here by hand (not read from the list).
# Near-miss texts by group and, for a held-out text, its split.
SHIPPED_NEAR_MISS_COUNTS = {("train", None): 145, ("control", None): 18, ("heldout", "development"): 37,
                            ("heldout", "final"): 36}
# 46 of the near-miss texts are Polish; they are left to accepted ElevenLabs voices, none so far.
SHIPPED_POLISH_NEAR_MISS_TEXTS = 46
# The phrase and the one other spelling the owner approved for synthesis.
SHIPPED_PHRASE_SPELLINGS = ("Hey Spotify", "Hay Spotify")
# Neutral: neither the phrase nor a negative.
NEUTRAL_TEXTS = ("Hi Spotify", "Ej Spotify", "Hej Sportify")
# Negatives, and the ones in the train group.
PHRASE_LABEL_NEGATIVES = ("Spotify", "OK Spotify", "Okay Spotify", "Play Spotify", "Hello Spotify")
# A greeting or "Hey" separated from "Spotify" by a word: negatives, trained.
SEPARATED_GREETING_NEGATIVES = ("Yo Spotify", "Good morning, Spotify", "Hey there, Spotify", "Hey, open Spotify",
                                "Hey, play Spotify", "Hey you, Spotify", "Cześć Spotify")
TRAIN_NEGATIVES = ("OK Spotify", "Okay Spotify", *SEPARATED_GREETING_NEGATIVES)

# Silence builder.
PURE_ZERO_SECONDS = {"train": [2.0, 3.0], "development": [2.5], "final": [3.5]}
ZERO_RUN_CLIPS = {"train": 6, "development": 2, "final": 2}
ZERO_RUN_CLIP_SECONDS = 3.0
NOISE_LEVELS_DBFS = [-60.0, -50.0]
ZERO_RUN_MILLISECONDS = [10, 40, 120]
ZERO_RUNS_PER_CLIP = {"minimum": 2, "maximum": 4}
SEED = 7
# A natural run of exact zeros in noise at the quietest test level is far shorter than the shortest
# configured run, so runs this long are the declared ones.
DETECTED_ZERO_RUN_SAMPLES = 64
# Noise samples next to a run may round to zero as well; a few at most at the test levels.
NEIGHBOUR_ZERO_SAMPLES = 8
NOISE_LEVEL_TOLERANCE_DB = 1.0
