# Wake-word pipeline

This document describes the Python tooling under `tool/` that builds a **personal, custom wake word**
(the author trained "Hey Spotify"; the pipeline is meant for any short phrase, but only that one has been trained) for the app: how the data is collected and synthesised, how a small classifier is trained
on top of a frozen audio frontend, how a model is judged, and how it is versioned and shipped to the phone.

It is an engineering overview, not a tutorial. For the Flutter/Android runtime that *consumes* the model see
[ARCHITECTURE.md](ARCHITECTURE.md); for setup, builds and test commands see [DEVELOPMENT.md](DEVELOPMENT.md).

> **Status, stated plainly.** The pipeline is complete end to end: data in, model out, model on a phone.
> The models trained with it so far are *interim*: no head is declared "accepted" by the gates of
> [Evaluation](#4-evaluation-methodology-and-gates). Trained models, the maintainer's registry, the author's
> recordings and the third-party audio corpora are **not** part of this repository.

## Contents

1. [Problem](#1-problem-and-approach)
2. [End-to-end pipeline](#2-end-to-end-pipeline)
3. [Stages](#3-stages)
4. [Evaluation methodology and gates](#4-evaluation-methodology-and-gates)
5. [Artifact store and registry](#5-artifact-store-and-registry)
6. [Running the main steps](#6-running-the-main-steps)
7. [Lessons learned](#7-lessons-learned-and-notable-decisions)

---

## 1. Problem and approach

**Goal.** A hands-free wake-phrase trigger that runs fully on the phone, listens continuously in a foreground
service, and hands over to speech-to-text and the voice agent when it fires.

**Why a personal model rather than an off-the-shelf keyword spotter.** No pre-trained detector exists for this
phrase, and the app is used on the move, so the detector has to cope with loud, varied surroundings and with
whatever microphone path the phone is using.

**What makes it hard**

| Difficulty | Consequence for the pipeline |
|---|---|
| Very few real positive recordings (one speaker, a handful of sessions) | Synthetic positives from several text-to-speech engines and many voices; the model must not overfit to the author's voice |
| A wake word fires thousands of times more often by accident than on purpose | The objective is dominated by **false accepts**: music, speech, clicks, silence, and phrases that merely *sound* like the target ("near-misses") |
| The phone microphone is not a studio microphone | Positives and negatives are rendered into real background recordings at configured levels, then passed through simulated microphone **channels** (equaliser, level curve, Bluetooth voice codecs, packet loss, noise floor) |
| Small data invites leakage | Everything is split by *source group* (voice, recording session, artist, ...) before anything else, and the split is enforced by code rather than by convention |
| An offline score is only useful if it predicts the phone | The phone's detector is re-implemented on the host and checked against scores captured on a real device |

**Base approach: openWakeWord-style frozen frontend + small trained head.** Confirmed in code
(`tool/personal_wake_word/intake/profiles.json`, `prepared_runtime/head_profile.py`,
`prepared_runtime/manifests/classifier.json`):

```mermaid
flowchart LR
    A["16 kHz mono PCM<br/>80 ms steps (1280 samples)"] --> B["Mel model (frozen TFLite)<br/>76 rows x 32 per step"]
    B --> C["Embedding model (frozen TFLite)<br/>96 values per step"]
    C --> D["Window of the newest 25 embeddings<br/>(about 2 s), shape 1 x 25 x 96"]
    D --> E["Trained head<br/>Flatten, Dense 32, LayerNorm, ReLU,<br/>Dense 32, LayerNorm, ReLU, Dense 1"]
    E --> F["sigmoid score"]
    F --> G["wake rule: score >= threshold,<br/>after warmup, outside cooldown"]
```

* The mel and embedding networks are the **pre-trained openWakeWord v0.5.1** models (download links, hashes and
  license in [`BACKBONE_MODELS.md`](../tool/personal_wake_word/BACKBONE_MODELS.md)), pinned by SHA-256 in
  `intake/profiles.json` (every trainer and the intake refuse other bytes). Only the small head (about 80 k
  weights, ~0.3 MB as TFLite) is trained.
* Window count, hidden units, shapes and the error budget of the head are **data** (`classifier.json`), not
  code: a different head variant is a different profile file. The phone reads the window count from the
  classifier's input tensor and refuses anything it cannot run.
* Frontend geometry (hop of 1280 samples, mel layout, history lengths) is configuration read once and validated
  in `prepared_runtime/geometry.py`.
* The upstream models are licensed CC BY-NC-SA 4.0. This is a personal, non-commercial project and the model
  files are deliberately not redistributed here; fetch them as described in
  [BACKBONE_MODELS.md](../tool/personal_wake_word/BACKBONE_MODELS.md).

---

## 2. End-to-end pipeline

```mermaid
flowchart TD
    subgraph SRC["Sources (outside the repository)"]
        P1["Own recordings<br/>(reviewed or machine-labelled)"]
        P2["Synthetic positives<br/>(several TTS engines, many voices)"]
        N1["Public corpora<br/>speech, keyboard, mouse, knock, music"]
        N2["Generated negatives<br/>local TTS speech, near-miss phrases,<br/>digital silence"]
        BG["Real background recordings"]
        CH["Channel measurements<br/>(paired playlist played through a device)"]
    end

    SRC --> INT["Intake and admission<br/>typed metadata, licences, split groups,<br/>phrase-absence, partition registry"]
    INT --> REN["dataset_batch<br/>plan / render / verify<br/>mix into backgrounds, level grid,<br/>channel chains (seeded)"]
    CH -.->|"fitted chain"| REN
    REN --> EXT["Feature extraction<br/>frozen mel + embedding,<br/>per-hop float32 store"]
    EXT --> ISS["Dataset issue<br/>issued index, one dataset digest,<br/>store transfer to trainer"]
    ISS --> TRN["Training on a GPU host<br/>class-balanced sampler, Adam,<br/>checkpoints every epoch, resumable"]
    TRN --> GATE["In-run development gate<br/>wakes per minute on dev-only streams"]
    TRN --> EXP["Head export<br/>frozen, built-in ops only,<br/>Keras vs TFLite parity 1e-5"]
    EXP --> EVAL["Stream scoring on held-out audio<br/>phone detector re-implemented on host"]
    EVAL -->|"pass / fail per set"| REG
    EXP --> STORE[("Artifact store<br/>content-addressed, S3")]
    STORE --> REG["Git registry<br/>release numbers + aliases"]
    REG --> APP["App assets<br/>tool/run_dev.ps1 -WakeModel"]
    APP --> PHONE["On-device runtime<br/>TFLite mel + embedding + head"]
    PHONE -.->|"debug capture of the real stream"| EVAL
```

Every arrow is an **immutable, hash-bound hand-off**: a directory of files plus documents that record the
SHA-256 of what they were made from. A later stage re-checks those bindings instead of trusting the path it was
given.

| Stage | Main code | Output |
|---|---|---|
| Intake / negatives | `tool/personal_wake_word/intake/`, `negative_sources/`, `annotation.py`, `auto_label.py`, `recording_session.py` | validated metadata, partition registry, negative sets |
| Rendering (augmentation + channels) | `tool/dataset_batch/`, `tool/personal_wake_word/channel_measurement/` | rendered set (WAV + plan + manifests) |
| Feature extraction | `tool/personal_wake_word/feature_extraction/`, `hop_layout.py`, `cache_views.py` | feature store |
| Dataset issue | `dataset_issue.py`, `issued_index.py`, `dataset_digest.py`, `store_transfer.py` | issued dataset directory |
| Training | `training.py`, `training_*.py`, `sampler_settings.py`, `guest/` | per-epoch checkpoints, run record |
| Evaluation | `development_gate*.py`, `prepared_runtime/stream_scoring.py`, `failure_report.py` | pass/fail per held-out set |
| Export | `prepared_runtime/head_export.py` and friends | `classifier.tflite` + report |
| Versioning | `tool/artifact_store/` | store versions, registry manifests |
| Shipping | `tool/wake_model_assets.ps1`, `tool/run_dev.ps1` | app assets |

---

## 3. Stages

### 3.1 Intake: positives, labels, and what "admitted" means

*Code:* `tool/personal_wake_word/intake/`, `annotation.py`, `auto_label.py`, `segmentation.py`,
`recording_session.py`, `dataset.py`, `reviewed_positive_corpus.py`

* **Metadata-first admission.** `intake/admission.py` validates a preparation manifest against a partition
  registry and an authority document **before any audio path is resolved** (`python -m
  tool.personal_wake_word.intake metadata-all` opens no audio and says so in its report:
  `"audio_opened": false`). Typed validators (`intake/typed_metadata.py`) accept closed member sets only.
* **Label authority is explicit.** A row says where its label came from. Human-reviewed boundaries,
  machine (ASR) consensus labels and synthetic labels are different authorities; weaker ones may be used for
  training but can never enter an evaluation split.
* **Human review tool.** `annotation.py` serves a loopback-only page (`annotation_ui.html`) with range-seekable
  playback, editable markers and resumable progress. Finishing a review writes an immutable evidence document
  bound to the WAV's SHA-256. Energy-based segmentation (`segmentation.py`) only *proposes* boundaries.
* **Machine labels.** `auto_label.py` runs two unprompted local ASR passes (faster-whisper,
  `requirements-labeling.txt`) and keeps a clip only if they agree and the timing survives conservative checks;
  everything else goes to an exception queue and its surrounding audio is excluded, never reused as a negative.
* **Recording sessions.** `recording_session.py` (`take`, `attach`, `import-wav`, `confirm`, `status`) keeps a
  plan of what must be recorded and which split each recording belongs to.
* **Synthetic positives.** The configured sources are several commercial and local TTS engines and many voices
  (the intake profile and `dataset_batch/cohorts/policy.json` classify them as `tts`/`synthetic`). The
  clip generator itself is **not part of this repository**; the repository consumes its WAV output as a
  *source set* (see [5](#5-artifact-store-and-registry)). The negative-side generator
  (`negative_sources/synthetic_negatives.py`, local Piper voices) is in the repository.
* **Partitions are immutable.** Source sessions and every derived ancestor are assigned to
  `train`/`development`/`final` globally; an exclusively-created *partition lock* prevents changed inputs from
  silently replacing reserved sets, and duplicate audio bytes are rejected.

### 3.2 Negatives: breadth plus near-misses

*Code:* `tool/personal_wake_word/negative_sources/`, `shared_negatives.py`, `shared_negative_corpus.py`

| Negative kind | Source | Notes |
|---|---|---|
| `speech` | Polish read speech (FLEURS), generated speech | split group = speaker/voice |
| `near_miss` | Generated with local TTS from a reviewed text list | 49 near-miss texts in 4 declared families (the word "Spotify" alone, other greetings, phonetic neighbours, other assistants/commands); 62 plain sentences. Each text is `train`, `control` or `heldout`, so *text* generalisation can be measured on unseen voices |
| `keyboard`, `mouse`, `knock_tap` | ESC-50 categories (folds mapped to splits) | clips under the sampling-plus licence are excluded |
| `music` | Free Music Archive, Creative-Commons subsets | split group = artist |
| `digital_silence` | Generated: pure zeros and quiet noise with exact-zero runs | silence is a *negative*; see lessons |
| background-only / room tone | Real recordings | contexts shared by both classes so "quiet" is not a cue |

Design points: every importer pins a source revision/commit and a licence list in
`negative_sources/public_sources.json`; each clip carries licence, split group and a **phrase-absence** attestation
(`negative_sources/negative_records.py`); levels are normalised to configured targets per kind
(`level_normalization.py`); the approved near-miss list carries an approval digest, so editing a text after
approval is a named refusal rather than a silent change.

### 3.3 Rendering: backgrounds, levels, microphone channels

*Code:* `tool/dataset_batch/` (entry: `python -m tool.dataset_batch {plan,render,verify,view,prepare}`)

The renderer turns clean foreground clips into training rows that look like the deployment signal.

```mermaid
flowchart LR
    S["Catalogue of sources<br/>(foregrounds, backgrounds, negative sets)"] --> PL["plan<br/>seeded row list + statistics"]
    PL --> RN["render<br/>foreground placed mid-background<br/>at a grid level"]
    RN --> CHN["channel chain per row<br/>(sampled from a family)"]
    CHN --> VF["verify<br/>re-derive, compare hashes"]
    VF --> PR["prepare<br/>documents for extraction"]
```

* **Plan before render.** `plan` is a pure function of the configuration and the sources. It reports
  counts per kind, background usage, level histograms and the symmetry statistics below, and refuses
  inconsistent configurations before any audio is written. A plan has an identity
  (`plan_identity.py`) that depends on what decides the rows, not on where or how fast they are rendered.
* **Mixing** (`render.py`, `mixing.py`): the foreground is centred in a whole real background recording,
  the background is scaled to a grid level, and one common headroom attenuation is applied. Foreground level
  can also be drawn (`foreground_level.py`).
* **Channel simulation** (`microphone_channel.py`): a channel is an ordered chain from a closed registry of
  deterministic, seeded transforms: `equalizer`, `parametric_equalizer`, `level_curve`, `speech_level_curve`,
  `gate_floor`, `noise_floor`, `band_pass`, `soft_clip`, `spectral_suppression`, `impulse_response`, `peak_limiter`,
  and Bluetooth voice-link effects `msbc_round_trip`, `cvsd_round_trip`, `lc3_round_trip` (LC3 needs a pinned
  `liblc3` shared library and is configuration-gated), plus `packet_loss` with waveform concealment. Every
  parameter is required (no defaults in code); each chain returns a receipt with input/output hashes.
* **Channel families** (`channel_family.py`): parameters can be distributions (`uniform`, `log_uniform`,
  `choice`, `one_of`); one concrete chain is drawn per row from the row seed, so the same plan always yields
  the same audio.
* **Held-out channels and routes** (`channel_holdout.py`): a configuration can keep entire channels or
  recording routes out of training; a guard refuses any training row that would break the rule, and the
  partition registry records the declaration so the intake's ancestry check also refuses it.
* **Shortcut guards.** `zero_run_symmetry.py` and the level statistics compare the two classes per
  (context, channel) cell and *refuse* a plan in which a class carries a cue the other lacks (for example,
  only positives having long runs of exact zeros, or only positives being louder).
* **Measured channels.** `personal_wake_word/channel_measurement/` builds a paired measurement playlist
  (sync sweeps, level ladder, clips), aligns a capture of it, fits equaliser/level/gate/floor parameters, validates
  the fitted simulation on *held-out* clips, and reports a domain-classifier AUC (can a linear model still tell the
  simulated clip from the real capture?). `coverage` checks that a family covers what real devices produce.
* **Crash safety:** sole-writer atomic files, a resumable journal, and `verify` that re-reads and re-hashes a
  finished render (`storage.py`, `runtime.py`). Pins for the Python runtime are in `runtime-lock.json`.

### 3.4 Augmentation of recorded positives

*Code:* `augment.py`, `derived.py`

Beyond channel simulation, a separate bounded, deterministic overlay creates a few *views* of original
recorded positives (`gain`, `offset`, `noise_easier`, `noise_moderate`). Views inherit the weaker authority and
the split of their ancestor, are TRAIN-only, and are bound to a frozen overlay lock.

### 3.5 Feature extraction

*Code:* `tool/personal_wake_word/feature_extraction/`, `hop_layout.py`, `cache_views.py`,
`intake/frontend.py`

* Streaming extraction reproduces the phone's frontend exactly: native 80 ms hops, initial mel rows of ones,
  zero embeddings before the first hop, no padding, no batching.
* **Two backends.** The reference is the frozen TFLite CPU frontend. A faster **GPU embedding backend**
  (CPU mel + LiteRT GPU embedding) exists and is *qualified against the CPU reference* on a sample of records
  within a numerical budget before use (`qualify`, then `extract`). A GPU-built store carries its own backend
  kind in every receipt and can never be relabelled as CPU-built (`feature_origin.py`).
* **Per-hop feature store.** One float32 96-vector per hop is stored; windows are assembled at read time
  (`hop_layout.assemble_window`), so one store serves any window count.
* Feature object identity binds the audio, the extraction profile, the model pins and the backend; selected
  views are read through authenticated catalogues (`cache_views.py`).

### 3.6 Dataset issue and transfer

*Code:* `issued_index.py`, `dataset_issue.py`, `dataset_digest.py`, `store_transfer.py`,
`issued_run_configuration.py`

* `dataset_issue` writes the directory a training run reads: an index of rows (label, split, group, eligible
  window positions), background metadata, locators, and **one `dataset.sha256`** over the whole directory
  (`dataset_digest.py`). Dry run is the default; `--apply` writes.
* `store_transfer` copies the feature store to the training machine and writes documents proving the copy.
  `issued_run_configuration` writes the run configuration that binds the dataset, sampler and gate documents
  (`issue-config`, `run-config`, `seed-configs`, `observe`).

### 3.7 Training

*Code:* `training.py`, `training_config.py`, `training_data.py`, `training_prefetch.py`,
`training_dispatch.py`, `training_checkpoint.py`, `training_resume.py`, `training_run_record.py`,
`sampler_settings.py`, `manifests/training-sampler.json`, `guest/`

* **Model and loss.** The head above, Adam (learning rate and batch size from the sampler settings file),
  `binary_crossentropy` with summed reduction, on a GPU. A run can demand a visible GPU with no CPU fallback
  (`--require-gpu`).
* **Sampler is data.** Each draw first picks a class, then a record uniformly within the class, then an eligible
  window uniformly. The shipped settings (`manifests/training-sampler.json`) are 30 % positive / 70 % negative, with
  per-category negative masses (speech 0.23, near-miss 0.10, music 0.08, background-only 0.05, ...). Draws per
  epoch, batch size, epochs and seeds are in the same file. Draws depend only on seed and epoch, so a resumed
  run draws exactly what an uninterrupted run would have (digests can be regenerated on a host without a GPU).
* **Bounded memory.** Row-at-a-time qualification, a detached-batch prefetch queue with a byte budget, and a
  joined shutdown (`training_prefetch.py`).
* **Observability.** JSONL progress records, per-draw scores and losses per epoch, per-category summaries, an
  optimizer-state file beside every epoch checkpoint, a run record, and a *completion verdict* computed with the
  standard library only (`training_run_completion.py`). A killed run has no run record, and a file under its final
  name is always complete (written via `.partial` + rename).
* **Seeds.** `training_run_sequence.py` runs several seeds one after another and records each outcome; a
  verdict is meant to be read over at least three seeds, because GPU arithmetic is not bit-reproducible.
* **Where it runs.** On a Linux guest with a GPU passed through, inside NVIDIA's TensorFlow container image
  unpacked into a root file system and entered with PRoot (`guest/guest_proot.sh`: address-space cap, file-size
  cap, bound directories only, exit status recorded in a file because PRoot's own status is unreliable for
  signal deaths). The container is pinned in `prepared_runtime/requirements-training.txt`. TensorFlow-dependent
  tests run in the same image on the development host.
* **Private paths.** Every writer refuses a destination that is not Git-ignored, untracked and outside `.git`
  (`prepared_runtime/private_destination.py`); on a tree without Git a caller supplies an explicit stage-directory
  policy (`stage_path_policy.py`).

### 3.8 Export to TFLite

*Code:* `prepared_runtime/head_export.py`, `export_contract.py`, `head_window_selection.py`,
`head_score_distribution.py`

* The checkpoint is read with pickle disabled and a declared-size cap, rebuilt from the head profile, frozen into
  a single fixed-signature function and converted with **built-in operators only** (resource-variable, custom and
  Flex ops are rejected).
* **Parity gate.** Keras and TFLite scores must agree within the profile's `maximum_absolute_score_error`
  (1e-5) on every export window. Because a trained head saturates (sigmoid is exactly 0 or 1 beyond about
  |logit| 16), parity is also checked against a float64 NumPy forward pass of the same weights, and the windows used
  are the **lowest-margin real windows** chosen by `head_window_selection.py`, not typical ones. A report with every
  window saturated is flagged as a weak check.
* **Installability.** Only a head trained with the *accepted* sampler settings (status `owner_accepted`) can be
  exported for the phone; experiment-status checkpoints train and evaluate but are refused at export.
* Outputs are created exclusively; a failed export leaves neither model nor report.

### 3.9 Wake-stream capture (debug builds only)

*Code:* `wake_stream_capture.py`, `capture_score_comparison.py`, `apk_capture_guard.py`, `android/app/src/debug/`

A **debug** build of the app can record the exact PCM that reaches the wake frontend plus the phone's per-step
scores. The host pulls it over `adb` (trusted only after length, format and hash match the sidecar), converts it
to a checked WAV, and `capture_score_comparison` replays the same samples through the host scorer, comparing
step by step. This is how "host score equals phone score" is demonstrated rather than assumed. While a capture
records, its wakes are withheld from the app: a wake would start a command recording, which stops wake listening
and with it the capture. The sidecar still keeps every wake flag and records `"wake_handoff": "withheld"`;
recordings without that field come from builds in which a wake ended the capture. The capture code
exists only in the debug source set; `apk_capture_guard.py` scans a release APK for its markers, and has a
positive-control mode so that a guard gone blind (renamed class) is noticed.

### 3.10 From model to the phone

*Code:* `tool/wake_model_assets.ps1`, `tool/run_dev.ps1`, `assets/models/README.md`, Android
`OpenWakeWordChannel.kt`, `PersonalWakeWordConfiguration.kt`, Dart `lib/voice/personal_wake_word*.dart`

```mermaid
sequenceDiagram
    participant Dev as run_dev.ps1 -WakeModel
    participant Reg as Git registry
    participant Store as Artifact store
    participant Assets as assets/models/personal/promoted
    participant App as App (Android)
    Dev->>Reg: resolve "model@release-or-alias"
    Dev->>Store: pull model package by content id
    Store-->>Dev: files, each checked against its recorded sha256
    Dev->>Assets: copy mel, embedding, classifier + runtime manifest (modelVersion = release)
    Dev->>App: flutter build/run with the manifest's asset key as a --dart-define
    App->>App: validate manifest and asset paths natively, load three TFLite interpreters
```

* The **runtime manifest** (`personal-wake-word-runtime`, version 2) names the three model files and holds
  `modelVersion`, `threshold`, `warmupSteps` and `cooldownSamples`. The app validates it natively: asset paths must
  lie under `assets/models/personal/`; a malformed manifest or a classifier whose input tensor is not
  `[1,N,96]` with `1 <= N <= 120` is refused.
* **Warmup** is at least the window count plus eight hops (33 steps for 25 windows), because earlier steps see a
  history seeded with constants rather than audio.
* **Cooldown** is counted in samples, not wall-clock time (16000 samples = 1 s by default).
* The detector runs the three TFLite interpreters on one thread. Without a valid manifest and model files the app
  stays **tap-to-talk only**; there is no fallback detector.
* What happens *after* a wake (speech recognition, agent, Spotify control) is in
  [ARCHITECTURE.md](ARCHITECTURE.md).

---

## 4. Evaluation methodology and gates

There are three layers; only the last decides whether a model is accepted.

### 4.1 Threshold selection (`contract.choose_threshold`)

On development scores: choose the threshold that **minimises false accepts first**, then maximises recall,
then takes the lowest such threshold. The "zero false accept" candidate is the next representable float32 above
the largest negative score. A threshold above 1.0 means "detector disabled" and is never reported as success.

### 4.2 In-run development gate (`development_gate.py`)

After chosen epochs of a training run the head being trained is scored on stored windows of **development-only**
rows, one stream per row, using the phone's wake rule (threshold, warmup steps, cooldown samples). Two set kinds:

| Set kind | Metric | Gate field |
|---|---|---|
| `non_phrase` | wakes **per minute** of audio | `maximum_wakes_per_minute` |
| `positive` | share of rows that wake inside their detection region (recall), plus recall on a fixed threshold grid | `minimum_recall` |

The gate **reports**; it never stops a run, picks a threshold, or accepts a model. A separate command
(`development_gate_checkpoint.py`) runs the same gate on a saved checkpoint, and `dev_evaluation.py` scores a
reserved negative development cohort inference-only.

### 4.3 Held-out stream scoring: the acceptance measurement (`prepared_runtime/stream_scoring.py`)

The phone's detector is restated on the host, step by step: 1280-sample steps, mel on the newest 1760 samples,
embedding on the newest 76 mel rows, head on the newest N embeddings, then the wake rule, with the *exact
`.tflite` files and manifest values the app bundles* run by LiteRT on CPU. Each file is scored at several start
offsets inside one step so the step grid falls differently on the audio.

* Short held-out clips are laid into **streams with real room-recording context** around them
  (`stream_evaluation_inputs.py`), so a clip is scored after warmup in a realistic history, not from seeded values.
* A **non-phrase set passes only with zero wakes after warmup** (`wakes_after_warmup == 0`), across every offset.
* A **positive set passes only if the lowest per-offset detection rate meets its `minimum_detection_rate`.**
* Reports are per set and per microphone channel, with several heads side by side on identical streams.
* `failure_report.py` and `row_catalogue.py` explain *why* a head woke: which region (clip, gap after, context),
  at what logit, and whether training had seen similar rows.

A host-replay policy (`evaluation.py`) additionally counts **false activations per listening hour**, duplicate
callbacks, misses and phrase-end latency. It explicitly states `device_callback_parity_verified: false`: the host
policy is not claimed to equal the phone's microphone stop/re-arm behaviour.

### 4.4 What the registry records

The registry manifest of each promoted model stores its result on every held-out non-phrase set: passed or failed,
and the number of wakes after warmup. The gate reports each set on its own: a head that stays silent on noise but
wakes on speech fails, instead of having the failure averaged away. That is why a weak gate that cannot fail would
be worse than none.

### 4.5 Diagnostic: does the frozen embedding keep the onset?

**Question.** "Hey Spotify" differs from "Say Spotify", "Pause Spotify" or "Hello Spotify" mainly in a short onset.
If the frozen openWakeWord embedding kept too little of it, no head trained on those embeddings could tell the phrases
apart.

**Probe.** Four small heads were trained on the same training windows, three on the 25 x 96 embedding window and, for
comparison, one CNN on the mel features. The figure is the share of quiet near-miss clips (clean and room tone) of the
development set that wake a head, at the threshold that gives recall 0.95 on the quiet positive clips; each is the
mean of 3 seeds.

| Probe head | Input | Quiet near-miss clips that wake it |
|---|---|---|
| Dense (the head shape of section 1) | embeddings | 9.8 % |
| MLP (1024, 1024, 512) | embeddings | 10.3 % |
| GRU (2 layers of 192) | embeddings | 2.1 % |
| Depthwise-separable CNN | mel | 28.7 % |

**Verdict: mixed.** The embedding is not shown to be the bottleneck: every head on embeddings separates the near-miss
windows it was trained on, and each of them wakes on fewer quiet near-misses than the mel CNN. The result is not a
clear problem with the data either, which would have shown as high shares with both inputs.

**Limits.**

* The figures come from a development set, not from the acceptance measurement of [4.3](#43-held-out-stream-scoring-the-acceptance-measurement-prepared_runtimestream_scoringpy),
  and each threshold is chosen on the clips it is read on.
* The mel arm is weak evidence about mel inputs. The CNN fits its training data and fails on the development set mainly
  by missing voices it never heard; a gap in level floor between those clips and the training audio was suspected,
  measured and ruled out as the cause. One small CNN scored on three positive voices does not bound what a mel input
  can do.
* The GRU's lead over the dense head (7.7 points) is under 8 points, the margin fixed before the run as too small to
  count as a difference, so the probe does not show that a GRU head is better.
* No probe head, the GRU included, meets the development gate's requirement for each channel family at any threshold:
  none gives both the required recall and at most 5 % of the near-miss control clips waking the head.
* The probe is a diagnostic. None of its models ships.

---

## 5. Artifact store and registry

*Code:* `tool/artifact_store/`; *registry:* the directory named by `registry_directory` in the store configuration

**What and why.** Datasets, feature stores and models are too large for Git and are expensive to recreate.
The artifact store keeps them as **versions** with an explicit lineage, in an S3-compatible bucket, so a result can
be traced to the exact data and code that produced it and a training machine can pull exactly that.

```mermaid
flowchart LR
    SS["source-set<br/>(clip sets)"] --> RS["rendered-set<br/>(dataset_batch output)"]
    RS --> FS["feature-store"]
    FS --> DS["dataset<br/>(issued directory)"]
    DS --> MD["model<br/>(exported package)"]
    EV["eval-set<br/>(held-out clips + evaluation.json)"] -. "compare" .-> MD
```

* **Content-addressed objects** (`objects.py`): a file is stored once per SHA-256 under
  `objects/sha256/<xx>/<digest>`; uploads are conditional (`put_if_absent`), downloads are written to a
  `.partial` file and renamed only after the hash verifies. Identical bytes in two versions are one object.
* **Identity is computed, not named** (`identity.py`): the digest of a version is the SHA-256 of a canonical JSON
  encoding of what defines it. A model's identity is its TFLite file, checkpoint, both frontend files and the three
  runtime values (threshold, warmup, cooldown): change any one and it is another version. The content id
  (for example `model-0123abcd`) is a short prefix of the digest. Inputs are recorded in each manifest, so `lineage <ref>` walks
  a model back to its source sets.
* **Resumable, receipt-bearing transfer** (`transfer.py`): a push uploads missing objects and writes the manifest
  *last*; a pull checks free space first, verifies every file, and writes a receipt that says `completed` only
  when all files are verified.
* **Registry** (one `<content id>.json` manifest per promoted version in the registry directory): release numbers
  (`1.1.0`), aliases, inputs and the metric summary live **in Git**, so a checkout names exactly which model it
  means (`model@1.1.0`, `model@<alias>`). `promote` writes them; model binaries never do.
* **Comparison.** `compare <model>... --eval <eval-set>` pulls versions and runs the stream scorer, then stores the
  report as a comparison.
* **Garbage collection.** `gc` removes only derived intermediates (rendered sets, feature stores) that no
  promoted version was made from, refuses to run on an unreadable registry, and must not race a push.
* **Credentials** come from the environment (`ARTIFACT_STORE_ACCESS_KEY_ID`,
  `ARTIFACT_STORE_SECRET_ACCESS_KEY`) or a mode-600 credentials file; code supplies no fallback. The training
  machine uses a separate identity that can read both buckets but write only models.
* **Running a store.** Any S3-compatible server with conditional writes and the two buckets serves; the test suite
  starts a disposable SeaweedFS container with Testcontainers (`tool/artifact_store/tests/store_support.py` shows
  the image, the buckets and the identities it configures).
  *Prerequisites:* an S3 endpoint with the two buckets, its credentials, and the endpoint and bucket names in
  `tool/artifact_store/config.local.json` (a copy of the tracked `config.example.json`).

---

## 6. Running the main steps

Prerequisites are named, never valued. Python 3.12 with NumPy, SciPy and jsonschema is the baseline; install
what each command needs (see [DEVELOPMENT.md](DEVELOPMENT.md)). All commands run from the repository root and
were checked to exist (`--help`); a full real run needs private data that is not in this repository.

| Step | Command | Needs |
|---|---|---|
| Check the near-miss text list | `python -B -m tool.personal_wake_word.negative_sources.synthetic_negatives check-texts` | nothing |
| Generate negatives (speech, silence) | `... synthetic_negatives {speech,silence,verify,restrict} --output DIR --profile ID` | Piper runtime and voice models (speech) |
| Import public negatives | `python -B -m tool.personal_wake_word.negative_sources.public_import import SOURCE --configuration F --destination DIR --repository .` / `check --destination DIR` | network, disk |
| Plan, render, verify a dataset | `python -B -m tool.dataset_batch {plan,render,verify,view,prepare} --config RUN.json --report OUT.json` | source catalogue, PyAV, SciPy; `LC3_LIBRARY` for LC3 chains |
| Measure a channel | `python -B -m tool.personal_wake_word.channel_measurement {report,coverage}` | a played and recorded measurement playlist |
| Qualify / extract features | `python -B -m tool.personal_wake_word.feature_extraction {qualify,extract,extract-development} --backend GPU.json ...` | GPU, LiteRT, the two pinned frontend models |
| Issue a dataset | `python -B -m tool.personal_wake_word.issued_run_configuration {issue-config,run-config,seed-configs,observe}`, `python -B -m tool.personal_wake_word.dataset_issue --config F [--apply]`, `store_transfer --config F [--apply]` | extracted store |
| Train | `python -B -m tool.personal_wake_word.training {plan,qualify-start,prepare-cache,train,...} --config RUN.json`; seeds via `training_run_sequence` | GPU, TensorFlow container (see 3.7) |
| Export a head | `python -B -m tool.personal_wake_word.prepared_runtime.head_export --profile P --checkpoint C --windows W --output-dir DIR` | TensorFlow |
| Score held-out streams | `python -B -m tool.personal_wake_word.prepared_runtime.stream_scoring --evaluation E.json --output-dir DIR` | LiteRT (`ai_edge_litert`) |
| Version / pull models | `python -m tool.artifact_store {status,push,pull,list,show,lineage,compare,promote,withdraw,gc}` | store endpoint, `ARTIFACT_STORE_ACCESS_KEY_ID`, `ARTIFACT_STORE_SECRET_ACCESS_KEY` |
| Build the app with a promoted model | `.\tool\run_dev.ps1 -WakeModel <release or alias> ...` | store access, Flutter/Android toolchain, plus the app's API-key defines (`ELEVENLABS_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, `SPOTIFY_CLIENT_ID`) read from Doppler (see [DEVELOPMENT.md](DEVELOPMENT.md) section 3.2). Without Doppler, copy the pulled model files and manifest to `assets/models/personal/`, add `"modelVersion": "<MAJOR.MINOR.PATCH>"` to the copied manifest (the app refuses a manifest without it), and build with plain `flutter`, passing the manifest path as `PERSONAL_WAKE_WORD_CONFIG_ASSET` |
| Debug capture from a phone | `python -B -m tool.personal_wake_word.wake_stream_capture {request,pull}` | debuggable app build, `adb` |
| Guard a release APK | `python -B -m tool.personal_wake_word.apk_capture_guard app-release.apk` | the APK |

Tests that need no private data, for example
`python -B -m unittest tool.personal_wake_word.tests.test_stream_scoring` (87 tests, 3 skipped without LiteRT),
`python -B -m pytest tool/dataset_batch` (the full suite expects a pinned LC3 library; the selection tests were run while writing this document), and `python -B -m pytest tool/artifact_store` (needs Docker). The
TensorFlow-dependent modules run in the NVIDIA TensorFlow container on CPU. The complete matrix is in
[DEVELOPMENT.md](DEVELOPMENT.md).

---

## 7. Lessons learned and notable decisions

1. **Fail closed, with named reasons.** Documents have closed member sets, no defaults in code, and every
   rejection is a stable reason string (`ContractError("head_export_first_layer_shape")`,
   `refused: <name>: ...` in the artifact store). Tests assert reasons, so a refusal that silently becomes a
   different refusal is caught. (`intake/typed_metadata.py`, `artifact_store/refusal.py`)
2. **Make the split a property of the data, not of the habit.** Source groups (voice, session, artist, fold) are
   registered once; training rows list their ancestors; the intake refuses a training row whose lineage touches a
   development/final identity, and a configuration can hold out whole channels and routes.
   (`partition_registry.py`, `channel_holdout.py`, `split_group_report.py`)
3. **Don't let the classes differ by artefact.** An early on-device head woke on clicks and quiet rooms: its
   positives had been padded with long runs of exact digital zeros while its negatives were loud ambience, so
   "silence" had become a feature of the positive class. The fix was structural: shared quiet contexts in both
   classes, digital silence as an explicit *negative*, and a renderer that refuses plans whose classes differ in
   zero-run, floor or level statistics. (`zero_run_symmetry.py`, `negative_sources/digital_silence.py`)
4. **A gate that can fail.** The development gate reports but cannot accept. Acceptance requires zero wakes on
   held-out non-phrase streams and a minimum detection rate on positives, scored by the phone's own arithmetic.
   The registry stores failing results next to passing ones rather than hiding them.
5. **Re-implement the deployment detector and prove it against the device.** The host scorer restates the Android
   detector; a debug-only capture records the phone's own scores so the two can be compared step by step; and a
   release-APK guard (with a positive control) ensures the capture code never ships.
6. **Sigmoid saturation hides export bugs.** Scores of exactly 0 or 1 make Keras-versus-TFLite parity trivially
   true. Export therefore checks logits against a float64 reference and picks the lowest-margin real windows.
7. **Content-addressed, computed identities.** A model version is a hash of its model, checkpoint, frontends and
   runtime values; a dataset has one directory digest; pulls verify every file and write receipts. Re-running a stage
   cannot silently produce a "same-named" different artefact. Hashes of a program's own outputs are computed at run
   time, not pinned in files.
8. **Configuration is only what someone sets differently.** The classifier variant (`classifier.json`), sampler
   masses, channel-family ranges and negative levels are data the maintainer tunes; internal limits, schema names
   and protocol constants are code. A guard test keeps the list of tracked JSON files classified.
   Reproducibility follows the same logic: draws depend on seed and epoch only, GPU nondeterminism is accepted and
   handled by judging runs over several seeds.

### Known limits (not hidden)

* No head is accepted; the promoted ones are interim. Training data volume and the synthetic-to-real gap are open
  problems.
* The cloud-TTS positive generator is outside this repository; the repository only consumes its output.
* The GPU feature-extraction backend, LC3 channel simulation and the channel-measurement fit are
  **experimental**: each is qualified or validated by its own check but none has a device-level acceptance result.
* Host replay is not a proof of device microphone behaviour (stop/re-arm, latency); only the debug capture
  comparison narrows that gap.
