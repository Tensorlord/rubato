# Dataset renderer

Renders positives into continuous real background at configured levels and prepares the audio of a dataset without
running a model or admitting anything to TRAIN. The convention (context rule, background pool, level grid, record fields,
refusals) is described in the module docstrings; JSON files are
classified in [CONFIGURATION_FILES.md](CONFIGURATION_FILES.md).

```powershell
python -m tool.dataset_batch plan   --config <absolute-run.json> --report <fresh-plan-report.json>
python -m tool.dataset_batch render --config <absolute-run.json> --report <fresh-render-report.json>
python -m tool.dataset_batch verify --config <absolute-run.json> --report <fresh-verify-report.json>
python -m tool.dataset_batch view   --config <absolute-run.json> --profile <groups.json> --report <fresh-view.json>
python -m tool.dataset_batch prepare --config <absolute-run.json> --settings <extraction-settings.json> --destination <new-directory> --report <fresh-prepare.json>
```

Run from the repository root under the Python and package versions of `runtime-lock.json`. The run configuration
(`runtime.schema.json`) supplies absolute paths for the output root, the source configuration, the selection profile and the
intake profiles (`input_profile`), the background level grid, the format recipe, bounded workers and the free-space
floor. The output root must be a fresh directory reserved to one writer. An optional `foreground_level` has the mix draw
the level of every phrase and other foreground sound.

A configuration with `extends` (a base root, an optional ledger and a canary) renders only the clips the base lacks, under
the rules the base was made under, and refuses a change that would touch a row of the base (`extension.py` lists the
refusals). Its canary plans and renders a sample of the base's rows and compares them with the ledger, so `plan` needs
the render's runtime.
`python -m tool.dataset_batch ledger --config <run.json of the base> --destination <new-file> --report <fresh-report.json>
--plan-report <report of the base's plan>` derives the row ledger of a set rendered whole, so it can be a base (without
`--plan-report` the ledger knows only the backgrounds the base's rows used); `verify --recheck-base-files` also hashes the
base's audio.
`prepare` of such a configuration (with `extends.base_registry`, the registry of the base's prepared dataset) composes the manifest of
the base's parts and the new part, the registry (the base's entries kept as they are) and the assets, and selects the new records
only for the extraction (`feature_extraction extract --extends`); `extension_composition.py` describes the composition.

Tests: `python -m pytest tool/dataset_batch`.

The render and verify reports hold `timing`, the mix time per row and the time per transform kind; `verify` times one thread.
