"""Public typed TRAIN planning and separately authorized start boundary."""

import argparse
from contextlib import closing
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .intake.profile import digest, require, validate_models
from .training_checkpoint import write_epoch_checkpoint
from .training_config import load_start_plan, read_binding, verify_run_inputs
from .training_optimizer_state import (STATE_CHECKPOINT_MULTIPLE, capture_variables, optimizer_state_name,
                                       state_bytes)
from .training_resume import admit_resume, restore_run, sampler_schedule_digest
from .training_dispatch import TRAINING_DEVICE, placed_on_training_device
from .training_observation import DrawScoreRecorder, draw_scores_maximum_bytes
from .training_run_record import RunRecord, frontend_summary, package_file_digests, source_summary
from .document_kinds import (CACHE_PROGRESS, CACHE_PROGRESS_OUTPUT, FIT_RESERVATION,
                             PERSONAL_UNACCEPTED_CHECKPOINT, ISSUED_TRAINING_CONFIG,
                             TRAINING_START_QUALIFICATION, schema_value)
from .development_gate import IN_RUN_SCORER, RESULT_FILE_TEMPLATE, SCORES_FILE_TEMPLATE, result_payload
from .training_progress import ExtractionStages, ProgressReporter, report_row_digest, scalar_counters


_REPORT_FILENAME = "start-result.json"


def _open_development_gate(plan, config):
    """Admit the optional gate before any update; its sets must not hold a TRAIN row."""
    from .development_gate import load_gate
    gate = load_gate(config["development_gate"], run_epochs=config["schedule"]["epochs"],
                     metadata_bytes=config["limits"]["metadata_bytes"],
                     input_shape=plan.head.input_shape,
                     maximum_array_bytes=config["limits"]["maximum_selected_file_bytes"])
    gate.require_disjoint_from(plan.admitted_rows)
    gate.require_arrays_authentic()
    return gate


def _head_scorer(tf, model):
    """Scores of the head being trained, on the training device, without touching its weights."""
    from .development_gate import SCORING_BATCH_WINDOWS

    def score(windows):
        parts = []
        for start in range(0, len(windows), SCORING_BATCH_WINDOWS):
            with tf.device(TRAINING_DEVICE):
                scores = model(tf.constant(windows[start:start + SCORING_BATCH_WINDOWS]), training=False)
            parts.append(np.asarray(scores.numpy()).reshape(-1))
        return np.concatenate(parts)
    return score


def plan_start(config_path):
    return load_start_plan(config_path).report


def prepare_cache_metadata(action, config_path, output_path, *, progress_reporter=None):
    """Publish a catalog or selected view without configuring a TRAIN runtime."""
    plan = load_start_plan(config_path, progress_observer=(
        lambda files, byte_count, seconds: progress_reporter.digest(
            files=files, bytes=byte_count, seconds=seconds)
    ) if progress_reporter is not None else None)
    require(output_path is not None, "start_metadata_output")
    if action == "create-cache-view":
        require("catalog" in plan.config["storage"], "start_catalog_required")
        from .cache_views import create_cache_view
        return create_cache_view(plan, plan.config["storage"]["catalog"], output_path,
                                 progress_reporter=progress_reporter)
    if action == "seal-feature-store":
        from .cache_views import seal_feature_store
        return seal_feature_store(plan, output_path, progress_reporter=progress_reporter)
    require(action == "create-cache-view", "start_metadata_action")


def _weights_sha256(model):
    return digest([{"shape": list(array.shape), "dtype": str(array.dtype),
                    "sha256": hashlib.sha256(array.tobytes()).hexdigest()}
                   for array in model.get_weights()])


def _configure_frontend(plan):
    # Neither planning nor failed metadata admission imports the heavy runtime.
    import tensorflow as tf
    from .prepared_runtime import train as backend
    from .prepared_runtime.runtime_identity import frontend_identity

    config = plan.config["runtime"]
    identity = frontend_identity(tf.keras)
    require(tf.__version__ == config["tensorflow_version"]
            and identity["keras"] == config["effective_keras_version"]
            and backend.tf is tf, "start_runtime_drift")
    return tf, backend, identity


def _configure_backend(plan):
    tf, backend, identity = _configure_frontend(plan)
    config = plan.config["runtime"]
    tf.config.set_soft_device_placement(config["soft_device_placement"])
    tf.config.experimental.set_synchronous_execution(config["synchronous_execution"])
    devices = tf.config.list_physical_devices("GPU")
    require(len(devices) == config["expected_gpu_count"], "start_gpu_count")
    for device in devices:
        require(list(tf.config.experimental.get_device_details(device)["compute_capability"])
                == config["compute_capability"], "start_gpu_architecture")
        tf.config.experimental.set_memory_growth(device, config["memory_growth"])
    require(tf.config.get_soft_device_placement() is False, "start_soft_placement")
    return tf, backend, identity


def _gpu_model(plan, tf, backend):
    with tf.device(TRAINING_DEVICE):
        model = backend.build_classifier(head_profile=plan.head)
    require(getattr(model, "optimizer", None) is None, "start_optimizer_forbidden")
    require(all(placed_on_training_device(variable.handle.device) for variable in model.weights),
            "start_variable_placement")
    return model


def _forward(plan, tf, model, features):
    device = TRAINING_DEVICE
    with tf.device(device):
        tensor = tf.constant(features)
        scores = model(tensor, training=False)
    require(placed_on_training_device(tensor.device) and placed_on_training_device(scores.device),
            "start_tensor_placement")
    values = scores.numpy()
    require(values.shape == (len(features), plan.head.output_shape[-1])
            and values.dtype == np.dtype(plan.head.document["dtype"])
            and np.isfinite(values).all() and np.any(values != 0)
            and np.all((values >= 0) & (values <= 1)), "start_forward_tensor")
    return {"input_shape": list(tensor.shape), "input_device": tensor.device,
            "output_shape": list(values.shape), "output_device": scores.device,
            "output_dtype": str(values.dtype), "finite": True, "nonzero": True,
            "output_sha256": hashlib.sha256(values.tobytes()).hexdigest()}, values


def _qualify_start(plan, tf, backend, assets, runtime_identity):
    """Execute the real start batch source, without constructing an optimizer."""
    from .head_qualification import fixture_values, precise_inference
    from .training_data import training_batches

    config = plan.config
    fixture = read_binding(config["runtime"]["analytic_fixture"], config["limits"]["metadata_bytes"])
    require(fixture["purpose"] == plan.head.document["artifact_purpose"], "start_analytic_purpose")
    model = _gpu_model(plan, tf, backend)
    before = _weights_sha256(model)
    passes = []
    extraction_passes = []
    forward_evidence = []
    with precise_inference(tf, config["runtime"]):
        for _ in range(config["runtime"]["qualification_repeats"]):
            observations = []
            trace = {"extracted_rows": [], "cached_rows": []}
            with closing(training_batches(plan, assets, tf.__version__, trace=trace)) as batches:
                for source in batches:
                    forward, values = _forward(plan, tf, model, source.batch.features)
                    observations.append({"row_id": source.row_id, "emitted_ends": list(source.emitted_ends),
                                     "feature_sha256": source.feature_sha256,
                                     "receipt_sha256": source.receipt_sha256,
                                     "identity": source.batch.identity,
                                     "labels_sha256": hashlib.sha256(source.batch.labels.tobytes()).hexdigest(),
                                     "weights_sha256": hashlib.sha256(source.batch.weights.tobytes()).hexdigest(),
                                     "groups_sha256": digest(source.batch.groups),
                                     "weight_mass": float(np.sum(source.batch.weights, dtype=np.float64)),
                                         "output_sha256": forward["output_sha256"]})
                    if not forward_evidence:
                        forward_evidence.append(forward)
            require(len(observations) == plan.report["batches_per_epoch"], "start_batch_coverage")
            passes.append(observations)
            extraction_passes.append(trace)
        require(all(observations == passes[0] for observations in passes[1:]),
                "start_recomputation_drift")
        if config["storage"]["mode"] == "row_cache":
            require(all(not trace["extracted_rows"] for trace in extraction_passes[1:])
                    and all(trace["cached_rows"] == config["selected_ids"] for trace in extraction_passes),
                    "start_cache_reextraction")
        else:
            require(all(trace["extracted_rows"] == config["selected_ids"] for trace in extraction_passes),
                    "start_uncached_recomputation")
        require(_weights_sha256(model) == before and getattr(model, "optimizer", None) is None,
                "start_model_mutation")
        # Named analytic weights provide an independent routing oracle on this
        # public start path. They are separate from the untouched initialized head.
        arrays, features = fixture_values(plan.head, fixture)
        analytic = _gpu_model(plan, tf, backend)
        analytic.set_weights(arrays)
        analytic_before = _weights_sha256(analytic)
        analytic_forward, scores = _forward(plan, tf, analytic, features)
        expected = np.asarray([row["expected_score"] for row in fixture["samples"]])
        require(np.allclose(scores.reshape(-1), expected,
                            atol=fixture["expected"]["absolute_score_tolerance"],
                            rtol=fixture["expected"]["relative_score_tolerance"]), "start_analytic_scores")
        require(_weights_sha256(analytic) == analytic_before
                and getattr(analytic, "optimizer", None) is None, "start_analytic_mutation")
    return {"schema": schema_value(TRAINING_START_QUALIFICATION), "purpose": config["purpose"],
            "fit_executed": False, "optimizer_constructed": False,
            "optimizer_iterations_before": None, "optimizer_iterations_after": None,
            "optimizer_updates": 0, "optimizer_iteration_evidence": "optimizer_absent_on_both_uncompiled_models",
            "weights_before_sha256": before, "weights_after_sha256": _weights_sha256(model),
            "weights_changed": False, "personal_model_accepted": False, "accuracy_evidence": False,
            "model_variable_devices": [variable.handle.device for variable in model.weights],
            "runtime": runtime_identity, "actual_tensorflow_version": tf.__version__,
            "soft_device_placement": tf.config.get_soft_device_placement(),
            "dataset_sha256": config["dataset"]["sha256"],
            "profile_sha256": plan.profile.fingerprint,
            "classifier_profile_sha256": plan.head.classifier_profile_sha256,
            "selection_sha256": plan.preparation.manifest_sha256,
            "registry_sha256": plan.preparation.registry_sha256,
            "authority_sha256": plan.preparation.authority_sha256,
            "storage_mode": config["storage"]["mode"],
            "qualified_records": len(plan.rows), "qualified_windows": plan.report["eligible_windows"],
            "repeats": len(passes), "deterministic_repeated_batches": True,
            "extraction_passes": extraction_passes,
            "batch_receipts": passes[0], "actual_forward": forward_evidence,
            "analytic_forward": analytic_forward,
            "analytic_max_absolute_error": float(np.max(np.abs(scores.reshape(-1) - expected))),
            "analytic_weights_unchanged": True, "protection": config["protection"],
            "producer_train_admitted": False, "evaluation_eligible": False}


def _checkpoint_metadata(plan, *, epoch, optimizer_updates):
    """Members of a checkpoint after `epoch` finished epochs; `final` marks the last epoch of the schedule."""
    config = plan.config
    draw = config["sampler"].get("draw")
    return {"schema": schema_value(PERSONAL_UNACCEPTED_CHECKPOINT), "purpose": "personal_training_unaccepted",
            "dataset_sha256": config["dataset"]["sha256"],
            "classifier_profile_sha256": plan.head.classifier_profile_sha256,
            "optimizer_updates": optimizer_updates,
            "epoch": epoch, "final": epoch == config["schedule"]["epochs"],
            "seed": None if draw is None else draw["seed"],
            "sampler_schedule_sha256": sampler_schedule_digest(config),
            "sampler_status": config["sampler"]["status"],
            "personal_model_accepted": False, "evaluation_eligible": False}


def _publish_checkpoint(plan, model, optimizer, epoch):
    arrays = model.get_weights()
    require(all(np.isfinite(array).all() for array in arrays), "start_trained_weights_nonfinite")
    config = plan.config
    metadata = _checkpoint_metadata(plan, epoch=epoch, optimizer_updates=int(optimizer.iterations.numpy()))
    values = capture_variables(optimizer)

    def optimizer_state(checkpoint_sha256):
        return optimizer_state_name(epoch), state_bytes(
            values, epoch=epoch, optimizer_updates=metadata["optimizer_updates"],
            checkpoint_sha256=checkpoint_sha256, cohort_sha256=config["training_identity"]["cohort_sha256"],
            intake_profile_sha256=config["intake"]["profile_sha256"])

    checkpoint_sha256 = write_epoch_checkpoint(config["paths"]["output"], metadata, arrays,
                                               companion=optimizer_state)
    return metadata, checkpoint_sha256


def _train(plan, tf, backend, assets, progress_reporter=None, run_record=None):
    """Future authorized TRAIN-only updates; no threshold or acceptance claims.

    `run_record` (a `RunRecord`) collects the epochs' members for `run_start`, which writes the record.
    """
    progress_reporter = progress_reporter or ProgressReporter()
    run_record = run_record or RunRecord(plan)
    from .training_data import PersonalTrainingSource, file_sha256
    from .training_dispatch import (TrainingBatchDispatcher, compile_training_model,
                                        training_dispatch_policy)

    config = plan.config
    require(config["purpose"] == "personal_training" and config["fit_authorized"] is True,
            "start_fit_not_authorized")
    dispatch_policy = training_dispatch_policy(
        config, dtype=plan.head.document['dtype'], label_dtype=plan.head.document['label_dtype'])
    prefetched = 'training_prefetch' in config
    issued_index = config.get('schema') == schema_value(ISSUED_TRAINING_CONFIG)
    # Only the issued run configuration carries `draw_scores` and `training_identity`, which every epoch's records
    # need; the training-start schema is closed and has neither. Refused here, before the fit reservation is taken.
    require(issued_index, "start_train_issued_index_required")
    if prefetched:
        from .training_prefetch import PrefetchedTrainingSource, validate_prefetch_policy
        prefetch_policy = validate_prefetch_policy(config['training_prefetch'])
        require(issued_index, 'start_prefetch_issued_index_required')
        require(prefetch_policy['maximum_outstanding_batches'] >= dispatch_policy['group_batches']
                and prefetch_policy['maximum_outstanding_bytes'] >= (
                    dispatch_policy['group_batches'] * prefetch_policy['maximum_batch_bytes']),
                'start_prefetch_dispatch_capacity')
    if dispatch_policy['mode'] == 'compiled_group':
        require(issued_index, 'start_dispatch_issued_index_required')
    gate = None
    if "development_gate" in config:
        require(issued_index, "start_gate_issued_index_required")
        gate = _open_development_gate(plan, config)
    if issued_index:
        # The head is observed in this runtime before any update; no declaration
        # or earlier capsule can stand in for it.
        from .training_input import observe_head_input, verify_training_head
        from .prepared_runtime.runtime_identity import frontend_identity
        observation = observe_head_input(plan, tf, backend, frontend_identity(tf.keras))
        verify_training_head(plan, observation)
    # Raw starts retain physical WAV custody. An authenticated selected view
    # binds the stored PCM provenance and tensor bytes without needing media.
    if "view" not in config["storage"]:
        for asset in assets.values():
            require(file_sha256(asset["path"]) == asset["sha256"], "start_asset_drift")
    verify_run_inputs(plan)
    # Refused before the fit reservation is taken, so a refused resume can be corrected and issued again.
    resume = admit_resume(plan)
    schedule = config["schedule"]
    tensorflow_version = tf.__version__
    source_context = (PrefetchedTrainingSource(
        lambda: PersonalTrainingSource(plan, tensorflow_version), policy=prefetch_policy,
        validates_before_dispatch=True)
        if prefetched else PersonalTrainingSource(plan, tensorflow_version))
    with source_context as source:
        with Path(config["paths"]["fit_reservation"]).open("x", encoding="utf-8") as stream:
            json.dump({"schema": schema_value(FIT_RESERVATION), "dataset_sha256": config["dataset"]["sha256"]}, stream)
        model = _gpu_model(plan, tf, backend)
        optimizer = compile_training_model(model, tf, schedule=schedule, device=TRAINING_DEVICE)
        if resume is not None:
            restore_run(model, optimizer, resume)
        # Dataset.from_tensors inside train_on_batch has a CPU-only kernel.
        # Leave source iteration and the Keras adapter outside the GPU scope;
        # make_train_function still delegates to the GPU-scoped unwrapped step.
        dispatcher = TrainingBatchDispatcher(
            model, tf, policy=dispatch_policy, input_shape=plan.head.input_shape,
            dtype=plan.head.document['dtype'], label_dtype=plan.head.document['label_dtype'])
        batches_per_epoch = plan.report["batches_per_epoch"]
        recorder = DrawScoreRecorder(plan.report["row_plans"], threshold=config["draw_scores"]["threshold"])
        run_record.begin_run(resume=resume, row_order_sha256=recorder.row_order_sha256)

        def observe_draws(draws, scores):
            recorder.observe(draws, scores)
            run_record.observe_draws(draws)

        progress_reporter.start_heartbeats(updates_total=schedule["epochs"] * batches_per_epoch)
        # The update budget counts the restored updates; batches and reader time count this run's own.
        updates_done = 0 if resume is None else resume.updates
        cumulative_batches = 0
        cumulative_reader_seconds = 0.0
        # Epoch numbers are absolute: epoch e draws from SeedSequence([seed, e]), whatever run reaches it.
        for epoch in range(0 if resume is None else resume.epoch, schedule["epochs"]):
            epoch_started = time.perf_counter()
            recorder.begin_epoch()
            run_record.begin_epoch()
            batch_wait = 0.0
            batch_count = 0
            with closing(source.batches(epoch)) as batches:
                def measured_batches():
                    nonlocal batch_wait, batch_count, updates_done, cumulative_batches, cumulative_reader_seconds
                    iterator = iter(batches)
                    while True:
                        waited = time.perf_counter()
                        try:
                            delivery = next(iterator)
                        except StopIteration:
                            return
                        duration = time.perf_counter() - waited
                        batch_wait += duration
                        cumulative_reader_seconds += duration
                        batch_count += 1
                        cumulative_batches += 1
                        yield {'features': delivery.batch.features, 'labels': delivery.batch.labels,
                               'weights': delivery.batch.weights, 'delivery': delivery}
                        updates_done += 1
                        progress_reporter.heartbeat(updates_done=updates_done,
                                                    batches=cumulative_batches,
                                                    reader_seconds=cumulative_reader_seconds)

                detached = measured_batches()
                validate_delivery = (source.revalidate_delivery if prefetched
                                     or dispatch_policy['mode'] == 'compiled_group' else None)
                dispatcher.run_epoch(
                    detached, validate_delivery=validate_delivery,
                    release_delivery=source.release_delivery if prefetched else None,
                    observe_draws=observe_draws)
            reader_counters = getattr(source, "reader_counters", None)
            if reader_counters is None:
                reader = source if hasattr(source, "io") else getattr(source, "source", None)
                reader_counters = scalar_counters(getattr(reader, "io", {}))
            category_summary = recorder.summary()
            progress_reporter.epoch(epoch=epoch, batches=batch_count,
                                    seconds=time.perf_counter() - epoch_started,
                                    reader_counters=reader_counters,
                                    batch_wait=batch_wait, categories=category_summary)
            # Published before the epoch's checkpoint: a checkpoint implies its draw scores.
            draw_scores_path = recorder.publish(config["paths"]["output"], epoch=epoch + 1,
                                                summary=category_summary)
            run_record.finish_epoch(epoch + 1, summary=category_summary, draw_scores_path=draw_scores_path)
            # The last epoch is published after the final custody check below.
            if epoch + 1 < schedule["epochs"]:
                metadata, checkpoint_sha256 = _publish_checkpoint(plan, model, optimizer, epoch + 1)
                run_record.checkpoint(epoch + 1, metadata=metadata, sha256=checkpoint_sha256)
            if gate is not None and epoch + 1 in gate.epochs:
                gate_started = time.perf_counter()
                result, scores = gate.evaluate(_head_scorer(tf, model), epoch=epoch + 1, scorer=IN_RUN_SCORER)
                files = []
                for template, document in ((RESULT_FILE_TEMPLATE, result), (SCORES_FILE_TEMPLATE, scores)):
                    name, payload = template.format(epoch=epoch + 1), result_payload(document)
                    with (Path(config["paths"]["output"]) / name).open("xb") as stream:
                        stream.write(payload)
                    files.append((name, hashlib.sha256(payload).hexdigest()))
                run_record.gate(epoch + 1, result=result, result_file=files[0], scores_file=files[1])
                progress_reporter.gate(result=result, seconds=time.perf_counter() - gate_started)
    # Fail closed before checkpoint publication if source custody changed while
    # any old batch was retained or a compiled execution was in flight.
    verify_run_inputs(plan)
    iterations = int(optimizer.iterations.numpy())
    require(iterations == schedule["epochs"] * plan.report["batches_per_epoch"], "start_update_budget")
    metadata, checkpoint_sha256 = _publish_checkpoint(plan, model, optimizer, schedule["epochs"])
    run_record.checkpoint(schedule["epochs"], metadata=metadata, sha256=checkpoint_sha256)
    return {**metadata, "fit_executed": True, **({} if resume is None else {"resumed_from": resume.parent})}


def run_start(action, config_path, *, progress_observer=None, progress_reporter=None):
    """Common validated start route; the action selects updates only after admission."""
    reporter = progress_reporter or ProgressReporter()
    phase_started = reporter.clock()
    plan = load_start_plan(config_path, progress_observer=(
        lambda files, byte_count, seconds: reporter.digest(
            files=files, bytes=byte_count, seconds=seconds)
    ))
    reporter.phase("admit_start_plan", seconds=reporter.clock() - phase_started)
    config = plan.config
    require(action in ("qualify-start", "prepare-cache", "train"), "start_action")
    require(progress_observer is None or action == "prepare-cache", "start_progress_action")
    if action == "train":
        require(config["purpose"] == "personal_training" and config["fit_authorized"] is True,
                "start_fit_not_authorized")
    elif action == "qualify-start":
        require(config["purpose"] == "technical_qualification" and config["fit_authorized"] is False,
                "start_qualification_authority")
    else:
        require(config["purpose"] == "feature_preparation" and config["fit_authorized"] is False
                and config["storage"]["mode"] == "row_cache", "start_cache_preparation_authority")
    from .training_data import RowCache, validate_runtime_paths

    assets = validate_runtime_paths(plan)
    if "view" in config["storage"]:
        from .cache_views import open_cache_view
        open_cache_view(plan, config["storage"]["view"])
    else:
        validate_models(plan.profile, config["runtime"]["models"])
        if config["storage"]["mode"] == "row_cache":
            RowCache(plan).admit_capacity()
    # Per epoch to run: a checkpoint, its optimizer state and its draw-scores file; the last checkpoint again under
    # the final name.
    epochs_to_run = config["schedule"]["epochs"] - config.get("resume", {}).get("epoch", 0)
    checkpoint_reserve = ((epochs_to_run * (1 + STATE_CHECKPOINT_MULTIPLE) + 1)
                          * plan.head.document["checkpoint_maximum_bytes"]
                          + epochs_to_run * draw_scores_maximum_bytes(config["sampler"]["draw"]["draws_per_epoch"])
                          if action == "train" else 0)
    require(shutil.disk_usage(config["paths"]["private_parent"]).free
            >= config["storage"]["free_reserve_bytes"] + config["limits"]["maximum_output_bytes"]
            + checkpoint_reserve, "start_disk_reserve")
    tf, backend, identity = (_configure_frontend(plan) if action == "prepare-cache"
                             else _configure_backend(plan))
    verify_run_inputs(plan)
    output = Path(config["paths"]["output"])
    output.mkdir(exist_ok=False)
    if action == "qualify-start":
        result = _qualify_start(plan, tf, backend, assets, identity)
    elif action == "prepare-cache":
        from .training_data import prepare_feature_cache
        window_bytes = plan.profile.document["selected"]["window_bytes"]
        total_records = len(plan.preparation.manifest_view["items"])
        stages = ExtractionStages(clock=reporter.clock)
        started = reporter.clock()

        def observe_cache(progress):
            if (report_row_digest(reporter, done=progress.completed_records, total=progress.total_records,
                                  bytes=progress.cached_windows * window_bytes, started=started)
                    and progress.completed_records != progress.total_records):
                reporter.extraction(records=progress.completed_records, stages=stages)
            if progress_observer is not None:
                progress_observer(progress)

        report_row_digest(reporter, done=0, total=total_records, bytes=0, started=started)
        result = prepare_feature_cache(plan, assets, tf.__version__, progress_observer=observe_cache,
                                       stages=stages)
        # The closing record also covers the final cache audit, which runs after the last row.
        reporter.extraction(records=result["prepared_records"], stages=stages)
    else:
        phase_started = reporter.clock()
        run_record = RunRecord(plan, frontend=frontend_summary(tf.__version__, identity),
                               source=source_summary(backend.source_identity(), package_file_digests()))
        result = _train(plan, tf, backend, assets, reporter, run_record)
        reporter.phase("training", seconds=reporter.clock() - phase_started)
    verify_run_inputs(plan)
    payload = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    require(len(payload) <= config["limits"]["maximum_output_bytes"], "start_output_budget")
    if action == "train":
        # Before the start result: a run that has one has its record.
        run_record.write(output)
    with (output / _REPORT_FILENAME).open("xb") as stream:
        stream.write(payload)
    return result


def _stdout_progress_observer(config_path):
    """Bind explicit control policy to the existing guard-owned stdout route."""
    config = json.loads(Path(config_path).read_bytes())
    require(isinstance(config, dict) and set(config) == {
                "schema", "output", "first_records", "every_records", "maximum_bytes"}
            and config["schema"] == schema_value(CACHE_PROGRESS_OUTPUT) and config["output"] == "stdout"
            and all(type(config[key]) is int and config[key] > 0
                    for key in ("first_records", "every_records", "maximum_bytes")),
            "start_progress_config")
    written_bytes = 0

    def observe(progress):
        nonlocal written_bytes
        count = progress.completed_records
        if not (count == progress.total_records or count == config["first_records"]
                or (count > config["first_records"]
                    and count % config["every_records"] == 0)):
            return
        payload = json.dumps({"schema": schema_value(CACHE_PROGRESS), **asdict(progress)},
                             sort_keys=True, allow_nan=False) + "\n"
        payload_bytes = len(payload.encode("utf-8"))
        require(written_bytes + payload_bytes <= config["maximum_bytes"], "start_progress_output_budget")
        # Sink/cap exceptions stay inside prepare_feature_cache's closing scope.
        # No final preparation report is published after an observer failure.
        print(payload, end="", flush=True)
        written_bytes += payload_bytes

    return observe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "qualify-start", "prepare-cache", "train",
                                          "seal-feature-store", "create-cache-view",
                                          'qualify-training-sample'))
    parser.add_argument("--config", required=True)
    parser.add_argument("--progress-config")
    parser.add_argument("--output")
    parser.add_argument('--observe-head', action='store_true')
    args = parser.parse_args()
    reporter = ProgressReporter()
    observer = None
    if args.progress_config is not None:
        require(args.action == "prepare-cache", "start_progress_action")
        observer = _stdout_progress_observer(args.progress_config)
    if args.action == "plan":
        print(json.dumps(plan_start(args.config), sort_keys=True, allow_nan=False))
    elif args.action == 'qualify-training-sample':
        from .training_sample import qualify_training_sample
        print(json.dumps(qualify_training_sample(args.config, observe=args.observe_head),
                         sort_keys=True, allow_nan=False))
    elif args.action in ("seal-feature-store", "create-cache-view"):
        print(json.dumps(prepare_cache_metadata(args.action, args.config, args.output,
                                                progress_reporter=reporter),
                                               sort_keys=True, allow_nan=False))
    else:
        print(json.dumps(run_start(args.action, args.config, progress_observer=observer,
                                   progress_reporter=reporter),
                         sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
