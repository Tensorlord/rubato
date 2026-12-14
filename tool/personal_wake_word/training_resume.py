"""Resume of a TRAIN run from the checkpoint of an earlier epoch.

A resumed run is a new run. Its configuration names the parent run, the epoch finished there, and the
parent's checkpoint and optimizer state of that epoch; it has its own private parent and output directory
and never writes into the parent's. It restores the weights and the optimizer state after the model is
compiled and continues at the next epoch. Epoch `e` draws from `SeedSequence([seed, e])`, so the batches
of the remaining epochs are those the uninterrupted run would have drawn; the GPU arithmetic is not
bit-reproducible, so the weights may differ.

`validate_member` checks the configuration member on any machine. `admit_resume` reads the parent's files
and refuses anything the configuration does not bind: a final epoch, another dataset, row order, sampler,
schedule, seed or head profile, a checkpoint without its optimizer state.
"""

from dataclasses import dataclass
from pathlib import PurePath

from .intake.profile import digest, require
from .prepared_runtime.head_export import admit_head_checkpoint
from .training_checkpoint import FINAL_CHECKPOINT_NAME, epoch_checkpoint_name
from .training_data import no_alias_path
from .training_optimizer_state import optimizer_state_name, read_state, restore_variables, state_maximum_bytes

RESUME_MEMBERS = {"run", "epoch", "checkpoint", "optimizer_state"}
CONFIG_REASON = "start_resume_config"


@dataclass(frozen=True)
class ResumePoint:
    epoch: int
    updates: int
    arrays: list
    state_metadata: dict
    state_arrays: list
    parent: dict


def sampler_schedule_digest(config):
    """Digest of the sampler and the schedule a checkpoint records; a resume must find it unchanged."""
    return digest({"sampler": config["sampler"], "schedule": config["schedule"]})


def validate_member(resume, *, epochs, private_parent, output):
    """The `resume` member of an issued run configuration: closed, typed, and not the parent's own directory."""
    require(type(resume) is dict and set(resume) == RESUME_MEMBERS, CONFIG_REASON)
    require(type(resume["run"]) is str and bool(resume["run"].strip())
            and type(resume["epoch"]) is int and resume["epoch"] >= 1, CONFIG_REASON)
    for key in ("checkpoint", "optimizer_state"):
        binding = resume[key]
        require(type(binding) is dict and set(binding) == {"path"}
                and type(binding["path"]) is str and bool(binding["path"].strip()), CONFIG_REASON)
    # Nothing remains to train after the last epoch.
    require(type(epochs) is int and resume["epoch"] < epochs, "start_resume_final_epoch")
    checkpoint, state = (PurePath(resume[key]["path"]) for key in ("checkpoint", "optimizer_state"))
    require(checkpoint.name == epoch_checkpoint_name(resume["epoch"])
            and state.name == optimizer_state_name(resume["epoch"]) and checkpoint.parent == state.parent,
            CONFIG_REASON)
    require(checkpoint.parent != PurePath(output) and resume["run"] != PurePath(private_parent).name,
            "start_resume_output_reuse")


def admit_resume(plan):
    """The point to resume from, or None for a run without a `resume` member."""
    config = plan.config
    if "resume" not in config:
        return None
    resume = config["resume"]
    require(config["schedule"]["epochs"] > resume["epoch"], "start_resume_final_epoch")
    checkpoint_path = no_alias_path(resume["checkpoint"]["path"])
    state_path = no_alias_path(resume["optimizer_state"]["path"])
    require(checkpoint_path.is_file(), "start_resume_checkpoint_missing")
    require(state_path.is_file(), "start_resume_optimizer_state_missing")
    require(checkpoint_path.name != FINAL_CHECKPOINT_NAME
            and checkpoint_path.parent != no_alias_path(config["paths"]["output"]), "start_resume_output_reuse")
    admitted = admit_head_checkpoint(plan.head, checkpoint_path)
    metadata = admitted.metadata
    updates = resume["epoch"] * plan.report["batches_per_epoch"]
    require(metadata["dataset_sha256"] == config["dataset"]["sha256"], "start_resume_dataset")
    require(metadata["sampler_schedule_sha256"] == sampler_schedule_digest(config)
            and metadata["seed"] == config["sampler"].get("draw", {}).get("seed"), "start_resume_sampler")
    require(metadata["epoch"] == resume["epoch"] and metadata["final"] is False
            and metadata["optimizer_updates"] == updates, "start_resume_epoch")
    state_metadata, state_arrays = read_state(state_path, maximum_bytes=state_maximum_bytes(plan.head))
    require(state_metadata["checkpoint_sha256"] == admitted.sha256 and state_metadata["epoch"] == resume["epoch"]
            and state_metadata["optimizer_updates"] == updates, "start_resume_optimizer_state")
    require(state_metadata["cohort_sha256"] == config["training_identity"]["cohort_sha256"],
            "start_resume_row_order")
    require(state_metadata["intake_profile_sha256"] == config["intake"]["profile_sha256"], "start_resume_profile")
    return ResumePoint(epoch=resume["epoch"], updates=updates, arrays=admitted.arrays,
                       state_metadata=state_metadata, state_arrays=state_arrays,
                       parent={"run": resume["run"], "epoch": resume["epoch"],
                               "checkpoint_sha256": admitted.sha256})


def restore_run(model, optimizer, point):
    """Weights and optimizer state of the parent, into the compiled model; the next update is the next epoch's."""
    model.set_weights(point.arrays)
    restore_variables(optimizer, model.trainable_variables, point.state_metadata, point.state_arrays)
