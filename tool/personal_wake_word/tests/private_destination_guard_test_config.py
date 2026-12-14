"""Names and values the private destination guard tests share, so no test restates them."""

REPOSITORY_DIRECTORY = "repository"
OTHER_REPOSITORY_DIRECTORY = "other-repository"
IGNORED_DIRECTORY = "ignored-output"
IGNORED_FILE = "result.json"
CHECKPOINT_FILE = "checkpoint.npz"
TRACKED_FILE = "tracked.json"
UNIGNORED_FILE = "unignored.json"
GIT_DIRECTORY = ".git"
UNREADABLE_MARKER_BYTES = bytes([0xFF, 0xFE]) + b" not text"
MISSING_GITDIR_TARGET = "no-such-git-directory"
LINKED_WORKTREE_DIRECTORY = "linked-worktree"
STORAGE_ARGUMENT = "--storage-config"
HELP_ARGUMENT = "--help"

GIT_IDENTITY = ("-c", "user.name=guard-test", "-c", "user.email=guard-test@example.invalid")

# What each writer says when the shared decision refuses a destination (the regular expressions
# match the wording the writer had before the decision was shared).
ANNOTATION_NOT_PRIVATE = "review file is not ignored and untracked"
ANNOTATION_INSIDE_GIT = "review files must not be inside a .git directory"
AUGMENTATION_NOT_PRIVATE = "augmentation output must be Git-ignored and untracked"
AUGMENTATION_INSIDE_GIT = "augmentation requires a private location outside .git"
AUGMENTATION_NO_REPOSITORY = "private output is not inside a Git repository"
TRAINER_NOT_PRIVATE = "output directory is not a Git-ignored private destination"
TRAINER_NOT_ABSOLUTE_OR_INSIDE_GIT = "output directory must be an absolute ignored private location"
ACQUISITION_TRACKED = "destination is tracked"
ACQUISITION_NOT_IGNORED = "destination is not ignored"

# Files whose Git calls are the shared decision itself; no other source file may ask Git
# whether a destination is ignored or tracked.
SHARED_DECISION_FILE = "private_destination.py"
GIT_QUERY_WORDS = ("check-ignore", "ls-files")
RELATIVE_DESTINATION = "relative-output/result.json"
