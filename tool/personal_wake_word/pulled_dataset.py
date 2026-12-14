"""A dataset pulled from the artifact store: where the pull puts it, and the custody its receipt gives a run.

``store pull dataset@<ref> <root>`` writes the issued directory into ``<root>/dataset``, the pair files of its
feature store at their own paths beside it (the layout ``store_transfer`` writes below its destination root) and
its receipt into ``<root>``. A run on such a root names the receipt as ``transfer.pull_receipt``: the pulled root
is the transfer root and the custody root, and the receipt's operation id is the run's lease.

The receipt is read by the store's own reader, imported where it is called: a run without a pull receipt needs
nothing of ``tool.artifact_store``.
"""

from pathlib import PurePosixPath

# The directory of the issued dataset below a pulled root; no pair file of the store lies in it.
PULLED_DATASET_DIRECTORY = "dataset"
_PAIR_ROLES = ("array", "receipt")


def pull_receipt_path(root):
    """Where a pull leaves the receipt of the destination ``root``."""
    from tool.artifact_store.file_list import RECEIPT_FILE

    return root / RECEIPT_FILE


def pull_custody_fault(content: bytes, *, operation_id, root, dataset_sha256, rows):
    """Why the receipt ``content`` gives no custody of a run's data, or None when it does.

    ``root`` is the run's transfer root, a path of the flavour the receipt must spell it in, and ``rows`` are
    the rows of the dataset's index. The answers, in the order they are decided:

    - ``receipt``: not a pull receipt;
    - ``incomplete``: the pull did not complete with every listed file verified;
    - ``lease``: the receipt of another pull than ``operation_id``;
    - ``root``: a pull into another root;
    - ``data``: not a pull of this dataset, or a pair file of the index is not among the pulled files, beside
      the dataset directory.
    """
    from tool.artifact_store.pull_receipt import COMPLETED, parse_receipt
    from tool.artifact_store.refusal import Refusal

    try:
        receipt = parse_receipt(content)
    except Refusal:
        return "receipt"
    files, verified = receipt["files"], receipt["verification"]
    size = sum(item["bytes"] for item in files)
    if (receipt["outcome"] != COMPLETED or receipt["bytes"] != size
            or (verified["files"], verified["bytes"]) != (len(files), size)):
        return "incomplete"
    if receipt["operation_id"] != operation_id:
        return "lease"
    if type(root)(receipt["root"]) != root:
        return "root"
    if (receipt["kind"], receipt["digest"]) != ("dataset", dataset_sha256):
        return "data"
    pulled = {(item["path"], item["bytes"], item["sha256"]) for item in files}
    for row in rows:
        for role in _PAIR_ROLES:
            pair = row[role]
            if (PurePosixPath(pair["relative"]).parts[0].casefold() == PULLED_DATASET_DIRECTORY
                    or (pair["relative"], pair["bytes"], pair["sha256"]) not in pulled):
                return "data"
    return None
