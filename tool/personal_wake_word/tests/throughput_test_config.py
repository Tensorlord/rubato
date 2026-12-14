"""Independent host-throughput test inputs; expected values in the tests derive from these."""

try:
    from tool.personal_wake_word.tests.issued_reader_test_config import PREFETCH_DRAWS_PER_EPOCH, SCHEDULE_BATCH_SIZE
except ModuleNotFoundError:
    from issued_reader_test_config import PREFETCH_DRAWS_PER_EPOCH, SCHEDULE_BATCH_SIZE

# Sizes of the batches the issued sample yields for one epoch, in delivery order.
BATCH_SIZES = tuple(min(SCHEDULE_BATCH_SIZE, PREFETCH_DRAWS_PER_EPOCH - start)
                    for start in range(0, PREFETCH_DRAWS_PER_EPOCH, SCHEDULE_BATCH_SIZE))
EPOCHS = 1
REPETITIONS = 2
# Dispatch group capacity (larger than the batches available, so one group holds the epoch).
GROUP_CAPACITY = 3
BATCH_BYTES = 1024 * 1024
# Group byte budget as a number of batches, and the deliberately starved budget.
GROUP_BYTE_BUDGET_BATCHES = 4
STARVED_GROUP_BYTES = 1
# Outstanding-batch capacity for the full-queue scenario.
QUEUE_CAPACITY = 2
# Which cancellation poll answers "cancelled" (inside the first group).
CANCEL_ON_CHECK = 4
# The optimizer update that raises in the step-failure scenario.
FAILING_UPDATE = 0
