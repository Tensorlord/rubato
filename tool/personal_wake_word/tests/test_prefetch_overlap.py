"""Prefetch overlap: the next read starts while the update runs, proven by event order.

No elapsed time decides a verdict. A reader on the worker thread and an update on the consumer thread are
coordinated with `threading.Event`s and record what happened in one log. The update does not end until the
read it must overlap with has started (and, when the read is the shorter one, has finished); when the update
is the shorter one, the read cannot finish until the update has ended. A prefetch that is serial never starts
that read during the update, so the bounded wait misses and the test fails with a message instead of hanging.
"""

from contextlib import closing
import threading
from types import SimpleNamespace
import unittest

import numpy as np

from ..training_prefetch import PrefetchedTrainingSource

UPDATES = 12
GROUP = 2
WAIT_SECONDS = 5  # upper bound for a hand-off between two threads; a miss fails the test, it never hangs
QUEUE_BATCHES = 6
BATCH_BYTES = 4096
POLICY = {'schema': 'training-prefetch-policy', 'maximum_outstanding_batches': QUEUE_BATCHES,
          'maximum_outstanding_bytes': QUEUE_BATCHES * BATCH_BYTES, 'maximum_batch_bytes': BATCH_BYTES}
READ_SHORTER = 'read shorter than the update'
UPDATE_SHORTER = 'update shorter than the read'


class Trace:
    """One ordered event log shared by the reader and the update; every wait is bounded and recorded."""

    def __init__(self):
        self._lock = threading.Lock()
        self._flags = {}
        self.events = []
        self.misses = []

    def _flag(self, event):
        with self._lock:
            return self._flags.setdefault(event, threading.Event())

    def record(self, kind, index):
        with self._lock:
            self.events.append((kind, index))
        self._flag((kind, index)).set()

    def wait_for(self, kind, index, why):
        """Block until the event happened; a miss is recorded once and later waits return at once."""
        if self.misses:
            return False
        if self._flag((kind, index)).wait(WAIT_SECONDS):
            return True
        self.misses.append(f'{why}: no {kind} {index} within {WAIT_SECONDS} s; events so far {self.events}')
        return False

    def position(self, kind, index):
        return self.events.index((kind, index))


class ChoreographedSource:
    """Reader and validation are controlled: reads are gated on events, validation is in memory."""

    def __init__(self, updates=UPDATES, *, trace=None, group=1, shorter=None):
        self.updates = updates
        self.trace = trace or Trace()
        self.group = group
        self.shorter = shorter
        self.validated = []
        self.validation_threads = set()
        self.owner = None
        self.failure = None
        self.iterator_closed = threading.Event()

    def __enter__(self):
        self.owner = threading.get_ident()
        return self

    def __exit__(self, *exception):
        pass

    def batches(self, epoch, *, draw_limit=None):
        try:
            for index in range(self.updates):
                self.trace.record('read_start', index)
                step = index // self.group
                if self.shorter == UPDATE_SHORTER and step > 0:
                    # A read for a later update cannot finish before the previous update has ended.
                    self.trace.wait_for('step_end', step - 1, f'read {index} gated on the previous update')
                features = np.full((2, 2), index, dtype='float32')
                labels = np.asarray([0, 1], dtype='int64')
                weights = np.ones(2, dtype='float32')
                batch = SimpleNamespace(features=features, labels=labels, weights=weights,
                                        groups=('g', 'g'), identity={})
                self.trace.record('read_end', index)
                yield SimpleNamespace(batch=batch, draws=(f'draw-{index}',), index=index,
                                      feature_sha256='f', receipt_sha256='r')
        finally:
            self.iterator_closed.set()

    def revalidate_delivery(self, delivery):
        self.validation_threads.add(threading.get_ident())
        if self.failure:
            raise RuntimeError(self.failure)
        self.validated.append(delivery.index)


def run_consumer(source, *, group):
    """The trainer's shape: pop a group, validate each delivery, update, release.

    The update ends only after the first read of the next group has started and, when the read is the
    shorter one, finished: an overlapped prefetch makes that possible, a serial one does not.
    """
    trace, order = source.trace, []
    with PrefetchedTrainingSource(lambda: source, policy=POLICY, validates_before_dispatch=True) as prefetched:
        with closing(prefetched.batches(0)) as batches:
            iterator = iter(batches)
            exhausted = False
            while not exhausted:
                pending = []
                for _ in range(group):
                    try:
                        pending.append(next(iterator))
                    except StopIteration:
                        exhausted = True
                        break
                for delivery in pending:
                    prefetched.revalidate_delivery(delivery)
                if pending:
                    step = pending[0].index // group
                    following = (step + 1) * group
                    trace.record('step_start', step)
                    if following < source.updates:
                        trace.wait_for('read_start', following, f'update {step} waiting for the next read to start')
                        if source.shorter == READ_SHORTER:
                            trace.wait_for('read_end', following, f'update {step} waiting for the next read to end')
                    trace.record('step_end', step)
                for delivery in pending:
                    order.append(delivery.index)
                    prefetched.release_delivery(delivery)
        alive_inside = prefetched.worker_alive
    return order, alive_inside, prefetched


class OverlapTests(unittest.TestCase):
    def test_next_read_starts_before_the_update_ends(self):
        for group in (1, GROUP):
            for shorter in (READ_SHORTER, UPDATE_SHORTER):
                with self.subTest(group=group, shorter=shorter):
                    source = ChoreographedSource(group=group, shorter=shorter)
                    order, _, prefetched = run_consumer(source, group=group)
                    trace = source.trace
                    self.assertEqual(trace.misses, [], 'the prefetch did not overlap read and update')
                    self.assertEqual(order, list(range(UPDATES)))
                    for step in range(UPDATES // group - 1):
                        following = (step + 1) * group
                        self.assertLess(trace.position('read_start', following), trace.position('step_end', step),
                                        f'read {following} started only after update {step}: serial prefetch')
                        if shorter == READ_SHORTER:
                            self.assertLess(trace.position('read_end', following), trace.position('step_end', step))
                        else:
                            self.assertLess(trace.position('step_end', step), trace.position('read_end', following))
                    self.assertFalse(prefetched.worker_alive)

    def test_one_round_trip_validates_the_whole_group_on_the_owner(self):
        source = ChoreographedSource(updates=GROUP)
        with PrefetchedTrainingSource(lambda: source, policy=POLICY, validates_before_dispatch=True) as prefetched:
            with closing(prefetched.batches(0)) as batches:
                first, second = next(batches), next(batches)
                self.assertEqual(source.validated, [])  # no hand-off check; the consumer validates
                prefetched.revalidate_delivery(first)
                self.assertEqual(source.validated, [first.index, second.index])
                prefetched.revalidate_delivery(second)
                self.assertEqual(source.validated, [first.index, second.index])
                prefetched.revalidate_delivery(second)  # a second use is checked again, with the unmarked first
                self.assertEqual(source.validated, [first.index, second.index, second.index, first.index])
                prefetched.release_delivery(first)
                prefetched.release_delivery(second)
        self.assertEqual(source.validation_threads, {source.owner})

    def test_validation_failure_reaches_the_consumer_and_joins_the_worker(self):
        source = ChoreographedSource(updates=GROUP)
        with self.assertRaisesRegex(RuntimeError, 'synthetic source change'):
            with PrefetchedTrainingSource(lambda: source, policy=POLICY, validates_before_dispatch=True) as prefetched:
                with closing(prefetched.batches(0)) as batches:
                    first, _ = next(batches), next(batches)
                    source.failure = 'synthetic source change'
                    prefetched.revalidate_delivery(first)
        self.assertFalse(prefetched.worker_alive)
        self.assertTrue(source.iterator_closed.is_set())

    def test_starved_consumer_and_release_without_validation_do_not_deadlock(self):
        # A consumer that never validates still receives every batch: the worker
        # prepares whenever the consumer waits on an empty queue.
        source = ChoreographedSource(updates=3)
        with PrefetchedTrainingSource(lambda: source, policy=POLICY, validates_before_dispatch=True) as prefetched:
            with closing(prefetched.batches(0)) as batches:
                for delivery in batches:
                    prefetched.release_delivery(delivery)
        self.assertFalse(prefetched.worker_alive)


if __name__ == '__main__':
    unittest.main()
