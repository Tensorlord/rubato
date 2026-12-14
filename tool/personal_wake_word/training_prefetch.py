"""One source owner, bounded detached deliveries, explicit consumer release.

The worker services validation even when preparation is capacity-blocked. Source
operations are cooperative: close waits for any current bounded source operation
and joins the non-daemon worker before returning. No TensorFlow is imported here.
"""

from collections import deque
from dataclasses import asdict, is_dataclass
import json
import threading
import traceback

import numpy as np

from .training_progress import scalar_counters


def validate_prefetch_policy(policy):
    fields = {'maximum_outstanding_batches', 'maximum_outstanding_bytes', 'maximum_batch_bytes'}
    if (type(policy) is not dict or set(policy) not in (fields, fields | {'schema'})
            or ('schema' in policy and (not isinstance(policy['schema'], str) or not policy['schema']))
            or any(type(policy[key]) is not int or policy[key] < 1
                   for key in fields)
            or policy['maximum_batch_bytes'] > policy['maximum_outstanding_bytes']):
        raise ValueError('training_prefetch_policy')
    return dict(policy)


def _detached_payload_bytes(delivery):
    batch = delivery.batch
    size = 0
    for array in (batch.features, batch.labels, batch.weights):
        if array is None:
            continue
        # A base-free ndarray cannot retain a mapping or a view owned by another
        # thread. Do not repair unsafe inputs with another hidden batch copy.
        if (type(array) is not np.ndarray or array.base is not None
                or not array.flags.owndata or array.dtype.hasobject):
            raise ValueError('training_prefetch_detached_payload')
        size += array.nbytes
    metadata = {'groups': batch.groups, 'identity': batch.identity,
                'draws': [asdict(draw) if is_dataclass(draw) else draw for draw in delivery.draws],
                'feature_sha256': delivery.feature_sha256, 'receipt_sha256': delivery.receipt_sha256}
    return size + len(json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode())


def _detach_failure(error):
    # Traceback frames can retain mappings, source iterators and transient
    # buffers. Transfer the error type/message/notes, never producer frames.
    error.add_note('training_prefetch_producer_traceback:\n' + ''.join(traceback.format_exception(error)))
    pending, visited = [error], set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in visited:
            continue
        visited.add(id(current))
        pending.extend((current.__cause__, current.__context__))
        current.__traceback__ = None
    return error


class PrefetchedTrainingSource:
    """Session-lifetime source context with one consumer and one producer.

    Every delivered batch remains charged until release_delivery, including
    batches retained by a grouped consumer. The consumer must release enough
    batches to admit its next group. Early iterator close discards its leases;
    natural exhaustion retains the final group's leases until explicit release.

    With `validates_before_dispatch` the consumer promises to call
    `revalidate_delivery` for every delivery before the update that uses it
    (the trainer does). Preparation then overlaps the update instead of
    queueing round trips behind it: the iterator's own hand-off check is
    skipped, one round trip validates every retained delivery, and the worker
    starts a preparation only while the consumer is updating or starved.
    """

    def __init__(self, source_factory, *, policy, validates_before_dispatch=False):
        self.policy = validate_prefetch_policy(policy)
        self._overlap = validates_before_dispatch is True
        self._held = {}
        self._marks = set()
        self._permits = 0
        self._starved = False
        self._source_factory = source_factory
        self._reader_source = None
        self._condition = threading.Condition()
        self._queue = deque()
        self._outstanding = {}
        self._count = 0
        self._bytes = 0
        self._ready = False
        self._stop = False
        self._stopped = False
        self._error = None
        self._epoch_active = False
        self._epoch_request = None
        self._abandon = False
        self._exhausted = False
        self._consumer_exhausted = False
        self._validation = None
        self._worker = None
        self._consumer = None
        self._peaks = {'outstanding_batches': 0, 'outstanding_bytes': 0}

    @property
    def worker_alive(self):
        return self._worker is not None and self._worker.is_alive()

    @property
    def diagnostics(self):
        with self._condition:
            return {**self._peaks, 'current_batches': self._count, 'current_bytes': self._bytes}

    @property
    def reader_counters(self):
        """Snapshot source-owned counters without exposing or operating the source."""
        source = self._reader_source
        try:
            return scalar_counters(getattr(source, 'io', {}))
        except RuntimeError:
            # The worker may mutate a per-row counter during this diagnostic read.
            return {}

    def _require_consumer(self):
        if threading.get_ident() != self._consumer:
            raise ValueError('training_prefetch_consumer')

    def _raise_failure(self):
        if self._error is not None:
            raise self._error
        if self._stopped or self._stop:
            raise ValueError('training_prefetch_closed')

    def __enter__(self):
        if self._worker is not None:
            raise ValueError('training_prefetch_context')
        self._consumer = threading.get_ident()
        self._worker = threading.Thread(target=self._run, daemon=False)
        self._worker.start()
        with self._condition:
            self._condition.wait_for(lambda: self._ready or self._stopped)
        if self._error is not None:
            self._worker.join()
            raise self._error
        return self

    def batches(self, epoch, *, draw_limit=None):
        """Yield exact source deliveries; use closing() for partial consumption."""
        self._require_consumer()
        with self._condition:
            self._raise_failure()
            if self._epoch_active:
                raise ValueError('training_prefetch_epoch_active')
            self._epoch_active = True
            self._epoch_request = (epoch, draw_limit)
            self._condition.notify_all()
        exhausted = False
        try:
            while True:
                with self._condition:
                    # A consumer waiting on an empty queue lets the worker prepare
                    # even when it would otherwise hold back for the update.
                    self._starved = not self._queue and not self._exhausted
                    self._condition.notify_all()
                    self._condition.wait_for(lambda: self._queue or self._exhausted or self._stopped)
                    self._starved = False
                    self._raise_failure()
                    if not self._queue:
                        exhausted = self._consumer_exhausted = True
                        break
                    delivery = self._queue.popleft()
                    self._held[id(delivery)] = delivery
                if not self._overlap:
                    self.revalidate_delivery(delivery)
                yield delivery
        finally:
            # A grouped consumer can observe StopIteration while retaining its
            # final short group. Natural exhaustion must keep those leases live
            # through validation/dispatch; explicit partial close abandons them.
            with self._condition:
                finish = not exhausted or not self._outstanding
            if finish:
                self._finish_epoch()

    def revalidate_delivery(self, delivery):
        """Run the source's live delivery check on its owner before consumption."""
        self._require_consumer()
        with self._condition:
            self._raise_failure()
            entry = self._outstanding.get(id(delivery))
            if entry is None or entry[0] is not delivery:
                raise ValueError('training_prefetch_delivery')
            if id(delivery) in self._marks:
                # Validated by the group's single round trip a moment ago.
                self._marks.discard(id(delivery))
                return
            # With overlap, one round trip binds every retained delivery, so a
            # group costs the consumer one worker wait, not one per batch.
            deliveries = [delivery] + ([other for key, other in self._held.items()
                                        if other is not delivery and key not in self._marks]
                                       if self._overlap else [])
            request = {'deliveries': deliveries, 'done': False}
            self._validation = request
            self._condition.notify_all()
            self._condition.wait_for(lambda: request['done'] or self._stopped)
            self._raise_failure()

    def release_delivery(self, delivery):
        """Release a consumer lease after its update, without retaining history."""
        self._require_consumer()
        with self._condition:
            entry = self._outstanding.get(id(delivery))
            if entry is None or entry[0] is not delivery:
                raise ValueError('training_prefetch_delivery')
            del self._outstanding[id(delivery)]
            self._held.pop(id(delivery), None)
            self._marks.discard(id(delivery))
            self._permits = 0
            self._count -= 1
            self._bytes -= entry[1]
            finish = self._consumer_exhausted and not self._outstanding
            self._condition.notify_all()
        if finish:
            self._finish_epoch()

    def _finish_epoch(self):
        with self._condition:
            if not self._epoch_active:
                return
            self._abandon = True
            self._condition.notify_all()
            self._condition.wait_for(lambda: not self._epoch_active or self._stopped)

    def close(self):
        """Cancel preparation, close the source on its owner, and join once."""
        self._require_consumer()
        with self._condition:
            self._stop = True
            self._condition.notify_all()
        if self._worker is not None:
            self._worker.join()
        if self._error is not None:
            raise self._error

    def __exit__(self, kind, error, traceback):
        try:
            self.close()
        except BaseException as cleanup:
            if error is None:
                raise
            if cleanup is not error:
                error.add_note('training_prefetch_close_failed:' + type(cleanup).__name__)

    def _reserve(self):
        self._count += 1
        self._bytes += self.policy['maximum_batch_bytes']
        self._peaks['outstanding_batches'] = max(self._peaks['outstanding_batches'], self._count)
        self._peaks['outstanding_bytes'] = max(self._peaks['outstanding_bytes'], self._bytes)

    def _can_prepare(self):
        return (self._count < self.policy['maximum_outstanding_batches']
                and self._bytes + self.policy['maximum_batch_bytes']
                <= self.policy['maximum_outstanding_bytes']
                # Overlap: a round trip arriving during a preparation waits for
                # all of it, so start one only against a permit (granted by a
                # validation, spent once per delivery that update will need) or
                # when the consumer waits on an empty queue.
                and (not self._overlap or self._permits > 0 or (self._starved and not self._queue)))

    def _clear_epoch(self):
        self._queue.clear()
        self._outstanding.clear()
        self._held.clear()
        self._marks.clear()
        self._permits = 0
        self._count = self._bytes = 0
        self._epoch_active = self._abandon = self._exhausted = False
        self._consumer_exhausted = False
        self._epoch_request = None
        self._condition.notify_all()

    def _run(self):
        iterator = None
        try:
            with self._source_factory() as source:
                self._reader_source = source
                if not callable(getattr(source, 'revalidate_delivery', None)):
                    raise ValueError('training_prefetch_delivery_validator')
                with self._condition:
                    self._ready = True
                    self._condition.notify_all()
                try:
                    while True:
                        with self._condition:
                            self._condition.wait_for(lambda: self._stop or self._validation is not None
                                or self._abandon or self._epoch_request is not None
                                or (iterator is not None and not self._exhausted and self._can_prepare()))
                            if self._stop:
                                break
                            if self._validation is not None:
                                action, payload = 'validate', self._validation
                            elif self._abandon:
                                action, payload = 'finish', None
                            elif self._epoch_request is not None:
                                action, payload = 'start', self._epoch_request
                                self._epoch_request = None
                            else:
                                action, payload = 'prepare', None
                                if self._overlap and not (self._starved and not self._queue):
                                    self._permits -= 1
                                self._reserve()
                        # Never hold the condition during source I/O, validation,
                        # generator close, or context cleanup.
                        if action == 'validate':
                            for delivery in payload['deliveries']:
                                source.revalidate_delivery(delivery)
                            with self._condition:
                                self._marks.update(id(delivery) for delivery in payload['deliveries'][1:]
                                                   if id(delivery) in self._outstanding)
                                if self._overlap:
                                    self._permits = len(payload['deliveries'])
                                payload['done'] = True
                                self._validation = None
                                self._condition.notify_all()
                        elif action == 'start':
                            epoch, draw_limit = payload
                            iterator = iter(source.batches(epoch, draw_limit=draw_limit))
                        elif action == 'finish':
                            if iterator is not None:
                                iterator.close()
                                iterator = None
                            with self._condition:
                                self._clear_epoch()
                        else:
                            try:
                                delivery = next(iterator)
                            except StopIteration:
                                with self._condition:
                                    self._count -= 1
                                    self._bytes -= self.policy['maximum_batch_bytes']
                                    self._exhausted = True
                                    self._condition.notify_all()
                            else:
                                size = _detached_payload_bytes(delivery)
                                if size > self.policy['maximum_batch_bytes']:
                                    raise ValueError('training_prefetch_batch_budget')
                                with self._condition:
                                    self._bytes += size - self.policy['maximum_batch_bytes']
                                    self._outstanding[id(delivery)] = (delivery, size)
                                    self._queue.append(delivery)
                                    self._condition.notify_all()
                                del delivery
                finally:
                    self._reader_source = None
                    if iterator is not None:
                        iterator.close()
        except BaseException as error:
            with self._condition:
                self._error = _detach_failure(error)
        finally:
            with self._condition:
                self._validation = None
                self._clear_epoch()
                self._stopped = True
                self._condition.notify_all()
