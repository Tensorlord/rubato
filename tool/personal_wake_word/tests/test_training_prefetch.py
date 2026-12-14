"""Public bounded ownership checks driven by independent named fixtures."""

from contextlib import closing
import gc
import threading
from types import SimpleNamespace
import unittest
import weakref

import numpy as np

from ..training_prefetch import PrefetchedTrainingSource
from .prefetch_test_config import MAXIMUM_BATCH_BYTES, QUEUE_BATCHES, WAIT_SECONDS


def prefetch_case():
    """Build detached batches and the failure cases used by the prefetch tests."""
    batches = [
        {"features": [[1, 2], [3, 4]], "labels": [0, 1], "draws": ["first", "second"],
         "feature_sha256": "first-features", "receipt_sha256": "first-receipts"},
        {"features": [[5, 6], [7, 8]], "labels": [1, 0], "draws": ["third", "fourth"],
         "feature_sha256": "second-features", "receipt_sha256": "second-receipts"},
        {"features": [[9, 10]], "labels": [0], "draws": ["last"],
         "feature_sha256": "last-features", "receipt_sha256": "last-receipts"},
    ]
    indexes = list(range(len(batches)))
    base = {"batch_indexes": indexes, "unsafe_view": False}
    single = {"batch_indexes": indexes[:1], "unsafe_view": False}
    policy = {"schema": "training-prefetch-policy", "maximum_outstanding_batches": QUEUE_BATCHES,
              "maximum_outstanding_bytes": QUEUE_BATCHES * MAXIMUM_BATCH_BYTES,
              "maximum_batch_bytes": MAXIMUM_BATCH_BYTES}
    return {
        "epoch": 0, "next_epoch": 1, "wait_seconds": WAIT_SECONDS, "policy": policy,
        "byte_policy": dict(policy, maximum_outstanding_batches=QUEUE_BATCHES * 4,
                            maximum_outstanding_bytes=MAXIMUM_BATCH_BYTES),
        "dtype": "float32", "label_dtype": "int64", "weight": 0.25,
        "group": "synthetic-group", "identity": {}, "batches": batches,
        "scenarios": {
            "ordered": base, "queued_validation_failure": dict(base, queued_failure="validate"),
            "empty": dict(base, batch_indexes=[]), "unsafe_view": dict(single, unsafe_view=True),
            "prepare_failure": dict(single, failure="prepare"),
            "producer_frame_failure": dict(single, failure="prepare"),
            "overlap": dict(base, consumer_gate_after_batches=QUEUE_BATCHES),
            "open_failure": dict(single, failure="open"), "close_failure": dict(single, failure="close"),
        },
        "expected": {"sizes": [len(batch["draws"]) for batch in batches], "zero": 0, "one": 1,
                     "count": len(batches), "source_context_count": 1, "validation_count": len(batches),
                     "empty": [], "producer_traceback_note": "training_prefetch_producer_traceback:",
                     "producer_traceback_function": "in batches"},
        "errors": {"prepare": "synthetic preparation failure", "validate": "synthetic queued source mutation",
                   "open": "synthetic source open failure", "close": "synthetic source close failure",
                   "consumer": "synthetic consumer failure", "unsafe_view": "training_prefetch_detached_payload",
                   "invalid_policy": "training_prefetch_policy", "released": "training_prefetch_delivery"},
        "invalid_policies": [dict(policy, maximum_outstanding_batches=True),
                             dict(policy, maximum_outstanding_batches=0),
                             dict(policy, maximum_outstanding_bytes=MAXIMUM_BATCH_BYTES - 1)],
    }


CASE = prefetch_case()


class ProducerResource:
    """Transient producer-owned state must not escape through exception frames."""


class SyntheticSource:
    def __init__(self, scenario):
        self.scenario = scenario
        self.open_threads = []
        self.prepare_threads = []
        self.validation_threads = []
        self.close_threads = []
        self.prepared = []
        self.validated = []
        self.iterator_closed = threading.Event()
        self.prepared_event = threading.Event()
        self.capacity_prepared = threading.Event()
        self.consumer_work_started = threading.Event()
        self.overlap_prepared = threading.Event()
        self.failure = scenario.get('failure')

    def __enter__(self):
        self.open_threads.append(threading.get_ident())
        if self.failure == 'open':
            raise RuntimeError(CASE['errors']['open'])
        return self

    def __exit__(self, *args):
        self.close_threads.append(threading.get_ident())
        if self.failure == 'close':
            raise RuntimeError(CASE['errors']['close'])

    def batches(self, epoch, *, draw_limit=None):
        try:
            for index in self.scenario['batch_indexes']:
                spec = CASE['batches'][index]
                during_consumer_work = self.scenario.get('consumer_gate_after_batches') == len(self.prepared)
                if during_consumer_work:
                    assert self.consumer_work_started.wait(CASE['wait_seconds']), 'consumer_work_not_started'
                if self.failure == 'prepare':
                    resource = ProducerResource()
                    self.resource_reference = weakref.ref(resource)
                    raise RuntimeError(CASE['errors']['prepare'])
                self.prepare_threads.append(threading.get_ident())
                features = np.asarray(spec['features'], dtype=CASE['dtype'])
                if self.scenario['unsafe_view']:
                    features = features.view()
                labels = np.asarray(spec['labels'], dtype=CASE['label_dtype'])
                weights = np.full(len(labels), CASE['weight'], dtype=CASE['dtype'])
                batch = SimpleNamespace(features=features, labels=labels, weights=weights,
                                        groups=tuple(CASE['group'] for _ in labels), identity=CASE['identity'])
                delivery = SimpleNamespace(batch=batch, draws=tuple(spec['draws']),
                    feature_sha256=spec['feature_sha256'], receipt_sha256=spec['receipt_sha256'])
                self.prepared.append(delivery)
                if during_consumer_work:
                    self.overlap_prepared.set()
                self.prepared_event.set()
                if len(self.prepared) == CASE['policy']['maximum_outstanding_batches']:
                    self.capacity_prepared.set()
                yield delivery
        finally:
            self.iterator_closed.set()

    def revalidate_delivery(self, delivery):
        self.validation_threads.append(threading.get_ident())
        if self.failure == 'validate':
            raise RuntimeError(CASE['errors']['validate'])
        self.validated.append(delivery)


class PrefetchTests(unittest.TestCase):
    def test_order_partial_batch_and_single_worker_owned_source(self):
        source = SyntheticSource(CASE['scenarios']['ordered'])
        consumer = threading.get_ident()
        with PrefetchedTrainingSource(lambda: source, policy=CASE['policy']) as prefetched:
            with closing(prefetched.batches(CASE['epoch'])) as batches:
                delivered = []
                for delivery in batches:
                    spec = CASE['batches'][len(delivered)]
                    np.testing.assert_array_equal(delivery.batch.features, spec['features'])
                    self.assertEqual(delivery.draws, tuple(spec['draws']))
                    self.assertEqual(delivery.feature_sha256, spec['feature_sha256'])
                    self.assertEqual(delivery.receipt_sha256, spec['receipt_sha256'])
                    self.assertIs(delivery, source.prepared[len(delivered)])
                    delivered.append(delivery)
                    prefetched.release_delivery(delivery)
            self.assertEqual([len(row.draws) for row in delivered], CASE['expected']['sizes'])
        self.assertEqual(len(source.open_threads), CASE['expected']['source_context_count'])
        self.assertEqual(len(source.close_threads), CASE['expected']['source_context_count'])
        worker = source.open_threads[CASE['expected']['zero']]
        self.assertNotEqual(worker, consumer)
        self.assertEqual(set(source.prepare_threads + source.validation_threads + source.close_threads), {worker})
        self.assertEqual(len(source.validated), CASE['expected']['validation_count'])
        self.assertFalse(prefetched.worker_alive)

    def test_full_queue_services_live_revalidation_and_keeps_held_batches_charged(self):
        source = SyntheticSource(CASE['scenarios']['ordered'])
        with PrefetchedTrainingSource(lambda: source, policy=CASE['policy']) as prefetched:
            with closing(prefetched.batches(CASE['epoch'])) as batches:
                first = next(batches)
                self.assertTrue(source.capacity_prepared.wait(CASE['wait_seconds']))
                self.assertEqual(len(source.prepared), CASE['policy']['maximum_outstanding_batches'])
                second = next(batches)
                # Both consumer-held batches still occupy the entire queue.
                prefetched.revalidate_delivery(first)
                prefetched.revalidate_delivery(second)
                self.assertEqual(prefetched.diagnostics['current_batches'], CASE['policy']['maximum_outstanding_batches'])
                self.assertEqual(len(source.prepared), CASE['policy']['maximum_outstanding_batches'])
                prefetched.release_delivery(first)
                prefetched.release_delivery(second)
                last = next(batches)
                prefetched.release_delivery(last)
            peaks = prefetched.diagnostics
        self.assertLessEqual(peaks['outstanding_batches'], CASE['policy']['maximum_outstanding_batches'])
        self.assertLessEqual(peaks['outstanding_bytes'], CASE['policy']['maximum_outstanding_bytes'])
        self.assertFalse(prefetched.worker_alive)

    def test_byte_budget_reserves_preparation_and_cancel_discards_queued_payloads(self):
        source = SyntheticSource(CASE['scenarios']['ordered'])
        with PrefetchedTrainingSource(lambda: source, policy=CASE['byte_policy']) as prefetched:
            with closing(prefetched.batches(CASE['epoch'])) as batches:
                first = next(batches)
                prefetched.revalidate_delivery(first)
                self.assertEqual(len(source.prepared), CASE['expected']['one'])
                self.assertEqual(prefetched.diagnostics['current_batches'], CASE['expected']['one'])
            self.assertTrue(source.iterator_closed.is_set())
            self.assertEqual(prefetched.diagnostics['current_bytes'], CASE['expected']['zero'])
            with self.assertRaisesRegex(ValueError, CASE['errors']['released']):
                prefetched.revalidate_delivery(first)
        self.assertFalse(prefetched.worker_alive)

    def test_producer_prepares_next_batch_during_retained_consumer_work(self):
        source = SyntheticSource(CASE['scenarios']['overlap'])
        with PrefetchedTrainingSource(lambda: source, policy=CASE['policy']) as prefetched:
            with closing(prefetched.batches(CASE['epoch'])) as batches:
                first = next(batches)
                second = next(batches)
                source.consumer_work_started.set()
                # The first update is complete; the consumer still holds the
                # second batch while a third batch is prepared independently.
                prefetched.release_delivery(first)
                self.assertTrue(source.overlap_prepared.wait(CASE['wait_seconds']))
                self.assertEqual(len(source.prepared), CASE['expected']['count'])
                self.assertEqual(prefetched.diagnostics['current_batches'], CASE['policy']['maximum_outstanding_batches'])
                prefetched.release_delivery(second)
                last = next(batches)
                prefetched.release_delivery(last)
        self.assertFalse(prefetched.worker_alive)

    def test_queued_source_mutation_fails_before_another_delivery_and_joins(self):
        scenario = CASE['scenarios']['queued_validation_failure']
        source = SyntheticSource(scenario)
        with self.assertRaisesRegex(RuntimeError, CASE['errors']['validate']):
            with PrefetchedTrainingSource(lambda: source, policy=CASE['policy']) as prefetched:
                with closing(prefetched.batches(CASE['epoch'])) as batches:
                    first = next(batches)
                    self.assertTrue(source.capacity_prepared.wait(CASE['wait_seconds']))
                    source.failure = scenario['queued_failure']
                    prefetched.release_delivery(first)
                    next(batches)
        self.assertFalse(prefetched.worker_alive)
        self.assertTrue(source.iterator_closed.is_set())
        self.assertEqual(len(source.validated), CASE['expected']['one'])

    def test_source_errors_cross_thread_and_context_always_joins(self):
        for scenario in ('open_failure', 'prepare_failure', 'close_failure'):
            with self.subTest(scenario=scenario):
                source = SyntheticSource(CASE['scenarios'][scenario])
                prefetched = PrefetchedTrainingSource(lambda: source, policy=CASE['policy'])
                with self.assertRaisesRegex(RuntimeError, CASE['errors'][source.failure]):
                    with prefetched:
                        with closing(prefetched.batches(CASE['epoch'])) as batches:
                            for delivery in batches:
                                prefetched.release_delivery(delivery)
                self.assertFalse(prefetched.worker_alive)

    def test_worker_failure_does_not_transfer_producer_resource_frames(self):
        source = SyntheticSource(CASE['scenarios']['producer_frame_failure'])
        prefetched = PrefetchedTrainingSource(lambda: source, policy=CASE['policy'])
        try:
            with prefetched:
                list(prefetched.batches(CASE['epoch']))
        except RuntimeError as error:
            self.assertEqual(str(error), CASE['errors']['prepare'])
            self.assertTrue(hasattr(error, '__notes__'))
            self.assertTrue(any(note.startswith(CASE['expected']['producer_traceback_note']) for note in error.__notes__))
            self.assertIn(CASE['expected']['producer_traceback_function'], '\n'.join(error.__notes__))
        else:
            self.fail('missing_producer_failure')
        gc.collect()
        self.assertIsNone(source.resource_reference())
        self.assertFalse(prefetched.worker_alive)

    def test_consumer_error_releases_full_queue_and_first_failure_survives(self):
        source = SyntheticSource(CASE['scenarios']['ordered'])
        with self.assertRaisesRegex(RuntimeError, CASE['errors']['consumer']):
            with PrefetchedTrainingSource(lambda: source, policy=CASE['policy']) as prefetched:
                with closing(prefetched.batches(CASE['epoch'])) as batches:
                    next(batches)
                    self.assertTrue(source.capacity_prepared.wait(CASE['wait_seconds']))
                    raise RuntimeError(CASE['errors']['consumer'])
        self.assertFalse(prefetched.worker_alive)
        self.assertTrue(source.iterator_closed.is_set())
        self.assertEqual(prefetched.diagnostics['current_batches'], CASE['expected']['zero'])

    def test_source_context_survives_epochs_and_empty_epoch_closes_cleanly(self):
        source = SyntheticSource(CASE['scenarios']['empty'])
        with PrefetchedTrainingSource(lambda: source, policy=CASE['policy']) as prefetched:
            self.assertEqual(list(prefetched.batches(CASE['epoch'])), CASE['expected']['empty'])
            self.assertEqual(list(prefetched.batches(CASE['next_epoch'])), CASE['expected']['empty'])
        self.assertEqual(len(source.open_threads), CASE['expected']['source_context_count'])
        self.assertEqual(len(source.close_threads), CASE['expected']['source_context_count'])

    def test_views_are_refused_instead_of_crossing_thread_ownership(self):
        source = SyntheticSource(CASE['scenarios']['unsafe_view'])
        with self.assertRaisesRegex(ValueError, CASE['errors']['unsafe_view']):
            with PrefetchedTrainingSource(lambda: source, policy=CASE['policy']) as prefetched:
                list(prefetched.batches(CASE['epoch']))
        self.assertFalse(prefetched.worker_alive)

    def test_invalid_resource_policy_refuses_before_source_creation(self):
        for policy in CASE['invalid_policies']:
            with self.subTest(policy=policy):
                with self.assertRaisesRegex(ValueError, CASE['errors']['invalid_policy']):
                    PrefetchedTrainingSource(lambda: self.fail('source_was_created'), policy=policy)
