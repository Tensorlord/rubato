import 'dart:async';

import 'package:fake_async/fake_async.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/trackwatch/media_session_channel.dart';
import 'package:rubato/trackwatch/track_change_dedupe.dart';
import 'package:rubato/trackwatch/track_change_service.dart';
import 'package:rubato/trackwatch/track_event.dart';

/// Returns results in order and repeats the last one.
class _SequenceFetcher {
  _SequenceFetcher(this.results);

  final List<CurrentTrackResult> results;
  int calls = 0;

  Future<CurrentTrackResult> fetch() async {
    final index = calls < results.length ? calls : results.length - 1;
    calls++;
    return results[index];
  }
}

void main() {
  const snapshotA = TrackSnapshot(
    track: TrackInfo(title: 'Song A', artist: 'Artist A', durationMs: 200000),
    isPlaying: true,
    positionMs: 1000,
  );

  late DateTime now;

  TrackChangeService buildService({
    required CurrentTrackFetcher fetch,
    Stream<TrackEvent>? pushEvents,
    Stream<PushStatus>? pushStatusEvents,
  }) {
    return TrackChangeService(
      fetchCurrentTrack: fetch,
      pushEvents: pushEvents,
      pushStatusEvents: pushStatusEvents,
      dedupe: TrackChangeDedupe(now: () => now),
    );
  }

  setUp(() {
    now = DateTime(2026, 8, 22);
  });

  void tick(FakeAsync async, Duration duration) {
    now = now.add(duration);
    async.elapse(duration);
    async.flushMicrotasks();
  }

  test('polls at the active cadence and forwards typed snapshots', () {
    fakeAsync((async) {
      final fetcher = _SequenceFetcher([snapshotA]);
      final service = buildService(fetch: fetcher.fetch);
      final events = <TrackEvent>[];
      final observations = <TrackEvent>[];
      service.events.listen(events.add);
      service.observations.listen(observations.add);
      service.start();

      tick(async, const Duration(seconds: 2));
      expect(fetcher.calls, 1);
      expect(events.single.title, 'Song A');
      expect(events.single.artist, 'Artist A');
      expect(events.single.durationMs, 200000);
      expect(events.single.positionMs, 1000);
      expect(events.single.state, PlaybackState.playing);
      expect(events.single.sessionGone, isFalse);

      // Same track, same state: deduped inside the debounce window, but a
      // position heartbeat is re-emitted after it (next poll).
      tick(async, const Duration(seconds: 2));
      expect(fetcher.calls, 2);
      expect(events, hasLength(2));
      expect(events.last.positionMs, 1000);
      expect(observations, hasLength(2));

      service.stop();
    });
  });

  test('429 backs off exponentially to the 30s cap and resets on success', () {
    fakeAsync((async) {
      final fetcher = _SequenceFetcher([
        const RateLimited(),
        const RateLimited(),
        const RateLimited(),
        const RateLimited(),
        const RateLimited(),
        snapshotA,
      ]);
      final service = buildService(fetch: fetcher.fetch);
      final events = <TrackEvent>[];
      service.events.listen(events.add);
      service.start();

      tick(async, const Duration(seconds: 2)); // 429 -> 4s
      expect(fetcher.calls, 1);
      tick(async, const Duration(seconds: 2)); // still inside 4s
      expect(fetcher.calls, 1);
      tick(async, const Duration(seconds: 2)); // t=6, 429 -> 8s
      expect(fetcher.calls, 2);
      tick(async, const Duration(seconds: 8)); // t=14, 429 -> 16s
      expect(fetcher.calls, 3);
      tick(async, const Duration(seconds: 16)); // t=30, 429 -> 30s cap
      expect(fetcher.calls, 4);
      tick(async, const Duration(seconds: 30)); // t=60, 429 -> cap holds
      expect(fetcher.calls, 5);
      tick(async, const Duration(seconds: 30)); // t=90, success -> 2s
      expect(fetcher.calls, 6);
      expect(events, hasLength(1));
      tick(async, const Duration(seconds: 2)); // t=92, back to active cadence
      expect(fetcher.calls, 7);

      service.stop();
    });
  });

  test('paused snapshots switch to the idle cadence', () {
    fakeAsync((async) {
      final fetcher = _SequenceFetcher([
        const TrackSnapshot(
          track: TrackInfo(title: 'Song A', artist: 'Artist A'),
          isPlaying: false,
          positionMs: 0,
        ),
      ]);
      final service = buildService(fetch: fetcher.fetch);
      final events = <TrackEvent>[];
      service.events.listen(events.add);
      service.start();

      tick(async, const Duration(seconds: 2));
      expect(fetcher.calls, 1);
      expect(events.single.state, PlaybackState.paused);

      tick(async, const Duration(seconds: 2)); // idle: no poll at 4s
      expect(fetcher.calls, 1);
      tick(async, const Duration(seconds: 28)); // t=32: idle poll
      expect(fetcher.calls, 2);

      service.stop();
    });
  });

  test('NoTrack emits one null-player read and idles', () {
    fakeAsync((async) {
      final fetcher = _SequenceFetcher([const NoTrack()]);
      final service = buildService(fetch: fetcher.fetch);
      final events = <TrackEvent>[];
      service.events.listen(events.add);
      service.start();

      tick(async, const Duration(seconds: 2));
      expect(fetcher.calls, 1);
      expect(events.single.nullPlayerRead, isTrue);
      expect(events.single.sessionGone, isFalse);

      tick(async, const Duration(seconds: 30)); // idle cadence, still gone
      expect(fetcher.calls, 2);
      expect(events, hasLength(1)); // consecutive null reads are deduped

      service.stop();
    });
  });

  test(
    'NoTrack then native session removal reaches public consumers distinctly',
    () {
      fakeAsync((async) {
        final nativeEvents = StreamController<TrackEvent>.broadcast();
        final service = buildService(
          fetch: _SequenceFetcher([const NoTrack()]).fetch,
          pushEvents: nativeEvents.stream,
        );
        final publicEvents = <TrackEvent>[];
        service.events.listen(publicEvents.add);
        service.start();

        tick(async, const Duration(seconds: 2));
        nativeEvents.add(const TrackEvent.sessionGone());
        async.flushMicrotasks();

        expect(publicEvents, hasLength(2));
        expect(publicEvents.first.nullPlayerRead, isTrue);
        expect(publicEvents.first.sessionGone, isFalse);
        expect(publicEvents.last.sessionGone, isTrue);
        // `main.dart`'s microphone gate consumes this public stream and must
        // observe the native removal rather than the earlier null-player read.
        expect(publicEvents.last.nullPlayerRead, isFalse);

        nativeEvents.add(const TrackEvent.sessionGone());
        async.flushMicrotasks();
        expect(publicEvents, hasLength(2));

        service.stop();
        unawaited(nativeEvents.close());
      });
    },
  );

  test('active push pauses polling; deactivation resumes it', () {
    fakeAsync((async) {
      final statusCtrl = StreamController<PushStatus>.broadcast();
      final eventCtrl = StreamController<TrackEvent>.broadcast();
      final fetcher = _SequenceFetcher([snapshotA]);
      final service = buildService(
        fetch: fetcher.fetch,
        pushEvents: eventCtrl.stream,
        pushStatusEvents: statusCtrl.stream,
      );
      final events = <TrackEvent>[];
      service.events.listen(events.add);
      service.start();

      // Before any status event the poller is the safety net.
      tick(async, const Duration(seconds: 2));
      expect(fetcher.calls, 1);

      statusCtrl.add(
        const PushStatus(accessGranted: true, tokenObserved: true),
      );
      async.flushMicrotasks();
      expect(service.pushActive, isTrue);

      // No polling while push is authoritative.
      tick(async, const Duration(seconds: 10));
      expect(fetcher.calls, 1);

      // A push event (new track) is forwarded.
      eventCtrl.add(
        const TrackEvent(
          title: 'Song B',
          artist: 'Artist B',
          durationMs: 210000,
          positionMs: 0,
          state: PlaybackState.playing,
        ),
      );
      async.flushMicrotasks();
      expect(events, hasLength(2));
      expect(events.last.title, 'Song B');

      // Push deactivated (token lost) -> poller resumes.
      statusCtrl.add(
        const PushStatus(accessGranted: true, tokenObserved: false),
      );
      async.flushMicrotasks();
      expect(service.pushActive, isFalse);
      tick(async, const Duration(seconds: 2));
      expect(fetcher.calls, 2);

      service.stop();
      unawaited(eventCtrl.close());
      unawaited(statusCtrl.close());
    });
  });

  test('duplicate push events are deduped; state changes pass', () {
    fakeAsync((async) {
      final statusCtrl = StreamController<PushStatus>.broadcast();
      final eventCtrl = StreamController<TrackEvent>.broadcast();
      var placeholderCalls = 0;
      Future<CurrentTrackResult> fetch() async {
        placeholderCalls++;
        return placeholderCurrentTrackFetcher();
      }

      final service = buildService(
        fetch: fetch,
        pushEvents: eventCtrl.stream,
        pushStatusEvents: statusCtrl.stream,
      );
      final events = <TrackEvent>[];
      service.events.listen(events.add);
      service.start();

      // Push active from the start: no polling interference.
      statusCtrl.add(
        const PushStatus(accessGranted: true, tokenObserved: true),
      );
      async.flushMicrotasks();
      tick(async, const Duration(seconds: 10));
      expect(placeholderCalls, 0);

      const first = TrackEvent(
        title: 'Song A',
        artist: 'Artist A',
        durationMs: 200000,
        positionMs: 100,
        state: PlaybackState.playing,
      );
      eventCtrl.add(first);
      async.flushMicrotasks();
      expect(events, hasLength(1));

      // Identical duplicate inside the debounce window: dropped.
      eventCtrl.add(first);
      async.flushMicrotasks();
      expect(events, hasLength(1));

      // State change on the same signature: emitted.
      eventCtrl.add(
        const TrackEvent(
          title: 'Song A',
          artist: 'Artist A',
          durationMs: 200000,
          positionMs: 100,
          state: PlaybackState.paused,
        ),
      );
      async.flushMicrotasks();
      expect(events, hasLength(2));
      expect(events.last.state, PlaybackState.paused);

      service.stop();
      unawaited(eventCtrl.close());
      unawaited(statusCtrl.close());
    });
  });

  test('sessionGone from push resumes polling', () {
    fakeAsync((async) {
      final statusCtrl = StreamController<PushStatus>.broadcast();
      final eventCtrl = StreamController<TrackEvent>.broadcast();
      final fetcher = _SequenceFetcher([snapshotA]);
      final service = buildService(
        fetch: fetcher.fetch,
        pushEvents: eventCtrl.stream,
        pushStatusEvents: statusCtrl.stream,
      );
      final events = <TrackEvent>[];
      service.events.listen(events.add);
      service.start();

      statusCtrl.add(
        const PushStatus(accessGranted: true, tokenObserved: true),
      );
      async.flushMicrotasks();
      tick(async, const Duration(seconds: 10));
      expect(fetcher.calls, 0);

      eventCtrl.add(const TrackEvent.sessionGone());
      async.flushMicrotasks();
      expect(events.single.sessionGone, isTrue);
      expect(service.pushActive, isFalse);

      // Poller takes over; the fresh snapshot is a new context.
      tick(async, const Duration(seconds: 2));
      expect(fetcher.calls, 1);
      expect(events, hasLength(2));
      expect(events.last.title, 'Song A');

      service.stop();
      unawaited(eventCtrl.close());
      unawaited(statusCtrl.close());
    });
  });

  test('native handover invalidates a pending poll before it is forwarded', () {
    fakeAsync((async) {
      final pendingPoll = Completer<CurrentTrackResult>();
      final eventCtrl = StreamController<TrackEvent>.broadcast();
      final service = TrackChangeService(
        fetchCurrentTrack: () => pendingPoll.future,
        pushEvents: eventCtrl.stream,
        dedupe: TrackChangeDedupe(now: () => now),
      );
      final observations = <TrackEvent>[];
      service.observations.listen(observations.add);
      service.start();

      tick(async, const Duration(seconds: 2));
      eventCtrl.add(
        const TrackEvent(
          title: 'Native replacement',
          source: TrackEventSource.nativeMediaSession,
        ),
      );
      async.flushMicrotasks();
      pendingPoll.complete(snapshotA);
      async.flushMicrotasks();

      expect(observations, hasLength(1));
      expect(observations.single.source, TrackEventSource.nativeMediaSession);
      expect(observations.single.sourceGeneration, greaterThan(0));

      service.stop();
      unawaited(eventCtrl.close());
    });
  });

  test('fetcher exceptions are contained and retried', () {
    fakeAsync((async) {
      var calls = 0;
      final service = buildService(
        fetch: () async {
          calls++;
          throw Exception('boom');
        },
      );
      service.start();
      tick(async, const Duration(seconds: 2));
      expect(calls, 1);
      tick(async, const Duration(seconds: 2));
      expect(calls, 2);
      service.stop();
    });
  });
}
