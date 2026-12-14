import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/trackwatch/track_change_dedupe.dart';
import 'package:rubato/trackwatch/track_event.dart';

void main() {
  group('TrackChangeDedupe', () {
    late DateTime now;
    late TrackChangeDedupe dedupe;

    TrackEvent ev({
      String? title = 'Song A',
      String? artist = 'Artist A',
      int durationMs = 200000,
      int? positionMs,
      PlaybackState state = PlaybackState.playing,
    }) => TrackEvent(
      title: title,
      artist: artist,
      durationMs: durationMs,
      positionMs: positionMs,
      state: state,
    );

    setUp(() {
      now = DateTime(2026, 8, 22);
      dedupe = TrackChangeDedupe(now: () => now);
    });

    test('first event is always accepted', () {
      expect(dedupe.accept(ev()), isTrue);
    });

    test('a new signature is always accepted', () {
      dedupe.accept(ev());
      expect(dedupe.accept(ev(title: 'Song B')), isTrue);
      expect(dedupe.accept(ev(artist: 'Artist B')), isTrue);
      expect(dedupe.accept(ev(durationMs: 210000)), isTrue);
    });

    test('a duplicate (signature, state) is dropped inside the window', () {
      dedupe.accept(ev());
      expect(dedupe.accept(ev()), isFalse);
      // Position drift alone is not a track change.
      expect(dedupe.accept(ev(positionMs: 9999)), isFalse);
    });

    test('a duplicate is re-emitted after the debounce window', () {
      dedupe.accept(ev());
      now = now.add(const Duration(seconds: 2));
      expect(dedupe.accept(ev()), isTrue);
    });

    test('a state change on the same signature passes immediately', () {
      dedupe.accept(ev());
      expect(dedupe.accept(ev(state: PlaybackState.paused)), isTrue);
    });

    test('sessionGone passes and resets the remembered track', () {
      dedupe.accept(ev());
      expect(dedupe.accept(const TrackEvent.sessionGone()), isTrue);
      // The same track after a session break is fresh context.
      expect(dedupe.accept(ev()), isTrue);
    });

    test('consecutive sessionGone events are deduped until a track event', () {
      expect(dedupe.accept(const TrackEvent.sessionGone()), isTrue);
      expect(dedupe.accept(const TrackEvent.sessionGone()), isFalse);
      // Still deduped after time passes: the poller idles at 30s and must not
      // re-emit "still gone" every cycle.
      now = now.add(const Duration(seconds: 5));
      expect(dedupe.accept(const TrackEvent.sessionGone()), isFalse);
      // A track event after the break is fresh context again.
      expect(dedupe.accept(ev()), isTrue);
    });

    test(
      'null-player reads and native removals remain distinct terminal events',
      () {
        expect(dedupe.accept(const TrackEvent.nullPlayerRead()), isTrue);
        expect(dedupe.accept(const TrackEvent.nullPlayerRead()), isFalse);

        expect(dedupe.accept(const TrackEvent.sessionGone()), isTrue);
        expect(dedupe.accept(const TrackEvent.sessionGone()), isFalse);
      },
    );
  });
}
