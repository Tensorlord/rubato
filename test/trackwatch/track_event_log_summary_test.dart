import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/trackwatch/track_event.dart';

void main() {
  group('TrackEvent.logSummary', () {
    test('describes the event kind only, never title, artist or URI', () {
      const event = TrackEvent(
        title: 'Song A',
        artist: 'Artist A',
        uri: 'spotify:track:abc123',
        state: PlaybackState.playing,
        source: TrackEventSource.activePlayerPoll,
      );

      expect(
        event.logSummary,
        'event source: activePlayerPoll, state: playing, '
        'sessionGone: false, nullPlayerRead: false',
      );
    });

    test('marks a gone session', () {
      expect(
        const TrackEvent.sessionGone().logSummary,
        'event source: nativeMediaSession, state: unknown, '
        'sessionGone: true, nullPlayerRead: false',
      );
    });
  });
}
