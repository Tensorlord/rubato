// The exemption names one playback epoch. Expected outcomes: it ends only at
// a different track, a session boundary or a confirmed new epoch of the same
// uri.
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/blacklist/current_playback_exemption.dart';

const String _uri = 'spotify:track:aaa';

CurrentPlaybackExemption _registered({int? positionMs = 90000}) =>
    CurrentPlaybackExemption()
      ..register(
        trackUri: _uri,
        name: "Don't Stop",
        artist: 'Artist A, Artist B',
        positionMs: positionMs,
      );

void main() {
  test('covers nothing before a track is registered', () {
    expect(
      CurrentPlaybackExemption().coversPlayback(trackUri: _uri),
      isFalse,
    );
  });

  test('keeps covering the same uri while playback continues', () {
    final exemption = _registered();

    expect(exemption.coversPlayback(trackUri: _uri, positionMs: 95000), isTrue);
    // Pause and resume report a later position of the same track.
    expect(exemption.coversPlayback(trackUri: _uri, positionMs: 96000), isTrue);
    // A duplicate event without a position says nothing new.
    expect(exemption.coversPlayback(trackUri: _uri), isTrue);
  });

  test('a different uri ends the exemption for good', () {
    final exemption = _registered();

    expect(
      exemption.coversPlayback(trackUri: 'spotify:track:bbb', positionMs: 1000),
      isFalse,
    );
    // The first track coming back is a later encounter, even mid-track.
    expect(exemption.coversPlayback(trackUri: _uri, positionMs: 96000), isFalse);
  });

  test('a restart of the same uri after progress is a new epoch', () {
    final exemption = _registered(positionMs: 150000);

    expect(exemption.coversPlayback(trackUri: _uri, positionMs: 1500), isFalse);
    expect(exemption.exemptTrackUri, isNull);
  });

  test('a seek back that stays inside the track is not a new epoch', () {
    final exemption = _registered(positionMs: 150000);

    expect(exemption.coversPlayback(trackUri: _uri, positionMs: 60000), isTrue);
  });

  test('an early position is not a restart before progress was seen', () {
    final exemption = _registered(positionMs: 2000);

    expect(exemption.coversPlayback(trackUri: _uri, positionMs: 1000), isTrue);
  });

  test('a position the exemption never saw cannot confirm a restart', () {
    final exemption = _registered(positionMs: null);

    expect(exemption.coversPlayback(trackUri: _uri, positionMs: 1000), isTrue);
  });

  test('the end of the session ends the exemption', () {
    final exemption = _registered()..endSession();

    expect(exemption.coversPlayback(trackUri: _uri, positionMs: 95000), isFalse);
  });

  group('without a uri the title and artist decide', () {
    test('the same title and an overlapping artist keep it', () {
      final exemption = _registered();

      expect(
        exemption.coversPlayback(title: 'dont stop', artist: 'Artist A'),
        isTrue,
      );
    });

    test('another title ends it', () {
      final exemption = _registered();

      expect(
        exemption.coversPlayback(title: 'Other', artist: 'Artist A'),
        isFalse,
      );
    });

    test('the same title by another artist ends it', () {
      final exemption = _registered();

      expect(
        exemption.coversPlayback(title: "Don't Stop", artist: 'Cover Band'),
        isFalse,
      );
    });

    test('an observation that names no track keeps it', () {
      final exemption = _registered();

      expect(exemption.coversPlayback(positionMs: 95000), isTrue);
    });
  });
}
