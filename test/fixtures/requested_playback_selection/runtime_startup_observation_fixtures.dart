import 'package:rubato/spotify/models.dart';
import 'package:rubato/trackwatch/playback_observation_owner.dart';

/// Independently authored startup reads for runtime policy tests. They model
/// the authoritative owner read, rather than any Home or voice presentation.
abstract final class RuntimeStartupObservationFixtures {
  static const String authorizationGeneration = 'fixture-startup-session';
  static const String trackUri = 'spotify:track:startup-capture';
  static const String deviceId = 'fixture-startup-device';
  static const String artistName = 'Fixture startup artist';
  static const String trackName = 'Fixture startup track';
  static const int trackDurationMs = 180000;
  static const int trackProgressMs = 1200;
  static final DateTime observedAt = DateTime.utc(2026, 9, 16, 12);
  static final StateError activePlayerReadFailure = StateError(
    'fixture startup active-player read failed',
  );

  static const PlayerSnapshot activePlayer = PlayerSnapshot(
    isPlaying: true,
    shuffleState: false,
    repeatState: RepeatMode.off,
    progressMs: trackProgressMs,
    device: Device(
      id: deviceId,
      name: 'Fixture startup device',
      isActive: true,
    ),
    item: PlaybackItem(
      kind: PlaybackItemKind.track,
      id: 'startup-capture',
      uri: trackUri,
      name: trackName,
      artistNames: <String>[artistName],
      durationMs: trackDurationMs,
    ),
  );

  static final List<RuntimeStartupReadScenario> unavailableScenarios =
      <RuntimeStartupReadScenario>[
        RuntimeStartupReadScenario(
          name: 'no active player',
          read: _readUnavailable,
          expectedOutageCause: PlaybackObservationOutageCause.isolatedNullRead,
        ),
        RuntimeStartupReadScenario(
          name: 'active-player read failure',
          read: _readFailure,
          expectedOutageCause:
              PlaybackObservationOutageCause.activePlayerReadError,
        ),
      ];

  static Future<PlayerSnapshot?> _readUnavailable() async => null;

  static Future<PlayerSnapshot?> _readFailure() =>
      Future<PlayerSnapshot?>.error(activePlayerReadFailure);
}

class RuntimeStartupReadScenario {
  const RuntimeStartupReadScenario({
    required this.name,
    required this.read,
    required this.expectedOutageCause,
  });

  final String name;
  final Future<PlayerSnapshot?> Function() read;
  final PlaybackObservationOutageCause expectedOutageCause;
}
