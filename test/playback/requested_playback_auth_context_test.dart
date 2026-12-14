import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/playback/requested_playback_auth_context.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/trackwatch/playback_observation_owner.dart';
import 'package:rubato/trackwatch/track_event.dart';

import '../helpers/test_auth_session.dart';

void main() {
  test(
    'default device context uses fresh active observation without forcing',
    () {
      final session = TestAuthSession(
        initialTokens: TokenData(
          accessToken: 'fixture-access',
          authorizationSessionId: 'fixture-authorization',
          authTime: DateTime.utc(2026),
        ),
      );
      PlaybackObservation? latest;
      final bridge = RequestedPlaybackAuthContextBridge(
        session: session,
        latestObservation: () => latest,
        forceDeviceId: () => null,
      );

      expect(bridge.current(), isNull);
      latest = PlaybackObservation(
        health: PlaybackObservationHealth.active,
        source: TrackEventSource.activePlayerPoll,
        sourceGeneration: 1,
        authorizationGeneration: 'fixture-authorization',
        receiptOrder: 1,
        localReadStartedAt: DateTime.utc(2026),
        localReadCompletedAt: DateTime.utc(2026),
        activeDevice: const Device(
          id: 'fixture-active-device',
          name: 'Fixture active device',
          isActive: true,
        ),
      );

      final context = bridge.current();
      expect(context?.targetDeviceId, 'fixture-active-device');
      expect(context?.forcedDeviceId, isNull);
    },
  );
}
