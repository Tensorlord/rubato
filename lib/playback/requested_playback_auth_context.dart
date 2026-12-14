import '../auth/auth_session.dart';
import '../auth/token_store.dart';
import '../trackwatch/playback_observation_owner.dart';
import 'requested_playback_command_coordinator.dart';

/// Converts the auth owner's opaque durable context into command validity
/// evidence. Unavailable/uncertain state deliberately returns null.
class RequestedPlaybackAuthContextBridge {
  RequestedPlaybackAuthContextBridge({
    required this.session,
    required this.latestObservation,
    this.forceDeviceId,
  });

  final AuthSession session;
  final PlaybackObservation? Function() latestObservation;
  final String? Function()? forceDeviceId;
  int _generation = 0;
  String? _lastId;

  String? authorizationSessionId() {
    final context = session.authorizationSession;
    if (context.availability != AuthorizationSessionAvailability.available ||
        context.id == null ||
        context.id!.isEmpty) {
      return null;
    }
    return context.id;
  }

  RequestedPlaybackCommandContext? current() {
    final currentAuthorizationSessionId = authorizationSessionId();
    if (currentAuthorizationSessionId == null) {
      return null;
    }
    final forcedDeviceId = forceDeviceId?.call();
    final targetDeviceId =
        forcedDeviceId ?? latestObservation()?.activeDevice?.id;
    if (targetDeviceId == null || targetDeviceId.isEmpty) return null;
    if (_lastId != currentAuthorizationSessionId) {
      _lastId = currentAuthorizationSessionId;
      _generation++;
    }
    return RequestedPlaybackCommandContext(
      authorizationSessionId: currentAuthorizationSessionId,
      authorizationGeneration: _generation,
      targetDeviceId: targetDeviceId,
      forcedDeviceId: forcedDeviceId,
    );
  }
}
