import 'package:flutter/services.dart';

/// How an attempt to connect to Spotify ended: the one automatic attempt of an
/// app start or the user-started approval step. The names are the wire names
/// sent by the native side; an unknown name is [failed].
enum SpotifyConnectOutcome {
  /// Not a fresh launcher start, or this app start already used its attempt.
  notAttempted,
  connected,
  authorizationRequired,
  spotifyMissing,
  notLoggedIn,
  offline,
  unsupported,
  serviceRefused,
  timedOut,
  notConfigured,
  failed;

  static SpotifyConnectOutcome fromWireName(Object? name) {
    for (final outcome in values) {
      if (outcome.name == name) return outcome;
    }
    return failed;
  }
}

/// Native boundary for the one automatic Spotify connection of an app start,
/// the user-started approval step and explicit Spotify recovery taps.
class SpotifyLaunchChannel {
  static const MethodChannel _channel = MethodChannel(
    'rubato/spotify_launch',
  );

  /// Commits the one decision of this Activity start. Native code makes no
  /// attempt for every origin except the first delivery of the Activity when
  /// it is a launcher delivery, and consumes refusals without retrying. The
  /// attempt does not depend on the foreground service:
  /// [foregroundServiceStarted] is only reported in the decision log line.
  /// Spotify is connected in the background; its screen is not opened.
  /// Completes when the connection attempt ended.
  Future<SpotifyConnectOutcome> finishFreshStart({
    required bool visibleEnableCompleted,
    required bool foregroundServiceStarted,
    required String clientId,
    required String redirectUri,
  }) async {
    try {
      return SpotifyConnectOutcome.fromWireName(
        await _channel.invokeMethod<String>(
          'finishFreshStart',
          <String, Object>{
            'visibleEnableCompleted': visibleEnableCompleted,
            'foregroundServiceStarted': foregroundServiceStarted,
            'clientId': clientId,
            'redirectUri': redirectUri,
          },
        ),
      );
    } on PlatformException catch (_) {
      return SpotifyConnectOutcome.failed;
    } on MissingPluginException {
      return SpotifyConnectOutcome.failed;
    }
  }

  /// Calls [onStarted] when native code reports a new Activity start that
  /// attached to this already running engine (a launcher start that reused
  /// the cached engine) and whose one decision is still open. A start that
  /// created the engine is not reported: its first frame runs the decision.
  void listenForVisibleActivityStarts(Future<void> Function() onStarted) {
    _channel.setMethodCallHandler((call) async {
      if (call.method != 'visibleActivityStarted') {
        throw MissingPluginException();
      }
      await onStarted();
      return null;
    });
  }

  /// The one-time approval step, started by a user tap in the visible app:
  /// connects to Spotify and lets Spotify show its authorization view. It
  /// does not use the app-start decision of [finishFreshStart]. Completes with
  /// the typed result of that one attempt; [SpotifyConnectOutcome.notAttempted]
  /// when the app was not in the foreground or another attempt was still open.
  Future<SpotifyConnectOutcome> authorizeBackgroundConnection({
    required String clientId,
    required String redirectUri,
  }) async {
    try {
      return SpotifyConnectOutcome.fromWireName(
        await _channel.invokeMethod<String>(
          'authorizeSpotifyConnection',
          <String, Object>{'clientId': clientId, 'redirectUri': redirectUri},
        ),
      );
    } on PlatformException catch (_) {
      return SpotifyConnectOutcome.failed;
    } on MissingPluginException {
      return SpotifyConnectOutcome.failed;
    }
  }

  /// Opens Spotify only from a user action; unavailable on missing installs.
  Future<bool> openForRecovery() async {
    try {
      return await _channel.invokeMethod<bool>('openSpotifyForRecovery') ??
          false;
    } on PlatformException catch (_) {
      return false;
    } on MissingPluginException {
      return false;
    }
  }
}
