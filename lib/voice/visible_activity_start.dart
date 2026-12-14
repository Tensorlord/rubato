import '../core/spotify_launch_channel.dart';
import 'voice_service_supervisor.dart';

/// How often and how long the app looks for the phone as a Spotify device
/// after Spotify was connected in the background. Spotify needs a moment to
/// list itself; the first device lookup of the app start ran before Spotify
/// was connected and its result is stale.
const int deviceLookupAttempts = 6;
const Duration deviceLookupInterval = Duration(seconds: 2);

/// The visible start of an app: enables listening, waits for the supervisor to
/// settle, then commits the one Spotify connection decision of this Activity
/// start ([decideSpotifyConnection]).
///
/// [restoreAuth] resolves startup sign-in before the enable, so a transient
/// `restoring` state is not recorded as a refusal.
Future<SpotifyConnectOutcome> completeVisibleActivityStart({
  required VoiceServiceSupervisor supervisor,
  required SpotifyLaunchChannel launchChannel,
  required String spotifyClientId,
  required String spotifyRedirectUri,
  required Future<bool> Function() refreshDevices,
  Future<void> Function()? restoreAuth,
  Future<void> Function(Duration duration) delay = _wait,
}) async {
  if (restoreAuth != null) await restoreAuth();
  await supervisor.start();
  return decideSpotifyConnection(
    supervisor: supervisor,
    launchChannel: launchChannel,
    spotifyClientId: spotifyClientId,
    spotifyRedirectUri: spotifyRedirectUri,
    refreshDevices: refreshDevices,
    delay: delay,
  );
}

/// The decision step of one Activity start: waits for the supervisor to
/// settle, so the microphone service start comes first when it is wanted, then
/// asks native code for the one automatic Spotify connection. The attempt does
/// not depend on whether wake listening is on or the service started; the
/// foreground-service state is passed for the decision log only. This step
/// neither enables listening nor restores auth.
///
/// When Spotify was connected, [refreshDevices] is called until it reports a
/// final answer (true: a device was found, or the lookup failed for a reason
/// another attempt cannot fix) or [deviceLookupAttempts] are used, so the
/// device state shown and used by the first command is not the one read before
/// Spotify was running. [delay] is injectable for tests.
Future<SpotifyConnectOutcome> decideSpotifyConnection({
  required VoiceServiceSupervisor supervisor,
  required SpotifyLaunchChannel launchChannel,
  required String spotifyClientId,
  required String spotifyRedirectUri,
  required Future<bool> Function() refreshDevices,
  Future<void> Function(Duration duration) delay = _wait,
}) async {
  await supervisor.settled();
  final outcome = await launchChannel.finishFreshStart(
    // Reaching this point is "the visible enable has settled"; the user's
    // listening switch is not an input of the decision.
    visibleEnableCompleted: true,
    foregroundServiceStarted:
        supervisor.lifecycle == VoiceServiceLifecycle.running,
    clientId: spotifyClientId,
    redirectUri: spotifyRedirectUri,
  );
  if (outcome == SpotifyConnectOutcome.connected) {
    for (var attempt = 0; attempt < deviceLookupAttempts; attempt++) {
      if (await refreshDevices()) break;
      if (attempt < deviceLookupAttempts - 1) await delay(deviceLookupInterval);
    }
  }
  return outcome;
}

/// One decision per Activity start, not per Flutter engine.
///
/// A start that creates the engine runs the whole visible start from the first
/// frame ([engineStarted]). A launcher start that attaches to an engine whose
/// `main()` already ran is reported by native code ([activityStarted]); it runs
/// only the decision step, so it neither restores auth nor enables listening
/// against the user's switch. Native code decides whether an attempt is made
/// at all (one per fresh launcher start); a [SpotifyConnectOutcome.notAttempted]
/// answer says nothing about Spotify and is not recorded.
class VisibleActivityStarts {
  VisibleActivityStarts({
    required this.supervisor,
    required this.launchChannel,
    required this.spotifyClientId,
    required this.spotifyRedirectUri,
    required this.refreshDevices,
    required this.record,
    this.restoreAuth,
    this.delay = _wait,
  }) {
    launchChannel.listenForVisibleActivityStarts(activityStarted);
  }

  final VoiceServiceSupervisor supervisor;
  final SpotifyLaunchChannel launchChannel;
  final String spotifyClientId;
  final String spotifyRedirectUri;
  final Future<bool> Function() refreshDevices;
  final Future<void> Function(SpotifyConnectOutcome outcome) record;
  final Future<void> Function()? restoreAuth;
  final Future<void> Function(Duration duration) delay;

  bool _engineStartBegan = false;

  /// The first frame of a new engine: auth restore, visible enable, decision.
  Future<void> engineStarted() async {
    _engineStartBegan = true;
    await _record(
      await completeVisibleActivityStart(
        supervisor: supervisor,
        launchChannel: launchChannel,
        spotifyClientId: spotifyClientId,
        spotifyRedirectUri: spotifyRedirectUri,
        refreshDevices: refreshDevices,
        restoreAuth: restoreAuth,
        delay: delay,
      ),
    );
  }

  /// A later Activity start on this engine. Before the engine's own first
  /// frame the report is dropped: that frame runs the decision.
  Future<void> activityStarted() async {
    if (!_engineStartBegan) return;
    await _record(
      await decideSpotifyConnection(
        supervisor: supervisor,
        launchChannel: launchChannel,
        spotifyClientId: spotifyClientId,
        spotifyRedirectUri: spotifyRedirectUri,
        refreshDevices: refreshDevices,
        delay: delay,
      ),
    );
  }

  Future<void> _record(SpotifyConnectOutcome outcome) async {
    if (outcome == SpotifyConnectOutcome.notAttempted) return;
    await record(outcome);
  }
}

Future<void> _wait(Duration duration) => Future<void>.delayed(duration);
