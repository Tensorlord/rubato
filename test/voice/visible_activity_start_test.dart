// The one Spotify connection decision of an Activity start: it waits for the
// settled supervisor state, does not depend on wake listening, and runs again
// for a later Activity start on the same engine (native code decides).
import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/spotify_launch_channel.dart';
import 'package:rubato/voice/visible_activity_start.dart';

import '../helpers/voice_listening_rig.dart';

class _RecordingLaunchChannel extends SpotifyLaunchChannel {
  final List<
    ({bool enabled, bool started, String clientId, String redirectUri})
  >
  decisions = [];

  /// What native code answers: the gate decides, whatever the service state.
  /// The first decision of an Activity start connects, a repeat on the same
  /// Activity does not.
  final List<SpotifyConnectOutcome> answers = [];
  Future<void> Function()? activityStartListener;

  @override
  void listenForVisibleActivityStarts(Future<void> Function() onStarted) {
    activityStartListener = onStarted;
  }

  @override
  Future<SpotifyConnectOutcome> finishFreshStart({
    required bool visibleEnableCompleted,
    required bool foregroundServiceStarted,
    required String clientId,
    required String redirectUri,
  }) async {
    decisions.add((
      enabled: visibleEnableCompleted,
      started: foregroundServiceStarted,
      clientId: clientId,
      redirectUri: redirectUri,
    ));
    return answers.isEmpty
        ? SpotifyConnectOutcome.connected
        : answers.removeAt(0);
  }
}

const _clientId = 'client';
const _redirectUri = 'app://callback';

void main() {
  late VoiceListeningRig rig;
  late _RecordingLaunchChannel launch;
  late List<Duration> delays;
  late int lookups;
  late List<bool> lookupAnswers;

  Future<SpotifyConnectOutcome> completeStart({
    Future<void> Function()? restoreAuth,
  }) => completeVisibleActivityStart(
    supervisor: rig.supervisor,
    launchChannel: launch,
    spotifyClientId: _clientId,
    spotifyRedirectUri: _redirectUri,
    refreshDevices: () async {
      final answer = lookups < lookupAnswers.length
          ? lookupAnswers[lookups]
          : false;
      lookups++;
      return answer;
    },
    restoreAuth: restoreAuth,
    delay: (duration) async => delays.add(duration),
  );

  setUp(() {
    delays = [];
    lookups = 0;
    lookupAnswers = [true];
    // The composition of main.dart, with the wake word on.
    rig = VoiceListeningRig();
    launch = _RecordingLaunchChannel();
  });

  test('waits for the settled state and makes exactly one attempt on a '
      'positive foreground acknowledgement', () async {
    final confirmation = Completer<bool>();
    final requestObserved = Completer<void>();
    rig.channel.pendingForegroundConfirmation = confirmation;
    rig.channel.startRequestObserved = requestObserved;
    rig.channel.onStop = () => rig.channel.emitServiceStopped(
      userInitiated: true,
      requestedByDart: true,
    );

    final done = completeStart(
      // The auth restore queues a reconciliation of its own.
      restoreAuth: () async => unawaited(rig.supervisor.sync()),
    );
    await requestObserved.future;
    await Future<void>.delayed(Duration.zero);
    expect(launch.decisions, isEmpty, reason: 'the start is not settled yet');

    confirmation.complete(true);
    await done;

    expect(launch.decisions, [
      (
        enabled: true,
        started: true,
        clientId: _clientId,
        redirectUri: _redirectUri,
      ),
    ]);
    expect(rig.channel.startCalls, 1);
    expect(rig.channel.stopCalls, 0);
  });

  test('a refused service start is still committed once, as not started, and '
      'the connection follows', () async {
    rig.channel.startAccepted = false;

    final outcome = await completeStart();

    expect(launch.decisions.single.started, isFalse);
    expect(outcome, SpotifyConnectOutcome.connected);
    expect(lookups, 1);
  });

  test('with wake listening off the decision is committed once and the device '
      'lookups run after the connection', () async {
    rig.coordinator.setWakeEnabled(false);
    lookupAnswers = [false, true];

    final outcome = await completeStart();

    expect(
      rig.channel.startCalls,
      0,
      reason: 'no microphone service is wanted',
    );
    expect(launch.decisions, [
      (
        enabled: true,
        started: false,
        clientId: _clientId,
        redirectUri: _redirectUri,
      ),
    ]);
    expect(outcome, SpotifyConnectOutcome.connected);
    expect(lookups, 2);
  });

  test(
    'auth is restored before the visible enable starts the service',
    () async {
      int? startsDuringRestore;

      await completeStart(
        restoreAuth: () async => startsDuringRestore = rig.channel.startCalls,
      );

      expect(startsDuringRestore, 0);
      expect(rig.channel.startCalls, 1);
    },
  );

  test('after a connection the device lookup repeats until a device is '
      'found', () async {
    lookupAnswers = [false, false, true];

    final outcome = await completeStart();

    expect(outcome, SpotifyConnectOutcome.connected);
    expect(lookups, 3);
    expect(delays, [deviceLookupInterval, deviceLookupInterval]);
  });

  test('the device lookup gives up after the bounded attempts', () async {
    lookupAnswers = [];

    await completeStart();

    expect(lookups, deviceLookupAttempts);
    expect(delays.length, deviceLookupAttempts - 1);
  });

  group('one decision per Activity start', () {
    late List<SpotifyConnectOutcome> recorded;
    late VisibleActivityStarts starts;

    setUp(() {
      recorded = [];
      starts = VisibleActivityStarts(
        supervisor: rig.supervisor,
        launchChannel: launch,
        spotifyClientId: _clientId,
        spotifyRedirectUri: _redirectUri,
        refreshDevices: () async {
          lookups++;
          return true;
        },
        record: (outcome) async => recorded.add(outcome),
        delay: (duration) async => delays.add(duration),
      );
    });

    test('a later Activity start on the same engine runs the decision again '
        'without restoring auth or enabling listening', () async {
      rig.coordinator.setWakeEnabled(false);
      await starts.engineStarted();
      final startsAfterEngine = rig.channel.startCalls;
      await rig.supervisor.stopListening();
      final desiredBefore = rig.supervisor.desiredListening;

      await launch.activityStartListener!();

      expect(launch.decisions.length, 2);
      expect(rig.channel.startCalls, startsAfterEngine);
      expect(rig.supervisor.desiredListening, desiredBefore);
      expect(desiredBefore, isFalse);
      expect(recorded, [
        SpotifyConnectOutcome.connected,
        SpotifyConnectOutcome.connected,
      ]);
    });

    test('a report before the first frame of the engine is dropped', () async {
      await launch.activityStartListener!();

      expect(launch.decisions, isEmpty);
    });

    test(
      'a notAttempted answer is not recorded and starts no lookup',
      () async {
        launch.answers.add(SpotifyConnectOutcome.notAttempted);

        await starts.engineStarted();

        expect(launch.decisions.length, 1);
        expect(recorded, isEmpty);
        expect(lookups, 0);
      },
    );

    test('a failed attempt is recorded', () async {
      launch.answers.add(SpotifyConnectOutcome.authorizationRequired);

      await starts.engineStarted();

      expect(recorded, [SpotifyConnectOutcome.authorizationRequired]);
      expect(lookups, 0);
    });
  });
}
