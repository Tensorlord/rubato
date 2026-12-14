// Desired-listening authority: the
// supervisor owns the user's wish to listen independently of utterance state;
// Stop, permission loss and service replacement retire the run generation and
// leave a truthful non-listening state that only a visible user action ends.
// Every test runs the composition lib/main.dart builds (the shared rig): a
// supervisor with its coordinator, the controller, the run guard, the capture
// release and the binding.
import 'dart:async';

import 'package:fake_async/fake_async.dart';
import 'package:flutter/widgets.dart' show AppLifecycleState;
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/permissions_hub.dart';
import 'package:rubato/voice/voice_controller.dart';
import 'package:rubato/voice/voice_run_guard.dart';
import 'package:rubato/voice/voice_service_channel.dart';
import 'package:rubato/voice/voice_service_supervisor.dart';

import '../helpers/voice_listening_rig.dart';

void main() {
  late VoiceListeningRig rig;

  setUp(() {
    rig = VoiceListeningRig();
    // The capture release is observable as the wake engine stop; the log
    // orders it against the native calls.
    rig.wake.onStop = () async => rig.channel.calls.add('releaseCapture');
  });

  group('visible Activity boundary', () {
    test('resumed, inactive and not-yet-reported count as visible', () {
      expect(isActivityVisible(AppLifecycleState.resumed), isTrue);
      expect(isActivityVisible(AppLifecycleState.inactive), isTrue);
      expect(isActivityVisible(null), isTrue);
    });

    test('paused, hidden and detached do not', () {
      expect(isActivityVisible(AppLifecycleState.paused), isFalse);
      expect(isActivityVisible(AppLifecycleState.hidden), isFalse);
      expect(isActivityVisible(AppLifecycleState.detached), isFalse);
    });
  });

  group('desired listening', () {
    test('a visible enable records the wish and starts the service', () async {
      await rig.enable();

      expect(rig.supervisor.desiredListening, isTrue);
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
      expect(rig.channel.startCalls, 1);
      expect(rig.controller.state, VoicePipelineState.listening);
    });

    test('does not depend on any utterance state: a run in flight leaves the '
        'wish and the service untouched', () async {
      await rig.enable();

      final run = rig.runGuard.begin(); // an utterance is being processed
      await rig.supervisor.sync();

      expect(run.isCurrent, isTrue);
      expect(rig.supervisor.desiredListening, isTrue);
      expect(rig.channel.stopCalls, 0);
    });

    test('a hidden Activity never starts the microphone service, the start '
        'happens when the Activity is visible again', () async {
      rig.activityVisible = false;

      await rig.enable();
      expect(rig.channel.startCalls, 0);
      expect(rig.supervisor.desiredListening, isTrue);
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.off);

      rig.activityVisible = true;
      await rig.supervisor.onActivityVisible();
      await rig.settle();
      expect(rig.channel.startCalls, 1);
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
      expect(rig.controller.state, VoicePipelineState.listening);
    });

    test('listening continues while Home or another app is in front', () async {
      await rig.enable();

      rig.activityVisible = false; // user pressed Home
      await rig.supervisor.sync(); // auth refresh etc. while hidden

      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
      expect(rig.channel.stopCalls, 0);
      expect(rig.channel.startCalls, 1);
    });

    test(
      'a pending hidden start is forgotten when the user stops first',
      () async {
        rig.activityVisible = false;
        await rig.enable();
        await rig.supervisor.stopListening();

        rig.activityVisible = true;
        await rig.supervisor.onActivityVisible();

        expect(rig.channel.startCalls, 0);
        expect(rig.supervisor.desiredListening, isFalse);
      },
    );
  });

  group('Stop', () {
    test('releases Dart capture before issuing the native stop', () async {
      await rig.enable();
      rig.channel.calls.clear();

      await rig.supervisor.stopListening();

      final calls = rig.channel.calls;
      expect(calls.first, 'releaseCapture');
      expect(calls.where((call) => call == 'stopService'), hasLength(1));
      expect(calls.last, 'stopService');
    });

    test('does not issue the native stop while capture is still being '
        'released', () async {
      final release = Completer<void>();
      await rig.enable();
      rig.channel.calls.clear();
      rig.wake.onStop = () async {
        rig.channel.calls.add('releaseCapture');
        await release.future;
      };

      final stopping = rig.supervisor.stopListening();
      await pumpEventQueue();
      expect(rig.channel.calls, ['releaseCapture']);

      release.complete();
      await stopping;
      expect(rig.channel.calls.first, 'releaseCapture');
      expect(rig.channel.calls.last, 'stopService');
      expect(
        rig.channel.calls.where((call) => call == 'stopService'),
        hasLength(1),
      );
    });

    test('retires the in-flight run before capture release starts', () async {
      await rig.enable();
      final run = rig.runGuard.begin();
      bool? currentWhenReleasing;
      rig.wake.onStop = () async {
        currentWhenReleasing ??= run.isCurrent;
      };

      await rig.supervisor.stopListening();

      expect(currentWhenReleasing, isFalse);
      expect(
        run.ensureCurrent,
        throwsA(
          isA<VoiceRunRetired>().having(
            (e) => e.reason,
            'reason',
            VoiceRunRetirement.stop,
          ),
        ),
      );
    });

    test(
      'leaves a non-listening state that background sync cannot undo',
      () async {
        await rig.enable();
        await rig.supervisor.stopListening();

        await rig.supervisor.sync();
        await rig.settle();

        expect(rig.supervisor.desiredListening, isFalse);
        expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.off);
        expect(rig.channel.startCalls, 1); // only the original enable
        expect(rig.controller.state, VoicePipelineState.idle);
      },
    );

    test(
      'a later visible enable listens again under a fresh generation',
      () async {
        await rig.enable();
        await rig.supervisor.stopListening();

        await rig.enable();
        final run = rig.runGuard.begin();

        expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
        expect(run.isCurrent, isTrue);
        expect(rig.controller.state, VoicePipelineState.listening);
      },
    );

    test('the notification Stop action retires the run, releases capture and '
        'is not undone by sync', () async {
      await rig.enable();
      final run = rig.runGuard.begin();
      final stopsBefore = rig.wake.stops;

      rig.channel.emitServiceStopped(userInitiated: true);
      await rig.settle();
      await rig.supervisor.sync();

      expect(run.isCurrent, isFalse);
      expect(rig.wake.stops, greaterThan(stopsBefore));
      expect(rig.supervisor.desiredListening, isFalse);
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.off);
      expect(rig.channel.startCalls, 1);
    });

    test('a Dart-requested stop followed by a newer enable keeps the newer '
        'wish and its runs', () async {
      await rig.enable();
      // The stop is acknowledged by native for the service that was running;
      // the newer enable starts the next instance.
      final stopped = rig.channel.initialSnapshot!['serviceIdentity'] as int;
      rig.nextServiceInstance();

      final stopping = rig.supervisor.stopListening();
      final enabling = rig.supervisor.enableListening();
      await stopping;
      await enabling;
      final run = rig.runGuard.begin();
      // The native acknowledgement of the older stop arrives late.
      rig.channel.emitServiceStopped(
        userInitiated: true,
        requestedByDart: true,
        serviceIdentity: stopped,
        engineGeneration: 1,
      );
      await rig.settle();

      expect(rig.supervisor.desiredListening, isTrue);
      expect(run.isCurrent, isTrue);
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
    });
  });

  group('permission loss', () {
    test('a visible recheck that finds the microphone revoked retires the run '
        'and releases capture', () async {
      await rig.enable();
      final run = rig.runGuard.begin();
      final stopsBefore = rig.wake.stops;

      rig.channel.emitMicrophonePermissionRechecked(granted: false);
      await rig.settle();

      expect(run.isCurrent, isFalse);
      expect(rig.wake.stops, greaterThan(stopsBefore));
      expect(rig.supervisor.desiredListening, isFalse);
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.micDenied);
      expect(rig.controller.state, VoicePipelineState.idle);
    });

    test('native reports the stop as a permission revocation', () async {
      await rig.enable();
      final run = rig.runGuard.begin();
      final stopsBefore = rig.wake.stops;

      rig.channel.emitServiceStopped(
        userInitiated: false,
        permissionRevoked: true,
      );
      await rig.settle();

      expect(run.isCurrent, isFalse);
      expect(rig.wake.stops, greaterThan(stopsBefore));
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.micDenied);
    });

    test('sync after the grant returns does not revive listening, only a '
        'visible enable does', () async {
      await rig.enable();
      rig.channel.emitMicrophonePermissionRechecked(granted: false);
      await rig.settle();

      rig.hub.micState = PermissionState.granted;
      await rig.supervisor.sync();
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.micDenied);
      expect(rig.channel.startCalls, 1);

      await rig.enable(); // guided re-grant button
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
      expect(rig.channel.startCalls, 2);
      expect(rig.controller.state, VoicePipelineState.listening);
    });

    test('a granted recheck changes nothing', () async {
      await rig.enable();
      final run = rig.runGuard.begin();
      final stopsBefore = rig.wake.stops;

      rig.channel.emitMicrophonePermissionRechecked(granted: true);
      await rig.settle();

      expect(run.isCurrent, isTrue);
      expect(rig.supervisor.desiredListening, isTrue);
      expect(rig.wake.stops, stopsBefore);
    });
  });

  group('service replacement and destruction', () {
    test('an OEM stop of the old service retires its run, releases capture '
        'and ends the wish', () async {
      await rig.enable();
      final run = rig.runGuard.begin();
      final stopsBefore = rig.wake.stops;

      rig.channel.emitServiceStopped(userInitiated: false);
      await rig.settle();

      expect(
        run.ensureCurrent,
        throwsA(
          isA<VoiceRunRetired>().having(
            (e) => e.reason,
            'reason',
            VoiceRunRetirement.serviceReplacement,
          ),
        ),
      );
      expect(rig.wake.stops, greaterThan(stopsBefore));
      expect(rig.supervisor.desiredListening, isFalse);
      expect(
        rig.supervisor.lifecycle,
        VoiceServiceLifecycle.stoppedUnexpectedly,
      );
      expect(rig.controller.state, VoicePipelineState.idle);
    });

    test('background sync never restarts a destroyed service', () async {
      await rig.enable();
      rig.channel.emitServiceStopped(userInitiated: false);
      await rig.settle();

      await rig.supervisor.sync();

      expect(rig.channel.startCalls, 1);
    });

    test('the visible restart-reminder tap starts a new service under a fresh '
        'generation', () async {
      await rig.enable();
      final old = rig.runGuard.begin();
      rig.channel.emitServiceStopped(userInitiated: false);
      await rig.settle();

      rig.channel.emitRestartRequested();
      await rig.settle();
      final fresh = rig.runGuard.begin();

      expect(rig.channel.startCalls, 2);
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
      expect(old.isCurrent, isFalse);
      expect(fresh.isCurrent, isTrue);
      expect(rig.controller.state, VoicePipelineState.listening);
    });

    test('the watchdog finding a dead service retires the run and leaves the '
        'controller not listening', () {
      fakeAsync((async) {
        final fakeRig = VoiceListeningRig();
        unawaited(fakeRig.supervisor.start());
        async.flushMicrotasks();
        expect(fakeRig.supervisor.lifecycle, VoiceServiceLifecycle.running);
        final run = fakeRig.runGuard.begin();
        fakeRig.channel.running = false;

        async.elapse(const Duration(minutes: 5));
        async.flushMicrotasks();

        expect(run.isCurrent, isFalse);
        expect(fakeRig.wake.stops, greaterThanOrEqualTo(1));
        expect(
          fakeRig.supervisor.lifecycle,
          VoiceServiceLifecycle.stoppedUnexpectedly,
        );
        expect(fakeRig.controller.state, VoicePipelineState.idle);
      });
    });
  });

  group('notification state', () {
    // A new service instance starts from "stopped" in the notification, and
    // the binding then publishes the controller's phase.
    test('a started service shows stopped, then the armed controller phase '
        'once', () async {
      await rig.enable();

      expect(rig.controller.listeningPhase, VoiceListeningPhase.armed);
      expect(rig.channel.publishedPhases, [
        VoiceListeningPhase.stopped,
        VoiceListeningPhase.armed,
      ]);
    });

    test(
      'publishes only the privacy-safe phase while the service runs',
      () async {
        await rig.enable();
        rig.channel.publishedPhases.clear();

        await rig.supervisor.publishListeningPhase(
          VoiceListeningPhase.processing,
        );
        await rig.supervisor.publishListeningPhase(VoiceListeningPhase.armed);

        expect(rig.channel.publishedPhases, [
          VoiceListeningPhase.processing,
          VoiceListeningPhase.armed,
        ]);
      },
    );

    test('an unchanged phase is not published twice', () async {
      await rig.enable();
      rig.channel.publishedPhases.clear();

      await rig.supervisor.publishListeningPhase(VoiceListeningPhase.armed);

      expect(rig.channel.publishedPhases, isEmpty);
    });

    test('nothing is published when no service is running', () async {
      await rig.supervisor.publishListeningPhase(VoiceListeningPhase.armed);

      expect(rig.channel.publishedPhases, isEmpty);
    });

    test('a replacement service gets the phase again', () async {
      await rig.enable();
      rig.channel.emitServiceStopped(userInitiated: false);
      await rig.settle();
      rig.channel.publishedPhases.clear();
      rig.nextServiceInstance();

      await rig.enable();

      expect(rig.channel.publishedPhases, [
        VoiceListeningPhase.stopped,
        VoiceListeningPhase.armed,
      ]);
    });
  });
}
