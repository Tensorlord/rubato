// After the microphone service ends from outside (Active apps Stop, any
// terminal stop) or the microphone permission is lost, the supervisor and the
// voice controller agree on a truthful non-listening state, nothing restarts
// the service without a visible action, and that action resumes listening
// (only a visible user restart resumes it).
import 'dart:async';

import 'package:fake_async/fake_async.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/permissions_hub.dart';
import 'package:rubato/voice/voice_controller.dart';
import 'package:rubato/voice/voice_service_channel.dart';
import 'package:rubato/voice/voice_service_supervisor.dart';

import '../helpers/voice_listening_rig.dart';

/// The terminal events a service can end with when the app did not ask for it.
enum _Loss {
  externalStop('an external stop reported as not user-initiated'),
  externalStopWithoutReminder('an external stop reported as user-initiated'),
  nativePermissionRevocation('a native stop for a permission revocation'),
  visiblePermissionRecheck('a visible microphone permission recheck');

  const _Loss(this.description);
  final String description;
}

void main() {
  late VoiceListeningRig rig;

  Future<void> settle() => Future<void>.delayed(Duration.zero);

  // The composition of main.dart (composeVoiceListening) on scripted seams,
  // enabled the way the visible start enables it.
  Future<void> compose() async {
    rig = VoiceListeningRig();
    await rig.supervisor.enableListening();
    await settle();
  }

  void lose(_Loss loss) {
    switch (loss) {
      case _Loss.externalStop:
        rig.channel.emitServiceStopped(userInitiated: false);
      case _Loss.externalStopWithoutReminder:
        rig.channel.emitServiceStopped(userInitiated: true);
      case _Loss.nativePermissionRevocation:
        rig.channel.emitServiceStopped(
          userInitiated: false,
          permissionRevoked: true,
        );
      case _Loss.visiblePermissionRecheck:
        rig.channel.emitMicrophonePermissionRechecked(granted: false);
    }
  }

  test('the composition listens before the loss (control)', () async {
    await compose();

    expect(rig.supervisor.desiredListening, isTrue);
    expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
    expect(rig.controller.state, VoicePipelineState.listening);
    expect(rig.controller.listeningPhase, VoiceListeningPhase.armed);
  });

  for (final loss in _Loss.values) {
    group(loss.description, () {
      test('leaves the supervisor and the controller not listening', () async {
        await compose();

        lose(loss);
        await settle();

        expect(rig.supervisor.desiredListening, isFalse);
        expect(rig.supervisor.lifecycle, isNot(VoiceServiceLifecycle.running));
        expect(rig.controller.state, VoicePipelineState.idle);
        expect(rig.controller.listeningPhase, VoiceListeningPhase.stopped);
        expect(rig.controller.wakeEligible, isFalse);
        expect(rig.wake.stops, greaterThanOrEqualTo(1));
      });

      test('no service start is attempted without a visible action', () async {
        await compose();
        lose(loss);
        await settle();
        final startsAfterLoss = rig.channel.startCalls;

        await rig.supervisor.sync(); // auth refresh, settings change, resume
        await rig.supervisor.onActivityVisible();
        await settle();

        expect(startsAfterLoss, 1);
        expect(rig.channel.startCalls, 1);
        expect(rig.wake.starts, 1);
        expect(rig.controller.state, VoicePipelineState.idle);
        expect(rig.supervisor.desiredListening, isFalse);
      });

      test('the watchdog does not restart it', () async {
        fakeAsync((async) {
          unawaited(compose());
          async.elapse(const Duration(milliseconds: 1));
          expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
          lose(loss);
          async.elapse(const Duration(milliseconds: 1));
          rig.channel.running = false;

          async.elapse(const Duration(minutes: 20));
          async.flushMicrotasks();

          expect(rig.channel.startCalls, 1);
          expect(rig.supervisor.desiredListening, isFalse);
          expect(rig.controller.state, VoicePipelineState.idle);
        });
      });

      test('a visible enable resumes listening under a fresh run', () async {
        await compose();
        lose(loss);
        await settle();
        if (loss == _Loss.nativePermissionRevocation ||
            loss == _Loss.visiblePermissionRecheck) {
          // The user grants the permission again in the guided re-grant.
          rig.hub.micState = PermissionState.granted;
        }

        await rig.supervisor.enableListening();
        await settle();

        expect(rig.channel.startCalls, 2);
        expect(rig.supervisor.desiredListening, isTrue);
        expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
        expect(rig.controller.state, VoicePipelineState.listening);
        expect(rig.runGuard.begin().isCurrent, isTrue);
      });
    });
  }
}
