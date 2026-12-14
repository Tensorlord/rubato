import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/voice_session_coordinator.dart';

void main() {
  final fixture = jsonDecode(
    File('test/voice/fixtures/voice_session_cases.json').readAsStringSync(),
  ) as Map<String, dynamic>;
  final cases = fixture['cases'] as Map<String, dynamic>;
  const firstService = 1;
  const secondService = 2;

  for (final entry in cases.entries) {
    test(entry.key, () {
      final coordinator = VoiceSessionCoordinator();
      VoiceCaptureLease? current;
      VoiceCaptureLease? previous;
      for (final raw in entry.value as List<dynamic>) {
        final step = raw as Map<String, dynamic>;
        switch (step['action']) {
          case 'ready':
            coordinator.setAuthenticated(true);
            coordinator.setMicrophoneGranted(true);
            coordinator.setWakeEnabled(true);
            coordinator.setWakeAvailable(true);
            coordinator.setWakeIntentReady(true);
            coordinator.setVisible(true);
            coordinator.serviceStarted(firstService);
          case 'activityReady':
            coordinator.setAuthenticated(true);
            coordinator.setMicrophoneGranted(true);
            coordinator.setVisible(true);
          case 'beginRoute':
            previous = current;
            current = coordinator.beginCapture(routeRequired: true);
          case 'beginRejected':
            expect(coordinator.beginCapture(routeRequired: true), isNull);
          case 'tap':
            previous = current;
            current = coordinator.beginCapture(
              routeRequired: true,
              userInitiated: true,
            );
          case 'tapRejected':
            expect(
              coordinator.beginCapture(
                routeRequired: true,
                userInitiated: true,
              ),
              isNull,
            );
          case 'resume':
            coordinator.resume();
          case 'wakeOff':
            coordinator.setWakeEnabled(false);
          case 'stop':
            coordinator.stop();
          case 'visible':
            coordinator.setVisible(true);
          case 'hidden':
            coordinator.setVisible(false);
          case 'logout':
            coordinator.setAuthenticated(false);
          case 'permissionLost':
            coordinator.setMicrophoneGranted(false);
          case 'login':
            coordinator.setAuthenticated(true);
          case 'serviceRetired':
            coordinator.serviceRetired(firstService);
          case 'newService':
            coordinator.serviceStarted(secondService);
          case 'oldServiceDestroyed':
            coordinator.serviceDestroyed(firstService);
          case 'microphoneReleased':
            coordinator.microphoneReleased(current!.generation);
          case 'routeReleased':
            coordinator.routeSettled(current!.generation, released: true);
          case 'routeUnavailable':
            coordinator.routeSettled(current!.generation, released: false);
          case 'oldRouteReleased':
            coordinator.routeSettled(previous!.generation, released: true);
          case 'oldRouteUnavailable':
            coordinator.routeSettled(previous!.generation, released: false);
          case 'oldCaptureReleased':
            coordinator.microphoneReleased(previous!.generation);
            coordinator.routeSettled(previous.generation, released: true);
          default:
            fail('Unknown fixture action: ${step['action']}');
        }
        final reason = '${entry.key}: ${step['action']}';
        if (step.containsKey('lease')) {
          expect(
            coordinator.activeLease != null,
            step['lease'],
            reason: reason,
          );
        }
        if (step.containsKey('serviceBound')) {
          expect(current?.serviceBound, step['serviceBound'], reason: reason);
        }
        if (step.containsKey('cancelled')) {
          expect(current?.cancelled, step['cancelled'], reason: reason);
        }
        if (step.containsKey('stopped')) {
          expect(coordinator.stopped, step['stopped'], reason: reason);
        }
        if (step.containsKey('captureStopped')) {
          expect(
            coordinator.captureStopped,
            step['captureStopped'],
            reason: reason,
          );
        }
        if (step.containsKey('wakeWanted')) {
          expect(coordinator.wakeWanted, step['wakeWanted'], reason: reason);
        }
        if (step.containsKey('refusal')) {
          expect(
            coordinator.captureRefusal(userInitiated: true)?.name,
            step['refusal'],
            reason: reason,
          );
        }
        if (step.containsKey('cleanupUnavailable')) {
          expect(
            coordinator.routeCleanupUnavailable,
            step['cleanupUnavailable'],
            reason: reason,
          );
        }
        if (step.containsKey('demand')) {
          expect(coordinator.serviceDemand, step['demand'], reason: reason);
        }
      }
    });
  }
  group('an unconfirmed microphone release', () {
    VoiceSessionCoordinator ready() => VoiceSessionCoordinator()
      ..setAuthenticated(true)
      ..setMicrophoneGranted(true)
      ..setVisible(true);

    test('blocks the next capture until the route of the same capture settles '
        'as released, and reports the confirmation once', () {
      final coordinator = ready();
      final confirmed = <int>[];
      coordinator.onMicrophoneReleaseConfirmed = confirmed.add;
      final lease = coordinator.beginCapture(routeRequired: true)!;
      coordinator.microphoneReleaseUnconfirmed(lease.generation);
      expect(coordinator.beginCapture(routeRequired: true), isNull);

      // A settlement of another capture says nothing about this reader.
      coordinator.routeSettled(lease.generation + 7, released: true);
      expect(coordinator.beginCapture(routeRequired: true), isNull);
      // A start that never held a route is no evidence either.
      coordinator.routeSettled(
        lease.generation,
        released: true,
        acquired: false,
      );
      expect(coordinator.beginCapture(routeRequired: true), isNull);
      expect(confirmed, isEmpty);

      coordinator.routeSettled(lease.generation, released: true);
      expect(confirmed, [lease.generation]);
      expect(coordinator.activeLease, isNull);
      expect(coordinator.beginCapture(routeRequired: true), isNotNull);
    });

    test('is confirmed at once when the route had already settled', () {
      final coordinator = ready();
      final confirmed = <int>[];
      coordinator.onMicrophoneReleaseConfirmed = confirmed.add;
      final lease = coordinator.beginCapture(routeRequired: true)!;
      coordinator.routeSettled(lease.generation, released: true);
      expect(coordinator.activeLease, isNotNull, reason: 'microphone unknown');
      coordinator.microphoneReleaseUnconfirmed(lease.generation);
      expect(confirmed, [lease.generation]);
      expect(coordinator.beginCapture(routeRequired: true), isNotNull);
    });

    test('after a release deadline without an edge ends with the late edge',
        () {
      final coordinator = ready();
      final lease = coordinator.beginCapture(routeRequired: true)!;
      coordinator.routeSettled(lease.generation, released: false);
      coordinator.microphoneReleaseUnconfirmed(lease.generation);
      expect(coordinator.routeCleanupUnavailable, isTrue);
      expect(coordinator.beginCapture(routeRequired: true), isNull);

      coordinator.routeSettled(lease.generation, released: true);
      expect(coordinator.routeCleanupUnavailable, isFalse);
      expect(coordinator.beginCapture(routeRequired: true), isNotNull);
    });

    test('a route that is not held is never confirmed by a settlement; only '
        'an explicit tap native admits ends the wait', () {
      final coordinator = ready();
      final confirmed = <int>[];
      coordinator.onMicrophoneReleaseConfirmed = confirmed.add;
      final lease = coordinator.beginCapture(routeRequired: false)!;
      coordinator.microphoneReleaseUnconfirmed(lease.generation);
      coordinator.routeSettled(
        lease.generation,
        released: true,
        acquired: false,
      );
      expect(coordinator.beginCapture(routeRequired: false), isNull);
      expect(confirmed, isEmpty);

      // A tap is admitted: native's idle gate decides whether it may run.
      final tap = coordinator.beginCapture(
        routeRequired: true,
        retryUnconfirmedRelease: true,
      );
      expect(tap, isNotNull);
      expect(coordinator.activeLease, same(tap));
      // Native opened it, so no earlier reader runs.
      coordinator.microphoneFreeAtStart();
      expect(confirmed, [lease.generation]);
    });

    test('a route past its release deadline whose reader exits without an '
        'edge admits an explicit tap, and a wake start still waits', () {
      final coordinator = ready();
      final lease = coordinator.beginCapture(routeRequired: true)!;
      coordinator.routeSettled(lease.generation, released: false);
      coordinator.microphoneReleaseUnconfirmed(lease.generation);
      expect(coordinator.beginCapture(routeRequired: true), isNull);

      final tap = coordinator.beginCapture(
        routeRequired: true,
        retryUnconfirmedRelease: true,
      );
      expect(tap, isNotNull);
      coordinator.microphoneFreeAtStart();
      coordinator.routeSettled(tap!.generation, released: true);
      coordinator.microphoneReleased(tap.generation);
      expect(coordinator.routeCleanupUnavailable, isFalse);
      expect(coordinator.beginCapture(routeRequired: true), isNotNull);
    });

    test('a retry tap that replaces a phone fallback capture leaves nothing '
        'outstanding once it ends, so the service demand ends too', () {
      final coordinator = ready()..serviceStarted(1);
      final fallback = coordinator.beginCapture(routeRequired: false)!;
      expect(fallback.serviceBound, isTrue);
      coordinator.microphoneReleaseUnconfirmed(fallback.generation);

      final tap = coordinator.beginCapture(
        routeRequired: true,
        retryUnconfirmedRelease: true,
      )!;
      coordinator.microphoneFreeAtStart();
      coordinator.microphoneReleased(tap.generation);
      coordinator.routeSettled(tap.generation, released: true);

      // The fallback held no route: nothing about it is left to settle.
      expect(coordinator.releaseOutstanding, isFalse);
      expect(coordinator.serviceDemand, isFalse);
    });

    test('a capture whose microphone release is still unknown blocks even an '
        'explicit tap', () {
      final coordinator = ready();
      final lease = coordinator.beginCapture(routeRequired: true)!;
      coordinator.routeSettled(lease.generation, released: false);
      expect(
        coordinator.beginCapture(
          routeRequired: true,
          retryUnconfirmedRelease: true,
        ),
        isNull,
      );
    });
  });
}
