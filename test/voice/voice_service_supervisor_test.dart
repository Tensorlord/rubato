// The mic-FGS lifecycle supervisor — start/stop decisions,
// denial degradation, and the 5-minute watchdog (fake_async driven). Every
// test runs the composition lib/main.dart builds (the shared rig:
// composeVoiceListening on scripted seams): the supervisor with its
// coordinator, run guard and capture release, the controller and the binding.
// All platform seams are faked; the Kotlin side is not exercised here.
import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:fake_async/fake_async.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/core/permissions_hub.dart';
import 'package:rubato/voice/voice_controller.dart';
import 'package:rubato/voice/voice_run_guard.dart';
import 'package:rubato/voice/voice_service_channel.dart';
import 'package:rubato/voice/voice_service_supervisor.dart';

import '../helpers/voice_listening_rig.dart';

Map<String, dynamic> _sessionCases() =>
    (jsonDecode(
          File('test/voice/fixtures/voice_session_cases.json')
              .readAsStringSync(),
        )['cases']
        as Map<String, dynamic>);

void main() {
  late VoiceListeningRig rig;

  test(
    'nativeStopWithActivityAlive fences a coordinator-backed supervisor',
    () async {
      final stop =
          (_sessionCases()['nativeStopWithActivityAlive'] as List<dynamic>)[2]
              as Map<String, dynamic>;
      rig = VoiceListeningRig();
      await rig.supervisor.start();
      final lease = rig.coordinator.beginCapture(routeRequired: true)!;
      rig.channel.emitServiceStopped(
        userInitiated: true,
        serviceIdentity: 1,
        engineGeneration: 1,
      );
      expect(rig.coordinator.stopped, stop['stopped']);
      expect(lease.cancelled, stop['cancelled']);
      expect(rig.coordinator.serviceDemand, stop['demand']);
      await rig.supervisor.sync();
      expect(rig.channel.startCalls, 1);
    },
  );

  test(
    'oldServiceDestroyedAfterNewSession leaves the new lease alone',
    () async {
      rig = VoiceListeningRig();
      rig.channel.initialSnapshot = runningServiceSnapshot(2);
      await rig.supervisor.start();
      final lease = rig.coordinator.beginCapture(routeRequired: true)!;
      rig.channel.emitServiceStopped(
        userInitiated: false,
        serviceIdentity: 1,
        engineGeneration: 1,
      );
      final expected =
          (_sessionCases()['oldServiceDestroyedAfterNewSession'] as List)[3]
              as Map<String, dynamic>;
      expect(lease.cancelled, expected['cancelled']);
      expect(rig.coordinator.activeLease != null, expected['lease']);
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
    },
  );

  test(
    'plannedStopRetiresService admits no service-bound capture while it stops',
    () async {
      final steps =
          _sessionCases()['plannedStopRetiresService'] as List<dynamic>;
      rig = VoiceListeningRig();
      await rig.supervisor.start();
      expect(rig.coordinator.healthyService, 1);

      // Wake goes off with nothing in flight: the supervisor sends the
      // planned stop, and the service is no longer admissible.
      rig.coordinator.setWakeEnabled(false);
      rig.coordinator.setVisible(false);
      await rig.supervisor.sync();

      expect(rig.channel.stopCalls, 1);
      expect(rig.coordinator.healthyService, isNull);
      final hiddenBegin = steps[3] as Map<String, dynamic>;
      expect(
        rig.coordinator.beginCapture(routeRequired: false) != null,
        hiddenBegin['lease'],
      );
    },
  );

  test('a mic re-grant seen on resume reopens the gate without restarting the service', () async {
    rig = VoiceListeningRig();
    await rig.supervisor.start();
    expect(rig.channel.startCalls, 1);

    rig.hub.micState = PermissionState.denied;
    rig.channel.emitMicrophonePermissionRechecked(granted: false);
    await rig.supervisor.sync();
    expect(rig.coordinator.microphoneGranted, isFalse);
    expect(rig.coordinator.beginCapture(routeRequired: false), isNull);

    rig.hub.micState = PermissionState.granted;
    rig.channel.emitMicrophonePermissionRechecked(granted: true);
    await rig.supervisor.sync();
    expect(rig.coordinator.microphoneGranted, isTrue);
    expect(rig.coordinator.beginCapture(routeRequired: false), isNotNull);
    expect(rig.channel.startCalls, 1);
  });

  group('sync — start/stop decisions', () {
    setUp(() => rig = VoiceListeningRig());

    test(
      'wanted + mic granted + platform accepts → running, FGS started',
      () async {
        await rig.supervisor.enableListening();
        expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
        expect(rig.channel.startCalls, 1);
        expect(rig.channel.stopCalls, 0);
      },
    );

    test('mic denied → micDenied, service never started, tap-to-talk '
        'untouched (degraded path)', () async {
      rig.hub.micState = PermissionState.denied;
      await rig.supervisor.enableListening();
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.micDenied);
      expect(rig.channel.startCalls, 0);
    });

    test('mic denied while wake is off or the user stopped → off, not the '
        'guided re-grant state', () async {
      rig.hub.micState = PermissionState.denied;
      rig.coordinator.setWakeEnabled(false);
      await rig.supervisor.enableListening();
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.off);

      rig.coordinator.setWakeEnabled(true);
      await rig.supervisor.stopListening();
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.off);
    });

    test('platform refuses the start (SecurityException path) → micDenied '
        'for the guided re-grant', () async {
      rig.channel.startAccepted = false;
      await rig.supervisor.enableListening();
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.micDenied);
      expect(rig.channel.startCalls, 1);
    });

    test('wake word off → service stopped, lifecycle off', () async {
      rig.coordinator.setWakeEnabled(false);
      await rig.supervisor.enableListening();
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.off);
      expect(rig.channel.stopCalls, 1);
      expect(rig.channel.startCalls, 0);
    });

    test(
      'guided re-grant: sync again after the grant starts the service',
      () async {
        rig.hub.micState = PermissionState.denied;
        await rig.supervisor.enableListening();
        expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.micDenied);
        expect(rig.channel.startCalls, 0);

        rig.hub.micState = PermissionState.granted;
        await rig.supervisor.enableListening();
        expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
        expect(rig.channel.startCalls, 1);
      },
    );

    test('native service loss revokes healthy lifecycle immediately', () async {
      await rig.supervisor.enableListening();

      rig.channel.emitServiceStopped(userInitiated: false);

      expect(
        rig.supervisor.lifecycle,
        VoiceServiceLifecycle.stoppedUnexpectedly,
      );
    });

    test('visible mic denial enters degraded lifecycle immediately', () async {
      await rig.supervisor.enableListening();

      rig.channel.emitMicrophonePermissionRechecked(granted: false);

      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.micDenied);
    });

    test(
      'accepted request stays off until foreground entry confirms',
      () async {
        final confirmation = Completer<bool>();
        final requestObserved = Completer<void>();
        rig.channel.pendingForegroundConfirmation = confirmation;
        rig.channel.startRequestObserved = requestObserved;

        final sync = rig.supervisor.enableListening();
        await requestObserved.future;
        expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.off);

        confirmation.complete(true);
        await sync;
        expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
      },
    );

    test('late foreground rejection degrades to micDenied', () async {
      final confirmation = Completer<bool>();
      final requestObserved = Completer<void>();
      rig.channel.pendingForegroundConfirmation = confirmation;
      rig.channel.startRequestObserved = requestObserved;

      final sync = rig.supervisor.enableListening();
      await requestObserved.future;
      confirmation.complete(false);
      await sync;

      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.micDenied);
    });
  });

  group('cold start reconciliation', () {
    late Completer<bool> confirmation;
    late Completer<void> requestObserved;

    setUp(() {
      rig = VoiceListeningRig();
      confirmation = Completer<bool>();
      requestObserved = Completer<void>();
      rig.channel.pendingForegroundConfirmation = confirmation;
      rig.channel.startRequestObserved = requestObserved;
    });

    test('two back-to-back syncs with the wish on keep the one started '
        'service: one start, no stop, one positive acknowledgement', () async {
      final stopEvents = <int>[];
      rig.channel.onStop = () {
        // A Dart-requested stop reaches the supervisor as an event.
        stopEvents.add(rig.channel.stopCalls);
        rig.channel.emitServiceStopped(
          userInitiated: true,
          requestedByDart: true,
        );
      };

      // Auth restore finished: its sync is queued, then the visible start
      // queues the second sync before the first one runs.
      final first = rig.supervisor.sync();
      final second = rig.supervisor.start();
      await requestObserved.future;
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.off);
      confirmation.complete(true);
      await Future.wait<void>([first, second]);
      await rig.supervisor.settled();

      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
      expect(rig.channel.startCalls, 1);
      expect(rig.channel.stopCalls, 0);
      expect(stopEvents, isEmpty);
    });

    // The interleaving the first test cannot reach: the second sync is queued
    // while the first start is already pending in native code.
    test('a second sync queued while the first start is pending keeps the one '
        'started service: one start, lifecycle running', () async {
      final first = rig.supervisor.sync();
      await requestObserved.future;
      final second = rig.supervisor.sync();
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.off);

      confirmation.complete(true);
      await Future.wait<void>([first, second]);
      await rig.supervisor.settled();

      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
      expect(rig.coordinator.healthyService, 1);
      expect(rig.channel.startCalls, 1);
      expect(rig.channel.stopCalls, 0);
    });

    test('a second sync queued during the pending start, with the wish gone '
        'before it completes, releases the service once', () async {
      final first = rig.supervisor.sync();
      await requestObserved.future;
      final second = rig.supervisor.sync();
      rig.coordinator.setWakeEnabled(false);

      confirmation.complete(true);
      await Future.wait<void>([first, second]);
      await rig.supervisor.settled();

      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.off);
      expect(rig.channel.startCalls, 1);
      expect(rig.channel.stopCalls, 1);
    });

    test(
      'a start whose wanted target went off meanwhile is released',
      () async {
        final enable = rig.supervisor.enableListening();
        await requestObserved.future;
        rig.coordinator.setWakeEnabled(false);
        confirmation.complete(true);
        await enable;

        expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.off);
        expect(rig.channel.startCalls, 1);
        expect(rig.channel.stopCalls, 1);
      },
    );

    test('settled waits for a reconciliation queued while it waits', () async {
      unawaited(rig.supervisor.enableListening());
      await requestObserved.future;
      var settled = false;
      final waiting = rig.supervisor.settled().then((_) => settled = true);
      unawaited(rig.supervisor.sync());
      confirmation.complete(true);
      await waiting;

      expect(settled, isTrue);
      expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
    });
  });

  // The start is confirmed and the supervisor reads the service state; the
  // target goes off before that read answers. Each row is the calls the app
  // makes for that change (Settings and the sign-out listener in
  // lib/main.dart pair the controller call with a sync).
  group('target gone during the post-start state read', () {
    final changes = <String, List<Future<void>> Function()>{
      'an in-app Stop': () => [rig.supervisor.stopListening()],
      'wake listening turned off': () => [
        rig.controller.setWakeWordEnabled(false),
        rig.supervisor.sync(),
      ],
      'a sign-out': () => [
        rig.controller.setAuthenticated(false),
        rig.supervisor.sync(),
      ],
    };

    for (final MapEntry(key: name, value: change) in changes.entries) {
      test('$name releases the started service once: lifecycle off', () async {
        rig = VoiceListeningRig();
        final read = Completer<void>();
        final readObserved = Completer<void>();
        rig.channel.pendingPostStartRead = read;
        rig.channel.postStartReadObserved = readObserved;
        // No service runs when the handshake reads the state: only the start
        // can tell the supervisor that there is one to stop.
        rig.channel.initialSnapshot = const {
          'engineGeneration': 1,
          'running': false,
          'stoppedByUser': false,
        };

        final enable = rig.supervisor.enableListening();
        await readObserved.future;
        rig.channel.initialSnapshot = runningServiceSnapshot();
        final changed = change();
        read.complete();
        await Future.wait<void>([enable, ...changed]);
        await rig.supervisor.settled();

        expect(rig.channel.startCalls, 1);
        expect(rig.channel.stopCalls, 1);
        expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.off);
        expect(rig.coordinator.healthyService, isNull);
      });
    }
  });

  // The watchdog the app runs: the rig is the composition main.dart builds,
  // so the supervisor runs with its coordinator and its controller. The
  // expected outcomes are the watchdog's duties, written by hand.
  group('watchdog on the coordinator path', () {
    late List<VoiceRunRetirement> retirements;

    /// The rig is built inside the fake clock so that its timers are faked.
    VoiceListeningRig newRig(FakeAsync async) {
      rig = VoiceListeningRig();
      retirements = <VoiceRunRetirement>[];
      rig.runGuard.retirements.listen(retirements.add);
      return rig;
    }

    /// Starts the supervisor and checks that the rig is the coordinator path:
    /// the wish follows the coordinator and the service is confirmed running.
    VoiceServiceSupervisor startRunning(
      FakeAsync async, {
      bool newComposition = true,
    }) {
      if (newComposition) newRig(async);
      final s = rig.supervisor;
      s.start();
      async.flushMicrotasks();
      expect(s.lifecycle, VoiceServiceLifecycle.running);
      expect(rig.channel.startCalls, 1);
      expect(s.desiredListening, isTrue);
      return s;
    }

    void tick(FakeAsync async) {
      async.elapse(AppConfig.voiceServiceWatchdogInterval);
      async.flushMicrotasks();
    }

    test('the supervisor wish follows the coordinator', () {
      fakeAsync((async) {
        final s = startRunning(async);
        rig.coordinator.stop();
        expect(s.desiredListening, isFalse);
        rig.coordinator.resume();
        expect(s.desiredListening, isTrue);
      });
    });

    test('service dead while wanted → one restart reminder, run generations '
        'retired as a service replacement, lifecycle stoppedUnexpectedly', () {
      fakeAsync((async) {
        final s = startRunning(async);

        rig.channel.running = false; // OEM kill
        tick(async);

        expect(rig.channel.probeCalls, 1);
        expect(rig.channel.reminderCalls, 1);
        expect(retirements, [VoiceRunRetirement.serviceReplacement]);
        expect(rig.controller.state, VoicePipelineState.idle);
        expect(s.lifecycle, VoiceServiceLifecycle.stoppedUnexpectedly);
        // Never restarts the mic FGS itself (Android 14+ rule).
        expect(rig.channel.startCalls, 1);
      });
    });

    test('service alive → no reminder, no retirement, no change', () {
      fakeAsync((async) {
        final s = startRunning(async);

        async.elapse(AppConfig.voiceServiceWatchdogInterval * 2);
        async.flushMicrotasks();

        expect(rig.channel.probeCalls, 2);
        expect(rig.channel.reminderCalls, 0);
        expect(retirements, isEmpty);
        expect(s.lifecycle, VoiceServiceLifecycle.running);
      });
    });

    test('service alive after an unexpected stop → not taken for recovery; '
        'a dead tick reminds again without a second retirement', () {
      fakeAsync((async) {
        final s = startRunning(async);
        rig.channel.running = false;
        tick(async);
        expect(s.lifecycle, VoiceServiceLifecycle.stoppedUnexpectedly);

        // Something restarted the service without a visible user action in
        // this supervisor: only that action returns it to running.
        rig.channel.running = true;
        tick(async);
        expect(rig.channel.probeCalls, 2);
        expect(rig.channel.reminderCalls, 1);
        expect(s.lifecycle, VoiceServiceLifecycle.stoppedUnexpectedly);
        expect(rig.channel.startCalls, 1);

        rig.channel.running = false;
        tick(async);
        expect(rig.channel.reminderCalls, 2); // once per dead tick
        expect(retirements, [VoiceRunRetirement.serviceReplacement]);
        expect(s.lifecycle, VoiceServiceLifecycle.stoppedUnexpectedly);
      });
    });

    test('an Activity-only capture survives the service replacement', () {
      fakeAsync((async) {
        // Taken before the service confirms foreground entry: no service
        // identity, so the lease holds no service.
        newRig(async);
        final lease = rig.coordinator.beginCapture(routeRequired: false)!;
        expect(lease.serviceBound, isFalse);
        startRunning(async, newComposition: false);
        expect(rig.coordinator.activeLease, same(lease));

        rig.channel.running = false;
        tick(async);

        expect(rig.channel.reminderCalls, 1);
        expect(retirements, isEmpty);
        expect(rig.coordinator.activeLease, same(lease));
        expect(lease.cancelled, isFalse);
      });
    });

    test('coordinator stopped → watchdog inert', () {
      fakeAsync((async) {
        final s = startRunning(async);
        rig.coordinator.stop();

        rig.channel.running = false;
        tick(async);

        expect(rig.channel.probeCalls, 0);
        expect(rig.channel.reminderCalls, 0);
        expect(retirements, isEmpty);
        expect(s.lifecycle, VoiceServiceLifecycle.running);
      });
    });

    test('wake word off → watchdog inert', () {
      fakeAsync((async) {
        final s = startRunning(async);
        rig.coordinator.setWakeEnabled(false);
        expect(rig.coordinator.wakeWanted, isFalse);

        rig.channel.running = false;
        tick(async);

        expect(rig.channel.probeCalls, 0);
        expect(rig.channel.reminderCalls, 0);
        expect(retirements, isEmpty);
        expect(s.lifecycle, VoiceServiceLifecycle.running);
      });
    });

    test('lifecycle off (start deferred while hidden) → not watched', () {
      fakeAsync((async) {
        final s = newRig(async).supervisor;
        rig.activityVisible = false;
        s.start();
        async.flushMicrotasks();
        expect(s.lifecycle, VoiceServiceLifecycle.off);
        expect(rig.coordinator.wakeWanted, isTrue);

        rig.channel.running = false;
        tick(async);

        expect(rig.channel.probeCalls, 0);
        expect(rig.channel.reminderCalls, 0);
        expect(s.lifecycle, VoiceServiceLifecycle.off);
      });
    });

    test('lifecycle micDenied (platform refused the start) → not watched', () {
      fakeAsync((async) {
        final s = newRig(async).supervisor;
        rig.channel.startAccepted = false;
        s.start();
        async.flushMicrotasks();
        expect(s.lifecycle, VoiceServiceLifecycle.micDenied);
        expect(rig.coordinator.wakeWanted, isTrue);

        rig.channel.running = false;
        tick(async);

        expect(rig.channel.probeCalls, 0);
        expect(rig.channel.reminderCalls, 0);
        expect(s.lifecycle, VoiceServiceLifecycle.micDenied);
      });
    });

    test('stopped during the probe → no reminder, no lifecycle change', () {
      fakeAsync((async) {
        final s = startRunning(async);
        rig.channel.running = false;
        rig.channel.pendingProbe = Completer<void>();
        tick(async);
        expect(rig.channel.probeCalls, 1);

        rig.coordinator.stop();
        rig.channel.pendingProbe!.complete();
        async.flushMicrotasks();

        expect(rig.channel.reminderCalls, 0);
        expect(retirements, isEmpty);
        expect(s.lifecycle, VoiceServiceLifecycle.running);
      });
    });

    test('stopped while the reminder is posted → no retirement, no lifecycle '
        'change', () {
      fakeAsync((async) {
        final s = startRunning(async);
        rig.channel.running = false;
        rig.channel.pendingReminder = Completer<void>();
        tick(async);
        expect(rig.channel.reminderCalls, 1);

        rig.coordinator.stop();
        rig.channel.pendingReminder!.complete();
        async.flushMicrotasks();

        expect(retirements, isEmpty);
        expect(s.lifecycle, VoiceServiceLifecycle.running);
      });
    });

    test('a newer sync during the probe → no reminder, no lifecycle '
        'change', () {
      fakeAsync((async) {
        final s = startRunning(async);
        rig.channel.running = false;
        rig.channel.pendingProbe = Completer<void>();
        tick(async);
        expect(rig.channel.probeCalls, 1);

        s.sync();
        async.flushMicrotasks();
        rig.channel.pendingProbe!.complete();
        async.flushMicrotasks();

        expect(rig.channel.reminderCalls, 0);
        expect(retirements, isEmpty);
        expect(s.lifecycle, VoiceServiceLifecycle.running);
      });
    });

    test('a newer sync while the reminder is posted → no retirement, no '
        'lifecycle change', () {
      fakeAsync((async) {
        final s = startRunning(async);
        rig.channel.running = false;
        rig.channel.pendingReminder = Completer<void>();
        tick(async);
        expect(rig.channel.reminderCalls, 1);

        s.sync();
        async.flushMicrotasks();
        rig.channel.pendingReminder!.complete();
        async.flushMicrotasks();

        expect(retirements, isEmpty);
        expect(s.lifecycle, VoiceServiceLifecycle.running);
      });
    });
  });

  group('VoiceServiceChannel extension fail-open contract', () {
    test(
      'isRunning/showRestartReminder no-op without the Android side',
      () async {
        TestWidgetsFlutterBinding.ensureInitialized();
        final real = VoiceServiceChannel();
        // Fail-open: true off-platform so the watchdog never nags where no
        // service exists.
        expect(await real.isRunning(), isTrue);
        await real.showRestartReminder(); // must not throw
      },
    );
  });
}
