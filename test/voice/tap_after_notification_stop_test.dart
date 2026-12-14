// A visible mic tap after a notification Stop starts an activity-only
// capture: the real controller, coordinator and supervisor over a fake service
// channel. Expected: the tap clears the capture intent only; no service
// starts, no wake listens, the wake and service intent stays stopped, and only
// a deliberate user action (wake toggle, restart button) clears it.
import 'dart:async';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/core/permissions_hub.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/vad.dart';
import 'package:rubato/voice/voice_controller.dart';
import 'package:rubato/voice/voice_service_supervisor.dart';
import 'package:rubato/voice/voice_session_coordinator.dart';
import 'package:rubato/voice/wake_word.dart';
import 'package:rubato/voice/voice_agent.dart';
import 'package:rubato/voice/voice_feedback.dart';
import 'package:rubato/voice/voice_run_result.dart';

import '../helpers/agent_test_support.dart';
import '../helpers/fake_voice_service.dart';

class _Stt implements SttEngine {
  var calls = 0;
  @override
  Future<SttResult> transcribe(Float32List samples) async {
    calls++;
    return const SttResult(
      text: 'next',
      engine: 'fixture',
      latency: Duration.zero,
    );
  }
}

/// Speech for the first frames of a capture, silence after.
class _Vad implements VadEngine {
  var frames = 0;
  @override
  bool isSpeech(Float32List frame) => frames++ < 15;
  @override
  void reset() => frames = 0;
  @override
  void dispose() {}
}

class _Wake implements WakeWordEngine {
  var starts = 0;
  var stops = 0;
  @override
  Future<void> start(void Function(int) onWake) async => starts++;
  @override
  Future<void> stop() async => stops++;
  @override
  Future<void> dispose() async {}
}

const _engineGeneration = 1;
const _serviceIdentity = 1;

class _Rig {
  _Rig() {
    channel.initialSnapshot = {
      'engineGeneration': _engineGeneration,
      'serviceIdentity': _serviceIdentity,
      'running': true,
      'stoppedByUser': false,
    };
    coordinator
      ..setAuthenticated(true)
      ..setMicrophoneGranted(true)
      ..setWakeEnabled(true)
      ..setWakeAvailable(true)
      ..setWakeIntentReady(true)
      ..setVisible(true);
    supervisor = VoiceServiceSupervisor(
      coordinator: coordinator,
      channel: channel,
      permissionHub: FakePermissionHub(micState: PermissionState.granted),
    );
    controller = VoiceController(
      wakeWord: wake,
      coordinator: coordinator,
      pcmStreamFactory: () async => frames.stream,
      onLeaseChanged: () => unawaited(supervisor.leaseChanged()),
      vadEngineFactory: () async => _Vad(),
      stt: stt,
      agent: agent,
      feedback: FakeVoiceFeedback(),
      authenticated: true,
      microphoneGranted: true,
      foregroundServiceHealthy: true,
      wakeWordEnabled: true,
    );
    // A hand-wired subset of the app's composition (no run guard, capture
    // release or binding): the supervisor feeds the controller's gates.
    supervisor.addListener(() {
      unawaited(controller.setMicrophoneGranted(supervisor.microphoneGranted));
      unawaited(
        controller.setForegroundServiceHealthy(
          supervisor.lifecycle == VoiceServiceLifecycle.running,
        ),
      );
      if (coordinator.stopped) unawaited(controller.stop());
    });
  }

  final channel = FakeVoiceServiceChannel();
  final coordinator = VoiceSessionCoordinator();
  final agent = FakeVoiceAgent(
    List<AgentRunReport>.generate(8, (_) => agentReport()),
  );
  final stt = _Stt();
  final wake = _Wake();
  final frames = StreamController<Float32List>();
  late final VoiceServiceSupervisor supervisor;
  late final VoiceController controller;

  Future<void> start() async {
    await supervisor.start();
    await controller.start();
    await pumpEventQueue();
  }

  Future<void> notificationStop() async {
    channel.emitServiceStopped(
      userInitiated: true,
      serviceIdentity: _serviceIdentity,
      engineGeneration: _engineGeneration,
    );
    await pumpEventQueue();
  }

  Future<void> speak() async {
    for (var i = 0; i < 120 && stt.calls == 0; i++) {
      frames.add(Float32List(AppConfig.voiceFrameLength));
      await pumpEventQueue();
    }
  }

  Future<void> dispose() async {
    controller.dispose();
    supervisor.dispose();
    unawaited(frames.close());
  }
}

void main() {

  late _Rig rig;
  setUp(() async {
    rig = _Rig();
    await rig.start();
  });
  tearDown(() => rig.dispose());

  test('wake listens before the notification Stop and stops with it', () async {
    expect(rig.wake.starts, 1);
    await rig.notificationStop();
    expect(rig.coordinator.stopped, isTrue);
    expect(rig.wake.stops, greaterThan(0));
  });

  test('a visible tap after the Stop runs an activity-only capture and '
      'dispatches, with the service and the wake stopped', () async {
    await rig.notificationStop();
    final startsBefore = rig.channel.startCalls;
    final wakeStartsBefore = rig.wake.starts;

    unawaited(rig.controller.tapToTalk(visibleUserTap: true));
    await pumpEventQueue();

    final lease = rig.coordinator.activeLease;
    expect(lease, isNotNull);
    expect(lease!.serviceBound, isFalse);
    expect(rig.controller.state, VoicePipelineState.capture);

    await rig.speak();
    await pumpEventQueue();
    expect(rig.agent.utterances, <String>['next']);

    // After the command and its cooldown nothing re-armed the wake or
    // started the service; the Stop is still recorded.
    await Future<void>.delayed(AppConfig.voiceCommandCooldown * 2);
    expect(rig.channel.startCalls, startsBefore);
    expect(rig.wake.starts, wakeStartsBefore);
    expect(rig.coordinator.stopped, isTrue);
    expect(rig.coordinator.wakeWanted, isFalse);
    expect(rig.coordinator.serviceDemand, isFalse);
    expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.off);
  });

  test('an entry that is not the visible mic tap stays refused after the '
      'Stop', () async {
    await rig.notificationStop();
    await rig.controller.tapToTalk();
    expect(rig.coordinator.activeLease, isNull);
    expect(rig.controller.state, VoicePipelineState.idle);
    expect(rig.stt.calls, 0);
  });

  test('late service and permission events neither clear the Stop nor '
      'cancel the activity-only capture', () async {
    await rig.notificationStop();
    unawaited(rig.controller.tapToTalk(visibleUserTap: true));
    await pumpEventQueue();
    final lease = rig.coordinator.activeLease!;
    final startsBefore = rig.channel.startCalls;

    // The planned stop Dart requested after the notification Stop, a
    // permission refresh and a wake re-arm offer all arrive late.
    rig.channel.emitServiceStopped(
      userInitiated: false,
      requestedByDart: true,
      serviceIdentity: _serviceIdentity,
      engineGeneration: _engineGeneration,
    );
    rig.channel.emitMicrophonePermissionRechecked(granted: true);
    rig.channel.emitWakeRearmAllowed(engineGeneration: _engineGeneration);
    await pumpEventQueue();

    expect(rig.coordinator.stopped, isTrue);
    expect(lease.cancelled, isFalse);
    expect(rig.coordinator.activeLease, same(lease));
    expect(rig.channel.startCalls, startsBefore);
    expect(rig.wake.starts, 1);
  });

  test('losing visibility cancels the activity-only capture', () async {
    await rig.notificationStop();
    unawaited(rig.controller.tapToTalk(visibleUserTap: true));
    await pumpEventQueue();
    final lease = rig.coordinator.activeLease!;

    rig.controller.setActivityVisible(false);
    await pumpEventQueue();

    expect(lease.cancelled, isTrue);
    expect(rig.controller.state, VoicePipelineState.idle);
    expect(rig.stt.calls, 0);
  });

  test('the explicit in-app Stop cancels the activity-only capture and '
      'blocks the next non-tap capture', () async {
    await rig.notificationStop();
    unawaited(rig.controller.tapToTalk(visibleUserTap: true));
    await pumpEventQueue();
    final lease = rig.coordinator.activeLease!;

    await rig.controller.stop();

    expect(lease.cancelled, isTrue);
    expect(rig.coordinator.captureStopped, isTrue);
    expect(rig.coordinator.stopped, isTrue);
  });

  test(
    'only a deliberate user action clears the wake and service Stop',
    () async {
      await rig.notificationStop();
      unawaited(rig.controller.tapToTalk(visibleUserTap: true));
      await pumpEventQueue();
      expect(rig.coordinator.stopped, isTrue);

      rig.supervisor.allowUserStart();
      expect(rig.coordinator.stopped, isFalse);
      expect(rig.coordinator.captureStopped, isFalse);
    },
  );

  group('a tap that is still refused says why', () {
    Future<void> refusedTap(
      VoiceRunUnavailableKind kind,
      Future<void> Function() setup,
    ) async {
      await rig.notificationStop();
      await setup();
      await rig.controller.tapToTalk(visibleUserTap: true);
      expect(rig.coordinator.activeLease, isNull);
      expect(rig.controller.state, VoicePipelineState.idle);
      expect(
        rig.controller.lastResult,
        isA<VoiceRunUnavailable>().having((r) => r.kind, 'kind', kind),
      );
    }

    test('without microphone permission', () {
      return refusedTap(
        VoiceRunUnavailableKind.microphonePermissionRequired,
        () => rig.controller.setMicrophoneGranted(false),
      );
    });

    test('when not signed in', () {
      return refusedTap(
        VoiceRunUnavailableKind.signInRequired,
        () => rig.controller.setAuthenticated(false),
      );
    });

    test('when the app is not visible', () {
      return refusedTap(
        VoiceRunUnavailableKind.appNotVisible,
        () async => rig.controller.setActivityVisible(false),
      );
    });
  });
}
