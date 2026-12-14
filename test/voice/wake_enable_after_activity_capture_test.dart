// Turning wake on again after a notification Stop and an activity-only capture
// arms the wake engine. The composition is main.dart's: one run guard, the
// supervisor's visible enable calls controller.start, and bindVoiceListening
// makes the controller follow the supervisor.
//
// Expectations, written from the intended behaviour and not from the code:
// - The activity-only capture re-arms nothing while the Stop holds, and a
//   deliberate user action (wake toggle, restart button) clears the Stop.
// - Pipeline: idle -> listening(wake) -> capture -> stt -> agent -> feedback,
//   cooldown after feedback; a visible enable arms wake when every gate is
//   open.
// The failure these tests guard against: after a Stop, a mic tap and wake
// switched on again, the service runs without a wake recorder until the end
// of the session.
import 'dart:async';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/core/permissions_hub.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/vad.dart';
import 'package:rubato/voice/voice_agent.dart';
import 'package:rubato/voice/voice_controller.dart';
import 'package:rubato/voice/voice_feedback.dart';
import 'package:rubato/voice/voice_listening_composition.dart';
import 'package:rubato/voice/voice_run_guard.dart';
import 'package:rubato/voice/voice_service_supervisor.dart';
import 'package:rubato/voice/voice_session_coordinator.dart';
import 'package:rubato/voice/wake_word.dart';

import '../helpers/agent_test_support.dart';
import '../helpers/fake_voice_service.dart';

class _Stt implements SttEngine {
  var calls = 0;
  @override
  Future<SttResult> transcribe(Float32List samples) async {
    calls++;
    return const SttResult(text: 'next', engine: 'fixture', latency: Duration.zero);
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
  @override
  Future<void> start(void Function(int) onWake) async => starts++;
  @override
  Future<void> stop() async {}
  @override
  Future<void> dispose() async {}
}

const _engineGeneration = 1;

class _Rig {
  _Rig() {
    channel.initialSnapshot = _snapshot(1);
    coordinator
      ..setAuthenticated(true)
      ..setMicrophoneGranted(true)
      ..setWakeEnabled(true)
      ..setWakeAvailable(true)
      ..setWakeIntentReady(true)
      ..setVisible(true);
    listening = composeVoiceListening(
      channel: channel,
      coordinator: coordinator,
      runGuard: runGuard,
      permissionHub: FakePermissionHub(micState: PermissionState.granted),
      buildController: (links) => VoiceController(
        runGuard: links.runGuard,
        wakeWord: wake,
        coordinator: links.coordinator,
        pcmStreamFactory: () async => _frames().stream,
        onLeaseChanged: links.onLeaseChanged,
        vadEngineFactory: () async => _Vad(),
        stt: stt,
        agent: agent,
        feedback: FakeVoiceFeedback(),
        wakeWordEnabled: true,
        authenticated: true,
        microphoneGranted: false,
        foregroundServiceHealthy: false,
      ),
    );
  }

  static Map<Object?, Object?> _snapshot(int identity) => {
    'engineGeneration': _engineGeneration,
    'serviceIdentity': identity,
    'running': true,
    'stoppedByUser': false,
  };

  final channel = FakeVoiceServiceChannel();
  final coordinator = VoiceSessionCoordinator();
  final runGuard = VoiceRunGuard();
  final agent = FakeVoiceAgent(List<AgentRunReport>.generate(8, (_) => agentReport()));
  final stt = _Stt();
  final wake = _Wake();
  final _captures = <StreamController<Float32List>>[];
  late final VoiceListeningComposition listening;
  VoiceServiceSupervisor get supervisor => listening.supervisor;
  VoiceController get controller => listening.controller;

  StreamController<Float32List> _frames() {
    final frames = StreamController<Float32List>();
    _captures.add(frames);
    return frames;
  }

  /// The visible app start: the supervisor's enable (main.dart runs it after
  /// the first frame).
  Future<void> start() async {
    await supervisor.enableListening();
    await settle();
  }

  Future<void> settle() async {
    for (var i = 0; i < 5; i++) {
      await pumpEventQueue();
    }
  }

  Future<void> notificationStop() async {
    channel.emitServiceStopped(
      userInitiated: true,
      serviceIdentity: channel.initialSnapshot!['serviceIdentity'] as int,
      engineGeneration: _engineGeneration,
    );
    await settle();
  }

  /// A visible mic tap, one spoken command, the agent run and the cooldown.
  Future<void> tapCommand() async {
    final sttBefore = stt.calls;
    unawaited(controller.tapToTalk(visibleUserTap: true));
    await settle();
    for (var i = 0; i < 120 && stt.calls == sttBefore; i++) {
      _captures.last.add(Float32List(AppConfig.voiceFrameLength));
      await pumpEventQueue();
    }
    await settle();
    await Future<void>.delayed(AppConfig.voiceCommandCooldown * 2);
    await settle();
  }

  /// The next service instance gets a new identity, as native gives it.
  void nextServiceInstance() {
    final identity = channel.initialSnapshot!['serviceIdentity'] as int;
    channel.initialSnapshot = _snapshot(identity + 1);
  }

  Future<void> dispose() async {
    listening.unbind();
    controller.dispose();
    supervisor.dispose();
    for (final frames in _captures) {
      unawaited(frames.close());
    }
  }
}

void main() {
  late _Rig rig;
  setUp(() async {
    rig = _Rig();
    await rig.start();
  });
  tearDown(() => rig.dispose());

  test('the rig arms wake at the visible start', () {
    expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
    expect(rig.controller.state, VoicePipelineState.listening);
    expect(rig.wake.starts, 1);
  });

  test('the restart button after a Stop and an activity-only capture arms the '
      'wake', () async {
    await rig.notificationStop();
    await rig.tapCommand();
    expect(rig.agent.utterances, <String>['next']);
    final wakeStartsBefore = rig.wake.starts;
    final serviceStartsBefore = rig.channel.startCalls;

    rig.nextServiceInstance();
    await rig.supervisor.enableListening();
    await rig.settle();

    expect(rig.channel.startCalls, serviceStartsBefore + 1);
    expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
    expect(rig.wake.starts, wakeStartsBefore + 1);
    expect(rig.controller.state, VoicePipelineState.listening);
  });

  test('the wake toggle off and on after a Stop and an activity-only capture '
      'arms the wake', () async {
    await rig.notificationStop();
    await rig.tapCommand();
    final wakeStartsBefore = rig.wake.starts;

    // main.dart: the settings listener, then the toggle-change hook.
    await rig.controller.setWakeWordEnabled(false);
    await rig.supervisor.sync();
    await rig.settle();
    rig.nextServiceInstance();
    await rig.controller.setWakeWordEnabled(true);
    await rig.supervisor.enableListening();
    await rig.settle();

    expect(rig.supervisor.lifecycle, VoiceServiceLifecycle.running);
    expect(rig.wake.starts, wakeStartsBefore + 1);
    expect(rig.controller.state, VoicePipelineState.listening);
  });

  // Another order, which that failure did not affect: wake off, the tap,
  // wake on again.
  test('a tap with wake turned off, then wake on, arms the wake', () async {
    await rig.controller.setWakeWordEnabled(false);
    rig.coordinator.setWakeEnabled(false);
    await rig.supervisor.sync();
    await rig.settle();
    await rig.tapCommand();
    final wakeStartsBefore = rig.wake.starts;

    rig.nextServiceInstance();
    await rig.controller.setWakeWordEnabled(true);
    await rig.supervisor.enableListening();
    await rig.settle();

    expect(rig.wake.starts, wakeStartsBefore + 1);
    expect(rig.controller.state, VoicePipelineState.listening);
  });
}
