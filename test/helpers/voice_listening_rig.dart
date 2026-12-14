// The supervisor-controller composition the app runs, on scripted platform
// seams: `composeVoiceListening` (the same function lib/main.dart calls) with a
// fake service channel, a fake permission hub, a fake wake engine and a
// controller whose collaborators are inert. A test that exercises the
// supervisor, the controller or their binding builds this rig, so it runs the
// coordinator path of production and nothing else.
import 'dart:async';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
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

import 'fake_voice_service.dart';

/// A wake engine that records its starts and stops. [onStop] runs inside every
/// stop, so a test can order the release against native calls or hold it.
class RecordingWakeEngine implements WakeWordEngine {
  var starts = 0;
  var stops = 0;
  Future<void> Function()? onStop;

  @override
  Future<void> start(void Function(int keywordIndex) onWake) async => starts++;

  @override
  Future<void> stop() async {
    stops++;
    await onStop?.call();
  }

  @override
  Future<void> dispose() async {}
}

class _Stt implements SttEngine {
  @override
  Future<SttResult> transcribe(Float32List samples) async =>
      const SttResult(text: 'next', engine: 'fake', latency: Duration.zero);
}

class _Vad implements VadEngine {
  @override
  bool isSpeech(Float32List frame) => false;

  @override
  void reset() {}

  @override
  void dispose() {}
}

/// The native service state a started service reports (identity [identity]).
Map<Object?, Object?> runningServiceSnapshot([int identity = 1]) => {
  'engineGeneration': 1,
  'serviceIdentity': identity,
  'running': true,
  'stoppedByUser': false,
};

class VoiceListeningRig {
  /// Everything a visible, signed-in session with the wake word on needs: the
  /// coordinator is ready for wake listening and the service reports a running
  /// instance when it is started.
  VoiceListeningRig({PermissionState mic = PermissionState.granted})
    : hub = FakePermissionHub(micState: mic) {
    channel.initialSnapshot = runningServiceSnapshot();
    coordinator
      ..setAuthenticated(true)
      ..setMicrophoneGranted(true)
      ..setWakeAvailable(true)
      ..setWakeIntentReady(true)
      ..setWakeEnabled(true)
      ..setVisible(true);
    listening = composeVoiceListening(
      channel: channel,
      coordinator: coordinator,
      runGuard: runGuard,
      permissionHub: hub,
      activityVisible: () => activityVisible,
      buildController: (links) => VoiceController(
        wakeWord: wake,
        pcmStreamFactory: () async => const Stream<Float32List>.empty(),
        vadEngineFactory: () async => _Vad(),
        stt: _Stt(),
        agent: FakeVoiceAgent(),
        feedback: FakeVoiceFeedback(),
        runGuard: links.runGuard,
        coordinator: links.coordinator,
        onLeaseChanged: links.onLeaseChanged,
        wakeWordEnabled: true,
        authenticated: true,
      ),
    );
    addTearDown(dispose);
  }

  final FakeVoiceServiceChannel channel = FakeVoiceServiceChannel();
  final FakePermissionHub hub;
  final VoiceSessionCoordinator coordinator = VoiceSessionCoordinator();
  final VoiceRunGuard runGuard = VoiceRunGuard();
  final RecordingWakeEngine wake = RecordingWakeEngine();
  late final VoiceListeningComposition listening;

  /// Whether the Activity counts as visible for starting the service.
  bool activityVisible = true;

  VoiceServiceSupervisor get supervisor => listening.supervisor;
  VoiceController get controller => listening.controller;

  /// Lets the notifications, the binding and the wake transitions run.
  Future<void> settle() async {
    for (var i = 0; i < 3; i++) {
      await pumpEventQueue();
    }
  }

  /// The visible enable of the app: the wish is recorded and the service
  /// starts.
  Future<void> enable() async {
    await supervisor.enableListening();
    await settle();
  }

  /// The next service instance gets a new identity, as native gives it.
  void nextServiceInstance() {
    final identity = channel.initialSnapshot!['serviceIdentity'] as int;
    channel.initialSnapshot = runningServiceSnapshot(identity + 1);
  }

  bool _disposed = false;
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    listening.unbind();
    controller.dispose();
    supervisor.dispose();
  }
}
