import 'dart:async';

// Scripted fakes for the FGS-lifecycle seams: the voice
// service control channel and the permissions hub. Shared by the
// supervisor unit tests and the UI widget tests so the denial/watchdog
// contract is scripted once.
import 'package:rubato/core/permissions_hub.dart';
import 'package:rubato/voice/voice_service_channel.dart';

/// Scripted [VoiceServiceChannel] — no platform channel is ever touched.
class FakeVoiceServiceChannel extends VoiceServiceChannel {
  var startCalls = 0;
  var stopCalls = 0;
  var reminderCalls = 0;
  var probeCalls = 0;

  /// Ordered log of native-facing calls (`startService`, `stopService`) that
  /// tests can interleave with their own markers to assert ordering.
  final List<String> calls = <String>[];

  /// Phases published for the foreground notification, in order.
  final List<VoiceListeningPhase> publishedPhases = <VoiceListeningPhase>[];
  final StreamController<VoiceServiceEvent> _events =
      StreamController<VoiceServiceEvent>.broadcast(sync: true);

  /// Scripted answers.
  var startAccepted = true;
  var foregroundEntryConfirmed = true;
  Completer<bool>? pendingForegroundConfirmation;
  Completer<void>? startRequestObserved;
  var running = true;
  Map<Object?, Object?>? initialSnapshot;

  /// When set, `isRunning` / `showRestartReminder` wait for the completer, so
  /// a test can change the supervisor's state while the call is in flight.
  Completer<void>? pendingProbe;
  Completer<void>? pendingReminder;

  /// When set, an `initialState` read made after a start waits for
  /// `pendingPostStartRead`, so a test can change the supervisor's target while
  /// that read is in flight. The handshake read before the first start is not
  /// held.
  Completer<void>? pendingPostStartRead;
  Completer<void>? postStartReadObserved;

  @override
  Future<Map<Object?, Object?>?> initialState() async {
    final held = pendingPostStartRead;
    if (held != null && startCalls > 0) {
      final observer = postStartReadObserved;
      if (observer != null && !observer.isCompleted) observer.complete();
      await held.future;
    }
    return initialSnapshot;
  }

  /// Runs inside every `stopService`, so a test can emit the native event.
  void Function()? onStop;

  @override
  Stream<VoiceServiceEvent> get events => _events.stream;

  @override
  Future<bool> startService() async {
    startCalls++;
    calls.add('startService');
    final observer = startRequestObserved;
    if (observer != null && !observer.isCompleted) observer.complete();
    if (!startAccepted) return false;
    return pendingForegroundConfirmation?.future ?? foregroundEntryConfirmed;
  }

  @override
  Future<void> stopService() async {
    stopCalls++;
    calls.add('stopService');
    onStop?.call();
  }

  @override
  Future<void> publishListeningPhase(VoiceListeningPhase phase) async {
    publishedPhases.add(phase);
  }

  @override
  Future<bool> isRunning() async {
    probeCalls++;
    final answer = running;
    await pendingProbe?.future;
    return answer;
  }

  @override
  Future<void> showRestartReminder() async {
    reminderCalls++;
    await pendingReminder?.future;
  }

  void emitServiceStopped({
    required bool userInitiated,
    bool requestedByDart = false,
    bool permissionRevoked = false,
    int? serviceIdentity,
    int? engineGeneration,
  }) {
    _events.add(
      VoiceServiceEvent.serviceStopped(
        userInitiated: userInitiated,
        requestedByDart: requestedByDart,
        permissionRevoked: permissionRevoked,
        serviceIdentity: serviceIdentity,
        engineGeneration: engineGeneration,
      ),
    );
  }

  void emitRouteSettled({
    required int captureGeneration,
    required bool released,
    bool acquired = true,
    int? engineGeneration,
  }) {
    _events.add(
      VoiceServiceEvent.routeSettled(
        captureGeneration: captureGeneration,
        released: released,
        acquired: acquired,
        engineGeneration: engineGeneration,
      ),
    );
  }

  void emitWakeRearmAllowed({int? engineGeneration}) {
    _events.add(
      VoiceServiceEvent.wakeRearmAllowed(engineGeneration: engineGeneration),
    );
  }

  void emitRestartRequested() {
    _events.add(const VoiceServiceEvent.restartRequested());
  }

  void emitMicrophonePermissionRechecked({required bool granted}) {
    if (!granted) running = false;
    _events.add(
      VoiceServiceEvent.microphonePermissionRechecked(
        microphoneGranted: granted,
      ),
    );
  }
}

/// Scripted [PermissionHub] — every state is a field, every call counted.
class FakePermissionHub implements PermissionHub {
  FakePermissionHub({
    this.micState = PermissionState.unknown,
    this.notifState = PermissionState.unknown,
    this.batteryState = PermissionState.unknown,
  });

  PermissionState micState;
  PermissionState notifState;
  PermissionState batteryState;
  var requestMicCalls = 0;
  var openNotificationSettingsCalls = 0;
  var requestBatteryCalls = 0;

  @override
  Future<PermissionState> microphone() async => micState;

  @override
  Future<PermissionState> notifications() async => notifState;

  @override
  Future<PermissionState> requestMicrophone() async {
    requestMicCalls++;
    micState = PermissionState.granted;
    return micState;
  }

  @override
  Future<void> openNotificationSettings() async {
    openNotificationSettingsCalls++;
  }

  @override
  Future<PermissionState> batteryOptimizationExemption() async => batteryState;

  @override
  Future<PermissionState> requestBatteryOptimizationExemption() async {
    requestBatteryCalls++;
    batteryState = PermissionState.granted;
    return batteryState;
  }
}
