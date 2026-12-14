import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

/// Native lifecycle notifications that can arrive independently of a
/// watchdog tick or a pending start request.
enum VoiceServiceEventType {
  serviceStopped,
  restartRequested,
  microphonePermissionRechecked,
  routeSettled,
  wakeRearmAllowed,
  foreignHolderChanged,
}

/// The only states the foreground-service notification may show. The wire
/// value is the enum name; no transcript, reply or Spotify metadata ever
/// crosses this boundary.
enum VoiceListeningPhase {
  /// Wake listening is armed.
  armed,

  /// An utterance is being captured or processed.
  processing,

  /// The service is up but nothing is listening for the wake word.
  stopped,
}

/// Typed boundary for native microphone-service lifecycle events.
class VoiceServiceEvent {
  const VoiceServiceEvent.serviceStopped({
    required this.userInitiated,
    required this.requestedByDart,
    this.permissionRevoked = false,
    this.serviceIdentity,
    this.engineGeneration,
  }) : type = VoiceServiceEventType.serviceStopped,
       captureGeneration = null,
       routeReleased = false,
       routeAcquired = true,
       foreignHolderHeld = false,
       microphoneGranted = null;

  const VoiceServiceEvent.restartRequested()
    : type = VoiceServiceEventType.restartRequested,
      userInitiated = true,
      requestedByDart = false,
      permissionRevoked = false,
      serviceIdentity = null,
      engineGeneration = null,
      captureGeneration = null,
      routeReleased = false,
      routeAcquired = true,
      foreignHolderHeld = false,
      microphoneGranted = null;

  const VoiceServiceEvent.microphonePermissionRechecked({
    required bool microphoneGranted,
  }) : type = VoiceServiceEventType.microphonePermissionRechecked,
       userInitiated = false,
       requestedByDart = false,
       permissionRevoked = !microphoneGranted,
       serviceIdentity = null,
       engineGeneration = null,
       captureGeneration = null,
       routeReleased = false,
       routeAcquired = true,
       foreignHolderHeld = false,
       microphoneGranted = microphoneGranted;

  /// The route hold of one capture ended: the route reached Released, the
  /// release deadline expired ([released] false), or the capture never held
  /// a route ([released] true).
  const VoiceServiceEvent.routeSettled({
    required int this.captureGeneration,
    required bool released,
    bool acquired = true,
    this.engineGeneration,
  }) : type = VoiceServiceEventType.routeSettled,
       routeAcquired = acquired,
       foreignHolderHeld = false,
       userInitiated = false,
       requestedByDart = false,
       permissionRevoked = false,
       serviceIdentity = null,
       routeReleased = released,
       microphoneGranted = null;

  /// The route lifecycle offers a wake re-arm: a refused wake start may be
  /// tried again. The offer carries no policy detail.
  const VoiceServiceEvent.wakeRearmAllowed({this.engineGeneration})
    : type = VoiceServiceEventType.wakeRearmAllowed,
      userInitiated = false,
      requestedByDart = false,
      permissionRevoked = false,
      serviceIdentity = null,
      captureGeneration = null,
      routeReleased = false,
      routeAcquired = true,
      foreignHolderHeld = false,
      microphoneGranted = null;

  /// Another app took ([held]) or released the headset communication device
  /// while this app holds no route. The wake pauses for it and re-arms on the
  /// built-in microphone when it is released; the event carries no detail.
  const VoiceServiceEvent.foreignHolderChanged({
    required bool held,
    this.engineGeneration,
  }) : type = VoiceServiceEventType.foreignHolderChanged,
       foreignHolderHeld = held,
       userInitiated = false,
       requestedByDart = false,
       permissionRevoked = false,
       serviceIdentity = null,
       captureGeneration = null,
       routeReleased = false,
       routeAcquired = true,
       microphoneGranted = null;

  final VoiceServiceEventType type;

  /// Whether a [VoiceServiceEventType.foreignHolderChanged] event reports a
  /// hold (true) or its release; false on every other event.
  final bool foreignHolderHeld;
  final bool userInitiated;
  final bool requestedByDart;
  final bool permissionRevoked;
  final bool? microphoneGranted;
  final int? serviceIdentity;
  final int? engineGeneration;

  /// The Dart capture lease a [VoiceServiceEventType.routeSettled] belongs to.
  final int? captureGeneration;
  final bool routeReleased;

  /// False when the capture never acquired a route: [routeReleased] then says
  /// only that it holds nothing, not that a release edge or deadline passed.
  /// Events of other types carry the default.
  final bool routeAcquired;
}

/// Dart side of the voice foreground-service control channel (with `isRunning`
/// + `showRestartReminder` for the watchdog; the Kotlin side is
/// `VoiceServiceChannel.kt` / `VoiceForegroundService.kt`).
///
/// Everything fails open: without the Android side (tests, iOS, desktop)
/// calls are logged no-ops so the UI/composition never crashes.
class VoiceServiceChannel {
  VoiceServiceChannel();

  static const MethodChannel _channel = MethodChannel(
    'rubato/voice_service',
  );
  bool _platformHandlerInstalled = false;
  int? _stopGeneration;
  final StreamController<VoiceServiceEvent> _events =
      StreamController<VoiceServiceEvent>.broadcast(sync: true);

  /// Native service-loss and visible-resume permission events.
  Stream<VoiceServiceEvent> get events {
    _ensurePlatformHandler();
    return _events.stream;
  }

  void _ensurePlatformHandler() {
    if (_platformHandlerInstalled) return;
    _channel.setMethodCallHandler(_handlePlatformCall);
    _platformHandlerInstalled = true;
  }

  Future<void> _handlePlatformCall(MethodCall call) async {
    switch (call.method) {
      case 'serviceStopped':
        final arguments = call.arguments;
        final map = arguments is Map ? arguments : const <Object?, Object?>{};
        _observeStopGeneration(map['stopGeneration'] as int?);
        _events.add(
          VoiceServiceEvent.serviceStopped(
            userInitiated: map['userInitiated'] == true,
            requestedByDart: map['requestedByDart'] == true,
            permissionRevoked: map['permissionRevoked'] == true,
            serviceIdentity: map['serviceIdentity'] as int?,
            engineGeneration: map['engineGeneration'] as int?,
          ),
        );
      case 'routeSettled':
        final arguments = call.arguments;
        final map = arguments is Map ? arguments : const <Object?, Object?>{};
        final capture = map['captureGeneration'];
        if (capture is int) {
          _events.add(
            VoiceServiceEvent.routeSettled(
              captureGeneration: capture,
              released: map['released'] == true,
              acquired: map['acquired'] != false,
              engineGeneration: map['engineGeneration'] as int?,
            ),
          );
        }
      case 'wakeRearmAllowed':
        final arguments = call.arguments;
        final map = arguments is Map ? arguments : const <Object?, Object?>{};
        _events.add(
          VoiceServiceEvent.wakeRearmAllowed(
            engineGeneration: map['engineGeneration'] as int?,
          ),
        );
      case 'foreignHolderChanged':
        final arguments = call.arguments;
        final map = arguments is Map ? arguments : const <Object?, Object?>{};
        _events.add(
          VoiceServiceEvent.foreignHolderChanged(
            held: map['held'] == true,
            engineGeneration: map['engineGeneration'] as int?,
          ),
        );
      case 'restartRequested':
        _events.add(const VoiceServiceEvent.restartRequested());
      case 'microphonePermissionRechecked':
        final arguments = call.arguments;
        final map = arguments is Map ? arguments : const <Object?, Object?>{};
        _events.add(
          VoiceServiceEvent.microphonePermissionRechecked(
            microphoneGranted: map['granted'] == true,
          ),
        );
    }
  }

  /// Snapshot taken after installing the event handler, closing the startup gap.
  Future<Map<Object?, Object?>?> initialState() async {
    _ensurePlatformHandler();
    try {
      final state = await _channel.invokeMapMethod<Object?, Object?>(
        'initialState',
      );
      _observeStopGeneration(state?['stopGeneration'] as int?);
      return state;
    } on MissingPluginException {
      return null;
    } on PlatformException {
      return null;
    }
  }

  void _observeStopGeneration(int? generation) {
    if (generation != null &&
        (_stopGeneration == null || generation > _stopGeneration!)) {
      _stopGeneration = generation;
    }
  }

  /// Starts the mic-type FGS (creates the cached FlutterEngine on first
  /// start). Returns false when the platform refused (RECORD_AUDIO not
  /// granted, Android 14+ restrictions) or the channel is missing.
  Future<bool> startService() async {
    _ensurePlatformHandler();
    // Native refuses a start that does not name the Stop generation it saw.
    if (_stopGeneration == null) await initialState();
    try {
      final ok = await _channel.invokeMethod<bool>('start', {
        'stopGeneration': _stopGeneration,
      });
      return ok ?? false;
    } on PlatformException catch (e) {
      debugPrint('[voice] service start refused: ${e.message}');
      return false;
    } on MissingPluginException {
      debugPrint('[voice] service channel missing (tests/desktop) — no-op');
      return false;
    }
  }

  /// Stops the FGS (notification "Stop" action or Settings toggle).
  Future<void> stopService() async {
    try {
      await _channel.invokeMethod<void>('stop');
    } on PlatformException catch (e) {
      debugPrint('[voice] service stop failed: ${e.message}');
    } on MissingPluginException {
      // No-op off-platform.
    }
  }

  /// Updates the foreground notification to a privacy-safe phase. No-op
  /// off-platform.
  Future<void> publishListeningPhase(VoiceListeningPhase phase) async {
    try {
      await _channel.invokeMethod<void>('publishPhase', <String, Object>{
        'phase': phase.name,
      });
    } on PlatformException catch (e) {
      debugPrint('[voice] notification phase failed: ${e.message}');
    } on MissingPluginException {
      // No-op off-platform.
    }
  }

  /// Whether the mic FGS is currently running (watchdog probe).
  ///
  /// Fails open to **true**: without the Android side there is no service
  /// to watch, and answering false would make the watchdog resurface the
  /// "wake word stopped" notification on platforms where none exists.
  Future<bool> isRunning() async {
    try {
      final running = await _channel.invokeMethod<bool>('isRunning');
      return running ?? true;
    } on PlatformException catch (e) {
      debugPrint('[voice] isRunning probe failed: ${e.message}');
      return true;
    } on MissingPluginException {
      return true;
    }
  }

  /// Resurfaces the persistent "wake word stopped — tap to restart"
  /// notification (watchdog path on OEM kill). No-op off-platform.
  Future<void> showRestartReminder() async {
    try {
      await _channel.invokeMethod<void>('showRestartReminder');
    } on PlatformException catch (e) {
      debugPrint('[voice] restart reminder failed: ${e.message}');
    } on MissingPluginException {
      // No-op off-platform.
    }
  }
}
