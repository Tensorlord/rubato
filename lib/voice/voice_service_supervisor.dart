// Public constructor parameter names document the seams; storage fields
// are private (prefer_initializing_formals would force public fields).
// ignore_for_file: prefer_initializing_formals

import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/widgets.dart' show AppLifecycleState;

import '../core/config.dart';
import '../core/permissions_hub.dart';
import 'voice_run_guard.dart';
import 'voice_service_channel.dart';
import 'voice_session_coordinator.dart';

/// Lifecycle of the mic foreground service as the Dart side sees it.
enum VoiceServiceLifecycle {
  /// Wake-word listening is off — the service is (being) stopped; only
  /// tap-to-talk works. Zero-battery state.
  off,

  /// Wake-word wanted, mic granted, FGS start accepted by the platform.
  running,

  /// Wake-word wanted but the mic permission is missing or the platform
  /// refused the start (Android 14+ SecurityException / FGS restrictions).
  /// Guided re-grant applies; tap-to-talk is the always-working degraded
  /// path.
  micDenied,

  /// The watchdog found the service dead while listening was wanted (OEM
  /// kill). A persistent "wake word stopped — tap to restart" notification
  /// was resurfaced; auto-restart is impossible on Android 14+ (a dead
  /// process cannot restart itself, and receiver starts are forbidden).
  stoppedUnexpectedly,
}

/// Whether the Activity counts as visible for starting the microphone FGS in
/// [state]. Android treats a microphone FGS started from a hidden Activity as
/// a background start, so `paused`, `hidden` and `detached` are not visible.
/// A null state (before the first lifecycle report) and `inactive` (a
/// permission dialog or transition over a visible Activity) are visible.
bool isActivityVisible(AppLifecycleState? state) =>
    state == null ||
    state == AppLifecycleState.resumed ||
    state == AppLifecycleState.inactive;

/// Owns the mic-FGS lifecycle decisions and the 5-minute watchdog.
///
/// [sync] is the single reconciliation point, called on startup, on the
/// wake-word settings toggle, after a mic re-grant and on background changes
/// (authentication, the watchdog): service demand + mic granted + Activity
/// visible → start; demand + mic denied/refused →
/// [VoiceServiceLifecycle.micDenied] (guided re-grant, tap-to-talk keeps
/// working); no demand → stop. [sync] never turns the wish on: only a visible
/// user action does ([enableListening]), and Stop or a loss clears it, so
/// nothing restarts the microphone after a Stop. The watchdog
/// ([AppConfig.voiceServiceWatchdogInterval]) probes [isRunning] and, on a
/// dead service, resurfaces the restart-reminder notification — the only
/// legal "auto-recovery" on Android 14+ (see
/// [VoiceServiceLifecycle]).
///
/// **Lifetime authority and run fence.** The [VoiceSessionCoordinator] owns the
/// wish, the service demand and the capture leases; the supervisor only reconciles the
/// native service with them. The [VoiceRunGuard] generation is retired by
/// Stop, microphone permission loss and the loss of the service that owned a
/// run, and the Dart capture is released before the
/// native stop. The microphone FGS starts only while the Activity
/// is visible ([activityVisible]); a start requested while hidden is deferred
/// until [onActivityVisible].
///
/// All platform seams are injectable; the channel itself fails open.
class VoiceServiceSupervisor extends ChangeNotifier {
  VoiceServiceSupervisor({
    VoiceServiceChannel? channel,
    PermissionHub? permissionHub,
    required VoiceSessionCoordinator coordinator,
    void Function()? onUserStart,
    void Function(int)? onServiceLost,
    VoiceRunGuard? runGuard,
    Future<void> Function()? releaseCapture,
    bool Function()? activityVisible,
    Duration watchdogInterval = AppConfig.voiceServiceWatchdogInterval,
  }) : _channel = channel ?? VoiceServiceChannel(),
       _permissionHub = permissionHub ?? PlatformPermissionHub(),
       _coordinator = coordinator,
       _onUserStart = onUserStart,
       _onServiceLost = onServiceLost,
       _runGuard = runGuard ?? VoiceRunGuard(),
       _releaseCapture = releaseCapture ?? _noCaptureToRelease,
       _activityVisible = activityVisible ?? _alwaysVisible,
       _watchdogInterval = watchdogInterval {
    _serviceEvents = _channel.events.listen(_handleServiceEvent);
  }

  static Future<void> _noCaptureToRelease() async {}
  static bool _alwaysVisible() => true;

  final VoiceServiceChannel _channel;
  final PermissionHub _permissionHub;
  final VoiceSessionCoordinator _coordinator;
  final void Function()? _onUserStart;
  final void Function(int)? _onServiceLost;
  final VoiceRunGuard _runGuard;
  final Future<void> Function() _releaseCapture;
  final bool Function() _activityVisible;
  int? _engineGeneration;
  int? get engineGeneration => _engineGeneration;
  int? _latestServiceIdentity;
  bool _disposed = false;
  bool _startBlocked = false;
  bool _nativeRunning = false;
  final Duration _watchdogInterval;
  late final StreamSubscription<VoiceServiceEvent> _serviceEvents;

  VoiceServiceLifecycle _lifecycle = VoiceServiceLifecycle.off;
  VoiceServiceLifecycle get lifecycle => _lifecycle;
  bool get microphoneGranted => _coordinator.microphoneGranted;

  bool _startDeferred = false;
  VoiceListeningPhase? _publishedPhase;

  /// Whether the user currently wants hidden wake listening: the absence of an
  /// explicit Stop or loss.
  bool get desiredListening => !_coordinator.stopped && !_startBlocked;

  /// The generation fence shared with the voice controller.
  VoiceRunGuard get runGuard => _runGuard;

  Timer? _watchdog;
  Future<void> _syncTransition = Future<void>.value();
  Future<void>? _initialHandshake;
  int _syncRevision = 0;

  /// Starts the watchdog and reconciles the service state. Idempotent.
  Future<void> start() async {
    _watchdog ??= Timer.periodic(_watchdogInterval, (_) => _watchdogTick());
    await sync();
  }

  /// A visible user action asks for listening (settings toggle on, guided mic
  /// re-grant, restart-reminder tap). Records the wish, then reconciles.
  Future<void> enableListening() {
    allowUserStart();
    return sync();
  }

  /// The user stops listening from inside the app. Retires the run
  /// generation, releases Dart capture, then stops the native service.
  Future<void> stopListening() async {
    _startDeferred = false;
    _syncRevision++;
    _coordinator.stop();
    _startBlocked = true;
    notifyListeners();
    _runGuard.retire(VoiceRunRetirement.stop);
    await _releaseCaptureSafely();
    // A user stop also dismisses a recorded loss (permission, OEM kill).
    if (_lifecycle != VoiceServiceLifecycle.running) {
      _setLifecycle(VoiceServiceLifecycle.off);
    }
    await sync();
  }

  /// The Activity became visible again: perform a start that was deferred
  /// while hidden.
  Future<void> onActivityVisible() {
    if (!_startDeferred) return Future<void>.value();
    _startDeferred = false;
    return sync();
  }

  /// Completes when every queued reconciliation, including one queued while
  /// waiting, has finished. The lifecycle read afterwards is the settled
  /// state of the visible enable (the Spotify launch decision's input).
  Future<void> settled() async {
    Future<void> seen;
    do {
      seen = _syncTransition;
      await seen;
    } while (!identical(seen, _syncTransition));
  }

  /// Shows [phase] in the foreground notification (armed, processing,
  /// stopped). Only the phase crosses the channel: never a transcript or
  /// reply. Ignored while no service runs, and a repeated phase is dropped.
  Future<void> publishListeningPhase(VoiceListeningPhase phase) async {
    if (_lifecycle != VoiceServiceLifecycle.running ||
        _publishedPhase == phase) {
      return;
    }
    _publishedPhase = phase;
    await _channel.publishListeningPhase(phase);
  }

  /// Retires the run generation for a loss that did not come from Dart and
  /// releases the Dart capture. A service replacement spares an Activity-only
  /// capture (it holds no service), which keeps its own lifetime rules.
  void _retireRuns(VoiceRunRetirement reason) {
    final lease = _coordinator.activeLease;
    if (reason == VoiceRunRetirement.serviceReplacement &&
        lease != null &&
        !lease.serviceBound) {
      return;
    }
    _runGuard.retire(reason);
    unawaited(_releaseCaptureSafely());
  }

  Future<void> _releaseCaptureSafely() async {
    try {
      await _releaseCapture();
    } on Object catch (error) {
      // The native stop must still follow; the retired generation already
      // bars every run from acting.
      debugPrint('[voice] capture release failed: $error');
    }
  }

  Future<void> _readInitialState() async {
    final state = await _channel.initialState();
    if (_disposed || state == null) return;
    _engineGeneration = state['engineGeneration'] as int?;
    _nativeRunning = state['running'] == true;
    if (state['stoppedByUser'] == true) {
      _coordinator.stop();
      _startBlocked = true;
    }
  }

  /// Reconciles wanted-state vs reality (startup, settings toggle, after
  /// the user re-grants the mic from the guided banner).
  Future<void> sync() {
    final revision = ++_syncRevision;
    final result = _syncTransition.then<void>((_) => _syncNow(revision));
    _syncTransition = result.then<void>(
      (_) {},
      onError: (Object error, StackTrace stack) {
        debugPrint('[voice] service sync failed: $error');
      },
    );
    return result;
  }

  Future<void> _syncNow(int revision) async {
    await (_initialHandshake ??= _readInitialState());
    if (_disposed || revision != _syncRevision) return;
    final mic = await _permissionHub.microphone();
    if (_disposed || revision != _syncRevision) return;
    final oldPermission = _coordinator.microphoneGranted;
    _coordinator.setMicrophoneGranted(mic == PermissionState.granted);
    if (oldPermission != _coordinator.microphoneGranted) notifyListeners();
    if (!_serviceDemand()) {
      _startDeferred = false;
      if (_nativeRunning) await _stopNativeService();
      // A wish that only the missing microphone permission blocks is the
      // guided re-grant state (tap-to-talk keeps working), not "off". The
      // coordinator's wish includes the permission, so this is the only place
      // where a denied microphone at sync time becomes visible.
      _setLifecycle(
        _coordinator.wakeIntended && mic != PermissionState.granted
            ? VoiceServiceLifecycle.micDenied
            : VoiceServiceLifecycle.off,
      );
      return;
    }
    if (_startBlocked || _disposed) return;
    if (_nativeRunning && _lifecycle == VoiceServiceLifecycle.running) return;
    if (!_activityVisible()) {
      // Android denies microphone access to a hidden FGS start. A running
      // service keeps running; a missing one starts when the Activity returns.
      _startDeferred = true;
      return;
    }
    if (mic != PermissionState.granted) {
      // Degraded path: never blocked — tap-to-talk in the Activity still
      // works; the guided re-grant banner points at the mic request.
      debugPrint('[voice] mic not granted ($mic) — tap-to-talk only');
      _setLifecycle(VoiceServiceLifecycle.micDenied);
      return;
    }
    final started = await _channel.startService();
    // The wanted target decides, never the number of syncs queued meanwhile: a
    // start whose target still holds is kept, so back-to-back syncs make one
    // start. Only a changed target (demand gone, a Stop or a loss that blocks
    // the start, disposal) supersedes it.
    if (_disposed || _startBlocked || !_serviceDemand()) {
      if (started) await _releaseSupersededStart();
      return;
    }
    if (started) {
      final state = await _channel.initialState();
      if (_disposed || _startBlocked || !_serviceDemand()) {
        await _releaseSupersededStart();
        return;
      }
      if (state?['stoppedByUser'] == true) {
        _coordinator.stop();
        _startBlocked = true;
        _setLifecycle(VoiceServiceLifecycle.off);
        return;
      }
      final identity = state?['serviceIdentity'] as int?;
      if (identity != null && state?['running'] == true) {
        _engineGeneration = state?['engineGeneration'] as int?;
        _latestServiceIdentity = identity;
        _nativeRunning = true;
        _coordinator.serviceStarted(identity);
      } else {
        _startBlocked = true;
        _setLifecycle(VoiceServiceLifecycle.micDenied);
        return;
      }
    }
    if (!started) _startBlocked = true;
    _setLifecycle(
      started ? VoiceServiceLifecycle.running : VoiceServiceLifecycle.micDenied,
    );
  }

  /// A confirmed start whose target changed before it was recorded. The
  /// service is marked running, so that a later reconciliation can stop it, and
  /// is stopped now when nothing demands it.
  Future<void> _releaseSupersededStart() async {
    _nativeRunning = true;
    if (!_serviceDemand()) await _stopNativeService();
  }

  /// A visible, deliberate user action permits a new foreground start.
  void allowUserStart() {
    _startBlocked = false;
    _coordinator.resume();
    _onUserStart?.call();
  }

  bool _serviceDemand() => _coordinator.serviceDemand;
  bool _wakeWanted() => _coordinator.wakeWanted;

  /// Sends the planned stop. The service stops being admissible first: a
  /// capture that bound to it now would be cancelled by its destruction.
  Future<void> _stopNativeService() async {
    _nativeRunning = false;
    final identity = _coordinator.healthyService;
    if (identity != null) _coordinator.serviceRetired(identity);
    await _channel.stopService();
  }

  /// Reconciles a release receipt, including one arriving after disposal.
  Future<void> leaseChanged() {
    if (!_disposed) return sync();
    if (!_coordinator.releaseOutstanding) {
      unawaited(_serviceEvents.cancel());
    }
    if (_nativeRunning && !_serviceDemand()) return _stopNativeService();
    return Future<void>.value();
  }

  /// Native lifecycle events revoke FGS health without waiting for the
  /// periodic watchdog. A notification Stop remains an explicit off action;
  /// only a Dart-requested stop may be reconciled if a newer toggle-on already
  /// arrived while the stop was in flight.
  void _handleServiceEvent(VoiceServiceEvent event) {
    if (event.engineGeneration != null &&
        _engineGeneration != null &&
        event.engineGeneration != _engineGeneration) {
      return;
    }
    if (_disposed) {
      // Only a routed lease still waiting for its settlement is listened for.
      if (event.type == VoiceServiceEventType.routeSettled) {
        _applyRouteSettlement(event);
      }
      return;
    }
    if (event.type == VoiceServiceEventType.microphonePermissionRechecked) {
      if (event.microphoneGranted == false) {
        _syncRevision++;
        _coordinator.setMicrophoneGranted(false);
        _startBlocked = true;
        _startDeferred = false;
        _retireRuns(VoiceRunRetirement.permissionLoss);
        _setLifecycle(VoiceServiceLifecycle.micDenied);
        unawaited(sync());
      } else if (event.microphoneGranted == true) {
        // Refreshes the permission gate only: after a loss the start stays
        // blocked until a deliberate user action.
        unawaited(sync());
      }
      return;
    }
    if (event.type == VoiceServiceEventType.restartRequested) {
      allowUserStart();
      if (_wakeWanted()) unawaited(sync());
      return;
    }
    if (event.type == VoiceServiceEventType.routeSettled) {
      _applyRouteSettlement(event);
      return;
    }
    if (event.type != VoiceServiceEventType.serviceStopped) return;

    final identity = event.serviceIdentity;
    if (identity != null) {
      final wasCurrent = _coordinator.healthyService == identity;
      if (!event.requestedByDart) _onServiceLost?.call(identity);
      _coordinator.serviceDestroyed(identity);
      if (_latestServiceIdentity != null &&
          identity < _latestServiceIdentity!) {
        return;
      }
      if (!wasCurrent &&
          !(_coordinator.healthyService == null &&
              event.userInitiated &&
              !event.requestedByDart)) {
        return;
      }
      _latestServiceIdentity = identity;
    }
    if (event.userInitiated && !event.requestedByDart) {
      _syncRevision++;
      _coordinator.stop();
      _startBlocked = true;
      _startDeferred = false;
      _retireRuns(VoiceRunRetirement.stop);
      if (_lifecycle == VoiceServiceLifecycle.off) notifyListeners();
      unawaited(sync());
    }

    if (event.permissionRevoked) {
      // A revocation is never requested by Dart: like the visible recheck, it
      // blocks the start until a deliberate user action.
      _startBlocked = true;
      _startDeferred = false;
      _retireRuns(VoiceRunRetirement.permissionLoss);
      _setLifecycle(VoiceServiceLifecycle.micDenied);
      return;
    }
    if (!event.requestedByDart) {
      _startBlocked = true;
      if (!event.userInitiated) {
        _retireRuns(VoiceRunRetirement.serviceReplacement);
      }
    }
    _setLifecycle(
      event.userInitiated || !_wakeWanted()
          ? VoiceServiceLifecycle.off
          : VoiceServiceLifecycle.stoppedUnexpectedly,
    );
  }

  /// The coordinator ignores a capture generation that is no longer its lease,
  /// so a late settlement of an older capture changes nothing.
  void _applyRouteSettlement(VoiceServiceEvent event) {
    final before = _coordinator.routeCleanupUnavailable;
    _coordinator.routeSettled(
      event.captureGeneration!,
      released: event.routeReleased,
      acquired: event.routeAcquired,
    );
    if (!_disposed && before != _coordinator.routeCleanupUnavailable) {
      notifyListeners();
    }
    unawaited(leaseChanged());
  }

  /// The last route release ended at its deadline without a release edge.
  bool get routeCleanupUnavailable => _coordinator.routeCleanupUnavailable;

  /// Watchdog tick: when listening is wanted but the service died (OEM
  /// kill), resurface the persistent restart notification. Never tries to
  /// restart the mic FGS itself — that would be a non-user-initiated start.
  Future<void> _watchdogTick() async {
    final revision = _syncRevision;
    if (_coordinator.stopped) return;
    if (!_wakeWanted()) return;
    if (_lifecycle != VoiceServiceLifecycle.running &&
        _lifecycle != VoiceServiceLifecycle.stoppedUnexpectedly) {
      return; // off or mic-denied: nothing to watch.
    }
    final alive = await _channel.isRunning();
    if (_disposed || revision != _syncRevision || _coordinator.stopped) {
      return;
    }
    // A live service after an unexpected stop is not taken for recovery here:
    // only a visible user action restarts it.
    if (alive) return;
    debugPrint('[voice] watchdog: service dead — resurfacing restart reminder');
    await _channel.showRestartReminder();
    if (_disposed || revision != _syncRevision || _coordinator.stopped) {
      return;
    }
    if (_lifecycle == VoiceServiceLifecycle.running) {
      _retireRuns(VoiceRunRetirement.serviceReplacement);
    }
    _setLifecycle(VoiceServiceLifecycle.stoppedUnexpectedly);
  }

  void _setLifecycle(VoiceServiceLifecycle next) {
    if (_lifecycle == next) return;
    _lifecycle = next;
    _publishedPhase = null; // a new service instance starts from "stopped".
    notifyListeners();
  }

  @override
  void dispose() {
    _disposed = true;
    _syncRevision++;
    _coordinator.stop();
    _watchdog?.cancel();
    // leaseChanged keeps the subscription while a routed lease awaits its
    // settlement and cancels it once nothing is outstanding.
    unawaited(leaseChanged());
    super.dispose();
  }
}
