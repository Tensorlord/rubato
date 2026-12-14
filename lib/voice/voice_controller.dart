// Public constructor parameter names document the seams; storage fields
// are private (prefer_initializing_formals would force public fields).
// ignore_for_file: prefer_initializing_formals

import 'dart:async';

import 'package:flutter/foundation.dart';

import '../core/config.dart';
import 'android_pcm_stream.dart'
    show
        AndroidPcmCapture,
        PcmCaptureRoute,
        PcmCaptureUnavailableException,
        PcmDiscontinuityException,
        PcmDiscontinuityReason,
        PcmMicrophoneReleaseException,
        PcmRouteKind,
        pcmReasonForLog,
        pcmReasonRefusedBeforeCapture,
        pcmReasonsCallSuspended,
        pcmReasonsHeadsetFailed,
        pcmReasonsRetry;
import 'capture_summary.dart';
import 'command_session.dart';
import 'spoken_dialogue.dart' show DialogueItem, DialogueItemLog;
import 'stt_engine.dart';
import 'utterance_buffer.dart';
import 'utterance_capture.dart';
import 'utterance_language.dart';
import 'utterance_recorder.dart';
import 'vad.dart';
import 'voice_agent.dart';
import 'voice_feedback.dart';
import 'voice_run_guard.dart';
import 'voice_run_presentation.dart';
import 'voice_run_result.dart';
import 'voice_service_channel.dart' show VoiceListeningPhase;
import 'voice_session_coordinator.dart';
import 'wake_route_admission.dart';
import 'wake_word.dart';

export 'utterance_capture.dart' show PcmStreamFactory;

/// Voice pipeline states:
/// `idle → listening(wake) → capture(VAD) → stt → agent → feedback`.
/// Tap-to-talk enters at capture directly.
enum VoicePipelineState { idle, listening, capture, stt, agent, feedback }

/// Per-command latency record: the post-speech tail (stt + agent) is what the
/// user waits for after speaking. The agent stage is bounded by the run
/// deadline of the selected provider (`voice_agent.json`).
class VoiceLatencyRecord {
  const VoiceLatencyRecord({
    required this.capturedAt,
    required this.capture,
    required this.stt,
    required this.agent,
    required this.sttEngine,
    required this.transcript,
    this.language,
  });

  final DateTime capturedAt;
  final Duration capture;
  final Duration stt;
  final Duration agent;
  final String sttEngine;

  /// The recognized text. Held for the in-memory latency log and its tests
  /// only: [toString] is what reaches logcat and never includes it.
  final String transcript;

  /// The language the STT backend reported for the utterance, looked up in
  /// the fixed language table; null when it reported none or an unknown one.
  final UtteranceLanguage? language;

  /// Post-speech processing tail.
  Duration get tail => stt + agent;

  /// The logcat line: timings, the STT engine name and the reported language
  /// (a name from the fixed table, or `none`), never the transcript.
  @override
  String toString() =>
      'voice latency: capture=${capture.inMilliseconds}ms '
      'stt=${stt.inMilliseconds}ms($sttEngine) '
      'agent=${agent.inMilliseconds}ms tail=${tail.inMilliseconds}ms '
      'lang=${language?.name ?? 'none'}';
}

/// What the user may be told about the microphone of the command in flight.
/// Readiness means verified capture that is consuming frames: a connected
/// headset, an accepted request or an opened recorder alone never earns it.
enum VoiceCaptureFeedback {
  /// No routed capture is in flight (ordinary built-in path, or idle).
  none,

  /// A routed capture is opening; native has not verified an input yet.
  connecting,

  /// The verified headset input is consuming frames; the ready cue has not
  /// arrived, so speech may still be clipped.
  headsetVerified,

  /// The verified headset input consumed its first frame with a non-zero
  /// sample.
  headsetReady,

  /// The labelled, verified phone microphone is consuming frames after a
  /// failed headset attempt.
  phoneVerified,
}

/// Orchestrates wake word → VAD capture → STT → agent run → feedback.
///
/// Mic ownership: the personal LiteRT engine owns native capture while
/// listening; it stops before [PcmStreamFactory] captures an utterance, then
/// listening re-arms. Legacy frame-fed engines remain a test seam. Wake
/// listening requires authentication, the wake setting, microphone permission,
/// healthy microphone FGS, and an on-device model. Playback/session state is
/// not an eligibility input; tap-to-talk remains available when degraded.
///
/// A recognised utterance always becomes an agent run ([VoiceAgent]); nothing
/// in this class decides what an utterance means. The run ends in one terminal
/// [VoiceRunResult], with one capture-ready cue after the first usable audio
/// and one outcome cue after the terminal result. Cues are best effort and
/// never change the result.
///
/// Two fences, one purpose each. The [VoiceRunGuard] ticket of a run is the
/// dispatch fence: the agent loop and its tool capabilities consult it after
/// every await and immediately before every mutating Spotify request, and it
/// is retired by Stop, permission loss, service replacement and, per run, by
/// the cancellation of the run's [CommandSession]. The [CommandSession] is
/// the capture and lifetime barrier: it snapshots the speech engine, cancels
/// capture, recognition and retries, and reports the microphone and resource
/// teardown that the coordinator's lease and the route lifecycle wait for.
class VoiceController extends ChangeNotifier {
  VoiceController({
    WakeWordEngine? wakeWord,
    required PcmStreamFactory pcmStreamFactory,
    required Future<VadEngine> Function() vadEngineFactory,
    required SttEngine stt,
    required VoiceAgent agent,
    required VoiceFeedback feedback,
    WakeWordErrorBridge? wakeWordErrorBridge,
    String? wakeWordUnavailableReason,

    /// Items of the spoken clarification of the latest run; cleared at each
    /// new capture so that nothing of a previous run stays on screen.
    DialogueItemLog? dialogueItems,
    bool wakeWordEnabled = AppConfig.wakeWordEnabledByDefault,
    // These gates intentionally default to false. A composition that has not
    // wired a lifecycle source must remain on the safe tap-to-talk path.
    bool authenticated = false,
    bool microphoneGranted = false,
    bool foregroundServiceHealthy = false,

    /// Generation fence shared with the service supervisor; a private one is
    /// created when the composition does not share it.
    VoiceRunGuard? runGuard,

    /// Debug-build measurement aid; null in a release composition. Only
    /// consulted behind `kDebugMode`.
    UtteranceRecorder? debugUtteranceRecorder,
    VoiceSessionCoordinator? coordinator,
    void Function()? onLeaseChanged,

    /// True when the capture about to start holds a headset route that must
    /// settle (Released or release deadline) before its lease ends. Absent
    /// means the built-in microphone path, which holds no route.
    bool Function()? commandRouteRequired,

    /// The route lifecycle that governs wake re-arm after a command. Absent
    /// means no route governs wake: re-arm follows the command cooldown only.
    WakeRouteAdmissionSource? wakeRouteAdmission,

    /// The route of the capture the latest [pcmStreamFactory] call opened;
    /// null when the ordinary recorder served it.
    PcmCaptureRoute? Function()? capturedRoute,

    /// Labelled phone-microphone captures native starts after a failed
    /// headset attempt; each runs as its own command under its own lease.
    Stream<AndroidPcmCapture>? phoneFallbackCaptures,
  }) : _wakeWord = wakeWord,
       _pcmStreamFactory = pcmStreamFactory,
       _vadEngineFactory = vadEngineFactory,
       _stt = stt,
       _agent = agent,
       _feedback = feedback,
       _dialogueItems = dialogueItems,
       _wakeWordEnabled = wakeWordEnabled,
       _authenticated = authenticated,
       _microphoneGranted = microphoneGranted,
       _foregroundServiceHealthy = foregroundServiceHealthy,
       _wakeWordErrorBridge = wakeWordErrorBridge,
       _wakeRouteAdmission = wakeRouteAdmission,
       _capturedRoute = capturedRoute,
       _wakeWordUnavailableReason = wakeWordUnavailableReason,
       _debugUtteranceRecorder = debugUtteranceRecorder,
       _runGuard = runGuard ?? VoiceRunGuard() {
    _coordinator = coordinator;
    coordinator?.onMicrophoneReleaseConfirmed = _handleReleaseConfirmed;
    _onLeaseChanged = onLeaseChanged;
    _commandRouteRequired = commandRouteRequired;
    _retirements = _runGuard.retirements.listen(_handleRunRetired);
    _dialogueItems?.addListener(_handleDialogueChanged);
    final terminalNotifier = _wakeWord;
    if (terminalNotifier is WakeWordTerminalNotifier) {
      (terminalNotifier as WakeWordTerminalNotifier).setTerminalHandler(
        _handleWakeWordTerminal,
      );
    }
    final captureSource = _wakeWord;
    if (captureSource is WakeCaptureTerminationSource) {
      (captureSource as WakeCaptureTerminationSource)
          .setCaptureTerminationHandler(_handleCaptureTermination);
    }
    final statusSource = _wakeWord;
    if (statusSource is WakeCaptureStatusSource) {
      (statusSource as WakeCaptureStatusSource).setCaptureStatusHandler(
        _handleCaptureStatus,
      );
    }
    _wakeWordErrorBridge?.bind(_handleWakeWordFailure);
    _wakeOffers = _wakeRouteAdmission?.offers.listen(_handleWakeRouteOffer);
    _foreignHolderChanges = _wakeRouteAdmission?.foreignHolderChanges.listen(
      _handleForeignHolderChanged,
    );
    _fallbackOffers = phoneFallbackCaptures?.listen(_handlePhoneFallback);
  }

  final WakeWordEngine? _wakeWord;
  late final VoiceSessionCoordinator? _coordinator;
  late final void Function()? _onLeaseChanged;
  late final bool Function()? _commandRouteRequired;
  final PcmStreamFactory _pcmStreamFactory;
  final Future<VadEngine> Function() _vadEngineFactory;
  SttEngine _stt;

  /// The engine the run in progress started with; a Settings swap applies to
  /// the next run.
  SttEngine? _runStt;
  final VoiceAgent _agent;
  final VoiceFeedback _feedback;
  final UtteranceRecorder? _debugUtteranceRecorder;
  final DialogueItemLog? _dialogueItems;
  final WakeWordErrorBridge? _wakeWordErrorBridge;
  final WakeRouteAdmissionSource? _wakeRouteAdmission;
  StreamSubscription<WakeRouteOffer>? _wakeOffers;
  StreamSubscription<bool>? _foreignHolderChanges;
  StreamSubscription<AndroidPcmCapture>? _fallbackOffers;
  final PcmCaptureRoute? Function()? _capturedRoute;
  final String? _wakeWordUnavailableReason;
  final VoiceRunGuard _runGuard;
  late final StreamSubscription<VoiceRunRetirement> _retirements;

  VoicePipelineState _state = VoicePipelineState.idle;
  VoicePipelineState get state => _state;

  /// Latest transcript (for UI feedback / the golden-set log).
  String? lastTranscript;

  /// Terminal result of the latest run; null while a run is in progress or
  /// before the first one.
  VoiceRunResult? lastResult;

  /// What the screen shows of the latest run: the recognised text, the spoken
  /// clarification, the reply and the verified outcomes, kept apart. A new
  /// object per read; empty from the moment a capture begins.
  VoiceRunPresentation get presentation => VoiceRunPresentation.of(
    transcript: lastTranscript,
    dialogue: _dialogueItems?.items ?? const <DialogueItem>[],
    result: lastResult,
  );

  bool _wakeWordEnabled;
  bool get wakeWordEnabled => _wakeWordEnabled;
  bool _disposed = false;

  bool _authenticated;
  bool _microphoneGranted;
  bool _foregroundServiceHealthy;
  bool _listeningWanted = false;
  bool _wakeRecoveryUnavailable = false;

  /// Failed wake-engine starts that are retried before the engine stays
  /// unavailable.
  static const int _wakeStartRetryLimit = 1;
  static const String _wakeFailureReason = 'wake word unavailable';

  // Consecutive failed wake-engine starts since the last successful arm or the
  // last visible enable.
  int _wakeStartFailures = 0;

  /// Wake capture needs user action; tap-to-talk remains available.
  bool get wakeRecoveryUnavailable => _wakeRecoveryUnavailable;

  bool get foregroundServiceHealthy => _foregroundServiceHealthy;

  /// Privacy-safe phase for the foreground notification: armed while the wake
  /// engine listens, processing while an utterance is handled, stopped
  /// otherwise. Never carries transcript or reply text.
  VoiceListeningPhase get listeningPhase => switch (_state) {
    VoicePipelineState.listening => VoiceListeningPhase.armed,
    VoicePipelineState.idle => VoiceListeningPhase.stopped,
    VoicePipelineState.capture ||
    VoicePipelineState.stt ||
    VoicePipelineState.agent ||
    VoicePipelineState.feedback => VoiceListeningPhase.processing,
  };

  // A wake start the route lifecycle refused (not Released yet) is not a
  // failure: the controller keeps wanting wake and retries on the next offer.
  bool _awaitingWakeRouteAdmission = false;
  int _wakeOffersSeen = 0;

  /// Wake is wanted and eligible but the route lifecycle has not admitted its
  /// start yet; it re-arms on the next offer. Tap-to-talk stays available.
  bool get awaitingWakeRouteAdmission => _awaitingWakeRouteAdmission;

  // Another app holds the headset communication device while the app holds
  // no route. Wake never listens on the headset, so it is paused,
  // not failed: no failure is counted and no Retry is needed, because the
  // route lifecycle offers the re-arm when that app releases the device.
  bool _wakePausedByForeignHolder = false;

  /// Wake listening is paused because another app is using the headset
  /// microphone; it re-arms on the phone microphone when that app is done.
  /// Reported only while wake is wanted and eligible: native sends the hold
  /// edges whether or not wake is on, and a pause is meaningless (and its
  /// "resumes when that app is done" text untrue) while nothing would resume.
  bool get wakePausedByForeignHolder =>
      _wakePausedByForeignHolder && _listeningWanted && wakeEligible;
  bool _detectorArmed = false;
  bool get detectorArmed => _detectorArmed;
  WakeRecorderState _wakeRecorderState = WakeRecorderState.unknown;
  WakeRecorderState get wakeRecorderState => _wakeRecorderState;

  void _handleCaptureStatus(int generation, WakeRecorderState status) {
    if (_disposed || generation != _activeWakeCaptureGeneration) return;
    _wakeRecorderState = status;
    notifyListeners();
  }

  void _markWakeCleanupFailure() {
    _microphoneAvailable = false;
    _wakeRecoveryUnavailable = true;
    lastResult = const VoiceRunUnavailable(
      'microphone release unconfirmed',
      kind: VoiceRunUnavailableKind.microphoneCleanupIncomplete,
    );
    if (!_disposed) notifyListeners();
  }

  /// Whether a usable on-device wake model was constructed.
  bool get wakeWordAvailable => _wakeWord != null;

  /// The complete wake-listening eligibility contract. Keep this as a single
  /// read-only predicate so every lifecycle transition uses the same gates.
  bool get wakeEligible =>
      !(_coordinator?.stopped ?? false) &&
      _authenticated &&
      _wakeWordEnabled &&
      _microphoneGranted &&
      _foregroundServiceHealthy &&
      wakeWordAvailable;

  // A transition can arrive while native start/stop is awaiting the mic. The
  // revision invalidates a stale start; serialization ensures the stale
  // engine releases the mic before the latest desired state re-arms it.
  int _eligibilityRevision = 0;
  Future<void> _wakeTransition = Future<void>.value();
  int? _activeWakeCaptureGeneration;
  int? _wakeServiceIdentity;
  int? _failedWakeCaptureGeneration;
  bool _captureRecoveryPending = false;

  VoiceCaptureFeedback _captureFeedback = VoiceCaptureFeedback.none;

  /// The user-visible state of the routed capture in flight.
  VoiceCaptureFeedback get captureFeedback => _captureFeedback;
  bool _readyCue = false;
  PcmCaptureRoute? _consumedRoute;

  /// The audible capture-ready cue of the command in flight (one per run).
  _OnceCue? _activeReadyCue;

  /// The numbers of the capture in flight, so a cue that arrives while it runs
  /// is placed among its frames.
  CaptureSummary? _captureSummary;

  void _setCaptureFeedback(VoiceCaptureFeedback feedback) {
    if (_captureFeedback == feedback) return;
    _captureFeedback = feedback;
    // The audible cue follows verified, consumed capture only.
    if (feedback == VoiceCaptureFeedback.headsetReady ||
        feedback == VoiceCaptureFeedback.phoneVerified) {
      _activeReadyCue?.fire();
    }
    if (!_disposed) notifyListeners();
  }

  /// Native reported the first verified frame of the headset command that
  /// holds a non-zero sample: the ready cue. Without verified frames being
  /// consumed it changes nothing.
  void markCommandReady() {
    _readyCue = true;
    _captureSummary?.noteCue();
    if (_captureFeedback == VoiceCaptureFeedback.headsetVerified) {
      _setCaptureFeedback(VoiceCaptureFeedback.headsetReady);
    }
  }

  /// True while a capture→agent pass is running — new wake/tap input is
  /// ignored in that window (state machine rule).
  bool _busy = false;
  bool _commandFromWake = false;
  int _commandGeneration = 0;
  CommandSession? _command;
  int? _commandServiceIdentity;
  bool _microphoneAvailable = true;

  /// The lease whose command-capture release native did not confirm. Unlike
  /// the latch above, it ends when a settlement of that capture's route
  /// confirms the release, or when native admits an explicit tap past its
  /// microphone-owner gate (which holds while a reader runs): native fences the
  /// next owner until the reader has exited.
  int? _unconfirmedReleaseGeneration;

  bool get _microphoneBlocked =>
      !_microphoneAvailable || _unconfirmedReleaseGeneration != null;

  /// True while the command in flight was started by a wake detection rather
  /// than a tap: its capture is a droppable start for the route lifecycle.
  bool get captureStartedByWake => _commandFromWake;

  /// The current command's dispatch admission token, for downstream consumers.
  CommandValidity? get commandValidity => _command?.validity;

  /// Current command and its independently observable completion barriers.
  CommandSession? get activeCommand => _command;

  /// Invalidates a command on capture or lifecycle loss without replaying it.
  void invalidateCommand() {
    _commandGeneration++;
    _cooldownTimer?.cancel();
    _cancelCommand();
  }

  /// An unexpected service loss affects only the command admitted under it.
  void invalidateServiceSession(int identity) {
    if (_command != null && _commandServiceIdentity == identity) {
      invalidateCommand();
    }
  }

  final List<VoiceLatencyRecord> _latencyLog = <VoiceLatencyRecord>[];

  /// Recent per-stage latencies, capped at
  /// [AppConfig.voiceLatencyLogCapacity] (golden-set / A-B reporting).
  List<VoiceLatencyRecord> get latencyLog => List.unmodifiable(_latencyLog);

  /// Starts wake-word listening when every eligibility gate is satisfied;
  /// otherwise stays idle (tap-to-talk still works).
  Future<void> start() {
    _listeningWanted = true;
    _resetWakeFailures();
    if (_wakeWord == null && _wakeWordUnavailableReason != null) {
      lastResult = VoiceRunUnavailable(_wakeWordUnavailableReason);
    }
    return _enqueueWakeTransition(() async {
      if (!_listeningWanted || _state != VoicePipelineState.idle || _busy) {
        return;
      }
      await _syncListening();
    });
  }

  /// Stops everything (service shutdown): retires the current run, cancels
  /// the command in flight, releases capture and the wake engine, and leaves
  /// listening unwanted until [setListeningWanted] or [start] (a visible user
  /// enable) turns it on again.
  Future<void> stop() {
    _coordinator?.stop();
    _runGuard.retire(VoiceRunRetirement.stop);
    return _disarm();
  }

  /// Mirrors the supervisor's desired-listening state. `true` is a visible
  /// user enable and arms the wake engine when every gate is open; `false`
  /// releases capture and the wake engine. The supervisor retires the run
  /// generation itself, so `false` here does not.
  Future<void> setListeningWanted(bool wanted) => wanted ? start() : _disarm();

  Future<void> _disarm() async {
    final pauseLabelShown = wakePausedByForeignHolder;
    _listeningWanted = false;
    _detectorArmed = false;
    _awaitingWakeRouteAdmission = false;
    _eligibilityRevision++;
    _cooldownTimer?.cancel();
    final command = _command;
    _cancelCommand();
    _restorePlayback();
    _setState(VoicePipelineState.idle);
    if (pauseLabelShown && !_disposed) notifyListeners();
    await _enqueueWakeTransition(() async {
      try {
        await _wakeWord?.stop();
      } on Object {
        _markWakeCleanupFailure();
        rethrow;
      }
      await command?.microphoneTeardown;
      _setState(VoicePipelineState.idle);
    });
  }

  /// Releases everything that holds the microphone: cancels the command in
  /// flight (awaiting its source's release) and stops the wake engine. The
  /// service supervisor awaits this before it issues the native stop. Retire
  /// the run generation first; this does not change what is wanted.
  Future<void> releaseCapture() async {
    _cooldownTimer?.cancel();
    _restorePlayback();
    final command = _command;
    _cancelCommand();
    await _enqueueWakeTransition(() async {
      try {
        await _wakeWord?.stop();
      } on Object {
        _markWakeCleanupFailure();
        rethrow;
      }
      await command?.microphoneTeardown;
      if (!_busy &&
          (_state == VoicePipelineState.listening ||
              _state == VoicePipelineState.feedback)) {
        _setState(VoicePipelineState.idle);
      }
    });
  }

  /// A question or an answer joined the dialogue, or the dialogue was
  /// cleared: the screen shows it while the run is still going on.
  void _handleDialogueChanged() {
    if (_disposed) return;
    notifyListeners();
  }

  /// A run was retired (Stop, permission loss, service replacement): nothing
  /// holds the microphone and nothing re-arms until a visible enable.
  void _handleRunRetired(VoiceRunRetirement reason) {
    _listeningWanted = false;
    _detectorArmed = false;
    _awaitingWakeRouteAdmission = false;
    _eligibilityRevision++;
    unawaited(
      releaseCapture().catchError((Object error) {
        debugPrint('[voice] capture release after retirement failed');
      }),
    );
  }

  /// Re-arm request carried by an asynchronous continuation of a run (its
  /// cooldown elapsing, a track-session event confirming playback). A
  /// continuation of a retired run is rejected and never re-arms; returns
  /// whether the run was still current.
  Future<bool> requestRearm(VoiceRunTicket origin) async {
    if (!origin.isCurrent) return false;
    await _enqueueWakeTransition(() async {
      if (!origin.isCurrent ||
          _disposed ||
          !_listeningWanted ||
          !wakeEligible ||
          _busy ||
          (_state != VoicePipelineState.idle &&
              _state != VoicePipelineState.feedback)) {
        return;
      }
      _setState(VoicePipelineState.idle);
      await _armListening(_eligibilityRevision);
    });
    return origin.isCurrent;
  }

  /// Settings toggle (AppSettingsController.wakeWordEnabled). Off = wake
  /// word fully disarmed; tap-to-talk unaffected. An active command finishes.
  Future<void> setWakeWordEnabled(bool enabled) {
    _coordinator?.setWakeEnabled(enabled);
    if (_wakeWordEnabled == enabled) return Future<void>.value();
    _wakeWordEnabled = enabled;
    if (enabled) _resetWakeFailures();
    _eligibilityRevision++;
    return _enqueueWakeTransition(_syncListening);
  }

  /// Updates authentication state. Track/session events must not call this;
  /// Spotify playback is deliberately outside wake eligibility.
  Future<void> setAuthenticated(bool authenticated) {
    _coordinator?.setAuthenticated(authenticated);
    if (_authenticated == authenticated) return Future<void>.value();
    _authenticated = authenticated;
    if (!authenticated) _cancelCommand();
    _eligibilityRevision++;
    return _enqueueWakeTransition(_syncListening);
  }

  /// Updates the runtime microphone permission gate.
  Future<void> setMicrophoneGranted(bool granted) {
    _coordinator?.setMicrophoneGranted(granted);
    if (_microphoneGranted == granted) return Future<void>.value();
    _microphoneGranted = granted;
    if (!granted) _cancelCommand();
    _eligibilityRevision++;
    return _enqueueWakeTransition(_syncListening);
  }

  /// Updates the confirmed native microphone FGS health gate.
  Future<void> setForegroundServiceHealthy(bool healthy) {
    if (_foregroundServiceHealthy == healthy) return Future<void>.value();
    _foregroundServiceHealthy = healthy;
    if (!healthy &&
        (_coordinator == null ||
            (_coordinator.activeLease?.serviceBound ?? false))) {
      _cancelCommand();
    }
    _eligibilityRevision++;
    return _enqueueWakeTransition(_syncListening);
  }

  /// Kept source-compatible for older compositions. Playback/session state
  /// has no effect on wake eligibility and must never stop the mic.
  @Deprecated('Spotify playback does not control wake eligibility')
  Future<void> setSpotifyActive(bool active) => Future<void>.value();

  Future<void> _syncListening() async {
    if (!_listeningWanted || !wakeEligible) {
      _awaitingWakeRouteAdmission = false;
      // The pause label follows eligibility, which just changed.
      if (_wakePausedByForeignHolder && !_disposed) notifyListeners();
      if (_state == VoicePipelineState.listening) {
        _detectorArmed = false;
        _setState(VoicePipelineState.idle);
        try {
          await _wakeWord?.stop();
        } on Object {
          _markWakeCleanupFailure();
          rethrow;
        }
      }
      return;
    }
    if (_state == VoicePipelineState.idle && !_busy) {
      await _armListening(_eligibilityRevision);
    }
  }

  /// The route lifecycle offers a wake re-arm. Only a start it refused waits
  /// for this; the retry goes through the serialized, eligibility-gated
  /// transition, so a stale offer cannot overlap another microphone owner.
  void _handleWakeRouteOffer(WakeRouteOffer offer) {
    if (_disposed) return;
    _wakeOffersSeen++;
    if (_awaitingWakeRouteAdmission) unawaited(_retryRefusedWakeStart());
  }

  void _handleForeignHolderChanged(bool held) {
    if (_disposed) return;
    if (held == _wakePausedByForeignHolder) return;
    _wakePausedByForeignHolder = held;
    if (held) {
      // The wake reader ends for this hold: not a wake failure, so none is
      // counted and the failure result is not shown. A failure that already
      // reached the limit stays: it has its own cause.
      if (_wakeStartFailures <= _wakeStartRetryLimit) {
        _wakeRecoveryUnavailable = false;
      }
      _wakeStartFailures = 0;
      if (identical(lastResult, _wakeFailureResult)) lastResult = null;
      _wakeFailureResult = null;
      if (_listeningWanted && wakeEligible && !_busy) {
        _awaitingWakeRouteAdmission = true;
      }
      debugPrint('[voice] wake paused: another app uses the headset microphone');
    } else {
      debugPrint('[voice] wake resumes: headset microphone released');
    }
    notifyListeners();
  }

  Future<void> _retryRefusedWakeStart() async {
    try {
      await _enqueueWakeTransition(() async {
        if (!_awaitingWakeRouteAdmission ||
            _disposed ||
            _busy ||
            _state != VoicePipelineState.idle) {
          return;
        }
        await _syncListening();
      });
    } catch (_) {
      debugPrint('[voice] wake re-arm after route offer failed');
    }
  }

  /// Re-arms wake listening after the adapter has completed terminal PCM
  /// teardown. The transition queue keeps this recovery behind any in-flight
  /// lifecycle change and ensures only one recorder open can be attempted.
  void _handleWakeWordTerminal() {
    _detectorArmed = false;
    unawaited(_rearmAfterWakeTerminal());
  }

  Future<void> _rearmAfterWakeTerminal() async {
    try {
      await _enqueueWakeTransition(() async {
        final wakeStateCanRecover =
            _state == VoicePipelineState.idle ||
            _state == VoicePipelineState.listening;
        if (!_listeningWanted ||
            !wakeEligible ||
            _busy ||
            !wakeStateCanRecover) {
          return;
        }
        _setState(VoicePipelineState.idle);
        await _armListening(_eligibilityRevision);
      });
    } catch (_) {
      // The native failure can contain private manifest-derived details.
      debugPrint('[voice] terminal wake re-arm failed');
    }
  }

  void _handleCaptureTermination(WakeCaptureTermination failure) {
    if (_disposed ||
        !_listeningWanted ||
        !wakeEligible ||
        _busy ||
        failure.generation != _activeWakeCaptureGeneration ||
        failure.generation == _failedWakeCaptureGeneration) {
      return;
    }
    _failedWakeCaptureGeneration = failure.generation;
    _detectorArmed = false;
    if (_wakePausedByForeignHolder) {
      _awaitingWakeRouteAdmission = true;
      _setState(VoicePipelineState.idle);
      return;
    }
    // The single recovery attempt decides whether wake is unavailable: the
    // flag stays off while it is pending, so Home does not tell the user to
    // restart the app for a failure that may still recover. Without a new
    // attempt (one is already pending) nothing else would set it.
    if (_captureRecoveryPending) _wakeRecoveryUnavailable = true;
    final revision = _eligibilityRevision;
    final serviceIdentity = _wakeServiceIdentity;
    _cooldownTimer?.cancel();
    lastTranscript = null;
    lastResult = const VoiceRunUnavailable(_wakeFailureReason);
    _setState(VoicePipelineState.idle);
    if (!_captureRecoveryPending) {
      _captureRecoveryPending = true;
      _recordWakeFailure(
        revision,
        serviceIdentity,
        onRecoveryDone: () => _captureRecoveryPending = false,
      );
    }
  }

  /// Native personal-capture failures cross the event channel after native
  /// teardown. Serialize an explicit stop behind that boundary before the
  /// eligibility-gated re-arm, so a stale failure cannot overlap a recorder
  /// opened by a newer lifecycle transition.
  void _handleWakeWordFailure(Object error, StackTrace stack) {
    if (_disposed || !_listeningWanted || !wakeEligible) return;
    if (_wakeStartInFlight) {
      // The engine reported while its start is still open: the start owns the
      // outcome and counts the failure once when it returns.
      _failureReportedDuringStart = true;
      return;
    }
    if (_state != VoicePipelineState.listening || _wakeEngineUnavailable) {
      return;
    }
    if (_wakePausedByForeignHolder) {
      // The reader ended because another app took the headset. Nothing
      // failed; the re-arm follows that app's release.
      _detectorArmed = false;
      _awaitingWakeRouteAdmission = true;
      _setState(VoicePipelineState.idle);
      return;
    }
    final revision = _eligibilityRevision;
    final serviceIdentity = _coordinator?.healthyService;
    _detectorArmed = false;
    _cooldownTimer?.cancel();
    lastTranscript = null;
    lastResult = const VoiceRunUnavailable(_wakeFailureReason);
    debugPrint('[voice] personal wake-word capture terminated');
    _setState(VoicePipelineState.idle);
    _recordWakeFailure(revision, serviceIdentity);
  }

  /// Wake-engine start or capture failed after a start that was admitted.
  /// The first failure queues the single serialized teardown and re-arm; the
  /// next one leaves the engine unavailable (idle, [lastResult] typed) until
  /// a visible enable. Never polls.
  void _recordWakeFailure(
    int revision,
    int? serviceIdentity, {
    void Function()? onRecoveryDone,
  }) {
    if (_wakePausedByForeignHolder) {
      // A start or capture another app's headset hold ended is not a wake
      // failure: wait for the lifecycle's re-arm offer.
      _awaitingWakeRouteAdmission = true;
      _setState(VoicePipelineState.idle);
      onRecoveryDone?.call();
      return;
    }
    _wakeStartFailures++;
    final result = const VoiceRunUnavailable(_wakeFailureReason);
    _wakeFailureResult = result;
    lastResult = result;
    _setState(VoicePipelineState.idle);
    if (_wakeStartFailures <= _wakeStartRetryLimit) {
      unawaited(
        _rearmAfterWakeFailure(
          revision,
          serviceIdentity,
        ).whenComplete(() => onRecoveryDone?.call()),
      );
      return;
    }
    _wakeRecoveryUnavailable = true;
    onRecoveryDone?.call();
    debugPrint('[voice] wake word unavailable until listening is re-enabled');
  }

  Future<void> _rearmAfterWakeFailure(
    int revision,
    int? serviceIdentity,
  ) async {
    bool stillEligible() =>
        !_disposed &&
        _listeningWanted &&
        wakeEligible &&
        !_busy &&
        _state == VoicePipelineState.idle &&
        revision == _eligibilityRevision &&
        (_coordinator == null ||
            (!_coordinator.stopped &&
                serviceIdentity != null &&
                _coordinator.healthyService == serviceIdentity));
    try {
      await _enqueueWakeTransition(() async {
        if (!stillEligible()) return;
        await _wakeWord?.stop();
        if (!stillEligible()) return;
        await _armListening(revision);
      });
    } catch (_) {
      debugPrint('[voice] personal wake re-arm failed');
      _markWakeCleanupFailure();
      if (!_disposed && revision == _eligibilityRevision) {
        _setState(VoicePipelineState.idle);
      }
    }
  }

  void _resetWakeFailures() {
    _wakeStartFailures = 0;
  }

  /// A second failed wake start or capture leaves the engine unavailable until
  /// the next visible enable resets the count.
  bool get _wakeEngineUnavailable =>
      _wakeStartFailures > _wakeStartRetryLimit;

  bool _wakeStartInFlight = false;
  bool _failureReportedDuringStart = false;

  /// Tap-to-talk entry point (mic button, FGS "Talk" action): enters the
  /// state machine at capture directly.
  ///
  /// [visibleUserTap] marks the in-app mic button: a deliberate, visible tap
  /// is admitted after a notification Stop as an activity-only capture (no
  /// service start, no wake). Any other entry stays refused while Stopped.
  Future<void> tapToTalk({bool visibleUserTap = false}) =>
      _beginCapture(userTap: visibleUserTap);

  /// Identity of the capture lease in flight, for a route that must tag its
  /// settlement with it; null when no capture is admitted.
  int? get captureGeneration => _coordinator?.activeLease?.generation;

  /// Activity-only captures are cancelled as soon as visibility is lost.
  void setActivityVisible(bool visible) {
    _coordinator?.setVisible(visible);
    if (!visible && (_coordinator?.activeLease?.cancelled ?? false)) {
      invalidateCommand();
    }
  }

  /// Swaps the STT engine (Settings backend selector). Applies from the next
  /// capture; an in-flight command finishes on the engine it started with.
  void setSttEngine(SttEngine engine) {
    _stt = engine;
  }

  /// The speech-to-text engine of the run in progress, or the selected one
  /// when idle. The spoken clarification listens with it, so one run uses one
  /// backend from the command to the last answer.
  SttEngine get activeSttEngine => _runStt ?? _stt;

  /// Stops the wake engine and completes when it released the microphone. The
  /// spoken clarification calls this before it speaks and before it opens the
  /// microphone; nothing here starts the engine again, the controller re-arms
  /// only after the run is terminal.
  Future<void> stopWakeEngine() =>
      _enqueueWakeTransition(() async => _wakeWord?.stop());

  VoiceRunUnavailable? _wakeFailureResult;

  Future<void> _armListening(int revision) async {
    final wakeWord = _wakeWord;
    if (!_listeningWanted ||
        !wakeEligible ||
        wakeWord == null ||
        _busy ||
        _microphoneBlocked ||
        _wakeEngineUnavailable) {
      _setState(VoicePipelineState.idle);
      return;
    }
    final captureSource = wakeWord is WakeCaptureTerminationSource
        ? wakeWord as WakeCaptureTerminationSource
        : null;
    final generation = captureSource?.nextCaptureGeneration;
    _activeWakeCaptureGeneration = generation;
    final serviceIdentity = _coordinator?.healthyService;
    _wakeServiceIdentity = serviceIdentity;
    if (wakeWord is WakeCaptureStatusSource) {
      _wakeRecorderState = WakeRecorderState.unknown;
    }
    _awaitingWakeRouteAdmission = false;
    final offersBeforeStart = _wakeOffersSeen;
    _wakeStartInFlight = true;
    _failureReportedDuringStart = false;
    try {
      await wakeWord.start((_) {
        if (!_disposed &&
            _listeningWanted &&
            wakeEligible &&
            revision == _eligibilityRevision &&
            (generation == null ||
                generation == _activeWakeCaptureGeneration) &&
            (generation == null ||
                generation != _failedWakeCaptureGeneration)) {
          unawaited(_beginCapture(fromWake: true));
        }
      });
      // A terminal callback owns teardown, even when it races this start.
      if (generation != null && generation == _failedWakeCaptureGeneration) {
        return;
      }
      // A gate may have changed while the native engine was opening. Release
      // the stale owner and let the serialized latest transition re-arm.
      if (_disposed ||
          !_listeningWanted ||
          revision != _eligibilityRevision ||
          !wakeEligible ||
          (_coordinator != null &&
              (_coordinator.stopped ||
                  _coordinator.healthyService != serviceIdentity)) ||
          _busy) {
        try {
          await wakeWord.stop();
        } on Object {
          _markWakeCleanupFailure();
          rethrow;
        }
        _setState(VoicePipelineState.idle);
        return;
      }
      if (_failureReportedDuringStart) {
        // The engine reported a failure while it was starting; it is not
        // listening. Release it and count the failure.
        _wakeStartInFlight = false;
        await wakeWord.stop();
        _recordWakeFailure(revision, serviceIdentity);
        return;
      }
      _detectorArmed = true;
      // Native admits a wake start only while no other app holds the headset.
      _wakePausedByForeignHolder = false;
      _wakeRecoveryUnavailable = false;
      _wakeStartFailures = 0;
      if (identical(lastResult, _wakeFailureResult)) lastResult = null;
      _wakeFailureResult = null;
      _setState(VoicePipelineState.listening);
    } on WakeStartNotAdmittedException {
      // The route lifecycle has not admitted wake yet (Released, or
      // the re-arm deadline). Nothing was opened and nothing failed, so this
      // is neither a recovery case nor a reason to strand wake: wait for the
      // next offer. An offer that raced this refusal retries at once.
      debugPrint('[voice] wake start awaits route admission');
      _detectorArmed = false;
      _awaitingWakeRouteAdmission = true;
      _setState(VoicePipelineState.idle);
      if (_wakeOffersSeen != offersBeforeStart) {
        unawaited(_retryRefusedWakeStart());
      }
    } on Exception {
      // Missing model assets or mic failure → degrade to tap-to-talk, after
      // the single serialized retry.
      debugPrint('[voice] wake word unavailable; tap-to-talk only');
      _detectorArmed = false;
      _wakeStartInFlight = false;
      _recordWakeFailure(revision, serviceIdentity);
    } finally {
      _wakeStartInFlight = false;
    }
  }

  /// A labelled phone-microphone capture native started after a failed
  /// headset attempt. It is its own command under its own lease and holds no
  /// route; anything that cannot run it releases the microphone at once.
  void _handlePhoneFallback(AndroidPcmCapture capture) {
    if (_disposed ||
        _busy ||
        _microphoneBlocked ||
        _stt is LiveListeningSttEngine) {
      _releaseFallback(capture);
      return;
    }
    unawaited(_beginCapture(fallback: capture));
  }

  void _releaseFallback(AndroidPcmCapture capture) {
    unawaited(capture.cancel().catchError((Object _) {}));
  }

  Future<void> _beginCapture({
    bool fromWake = false,
    bool userTap = false,
    AndroidPcmCapture? fallback,
  }) {
    // An explicit tap goes to native after an unconfirmed release: native
    // admits it only once the reader is released, and ends it unavailable
    // while a reader runs. No settlement of that capture may ever arrive.
    // Only a capture native opens passes native's owner gate: a recognizer the
    // platform runs itself opens the microphone with no such gate.
    final retryUnconfirmed =
        !fromWake &&
        fallback == null &&
        _stt is! LiveListeningSttEngine &&
        _microphoneAvailable &&
        _unconfirmedReleaseGeneration != null;
    if (_busy || _disposed || (_microphoneBlocked && !retryUnconfirmed)) {
      if (!_disposed && _microphoneBlocked) {
        lastResult = const VoiceRunUnavailable(
          'microphone release unconfirmed',
          kind: VoiceRunUnavailableKind.microphoneCleanupIncomplete,
        );
        notifyListeners();
      }
      if (fallback != null) _releaseFallback(fallback);
      return Future<void>.value();
    }
    // A route is held only by a capture native opens through the route
    // lifecycle. A platform-managed live recognizer (system STT) never opens
    // one, and a phone fallback capture runs after the route was released.
    final routed =
        fallback == null &&
        _stt is! LiveListeningSttEngine &&
        (_commandRouteRequired?.call() ?? false);
    final lease = _coordinator?.beginCapture(
      routeRequired: routed,
      userInitiated: userTap,
      retryUnconfirmedRelease: retryUnconfirmed,
    );
    if (_coordinator != null && lease == null) {
      if (fallback != null) {
        _releaseFallback(fallback);
      } else if (!fromWake) {
        _reportRefusedTap(_coordinator.captureRefusal(userInitiated: userTap));
      }
      return Future<void>.value();
    }
    _busy = true;
    _commandFromWake = fromWake;
    _detectorArmed = false;
    _cooldownTimer?.cancel();
    // Read the engine once: a Settings swap mid-flight applies to the NEXT
    // command, not to the one already running.
    final session = CommandSession(
      generation: ++_commandGeneration,
      stt: _stt,
    );
    _runStt = session.stt;
    _command = session;
    _commandServiceIdentity = lease?.serviceIdentity;
    final run = _runGuard.begin();
    // One cancellation closes the dispatch fence of the run in the same turn.
    session.validity.onCancel(run.withdraw);
    if (lease != null) {
      unawaited(
        session.microphoneTeardown.then((released) {
          if (released) {
            _coordinator?.microphoneReleased(lease.generation);
          } else {
            _coordinator?.microphoneReleaseUnconfirmed(lease.generation);
          }
          _onLeaseChanged?.call();
        }),
      );
      _onLeaseChanged?.call();
    }
    unawaited(
      _runCommand(session, run, lease, routed: routed, fallback: fallback),
    );
    return session.result.then((_) {});
  }

  /// A refused tap says why instead of doing nothing. A refusal that is only
  /// a release still pending, or an explicit Stop that a non-tap entry may not
  /// clear, has nothing for the user to act on and stays silent.
  void _reportRefusedTap(CaptureRefusal? refusal) {
    final kind = switch (refusal) {
      CaptureRefusal.notAuthenticated => VoiceRunUnavailableKind.signInRequired,
      CaptureRefusal.microphonePermission =>
        VoiceRunUnavailableKind.microphonePermissionRequired,
      CaptureRefusal.notVisible => VoiceRunUnavailableKind.appNotVisible,
      CaptureRefusal.stopped || null => null,
    };
    if (kind == null || _disposed) return;
    lastTranscript = null;
    lastResult = VoiceRunUnavailable(refusal!.name, kind: kind);
    notifyListeners();
  }

  void _cancelCommand() {
    if (_command == null) return;
    _command!.cancel();
    lastTranscript = null;
    lastResult = null;
    if (!_disposed) _setState(VoicePipelineState.idle);
  }

  /// Nothing of the previous run stays visible once a new capture begins.
  void _clearPreviousRun() {
    lastTranscript = null;
    lastResult = null;
    _dialogueItems?.clear();
  }

  /// Ends the run with its terminal [result]. A run retired or cancelled
  /// meanwhile shows nothing and plays no cue, except that an agent run which
  /// already sent a mutation keeps reporting the outcomes it recorded (a sent
  /// mutation is completed or unknown, never cancelled).
  void _finish(
    VoiceRunTicket run,
    CommandValidity validity,
    VoiceRunResult result,
  ) {
    if (!validity.isValid || !run.isCurrent) {
      if (result is VoiceRunAgentEnded &&
          result.report.result.outcomes.isNotEmpty &&
          !_disposed) {
        lastResult = result;
      }
      if (!_disposed) _setState(VoicePipelineState.idle);
      return;
    }
    lastResult = result;
    _playCue(_feedback.playOutcome, 'outcome');
    _setState(VoicePipelineState.feedback);
  }

  Future<void> _runCommand(
    CommandSession session,
    VoiceRunTicket run,
    VoiceCaptureLease? lease, {
    required bool routed,
    AndroidPcmCapture? fallback,
  }) async {
    final stt = session.stt;
    // Native settles a lease's route only for a start that reached it.
    var routeStartIssued = false;
    _readyCue = false;
    _consumedRoute = null;
    final validity = session.validity;
    var microphoneReleased = true;
    var captureReleaseUnconfirmed = false;
    var recognizerWithoutReceiptStarted = false;
    _clearPreviousRun();
    final readyCue = _OnceCue(_playCaptureReady);
    _activeReadyCue = readyCue;
    try {
      // An unusable speech recognition configuration stops the run before the
      // microphone opens.
      if (stt is UnconfiguredSttEngine) throw stt.fault;
      // Requested before the microphone opens and the ready cue plays, and
      // not awaited, so the capture is never delayed by it.
      _duckPlayback();
      try {
        await _wakeWord?.stop();
      } on Object {
        microphoneReleased = false;
        _markWakeCleanupFailure();
        rethrow;
      }
      validity.check();
      if (stt is LiveSttHandoffCapability &&
          !await (stt as LiveSttHandoffCapability).automaticHandoffSupported) {
        validity.check();
        _restorePlayback();
        lastTranscript = null;
        _finish(
          run,
          validity,
          const VoiceRunUnavailable(
            'live recognizer handoff unsupported',
            kind: VoiceRunUnavailableKind.microphoneCleanupIncomplete,
          ),
        );
        return;
      }
      _setState(VoicePipelineState.capture);
      validity.check();

      final captureWatch = Stopwatch()..start();
      Float32List? utterance;
      if (stt is LiveListeningSttEngine) {
        // Live-listening engines (system STT) own the mic and endpoint the
        // utterance themselves — the record+VAD capture stage is skipped;
        // the agent path below is unchanged.
        utterance = Float32List(0);
      } else {
        final vad = await _vadEngineFactory();
        try {
          validity.check();
          vad.reset();
          microphoneReleased = false;
          final Stream<Float32List> stream;
          if (fallback != null) {
            stream = fallback.frames;
            _consumedRoute = fallback.route;
          } else {
            routeStartIssued = true;
            if (routed) _setCaptureFeedback(VoiceCaptureFeedback.connecting);
            try {
              stream = await _pcmStreamFactory();
              // Native opened it past its owner gate, so no earlier reader
              // still runs. That holds because an unconfirmed release exists
              // only after a native capture, and the route session that
              // remembers its reader is never closed: the factory's Record
              // fallback (no native gate) cannot follow such a capture.
              if (_unconfirmedReleaseGeneration != null) {
                _coordinator?.microphoneFreeAtStart();
              }
            } on PcmCaptureUnavailableException catch (e) {
              // A route refusal precedes any recorder: no microphone owner
              // exists, so nothing awaits a release receipt. Every other open
              // failure keeps the conservative unreleased mark.
              if (pcmReasonRefusedBeforeCapture(e.reason)) {
                microphoneReleased = true;
              }
              rethrow;
            }
            _consumedRoute = _capturedRoute?.call();
          }
          var firstFrame = true;
          final buffer = UtteranceBuffer();
          final summary = CaptureSummary();
          // A cue that arrived before the first frame precedes every frame.
          if (_readyCue) summary.noteCue();
          _captureSummary = summary;
          // Any exit that sets no cause below is a failure of the capture.
          var endCause = CaptureEndCause.error;
          final iterator = StreamIterator<Float32List>(stream);
          try {
            var next = iterator.moveNext();
            while (true) {
              final hasFrame = await Future.any<bool>([
                next,
                validity.cancelled.then((_) => false),
              ]);
              validity.check();
              final UtteranceFrameResult result;
              if (hasFrame) {
                final frame = iterator.current;
                if (firstFrame) {
                  firstFrame = false;
                  _noteVerifiedFrames();
                }
                final isSpeech = vad.isSpeech(frame);
                summary.add(frame, isSpeech: isSpeech);
                result = buffer.addFrame(frame, isSpeech: isSpeech);
              } else {
                // The stream ended normally (and the command is still
                // valid): for a headset command that is native's utterance
                // cap, which means "to STT". The speech seen so far is the
                // utterance; the buffer discards it only when it is too short.
                result = buffer.finish();
              }
              switch (result) {
                case UtteranceOngoing():
                  break;
                case UtteranceComplete(:final samples, :final reason):
                  utterance = samples;
                  endCause = CaptureEndCause.of(reason, complete: true);
                case UtteranceDiscarded(:final reason):
                  utterance = null;
                  endCause = CaptureEndCause.of(reason, complete: false);
              }
              if (result is! UtteranceOngoing) break;
              next = iterator.moveNext();
            }
          } on CommandCancelled {
            endCause = CaptureEndCause.cancelled;
            rethrow;
          } finally {
            final endLine = summary.line(
              cause: endCause,
              route: _captureRouteLabel(),
            );
            debugPrint('[voice] $endLine');
            _captureSummary = null;
            try {
              await iterator.cancel();
              microphoneReleased = true;
            } on PcmMicrophoneReleaseException {
              // The capture itself ended: its utterance (if any) stays valid
              // and reaches STT. Only the next microphone owner waits.
              captureReleaseUnconfirmed = true;
            }
          }
        } finally {
          try {
            vad.dispose();
          } finally {
            if (captureReleaseUnconfirmed &&
                lease != null &&
                _coordinator != null) {
              _unconfirmedReleaseGeneration = lease.generation;
            } else {
              _microphoneAvailable = microphoneReleased;
            }
            session.completeMicrophoneTeardown(released: microphoneReleased);
          }
        }
      }
      validity.check();
      // The capture is over; the recognition needs no quiet room. A live
      // engine captures inside its recognition, so it keeps the ducking until
      // that returns.
      if (stt is! LiveListeningSttEngine) _restorePlayback();
      final captureDuration = captureWatch.elapsed;

      if (utterance == null) {
        lastTranscript = null;
        _finish(run, validity, const VoiceRunNoSpeech());
        return;
      }

      _setState(VoicePipelineState.stt);
      validity.check();
      // Debug builds only: the write runs beside the recognition and never
      // throws, so it neither delays nor changes the run. Release builds drop
      // this branch (the guard is a compile-time constant).
      final Future<void>? debugRecording = kDebugMode
          ? _debugUtteranceRecorder?.record(utterance)
          : null;
      final sttWatch = Stopwatch()..start();
      recognizerWithoutReceiptStarted =
          stt is LiveListeningSttEngine && stt is! CancellableLiveSttEngine;
      final SttResult sttResult;
      if (stt is CancellableLiveSttEngine) {
        sttResult = await _recognizeLive(stt, session, readyCue.fire);
      } else if (stt is ListeningSignalSttEngine) {
        sttResult = await stt.transcribeLive(onListening: readyCue.fire);
      } else {
        sttResult = await transcribeWithValidity(stt, utterance, validity);
      }
      await debugRecording;
      if (stt is LiveListeningSttEngine && stt is! CancellableLiveSttEngine) {
        session.completeMicrophoneTeardown(released: true);
        recognizerWithoutReceiptStarted = false;
      }
      // A live-listening engine captures inside its recognition call.
      _restorePlayback();
      validity.check();
      final sttDuration = sttWatch.elapsed;
      lastTranscript = sttResult.text;
      if (sttResult.text.trim().isEmpty) {
        _finish(run, validity, const VoiceRunNoSpeech());
        return;
      }

      _setState(VoicePipelineState.agent);
      validity.check();
      final agentWatch = Stopwatch()..start();
      final report = await _agent.run(
        utterance: sttResult.text,
        ticket: run,
        language: sttResult.language,
      );
      final agentDuration = agentWatch.elapsed;
      final agentResult = report.result;
      debugPrint(
        '[voice] agent run ended: ${agentResult.end.name}'
        '${agentResult.fault == null ? '' : ' fault=${agentResult.fault!.kind.name}'}'
        ' provider=${report.providerId ?? 'none'}',
      );
      _recordLatency(
        VoiceLatencyRecord(
          capturedAt: DateTime.now(),
          capture: captureDuration,
          stt: sttDuration,
          agent: agentDuration,
          sttEngine: sttResult.engine,
          transcript: sttResult.text,
          language: sttResult.language,
        ),
      );
      _finish(run, validity, VoiceRunAgentEnded(report));
    } on CommandCancelled {
      // The result is settled by cancellation; late work is discarded.
    } on VoiceRunRetired {
      // Stop, permission loss or service replacement: no result is shown.
      if (!_disposed) _setState(VoicePipelineState.idle);
    } on SttConfigException catch (e) {
      // Configuration failures are a deliberate user-facing outcome, not a
      // raw backend exception. The cooldown in finally still re-arms wake
      // listening after the user sees the setup guidance.
      debugPrint('[voice] STT configuration unavailable: ${e.issue}');
      lastTranscript = null;
      _finish(run, validity, VoiceRunSetupRequired(e.issue));
    } on SttChainFailedException catch (e) {
      // Every cloud engine failed: a visible failure, no agent run. The
      // cooldown in finally re-arms wake listening. The log names the engines
      // and exception types, never the provider's message.
      debugPrint('[voice] STT failed: ${e.message}');
      lastTranscript = null;
      _finish(run, validity, const VoiceRunSttFailed());
    } on PcmCaptureUnavailableException catch (e) {
      // The capture could not start (for a wake-triggered command while the
      // route is Unavailable: no route was requested). The cooldown in
      // finally re-arms wake without leaving Unavailable.
      debugPrint(
        '[voice] command capture unavailable: ${pcmReasonForLog(e.reason)}',
      );
      lastTranscript = null;
      _finish(
        run,
        validity,
        VoiceRunUnavailable(e.reason, kind: _unavailableKind(e.reason)),
      );
    } on PcmDiscontinuityException catch (e) {
      // The utterance is discarded; a lost or changed headset link is the
      // user-visible case, the other reasons are internal.
      final detail = e.detail;
      final metrics = e.metrics;
      debugPrint(
        '[voice] command capture discontinuity: ${e.reason.name}'
        '${detail == null ? '' : ' detail=$detail'}'
        '${detail == null || metrics == null ? '' : ' $metrics'}',
      );
      lastTranscript = null;
      _finish(
        run,
        validity,
        VoiceRunUnavailable(
          e.reason.name,
          kind:
              e.reason == PcmDiscontinuityReason.routeLost ||
                  e.reason == PcmDiscontinuityReason.routeChanged
              ? VoiceRunUnavailableKind.headsetUnavailable
              : VoiceRunUnavailableKind.generic,
        ),
      );
    } on FlutterError catch (e) {
      // Asset-bundle misses (git-ignored .onnx absent on a fresh
      // checkout) throw FlutterError — an Error, not an Exception, so the
      // guard below would let it escape tapToTalk() uncaught.
      debugPrint('[voice] asset error: ${e.runtimeType}');
      _finish(run, validity, VoiceRunUnavailable('$e'));
    } on Exception catch (e) {
      debugPrint('[voice] pipeline error: ${e.runtimeType}');
      _finish(run, validity, VoiceRunUnavailable('$e'));
    } catch (error) {
      // A programming error must still end the run visibly: the run is
      // otherwise stuck in the agent state with no result.
      debugPrint('[voice] pipeline failure: ${error.runtimeType}');
      _finish(run, validity, VoiceRunUnavailable('${error.runtimeType}'));
    } finally {
      _setCaptureFeedback(VoiceCaptureFeedback.none);
      _readyCue = false;
      _consumedRoute = null;
      _activeReadyCue = null;
      _restorePlayback();
      if (lease != null && routed && !routeStartIssued) {
        // Nothing reached native, so no settlement will come for this lease.
        _coordinator?.routeSettled(
          lease.generation,
          released: true,
          acquired: false,
        );
      }
      if (recognizerWithoutReceiptStarted && !validity.isValid) {
        // This recognizer has no release receipt. A late result is not
        // evidence that it is safe to open a second microphone owner.
        microphoneReleased = false;
        _microphoneAvailable = false;
      }
      if (!_microphoneAvailable && !_disposed) {
        lastTranscript = null;
        lastResult = const VoiceRunUnavailable(
          'microphone release unconfirmed',
          kind: VoiceRunUnavailableKind.microphoneCleanupIncomplete,
        );
        notifyListeners();
      }
      session.completeMicrophoneTeardown(released: microphoneReleased);
      unawaited(session.completeResourceTeardown());
      session.completeResult();
      if (identical(_command, session)) {
        _command = null;
        _commandServiceIdentity = null;
      }
      _runStt = null;
      _busy = false;
      _commandFromWake = false;
      unawaited(_announceCommandFinished());
      final cancelled = !validity.isValid;
      validity.completeWithoutCancellation();
      validity.cancel();
      if (!cancelled && !_disposed) {
        // Cooldown, then re-arm the wake word (state machine rule). Only a
        // run that is still current may schedule it; the timer re-checks the
        // ticket when it fires. The cooldown ends the feedback state whether
        // or not wake is wanted: a run with listening unwanted (an
        // activity-only capture after a Stop) returns to idle, so the next
        // visible enable finds the controller idle and arms the wake.
        _cooldownTimer?.cancel();
        _cooldownTimer = Timer(AppConfig.voiceCommandCooldown, () async {
          if (!_busy && !_disposed) {
            await _enqueueWakeTransition(() async {
              if (_busy ||
                  !run.isCurrent ||
                  _commandGeneration != session.generation ||
                  _state != VoicePipelineState.feedback) {
                return;
              }
              if (!_listeningWanted) {
                _setState(VoicePipelineState.idle);
                return;
              }
              await _armListening(_eligibilityRevision);
            });
          }
        });
      } else if (!_disposed && !run.isCurrent) {
        // A retired run holds the controller busy until its last await
        // returns. A visible enable or a gate change in that window found it
        // busy and did nothing, and the retired run schedules no cooldown, so
        // reconcile now against what is wanted, eligible and no longer busy.
        unawaited(_reconcileAfterRetiredRun());
      }
    }
  }

  /// [generation]'s microphone release became known: a late released
  /// settlement of its route arrived (normally after the reader exited, which
  /// native's owner gate still enforces on the next start), or native
  /// admitted an explicit tap past its owner gate (the route need not be
  /// released then). The microphone is available again for the next command,
  /// and wake listening that waited for it re-arms.
  void _handleReleaseConfirmed(int generation) {
    if (_disposed || _unconfirmedReleaseGeneration != generation) return;
    _unconfirmedReleaseGeneration = null;
    final result = lastResult;
    if (result is VoiceRunUnavailable &&
        result.kind == VoiceRunUnavailableKind.microphoneCleanupIncomplete &&
        _microphoneAvailable) {
      lastResult = null;
    }
    notifyListeners();
    if (!_busy) unawaited(_reconcileAfterRetiredRun());
  }

  Future<void> _reconcileAfterRetiredRun() async {
    try {
      await _enqueueWakeTransition(_syncListening);
    } catch (_) {
      debugPrint('[voice] re-arm after a retired run failed');
    }
  }

  Future<SttResult> _recognizeLive(
    CancellableLiveSttEngine engine,
    CommandSession session,
    void Function() onStarted,
  ) async {
    final validity = session.validity;
    validity.check();
    _microphoneAvailable = false;
    final CancellableLiveRecognition recognition;
    try {
      recognition = engine.startRecognition();
    } catch (_) {
      session.completeMicrophoneTeardown(released: false);
      rethrow;
    }
    // The platform session reports no readiness of its own: the cue follows
    // the start of the recognition.
    onStarted();
    Future<void>? cancelWork;
    var finished = false;
    Future<void> cancel() => cancelWork ??= recognition.cancel();
    unawaited(
      validity.cancelled.then((_) async {
        if (finished) return;
        try {
          await cancel();
        } catch (_) {
          // Teardown is still classified by the release receipt below.
        }
      }),
    );
    try {
      final result = await Future.any<SttResult>([
        recognition.result,
        validity.cancelled.then<SttResult>(
          (_) => throw const CommandCancelled(),
        ),
      ]);
      validity.check();
      return result;
    } finally {
      var released = false;
      try {
        if (!validity.isValid) await cancel();
        released = await recognition.microphoneReleased;
      } finally {
        finished = true;
        _microphoneAvailable = released;
        if (!released && !_disposed) {
          lastTranscript = null;
          lastResult = const VoiceRunUnavailable(
            'microphone release unconfirmed',
            kind: VoiceRunUnavailableKind.microphoneCleanupIncomplete,
          );
          notifyListeners();
        }
        session.completeMicrophoneTeardown(released: released);
      }
    }
  }

  static VoiceRunUnavailableKind _unavailableKind(String reason) {
    if (pcmReasonsCallSuspended.contains(reason)) {
      return VoiceRunUnavailableKind.callSuspended;
    }
    if (pcmReasonsRetry.contains(reason)) {
      return VoiceRunUnavailableKind.routeNotReleased;
    }
    if (pcmReasonsHeadsetFailed.contains(reason)) {
      return VoiceRunUnavailableKind.headsetUnavailable;
    }
    return VoiceRunUnavailableKind.generic;
  }

  /// The microphone the capture in flight reads, for the capture-end line.
  CaptureRouteLabel _captureRouteLabel() {
    final route = _consumedRoute;
    if (route == null) return CaptureRouteLabel.builtIn;
    if (route.phoneFallback) return CaptureRouteLabel.fallback;
    return route.kind == PcmRouteKind.bluetoothSco
        ? CaptureRouteLabel.sco
        : CaptureRouteLabel.builtIn;
  }

  /// The first frame reached the pipeline: only an input native verified
  /// earns a headset or phone status; anything else stays unlabelled. An
  /// ordinary built-in capture has no route to wait for, so its first frame
  /// is the ready cue.
  void _noteVerifiedFrames() {
    final route = _consumedRoute;
    if (route == null || !route.inputVerified) {
      _setCaptureFeedback(VoiceCaptureFeedback.none);
      if (route == null) _activeReadyCue?.fire();
    } else if (route.phoneFallback) {
      _setCaptureFeedback(VoiceCaptureFeedback.phoneVerified);
    } else if (route.kind == PcmRouteKind.bluetoothSco) {
      _setCaptureFeedback(
        _readyCue
            ? VoiceCaptureFeedback.headsetReady
            : VoiceCaptureFeedback.headsetVerified,
      );
    } else {
      _setCaptureFeedback(VoiceCaptureFeedback.none);
      _activeReadyCue?.fire();
    }
  }

  /// Ends the route lifecycle's busy span, with the wake intent it needs to
  /// offer a re-arm. A failure to tell native must not strand the controller.
  Future<void> _announceCommandFinished() async {
    final admission = _wakeRouteAdmission;
    if (admission == null) return;
    try {
      await admission.commandFinished(
        wakeWanted: _listeningWanted && wakeEligible,
      );
    } catch (_) {
      debugPrint('[voice] route busy span end not delivered');
    }
  }

  void _playCaptureReady() =>
      _playCue(_feedback.playCaptureReady, 'capture-ready');

  /// Whether this controller holds the playback ducking of a command capture.
  bool _playbackDucked = false;

  /// Ducks other apps' playback for the span of a command capture, so the
  /// microphone hears the speaker and not the music. Best effort and not
  /// awaited: a failure never changes the outcome or delays the capture.
  void _duckPlayback() {
    if (_playbackDucked) return;
    _playbackDucked = true;
    _playCue(_feedback.duckPlayback, 'duck-playback');
  }

  /// Ends the ducking of [_duckPlayback]; safe on every path.
  void _restorePlayback() {
    if (!_playbackDucked) return;
    _playbackDucked = false;
    _playCue(_feedback.restorePlayback, 'restore-playback');
  }

  /// Starts a cue without waiting; a cue that throws is logged by name only and
  /// never changes the outcome of the run.
  void _playCue(void Function() play, String name) {
    try {
      play();
    } on Object catch (error) {
      debugPrint('[voice] $name cue failed: ${error.runtimeType}');
    }
  }

  Timer? _cooldownTimer;

  @override
  void dispose() {
    _coordinator?.stop();
    if (_coordinator?.onMicrophoneReleaseConfirmed == _handleReleaseConfirmed) {
      _coordinator?.onMicrophoneReleaseConfirmed = null;
    }
    _disposed = true;
    _listeningWanted = false;
    _eligibilityRevision++;
    unawaited(_retirements.cancel());
    _dialogueItems?.removeListener(_handleDialogueChanged);
    _cancelCommand();
    _restorePlayback();
    _awaitingWakeRouteAdmission = false;
    unawaited(_wakeOffers?.cancel());
    _wakeOffers = null;
    unawaited(_foreignHolderChanges?.cancel());
    _foreignHolderChanges = null;
    unawaited(_fallbackOffers?.cancel());
    _fallbackOffers = null;
    _wakeWordErrorBridge?.unbind();
    final statusSource = _wakeWord;
    if (statusSource is WakeCaptureStatusSource) {
      (statusSource as WakeCaptureStatusSource).setCaptureStatusHandler(null);
    }
    final captureSource = _wakeWord;
    if (captureSource is WakeCaptureTerminationSource) {
      (captureSource as WakeCaptureTerminationSource)
          .setCaptureTerminationHandler(null);
    }
    _cooldownTimer?.cancel();
    // Release the engine's native resources (frame-fed stream) on teardown —
    // previously the cooldown timer was cancelled but the engine never
    // disposed, leaking native KeywordSpotter.free()/stream.
    _wakeWord?.dispose();
    super.dispose();
  }

  void _recordLatency(VoiceLatencyRecord record) {
    _latencyLog.add(record);
    if (_latencyLog.length > AppConfig.voiceLatencyLogCapacity) {
      _latencyLog.removeAt(0);
    }
    debugPrint('[voice] $record');
  }

  /// Serializes native wake-engine transitions. The returned future preserves
  /// operation failures for the caller while the queue remains usable after a
  /// failed transition.
  Future<void> _enqueueWakeTransition(Future<void> Function() operation) {
    final result = _wakeTransition.then<void>((_) => operation());
    _wakeTransition = result.then<void>(
      (_) {},
      onError: (Object error, StackTrace stack) {
        debugPrint('[voice] wake transition failed');
      },
    );
    return result;
  }

  void _setState(VoicePipelineState state) {
    _state = state;
    if (_disposed) return;
    notifyListeners();
  }
}

/// Runs [_action] on the first [fire] only: one cue per capture whichever
/// source (verified first frame, native ready cue or provider-ready callback)
/// reports readiness first.
class _OnceCue {
  _OnceCue(this._action);

  final void Function() _action;
  bool _fired = false;

  void fire() {
    if (_fired) return;
    _fired = true;
    _action();
  }
}
