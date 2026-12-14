import 'dart:async';
import 'dart:collection';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart';

import '../core/config.dart';
import 'voice_controller.dart' show PcmStreamFactory;

/// Why a capture is being opened; native routes the capture accordingly.
enum PcmPurpose {
  /// An utterance for the command pipeline (tap or wake handoff).
  command,

  /// Frames for a frame-fed wake provider on the built-in microphone.
  wake,
}

/// Who asked for a command capture; the route lifecycle treats a tap as an
/// explicit request and a wake or automatic start as droppable.
enum PcmStartTrigger { explicit, automatic, wake }

/// Native reason token of a capture that ended unavailable because the route
/// is not Released (a wake or automatic start never acquires from Unavailable).
const String pcmReasonRouteNotReleased = 'route_not_released';

/// Native tokens (the lowercase names of the route lifecycle's unavailable
/// reasons plus the transport's own) grouped by what the user is told.
const Set<String> pcmReasonsCallSuspended = {'audio_mode'};

/// A start that was dropped, refused for a busy or unreleased route, or whose
/// release was never confirmed: tapping again may succeed.
const Set<String> pcmReasonsRetry = {
  pcmReasonRouteNotReleased,
  'release_unconfirmed',
  'route_not_acquired',
  'capture_busy',
  'idle_gate_sco',
  'microphone_owner',
  'silenced',
};

/// The headset attempt itself failed.
const Set<String> pcmReasonsHeadsetFailed = {
  'activation_expired',
  'no_live_audio',
  'request_rejected',
  'fallback_unverified',
  'unknown_state',
  'permission',
};

/// True for a route refusal answered before any recorder existed: no
/// microphone owner is left, so nothing awaits a release receipt.
bool pcmReasonRefusedBeforeCapture(String reason) =>
    pcmReasonsCallSuspended.contains(reason) ||
    pcmReasonsRetry.contains(reason) ||
    pcmReasonsHeadsetFailed.contains(reason);

/// The microphone input a capture actually uses, as reported by native.
enum PcmRouteKind { bluetoothSco, builtIn }

/// Actual-route metadata of a capture. [phoneFallback] marks the labelled
/// verified phone microphone used after a headset attempt failed.
final class PcmCaptureRoute {
  const PcmCaptureRoute({
    required this.kind,
    required this.phoneFallback,
    required this.inputVerified,
  });

  final PcmRouteKind kind;
  final bool phoneFallback;
  final bool inputVerified;
}

enum PcmDiscontinuityReason {
  /// Native had no credit for the next batch (a paused or slow consumer).
  noCredit,
  routeChanged,
  routeLost,
  nativeFailure,

  /// The route session needed the microphone for a command.
  preempted,
  sequenceGap,
  protocolViolation,
}

sealed class PcmTransportException implements Exception {
  const PcmTransportException(this.message);

  final String message;

  @override
  String toString() => '$runtimeType: $message';
}

/// The PCM stream lost audio: a command utterance is discarded and frame-fed
/// wake history is reset. The capture is stopped; a new capture starts fresh.
final class PcmDiscontinuityException extends PcmTransportException {
  const PcmDiscontinuityException(this.reason, {this.detail, this.metrics})
    : super('PCM stream discontinuity');

  final PcmDiscontinuityReason reason;

  /// The closed native token of the check that stopped the recorder (for
  /// example `timestamp_invalid`), present only for a native failure that
  /// names one. It never carries free text, audio or an address.
  final String? detail;

  /// The recorder's numeric diagnostics at that moment: space-separated
  /// `key=integer` pairs (lower-case keys, signed integers), present only
  /// with a [detail]. Anything outside that grammar is dropped.
  final String? metrics;

  @override
  String toString() =>
      'PcmDiscontinuityException(${reason.name}'
      '${detail == null ? '' : ', $detail'})';
}

/// The capture ended without a usable utterance (cancelled by native, or the
/// route or microphone was unavailable). [reason] is the native token.
final class PcmCaptureUnavailableException extends PcmTransportException {
  const PcmCaptureUnavailableException(this.reason)
    : super('PCM capture unavailable');

  final String reason;

  @override
  String toString() => 'PcmCaptureUnavailableException($reason)';
}

/// Native did not confirm that the microphone was released in time.
final class PcmMicrophoneReleaseException extends PcmTransportException {
  const PcmMicrophoneReleaseException()
    : super('microphone release was not confirmed');
}

sealed class PcmOpenResult {
  const PcmOpenResult();
}

final class PcmOpened extends PcmOpenResult {
  const PcmOpened(this.capture);

  final AndroidPcmCapture capture;
}

/// Native opened nothing; the ordinary recorder serves this capture.
final class PcmNotInUse extends PcmOpenResult {
  const PcmNotInUse(this.reason);

  final String reason;
}

/// Wire constants of schema version 1.
abstract final class _Wire {
  static const schemaVersion = 1;
  static const frameBytes = AppConfig.voiceFrameLength * 2;
}

typedef _Contribution = ({_Batch batch, int samples});

final class _Batch {
  _Batch(this.sequence, this.remainingSamples);

  final int sequence;
  int remainingSamples;
}

final class _Chunk {
  _Chunk(this.bytes, this.batch, this.startUs);

  final Uint8List bytes;
  final _Batch batch;
  final int startUs;
  int offset = 0;
}

/// One capture's frames. Batches arrive over the event channel; every batch
/// keeps its native credit until the samples in it were consumed by the
/// downstream subscriber or discarded here, and only then is it acknowledged.
///
/// A frame counts as consumed when its subscriber is not paused after the
/// delivery, or resumes: the frame-fed adapter and `StreamIterator` pause for
/// each frame they process, so a slow consumer withholds credits and native
/// ends the capture with a discontinuity instead of buffering.
class AndroidPcmCapture {
  AndroidPcmCapture._(
    this._transport,
    this.purpose,
    this.generation,
    this.route,
    this._maxOutstandingBatches,
  ) {
    _controller = StreamController<Float32List>(
      sync: true,
      onListen: () {
        _listening = true;
        // Batches can arrive before the first subscriber; deliver them once it listens.
        scheduleMicrotask(_pump);
      },
      onResume: _onResume,
      onCancel: cancel,
    );
  }

  final AndroidPcmTransport _transport;
  final PcmPurpose purpose;
  final int generation;
  final PcmCaptureRoute route;
  final int _maxOutstandingBatches;

  late final StreamController<Float32List> _controller;
  final _chunks = Queue<_Chunk>();
  final _unacknowledged = <int>{};
  var _availableBytes = 0;
  var _expectedSequence = 0;
  var _listening = false;
  var _pumping = false;
  var _endRequested = false;
  var _closed = false;
  List<_Contribution>? _inFlight;
  Future<void>? _cancelInFlight;

  /// Frames of exactly [AppConfig.voiceFrameLength] 16 kHz mono samples.
  Stream<Float32List> get frames => _controller.stream;

  /// True once no more frames or errors can arrive.
  bool get closed => _closed;

  /// Invoked when native reports the first verified frame with a non-zero
  /// sample of a command (the ready cue).
  void Function()? onReadyCue;

  // ---- Events from native, in order ----

  void _handle(Map<Object?, Object?> event) {
    if (_closed) {
      if (event['type'] == 'batch') _drainUnexpected(event);
      return;
    }
    switch (event['type']) {
      case 'batch':
        _onBatch(event);
      case 'end':
        _onEnd(event);
      case 'discontinuity':
        final detail = _detailFromWire(event['detail']);
        _fail(
          _reasonFromWire(event['reason']),
          detail: detail,
          metrics: detail == null ? null : _metricsFromWire(event['metrics']),
        );
      case 'ready':
        onReadyCue?.call();
    }
  }

  void _onBatch(Map<Object?, Object?> event) {
    final sequence = event['sequence'];
    final samples = event['samples'];
    final pcm = event['pcm'];
    final startUs = event['captureStartUs'];
    if (event['schemaVersion'] != _Wire.schemaVersion ||
        sequence is! int ||
        samples is! int ||
        pcm is! Uint8List ||
        startUs is! int ||
        samples <= 0 ||
        pcm.length != samples * 2) {
      _failAndStopNative(PcmDiscontinuityReason.protocolViolation);
      return;
    }
    if (sequence < _expectedSequence) {
      // A duplicate delivery: its first copy owns the credit, so settle nothing.
      return;
    }
    if (sequence > _expectedSequence) {
      _failAndStopNative(PcmDiscontinuityReason.sequenceGap);
      _transport._acknowledge(purpose, generation, sequence);
      return;
    }
    if (_unacknowledged.length >= _maxOutstandingBatches) {
      _failAndStopNative(PcmDiscontinuityReason.protocolViolation);
      _transport._acknowledge(purpose, generation, sequence);
      return;
    }
    _expectedSequence = sequence + 1;
    final batch = _Batch(sequence, samples);
    _unacknowledged.add(sequence);
    _chunks.add(_Chunk(pcm, batch, startUs));
    _availableBytes += pcm.length;
    _pump();
  }

  void _onEnd(Map<Object?, Object?> event) {
    final reason = event['reason'];
    if (reason == 'captured') {
      _endRequested = true;
      _pump();
    } else {
      _failWith(
        PcmCaptureUnavailableException(
          '${event['unavailableReason'] ?? reason}',
        ),
      );
    }
  }

  /// A late batch of a closed capture is retired queued work: drain it.
  void _drainUnexpected(Map<Object?, Object?> event) {
    final sequence = event['sequence'];
    if (sequence is int && !_unacknowledged.contains(sequence)) {
      _transport._acknowledge(purpose, generation, sequence);
    }
  }

  // ---- Delivery to the subscriber ----

  void _onResume() {
    // The paused frame is consumed now. The next one is delivered from a
    // microtask: a sync controller queues an add made inside its own resume
    // callback, which would make the pause check in [_pump] unreliable.
    if (_inFlight != null) _settleInFlight();
    scheduleMicrotask(_pump);
  }

  void _pump() {
    if (_pumping || _closed) return;
    _pumping = true;
    try {
      while (!_closed &&
          _listening &&
          _inFlight == null &&
          !_controller.isPaused &&
          _availableBytes >= _Wire.frameBytes) {
        final (frame, contributions) = _takeFrame();
        _inFlight = contributions;
        _controller.add(frame);
        if (_closed) return;
        // A subscriber that did not pause has consumed the frame already.
        if (!_controller.isPaused) _settleInFlight();
      }
      if (!_closed &&
          _endRequested &&
          _inFlight == null &&
          _availableBytes < _Wire.frameBytes) {
        _finish();
      }
    } finally {
      _pumping = false;
    }
  }

  (Float32List, List<_Contribution>) _takeFrame() {
    final frame = Float32List(AppConfig.voiceFrameLength);
    final contributions = <_Contribution>[];
    var filled = 0;
    while (filled < frame.length) {
      final chunk = _chunks.first;
      final available = (chunk.bytes.length - chunk.offset) ~/ 2;
      final take = math.min(frame.length - filled, available);
      final view = ByteData.sublistView(
        chunk.bytes,
        chunk.offset,
        chunk.offset + take * 2,
      );
      for (var i = 0; i < take; i++) {
        frame[filled + i] = view.getInt16(i * 2, Endian.little) / 32768.0;
      }
      contributions.add((batch: chunk.batch, samples: take));
      chunk.offset += take * 2;
      filled += take;
      if (chunk.offset == chunk.bytes.length) _chunks.removeFirst();
    }
    _availableBytes -= _Wire.frameBytes;
    return (frame, contributions);
  }

  void _settleInFlight() {
    final contributions = _inFlight;
    _inFlight = null;
    if (contributions == null) return;
    for (final part in contributions) {
      _settleSamples(part.batch, part.samples);
    }
  }

  void _settleSamples(_Batch batch, int samples) {
    batch.remainingSamples -= samples;
    if (batch.remainingSamples == 0 && _unacknowledged.remove(batch.sequence)) {
      _transport._acknowledge(purpose, generation, batch.sequence);
    }
  }

  /// Settles everything not yet consumed: the samples are discarded.
  void _discardRemaining() {
    _settleInFlight();
    for (final chunk in _chunks) {
      _settleSamples(chunk.batch, (chunk.bytes.length - chunk.offset) ~/ 2);
    }
    _chunks.clear();
    _availableBytes = 0;
  }

  // ---- Termination ----

  void _finish() {
    // A trailing partial frame is not a frame: discard it.
    _discardRemaining();
    _close();
    unawaited(_controller.close());
  }

  void _fail(
    PcmDiscontinuityReason reason, {
    String? detail,
    String? metrics,
  }) => _failWith(
    PcmDiscontinuityException(reason, detail: detail, metrics: metrics),
  );

  /// A violation Dart detected itself: native is still capturing, so stop it too.
  void _failAndStopNative(PcmDiscontinuityReason reason) {
    _fail(reason);
    unawaited(cancel().catchError((Object _) {}));
  }

  void _failWith(PcmTransportException error) {
    if (_closed) return;
    _discardRemaining();
    _close();
    _controller.addError(error);
    unawaited(_controller.close());
  }

  void _close() {
    _closed = true;
    _transport._retire(this);
  }

  /// Ends the capture. Resolves when native confirmed that the microphone is
  /// released; the credits of batches still in flight stay with native until
  /// they are drained. Throws [PcmMicrophoneReleaseException] when the release
  /// was not confirmed within native's wait.
  Future<void> cancel() => _cancelInFlight ??= () async {
    if (!_closed) {
      _discardRemaining();
      _close();
    }
    final released = await _transport._cancel(generation);
    if (!released) throw const PcmMicrophoneReleaseException();
  }();
}

PcmDiscontinuityReason _reasonFromWire(Object? reason) => switch (reason) {
  'no_credit' => PcmDiscontinuityReason.noCredit,
  'route_changed' => PcmDiscontinuityReason.routeChanged,
  'route_lost' => PcmDiscontinuityReason.routeLost,
  'native_failure' => PcmDiscontinuityReason.nativeFailure,
  'preempted' => PcmDiscontinuityReason.preempted,
  _ => PcmDiscontinuityReason.protocolViolation,
};

final RegExp _detailToken = RegExp(r'^[a-z_]{1,40}$');

/// The native stop-reason token; anything outside the closed token grammar is
/// dropped rather than logged.
String? _detailFromWire(Object? detail) =>
    detail is String && _detailToken.hasMatch(detail) ? detail : null;

/// A native unavailable-reason token as it may be logged: only a token of the
/// closed grammar (lower-case letters and underscores), anything else is
/// replaced, like [_detailFromWire] does for the stop detail.
String pcmReasonForLog(String reason) =>
    _detailFromWire(reason) ?? 'unrecognized';

/// Up to 28 `key=integer` pairs (`CaptureDiagnostics.MAX_PAIRS`): a lower-case
/// key of up to 24 characters and a signed integer of up to 20 characters, one
/// space between pairs.
final RegExp _metricsGrammar = RegExp(
  r'^[a-z_]{1,24}=-?[0-9]{1,20}( [a-z_]{1,24}=-?[0-9]{1,20}){0,27}$',
);

/// The native recorder's numeric diagnostics; anything outside the closed
/// grammar is dropped rather than logged.
String? _metricsFromWire(Object? metrics) =>
    metrics is String && _metricsGrammar.hasMatch(metrics) ? metrics : null;

/// Dart side of the native PCM channel: opens captures, routes batches to
/// them and returns credits by acknowledgement.
class AndroidPcmTransport {
  AndroidPcmTransport({
    MethodChannel? methodChannel,
    EventChannel? eventChannel,
  }) : _method = methodChannel ?? const MethodChannel(channelName),
       _events = eventChannel ?? const EventChannel(eventChannelName);

  static const channelName = 'rubato/command_pcm';
  static const eventChannelName = 'rubato/command_pcm/events';

  final MethodChannel _method;
  final EventChannel _events;
  StreamSubscription<Object?>? _subscription;
  final _captures = <String, AndroidPcmCapture>{};
  final _fallbackCaptures = StreamController<AndroidPcmCapture>.broadcast();
  // Events of a capture can overtake its open reply (separate channels).
  final _early = <Map<Object?, Object?>>[];
  var _opening = 0;
  var _commandRoutingInUse = false;

  /// Whether native routes command captures through the route lifecycle
  /// (API level, manifest and rollout admit it). Until [queryCommandRouting]
  /// answered it is false: the ordinary recorder serves every capture and a
  /// tagged start would never be settled by native.
  bool get commandRoutingInUse => _commandRoutingInUse;

  /// Asks native once whether command captures are routed. Static for the
  /// process; any failure keeps the built-in path.
  Future<bool> queryCommandRouting({int? utteranceMaxMs}) async {
    try {
      final reply = await _method.invokeMapMethod<Object?, Object?>('routing', {
        'utteranceMaxMs':
            utteranceMaxMs ?? AppConfig.vadMaxUtterance.inMilliseconds,
      });
      _commandRoutingInUse = reply?['inUse'] == true;
    } on MissingPluginException {
      _commandRoutingInUse = false;
    } on PlatformException {
      _commandRoutingInUse = false;
    }
    return _commandRoutingInUse;
  }

  /// Labelled phone-microphone captures that native started after a failed
  /// headset attempt. Listen before opening a command capture.
  Stream<AndroidPcmCapture> get fallbackCaptures => _fallbackCaptures.stream;

  static String _key(PcmPurpose purpose, int generation) =>
      '${purpose.name}:$generation';

  void _ensureListening() {
    _subscription ??= _events.receiveBroadcastStream().listen(
      _onEvent,
      onError: (Object error, StackTrace stack) {
        // A failed event channel ends every capture: audio can no longer be accounted for.
        for (final capture in _captures.values.toList()) {
          capture._failWith(
            const PcmDiscontinuityException(
              PcmDiscontinuityReason.nativeFailure,
            ),
          );
        }
      },
    );
  }

  /// Opens a capture. Native answers `started` once the capture exists (a
  /// command: once its recorder starts), or reports that it opened nothing.
  /// A capture that cannot start throws [PcmCaptureUnavailableException].
  Future<PcmOpenResult> open({
    required PcmPurpose purpose,
    PcmStartTrigger trigger = PcmStartTrigger.explicit,
    int? utteranceMaxMs,
    int? captureGeneration,
  }) async {
    _ensureListening();
    _opening++;
    try {
      final Map<Object?, Object?>? reply;
      try {
        reply = await _method.invokeMapMethod<Object?, Object?>('open', {
          'schemaVersion': _Wire.schemaVersion,
          'purpose': purpose.name,
          'trigger': trigger.name,
          'utteranceMaxMs':
              utteranceMaxMs ?? AppConfig.vadMaxUtterance.inMilliseconds,
          // The lease generation tags the native route start (settlement echoes it).
          'captureGeneration': ?captureGeneration,
        });
      } on MissingPluginException {
        return const PcmNotInUse('no_native_transport');
      }
      switch (reply?['status']) {
        case 'started':
          final capture = _register(reply!);
          return PcmOpened(capture);
        case 'built_in_path':
          return const PcmNotInUse('built_in_path');
        case 'not_in_use':
          return PcmNotInUse('${reply?['reason']}');
        case 'unavailable':
          throw PcmCaptureUnavailableException('${reply?['reason']}');
        default:
          throw const PcmDiscontinuityException(
            PcmDiscontinuityReason.protocolViolation,
          );
      }
    } finally {
      _opening--;
      if (_opening == 0) _replayEarly();
    }
  }

  AndroidPcmCapture _register(Map<Object?, Object?> description) {
    final purpose = switch (description['purpose']) {
      'wake' => PcmPurpose.wake,
      _ => PcmPurpose.command,
    };
    final generation = description['generation'];
    final batchLimit = description['maxOutstandingCredits'];
    if (description['schemaVersion'] != _Wire.schemaVersion ||
        generation is! int ||
        batchLimit is! int) {
      throw const PcmDiscontinuityException(
        PcmDiscontinuityReason.protocolViolation,
      );
    }
    final capture = AndroidPcmCapture._(
      this,
      purpose,
      generation,
      PcmCaptureRoute(
        kind: description['route'] == 'bluetooth_sco'
            ? PcmRouteKind.bluetoothSco
            : PcmRouteKind.builtIn,
        phoneFallback: description['phoneFallback'] == true,
        inputVerified: description['inputVerified'] == true,
      ),
      batchLimit,
    );
    _captures[_key(purpose, generation)] = capture;
    return capture;
  }

  void _onEvent(Object? raw) {
    if (raw is! Map) return;
    final event = Map<Object?, Object?>.from(raw);
    if (event['type'] == 'captureOpened') {
      if (event['schemaVersion'] == _Wire.schemaVersion) {
        try {
          _fallbackCaptures.add(_register(event));
        } on PcmTransportException {
          // A malformed offer cannot be attached; native stops it on its own deadline.
        }
      }
      return;
    }
    final purpose = switch (event['purpose']) {
      'command' => PcmPurpose.command,
      'wake' => PcmPurpose.wake,
      _ => null,
    };
    final generation = event['generation'];
    if (purpose == null || generation is! int) return;
    final capture = _captures[_key(purpose, generation)];
    if (capture != null) {
      capture._handle(event);
    } else if (_opening > 0) {
      _early.add(event);
    } else {
      _drain(event);
    }
  }

  void _replayEarly() {
    final events = List.of(_early);
    _early.clear();
    for (final event in events) {
      final purpose = event['purpose'] == 'wake'
          ? PcmPurpose.wake
          : PcmPurpose.command;
      final capture = _captures[_key(purpose, event['generation']! as int)];
      if (capture != null) {
        capture._handle(event);
      } else {
        _drain(event);
      }
    }
  }

  /// A batch of a capture nobody holds is retired queued work: acknowledge it
  /// so native frees its credit. Native settles only the exact reservation.
  void _drain(Map<Object?, Object?> event) {
    if (event['type'] != 'batch') return;
    final purpose = event['purpose'] == 'wake'
        ? PcmPurpose.wake
        : PcmPurpose.command;
    final generation = event['generation'];
    final sequence = event['sequence'];
    if (generation is int && sequence is int) {
      _acknowledge(purpose, generation, sequence);
    }
  }

  void _retire(AndroidPcmCapture capture) {
    _captures.remove(_key(capture.purpose, capture.generation));
    // The registry entry is gone; late batches are drained by [_drain].
  }

  void _acknowledge(PcmPurpose purpose, int generation, int sequence) {
    unawaited(
      _method
          .invokeMethod<void>('acknowledge', {
            'purpose': purpose.name,
            'generation': generation,
            'sequence': sequence,
          })
          .catchError((Object _) {
            // The credit stays with native until the listener is detached.
          }),
    );
  }

  Future<bool> _cancel(int generation) async {
    try {
      final reply = await _method.invokeMapMethod<Object?, Object?>('cancel', {
        'generation': generation,
      });
      return reply?['released'] == true;
    } on MissingPluginException {
      return true;
    }
  }

  /// Tells native that the controller's busy span for the command ended
  /// (capture start through execution and feedback). The route lifecycle
  /// needs it before it accepts another command or re-arms wake.
  /// [wakeWanted] is the controller's wake intent: the lifecycle offers a wake
  /// re-arm only when wake is wanted.
  Future<void> commandFinished({required bool wakeWanted}) async {
    try {
      await _method.invokeMethod<void>('commandFinished', {
        'wakeWanted': wakeWanted,
      });
    } on MissingPluginException {
      // No native transport: nothing tracks a busy span.
    }
  }

  Future<void> dispose() async {
    await _subscription?.cancel();
    _subscription = null;
    for (final capture in _captures.values.toList()) {
      capture._discardRemaining();
      capture._close();
    }
    await _fallbackCaptures.close();
  }
}

/// Production [PcmStreamFactory] for a native-owned capture. When native opened
/// nothing (no headset command capture, API level, manifest or rollout), the
/// capture is served by [fallback] instead: exactly one factory records each
/// capture, never both. A capture native could not start throws
/// [PcmCaptureUnavailableException] and is never silently re-recorded.
class AndroidPcmStreamFactory {
  AndroidPcmStreamFactory({
    required AndroidPcmTransport transport,
    required PcmStreamFactory fallback,
    this.purpose = PcmPurpose.command,
    this.trigger = PcmStartTrigger.explicit,
    this.triggerProvider,
    this.captureGeneration,
    this.onReadyCue,
    this.onRouteNotHeld,
  }) : _transport = transport, // ignore: prefer_initializing_formals
       _fallback = fallback; // ignore: prefer_initializing_formals

  final AndroidPcmTransport _transport;
  final PcmStreamFactory _fallback;
  final PcmPurpose purpose;
  final PcmStartTrigger trigger;

  /// Overrides [trigger] per capture, read when the capture opens: a wake
  /// handoff is a droppable start, a tap is an explicit one.
  final PcmStartTrigger Function()? triggerProvider;

  /// The active lease generation of the controller, read when a capture opens.
  final int? Function()? captureGeneration;

  /// Called when the headset capture's first verified frame with a non-zero
  /// sample arrived (the ready cue).
  final void Function()? onReadyCue;

  /// Called with the capture generation of a tagged open for which native will
  /// send no route settlement: it opened nothing, or the request itself
  /// failed before reaching the route lifecycle.
  final void Function(int captureGeneration)? onRouteNotHeld;

  /// The route of the capture opened by the latest [call], null when the
  /// fallback factory served it.
  PcmCaptureRoute? lastRoute;

  Future<Stream<Float32List>> call() async {
    final tag = captureGeneration?.call();
    final PcmOpenResult result;
    try {
      result = await _transport.open(
        purpose: purpose,
        trigger: triggerProvider?.call() ?? trigger,
        captureGeneration: tag,
      );
    } on PcmCaptureUnavailableException {
      // Native answers every tagged start it accepted, refusals included.
      rethrow;
    } on Object {
      if (tag != null) onRouteNotHeld?.call(tag);
      rethrow;
    }
    switch (result) {
      case PcmOpened(:final capture):
        lastRoute = capture.route;
        capture.onReadyCue = onReadyCue;
        return capture.frames;
      case PcmNotInUse(:final reason):
        lastRoute = null;
        // built_in_path is a tagged start the lifecycle answered; every other
        // reason means the lifecycle never saw it.
        if (tag != null && reason != 'built_in_path') onRouteNotHeld?.call(tag);
        return _fallback();
    }
  }
}
