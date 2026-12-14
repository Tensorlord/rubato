import 'dart:async';
import 'dart:collection';
import 'dart:typed_data';

import 'package:flutter/services.dart';

import '../core/config.dart';
import 'wake_word.dart';
import 'voice_clock.dart';

/// Stable native channel codes of the openWakeWord detector.
abstract final class OpenWakeWordCode {
  static const capture = 'OWW_CAPTURE';
  static const routeUnavailable = 'OWW_ROUTE_UNAVAILABLE';
  static const routeSelection = 'OWW_ROUTE_SELECTION';
  static const wakeNotAdmitted = 'OWW_WAKE_NOT_ADMITTED';
  static const badFrame = 'OWW_BAD_FRAME';
  static const notInitialized = 'OWW_NOT_INITIALIZED';
  static const modelLoad = 'OWW_MODEL_LOAD';
  static const inference = 'OWW_INFERENCE';
  static const disposed = 'OWW_DISPOSED';
  static const backpressure = 'OWW_BACKPRESSURE';
}

/// A caller-owned, current-run input route request for native diagnostics.
/// Device IDs are Android's ephemeral [AudioDeviceInfo.id] values; they are
/// never persisted or treated as a Bluetooth address.
final class OpenWakeWordInputRoute {
  const OpenWakeWordInputRoute.bluetoothSco({
    this.deviceId,
    this.sampleRate = 16000,
  }) : kind = 'bluetoothSco';

  final String kind;
  final int? deviceId;
  final int sampleRate;

  const OpenWakeWordInputRoute.currentBluetoothSco({int? deviceId})
    : this.bluetoothSco(deviceId: deviceId);

  Map<String, Object?> toMap() => <String, Object?>{
    'kind': kind,
    'deviceId': deviceId,
    'sampleRate': sampleRate,
  };
}

typedef OpenWakeWordRouteRequest = OpenWakeWordInputRoute;

/// A typed failure returned by the native personal LiteRT wake seam.
final class OpenWakeWordException implements Exception {
  const OpenWakeWordException(this.code, this.message, [this.details]);

  final String code;
  final String message;
  final Map<Object?, Object?>? details;

  @override
  String toString() => 'OpenWakeWordException($code): $message';
}

typedef OpenWakeWordErrorHandler = void Function(OpenWakeWordException error);

/// Metadata-only score event. No audio is retained in this object or in the
/// native event payload.
final class OpenWakeWordScore {
  const OpenWakeWordScore({
    required this.sequence,
    required this.step,
    this.windowStartUs,
    required this.captureEndUs,
    required this.score,
    required this.inferenceMs,
    required this.admissionToScoreMs,
    this.fullWindowMs,
    this.chunkInterArrivalMs,
    this.captureTimestampUs,
    this.nativeScoreUs,
    this.mainDispatchDelayMs,
    this.dartReceiptDelayMs,
    required this.wake,
  });

  final int sequence;
  final int step;
  final int? windowStartUs;
  final int captureEndUs;
  final double score;
  final double inferenceMs;
  final double admissionToScoreMs;
  final double? fullWindowMs;
  final double? chunkInterArrivalMs;
  final int? captureTimestampUs;
  final int? nativeScoreUs;
  final double? mainDispatchDelayMs;
  final double? dartReceiptDelayMs;
  final bool wake;

  static OpenWakeWordScore? tryParse(Object? value) {
    if (value is! Map) return null;
    final score = (value['score'] as num?)?.toDouble();
    if (score == null || !score.isFinite) return null;
    return OpenWakeWordScore(
      sequence: (value['sequence'] as num?)?.toInt() ?? 0,
      step: (value['step'] as num?)?.toInt() ?? 0,
      windowStartUs: (value['windowStartUs'] as num?)?.toInt(),
      captureEndUs: (value['captureEndUs'] as num?)?.toInt() ?? 0,
      score: score,
      inferenceMs: (value['inferenceMs'] as num?)?.toDouble() ?? 0,
      admissionToScoreMs:
          (value['admissionToScoreMs'] as num?)?.toDouble() ?? 0,
      fullWindowMs: (value['fullWindowMs'] as num?)?.toDouble(),
      chunkInterArrivalMs: (value['chunkInterArrivalMs'] as num?)?.toDouble(),
      captureTimestampUs: (value['captureTimestampUs'] as num?)?.toInt(),
      nativeScoreUs: (value['nativeScoreUs'] as num?)?.toInt(),
      mainDispatchDelayMs: (value['mainDispatchDelayMs'] as num?)?.toDouble(),
      wake: value['wake'] == true,
    );
  }
}

final class _OpenWakeWordAdmission {
  _OpenWakeWordAdmission(this.captureTimestampUs);

  final int captureTimestampUs;
}

/// Bounded percentile helper used by the device latency gate.
abstract final class OpenWakeWordTiming {
  static double percentile(Iterable<double> samples, double p) {
    final values = samples.toList()..sort();
    if (values.isEmpty) return 0;
    final index = ((values.length - 1) * p).floor();
    return values[index];
  }
}

/// Android LiteRT detector for the owner-trained personal wake-word model.
/// Its manifest is required: native code never chooses a bundled or generic
/// model when the owner configuration is absent.
class OpenWakeWordDetector
    implements
        WakeWordFrameSink,
        TimestampedWakeWordFrameSink,
        TelemetryWakeWordFrameSink,
        WakeWordCaptureModeAware,
        WakeWordCaptureSourceReservation {
  // The sole personal wake phrase maps to one legacy callback token; the
  // controller treats the callback only as a wake signal.
  static const int _personalWakePhraseIndex = 0;

  OpenWakeWordDetector({
    MethodChannel? methodChannel,
    EventChannel? eventChannel,
    this.onScore,
    this.onError,
    this.onTerminalFailure,
    required this.modelConfiguration,
    WakeWordCaptureMode? captureMode,
    @Deprecated('Use captureMode: WakeWordCaptureMode.native')
    bool? nativeCapture,
    this.inputRoute,
    int Function()? nowUs,
  }) : _methodChannel = methodChannel ?? const MethodChannel(channelName),
       _eventChannel = eventChannel ?? const EventChannel(eventChannelName),
       captureMode =
           captureMode ??
           ((nativeCapture ?? false)
               ? WakeWordCaptureMode.native
               : WakeWordCaptureMode.frameFed),
       _nowUs = nowUs ?? VoiceClock.nowUs {
    if (captureMode != null && nativeCapture != null) {
      throw const OpenWakeWordException(
        OpenWakeWordCode.capture,
        'captureMode and nativeCapture are mutually exclusive',
      );
    }
  }

  static const channelName = 'rubato/openwakeword';
  static const eventChannelName = 'rubato/openwakeword/events';

  final MethodChannel _methodChannel;
  final EventChannel _eventChannel;
  final void Function(OpenWakeWordScore score)? onScore;
  final OpenWakeWordErrorHandler? onError;
  final void Function(OpenWakeWordException error)? onTerminalFailure;
  void Function(OpenWakeWordException error)? terminalObserver;
  void Function(WakeRecorderState state)? nativeRecorderObserver;

  /// Called after each start whose native initialization succeeded. Native
  /// loads the models on the first one and keeps them for the later ones.
  void Function()? initializedObserver;

  void _notifyTerminal(OpenWakeWordException error) {
    onTerminalFailure?.call(error);
    terminalObserver?.call(error);
  }

  /// Opaque local manifest. Native validates it before opening a model.
  final Map<String, Object?> modelConfiguration;
  final OpenWakeWordInputRoute? inputRoute;

  /// Explicitly selects the only microphone source for this detector.
  /// Native mode emits score/metadata events only; frame-fed mode accepts Dart
  /// recorder frames. The deprecated boolean is retained as a source-
  /// compatible migration shim for legacy callers.
  @override
  final WakeWordCaptureMode captureMode;

  @Deprecated('Use captureMode')
  bool get nativeCapture => captureMode == WakeWordCaptureMode.native;
  final int Function() _nowUs;

  StreamSubscription<Object?>? _events;
  final List<double> _completedWindowMs = <double>[];
  final List<double> _chunkInterArrivalMs = <double>[];
  final List<double> _mainDispatchDelayMs = <double>[];
  final List<double> _dartReceiptDelayMs = <double>[];
  final Queue<_OpenWakeWordAdmission> _inflightAdmissions =
      Queue<_OpenWakeWordAdmission>();
  bool _resettingAfterFailure = false;
  bool _resetBoundary = false;
  Future<void>? _stopInFlight;
  OpenWakeWordException? _terminalResetFailure;
  bool _started = false;
  bool _disposed = false;
  bool _terminalFailureReported = false;
  bool _nativeWakeHigh = false;
  var _eventGeneration = 0;

  /// Converts recorder Float32 samples to the exact signed PCM16 contract.
  /// This returns a fresh buffer so recorder-buffer reuse cannot race native.
  static Int16List toPcm16(Float32List frame) {
    final output = Int16List(frame.length);
    for (var i = 0; i < frame.length; i++) {
      var value = frame[i];
      if (!value.isFinite) value = 0;
      value = value.clamp(-1.0, 1.0);
      var sample = (value * 32768).round();
      if (sample < -32768) sample = -32768;
      if (sample > 32767) sample = 32767;
      output[i] = sample;
    }
    return output;
  }

  @override
  Future<void> start(void Function(int keywordIndex) onWake) async {
    _checkNotDisposed();
    final stopping = _stopInFlight;
    if (stopping != null) await stopping;
    final resetFailure = _terminalResetFailure;
    if (resetFailure != null) throw resetFailure;
    if (_started) return;
    _started = true;
    _terminalFailureReported = false;
    _nativeWakeHigh = false;
    final eventGeneration = ++_eventGeneration;
    _events = _eventChannel.receiveBroadcastStream().listen(
      (event) {
        if (!_isCurrentEventGeneration(eventGeneration)) return;
        if (event is Map && event['event'] == 'nativeCaptureActive') {
          nativeRecorderObserver?.call(WakeRecorderState.active);
          return;
        }
        if (event is Map && event['type'] == 'error') {
          final error = OpenWakeWordException(
            '${event['code'] ?? OpenWakeWordCode.inference}',
            '${event['message'] ?? 'openWakeWord stream failed'}',
            <Object?, Object?>{'sequence': event['sequence']},
          );
          onError?.call(error);
          if (_isNativeTerminalCode(error.code)) {
            if (_handleNativeTerminalFailure()) _notifyTerminal(error);
          }
          return;
        }
        final score = OpenWakeWordScore.tryParse(event);
        if (score != null) {
          // Snapshot the Dart event-receipt clock exactly once. This timestamp
          // is also the end of the documented fullWindowMs measurement.
          final dartReceiptUs = _nowUs();
          final startedUs =
              score.windowStartUs ??
              (event is Map ? event['dartStartUs'] as num? : null)?.toInt();
          final fullWindowMs = startedUs == null
              ? score.fullWindowMs
              : (dartReceiptUs - startedUs) / 1000.0;
          final measured = OpenWakeWordScore(
            sequence: score.sequence,
            step: score.step,
            windowStartUs: score.windowStartUs,
            captureEndUs: score.captureEndUs,
            score: score.score,
            inferenceMs: score.inferenceMs,
            admissionToScoreMs: score.admissionToScoreMs,
            fullWindowMs: fullWindowMs,
            chunkInterArrivalMs: score.chunkInterArrivalMs,
            captureTimestampUs: score.captureTimestampUs,
            nativeScoreUs: score.nativeScoreUs,
            mainDispatchDelayMs: score.mainDispatchDelayMs,
            dartReceiptDelayMs: score.captureTimestampUs == null
                ? null
                : (dartReceiptUs - score.captureTimestampUs!) / 1000.0,
            wake: score.wake,
          );
          if (fullWindowMs != null && fullWindowMs.isFinite) {
            if (_completedWindowMs.length == 100) {
              _completedWindowMs.removeAt(0);
            }
            _completedWindowMs.add(fullWindowMs);
          }
          _recordBounded(_chunkInterArrivalMs, score.chunkInterArrivalMs);
          _recordBounded(_mainDispatchDelayMs, score.mainDispatchDelayMs);
          _recordBounded(_dartReceiptDelayMs, measured.dartReceiptDelayMs);
          onScore?.call(measured);
          // Native owns score eligibility. Dart only makes its authoritative
          // boolean edge-triggered so repeated high scores cannot start
          // overlapping command captures.
          final risingWake = measured.wake && !_nativeWakeHigh;
          _nativeWakeHigh = measured.wake;
          if (risingWake) onWake(_personalWakePhraseIndex);
        }
      },
      onError: (Object error, StackTrace stack) {
        if (!_isCurrentEventGeneration(eventGeneration)) return;
        final typed = _asException(error);
        if (_isNativeTerminalCode(typed.code)) {
          if (_handleNativeTerminalFailure()) _notifyTerminal(typed);
        }
        onError?.call(typed);
      },
    );
    try {
      await _methodChannel.invokeMethod<void>('initialize', modelConfiguration);
      initializedObserver?.call();
      if (captureMode == WakeWordCaptureMode.native) {
        await _methodChannel.invokeMethod<void>(
          'startCapture',
          <String, Object?>{
            'dartClockUs': _nowUs(),
            'captureMode': 'native',
            if (inputRoute != null) 'inputRoute': inputRoute!.toMap(),
          },
        );
      } else {
        await claimFrameFedCapture();
      }
    } on Object catch (error) {
      final typed = _asException(error);
      if (_isNativeTerminalCode(typed.code) && _handleNativeTerminalFailure()) {
        _notifyTerminal(typed);
      }
      await _events?.cancel();
      _events = null;
      _started = false;
      throw typed;
    }
  }

  @override
  Future<void> claimFrameFedCapture() async {
    _checkNotDisposed();
    if (captureMode == WakeWordCaptureMode.native) {
      throw const OpenWakeWordException(
        OpenWakeWordCode.capture,
        'native capture mode cannot claim a Dart recorder',
      );
    }
    try {
      await _methodChannel.invokeMethod<void>('claimFrameFedCapture');
    } on Object catch (error) {
      throw _asException(error);
    }
  }

  @override
  Future<void> releaseFrameFedCapture() async {
    if (_disposed || captureMode == WakeWordCaptureMode.native) return;
    try {
      await _methodChannel.invokeMethod<void>('reset');
    } on Object catch (error) {
      throw _asException(error);
    }
  }

  /// Closes the Dart/native event boundary synchronously, then waits for the
  /// platform reset before allowing the same detector to restart.
  bool _handleNativeTerminalFailure() {
    if (_disposed || _stopInFlight != null || _terminalFailureReported) {
      return false;
    }
    _terminalFailureReported = true;
    _eventGeneration++;
    _started = false;
    _resetBoundary = true;
    final operation = _resetAfterNativeFailure();
    _stopInFlight = operation;
    unawaited(
      operation.whenComplete(() {
        if (identical(_stopInFlight, operation)) _stopInFlight = null;
      }),
    );
    return true;
  }

  Future<void> _resetAfterNativeFailure() async {
    try {
      await _methodChannel.invokeMethod<void>('reset');
      if (captureMode == WakeWordCaptureMode.native) {
        await _methodChannel.invokeMethod<void>('awaitCaptureReaderExit');
        nativeRecorderObserver?.call(WakeRecorderState.exited);
      }
    } on Object catch (error) {
      nativeRecorderObserver?.call(WakeRecorderState.unknown);
      _terminalResetFailure = _asException(error);
      onError?.call(_terminalResetFailure!);
    } finally {
      await _events?.cancel();
      _events = null;
      _resetBoundary = false;
      _resettingAfterFailure = false;
      _terminalFailureReported = false;
      _nativeWakeHigh = false;
      _completedWindowMs.clear();
      _chunkInterArrivalMs.clear();
      _mainDispatchDelayMs.clear();
      _dartReceiptDelayMs.clear();
    }
  }

  @override
  Future<void> acceptFrame(Float32List frame) async {
    await _acceptFrame(frame, VoiceClock.nowUs());
  }

  @override
  Future<void> acceptFrameAt(Float32List frame, int captureStartUs) async {
    await _acceptFrame(frame, captureStartUs);
  }

  @override
  Future<void> acceptFrameWithTelemetry(
    Float32List frame,
    PcmFrameMetadata metadata,
  ) async {
    await _acceptFrame(frame, metadata.captureStartUs, metadata: metadata);
  }

  Future<void> _acceptFrame(
    Float32List frame,
    int captureStartUs, {
    PcmFrameMetadata? metadata,
  }) async {
    _checkNotDisposed();
    if (captureMode == WakeWordCaptureMode.native) {
      throw const OpenWakeWordException(
        OpenWakeWordCode.capture,
        'native capture mode does not accept Dart recorder frames',
      );
    }
    if (frame.length != AppConfig.voiceFrameLength) {
      throw const OpenWakeWordException(
        OpenWakeWordCode.badFrame,
        'expected exactly 512 samples',
      );
    }
    if (_resetBoundary) {
      final error = OpenWakeWordException(
        OpenWakeWordCode.backpressure,
        'openWakeWord reset is pending',
        _admissionDetails(),
      );
      onError?.call(error);
      throw error;
    }
    if (!_started) {
      throw const OpenWakeWordException(
        OpenWakeWordCode.notInitialized,
        'openWakeWord detector is not started',
      );
    }
    final captureTimestampUs = _nowUs();
    if (_inflightAdmissions.length >=
        AppConfig.openWakeWordMaxPendingAdmissions) {
      const error = OpenWakeWordException(
        OpenWakeWordCode.backpressure,
        'openWakeWord admission queue is full',
      );
      final typed = OpenWakeWordException(
        OpenWakeWordCode.backpressure,
        error.message,
        <Object?, Object?>{
          'queueDepth': _inflightAdmissions.length,
          'oldestTimestampUs': _inflightAdmissions.first.captureTimestampUs,
        },
      );
      onError?.call(typed);
      unawaited(_resetAfterFailure());
      throw typed;
    }
    // A typed-data copy is sent over the channel; no PCM is placed in any
    // diagnostic/event structure. Native performs the same conversion as a
    // defensive boundary check.
    final copy = Float32List.fromList(frame);
    final admission = _OpenWakeWordAdmission(captureTimestampUs);
    _inflightAdmissions.addLast(admission);
    final dartStartUs = captureStartUs;
    try {
      await _methodChannel.invokeMethod<Object?>(
        'acceptFrame',
        <String, Object?>{
          'samples': copy,
          'sampleRate': AppConfig.voiceSampleRate,
          'channels': 1,
          'captureTimestampUs': captureTimestampUs,
          'dartStartUs': dartStartUs,
          'chunkDeliveredUs': metadata?.chunkDeliveredUs,
          'chunkInterArrivalUs': metadata?.chunkInterArrivalUs,
        },
      );
    } on Object catch (error) {
      final typed = _asException(error);
      // A native admission/inference failure invalidates stream continuity.
      // Surface it to the caller and asynchronously run the same reset
      // barrier used by stop(), so a recorder cannot keep feeding a partial
      // window after overload or a post-admission failure.
      onError?.call(typed);
      if (typed.code == OpenWakeWordCode.backpressure ||
          typed.code == OpenWakeWordCode.inference) {
        unawaited(_resetAfterFailure());
      }
      throw typed;
    } finally {
      _inflightAdmissions.remove(admission);
    }
  }

  Future<void> _resetAfterFailure() async {
    if (_resettingAfterFailure || _disposed || !_started) return;
    _resettingAfterFailure = true;
    try {
      await stop();
    } catch (error) {
      onError?.call(_asException(error));
    } finally {
      _resettingAfterFailure = false;
      _nativeWakeHigh = false;
    }
  }

  @override
  Future<void> stop() async {
    final existing = _stopInFlight;
    if (existing != null) {
      await existing;
      final failure = _terminalResetFailure;
      if (failure != null) throw failure;
      return;
    }
    final resetFailure = _terminalResetFailure;
    if (resetFailure != null) throw resetFailure;
    if (_disposed || !_started) return;
    // Close the Dart admission boundary before the native reset crosses the
    // platform channel. This prevents an immediate post-stop frame from
    // passing the started check while native reset is still queued.
    _eventGeneration++;
    _resetBoundary = true;
    _started = false;
    final operation = _stopInternal();
    _stopInFlight = operation;
    try {
      await operation;
    } finally {
      if (identical(_stopInFlight, operation)) _stopInFlight = null;
    }
  }

  Future<void> _stopInternal() async {
    try {
      await _methodChannel.invokeMethod<void>('reset');
      if (captureMode == WakeWordCaptureMode.native) {
        await _methodChannel.invokeMethod<void>('awaitCaptureReaderExit');
        nativeRecorderObserver?.call(WakeRecorderState.exited);
      }
    } on Object catch (error) {
      if (captureMode == WakeWordCaptureMode.native) {
        nativeRecorderObserver?.call(WakeRecorderState.unknown);
      }
      final failure = _asException(error);
      if (captureMode == WakeWordCaptureMode.native) {
        _terminalResetFailure = failure;
      }
      throw failure;
    } finally {
      await _events?.cancel();
      _events = null;
      _resetBoundary = false;
      _nativeWakeHigh = false;
      _resettingAfterFailure = false;
      _completedWindowMs.clear();
      _chunkInterArrivalMs.clear();
      _mainDispatchDelayMs.clear();
      _dartReceiptDelayMs.clear();
    }
  }

  @override
  Future<void> dispose() async {
    if (_disposed) return;
    _disposed = true;
    // Close the Dart event boundary before asking native to tear down. A
    // score already queued on the platform channel must not reach callbacks
    // after disposal has begun.
    _eventGeneration++;
    _started = false;
    _resetBoundary = true;
    try {
      await _methodChannel.invokeMethod<void>('dispose');
    } on MissingPluginException {
      // A test or unsupported platform may not register the optional seam.
    } on Object catch (error) {
      throw _asException(error);
    } finally {
      await _events?.cancel();
      _events = null;
      _resetBoundary = false;
      _completedWindowMs.clear();
      _chunkInterArrivalMs.clear();
      _mainDispatchDelayMs.clear();
      _dartReceiptDelayMs.clear();
    }
  }

  /// Returns bounded timing/counter metadata for the device gate. The map
  /// intentionally has no samples, buffers, or model inputs.
  Future<Map<Object?, Object?>> diagnostics() async {
    _checkNotDisposed();
    final Object? value;
    try {
      value = await _methodChannel.invokeMethod<Object?>('metrics');
    } on Object catch (error) {
      throw _asException(error);
    }
    if (value is! Map) {
      throw const OpenWakeWordException(
        OpenWakeWordCode.inference,
        'openWakeWord diagnostics response is invalid',
      );
    }
    final diagnostics = Map<Object?, Object?>.from(value);
    diagnostics['completedWindows'] = _completedWindowMs.length;
    diagnostics['p95FullWindowMs'] = OpenWakeWordTiming.percentile(
      _completedWindowMs,
      0.95,
    );
    diagnostics['maxFullWindowMs'] = _completedWindowMs.isEmpty
        ? 0.0
        : _completedWindowMs.reduce((a, b) => a > b ? a : b);
    diagnostics['p95ChunkInterArrivalMs'] = OpenWakeWordTiming.percentile(
      _chunkInterArrivalMs,
      0.95,
    );
    diagnostics['maxChunkInterArrivalMs'] = _maxOrZero(_chunkInterArrivalMs);
    diagnostics['p95MainDispatchDelayMs'] = OpenWakeWordTiming.percentile(
      _mainDispatchDelayMs,
      0.95,
    );
    diagnostics['maxMainDispatchDelayMs'] = _maxOrZero(_mainDispatchDelayMs);
    diagnostics['p95DartReceiptDelayMs'] = OpenWakeWordTiming.percentile(
      _dartReceiptDelayMs,
      0.95,
    );
    diagnostics['maxDartReceiptDelayMs'] = _maxOrZero(_dartReceiptDelayMs);
    return diagnostics;
  }

  static void _recordBounded(List<double> values, double? value) {
    if (value == null || !value.isFinite) return;
    if (values.length == 100) values.removeAt(0);
    values.add(value);
  }

  static double _maxOrZero(List<double> values) =>
      values.isEmpty ? 0.0 : values.reduce((a, b) => a > b ? a : b);

  void _checkNotDisposed() {
    if (_disposed) {
      throw const OpenWakeWordException(
        OpenWakeWordCode.disposed,
        'openWakeWord detector is disposed',
      );
    }
  }

  static OpenWakeWordException _asException(Object error) {
    if (error is OpenWakeWordException) return error;
    if (error is PlatformException) {
      return OpenWakeWordException(
        error.code,
        error.message ?? error.code,
        error.details is Map
            ? Map<Object?, Object?>.from(error.details as Map)
            : null,
      );
    }
    return OpenWakeWordException(
      OpenWakeWordCode.inference,
      'openWakeWord platform call failed',
    );
  }

  static bool _isNativeTerminalCode(String code) =>
      code == OpenWakeWordCode.capture ||
      code == OpenWakeWordCode.modelLoad ||
      code == OpenWakeWordCode.inference ||
      code == OpenWakeWordCode.routeUnavailable ||
      code == OpenWakeWordCode.routeSelection;

  bool _isCurrentEventGeneration(int generation) =>
      generation == _eventGeneration && _started && !_resetBoundary;

  Map<Object?, Object?> _admissionDetails() => <Object?, Object?>{
    'queueDepth': _inflightAdmissions.length,
    'oldestTimestampUs': _inflightAdmissions.isEmpty
        ? null
        : _inflightAdmissions.first.captureTimestampUs,
  };
}
