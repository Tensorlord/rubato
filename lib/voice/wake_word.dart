import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:path/path.dart' as p;
import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa;

import '../core/config.dart';
import 'android_pcm_stream.dart'
    show PcmCaptureUnavailableException, pcmReasonRouteNotReleased;
import 'asset_extract.dart';
import 'voice_controller.dart' show PcmStreamFactory;

// Public constructor parameters document the seams; storage fields are
// private (prefer_initializing_formals would force public fields).
// ignore_for_file: prefer_initializing_formals

/// Wake-word engine build failure (missing model assets). A real [Exception]
/// so the startup guard in main.dart (`on Exception`) actually catches it —
/// rootBundle.load throws FlutterError, an Error, for absent assets (fresh
/// checkout: the model binaries are git-ignored).
final class WakeWordException implements Exception {
  const WakeWordException(this.message);

  final String message;

  @override
  String toString() => 'WakeWordException($message)';
}

/// A wake start the microphone-route lifecycle does not admit yet (the route
/// is not Released). It is a refusal, not a capture failure: nothing was
/// opened, and the caller retries when the lifecycle offers a re-arm.
final class WakeStartNotAdmittedException implements Exception {
  const WakeStartNotAdmittedException();

  @override
  String toString() => 'WakeStartNotAdmittedException()';
}

/// Carries asynchronous wake-engine failures from a capture callback to the
/// controller without leaving an unobserved Future behind.
final class WakeWordErrorBridge {
  void bind(void Function(Object error, StackTrace stack) handler) {
    _handler = handler;
  }

  void unbind() {
    _handler = null;
  }

  void report(Object error, StackTrace stack) {
    try {
      _handler?.call(error, stack);
    } on Object {
      // A terminal capture failure is already being handled; reporting it
      // must not create a second asynchronous failure.
    }
  }

  void Function(Object error, StackTrace stack)? _handler;
}

/// Wake-word detection seam. On-device only — wake-word
/// audio never leaves the device. Tests fake this interface; production uses the personal LiteRT wake
/// engine with native capture.
abstract interface class WakeWordEngine {
  /// Starts listening; [onWake] fires with a provider-defined keyword index.
  /// Throws [WakeStartNotAdmittedException] when the route lifecycle refuses
  /// the start for now; no microphone is held then.
  Future<void> start(void Function(int keywordIndex) onWake);

  /// Stops listening and releases the mic.
  Future<void> stop();

  /// Releases native resources.
  Future<void> dispose();
}

/// A terminal native capture event tied to one wake start.
final class WakeCaptureTermination {
  const WakeCaptureTermination(this.generation, this.error);

  final int generation;
  final Object error;
}

/// Native capture failures retain their type and wake-start identity.
abstract interface class WakeCaptureTerminationSource {
  int get nextCaptureGeneration;
  void setCaptureTerminationHandler(
    void Function(WakeCaptureTermination)? handler,
  );
}

/// Native recorder status is independent of service and detector state.
enum WakeRecorderState { unknown, active, exited }

abstract interface class WakeCaptureStatusSource {
  void setCaptureStatusHandler(
    void Function(int generation, WakeRecorderState state)? handler,
  );
}

/// Optional wake-engine capability for a terminal source notification. The
/// handler runs only after the engine has released the terminal stream and
/// sink, so a controller can re-arm without racing mic teardown.
abstract interface class WakeWordTerminalNotifier {
  void setTerminalHandler(void Function() handler);
}

/// Legacy/test-only frame-fed wake-word contract. Sherpa KWS and Vosk consume caller-pushed
/// PCM frames and do not own the mic. [acceptFrame] receives 16 kHz mono
/// float-PCM frames; a match fires the [onWake] callback installed by [start].
/// Legacy tests may use [FrameFedWakeWordAdapter] to supply frames from a
/// [PcmStreamFactory]; the canonical personal runtime does not construct it.
abstract interface class WakeWordFrameSink {
  /// Arms detection and installs [onWake], fired with the matched keyword
  /// index on a detection.
  Future<void> start(void Function(int keywordIndex) onWake);

  /// Feeds one 16 kHz float-PCM frame to the detector.
  Future<void> acceptFrame(Float32List frame);

  /// Stops detection.
  Future<void> stop();

  /// Releases native resources.
  Future<void> dispose();
}

/// Identifies which side owns microphone capture for a frame-fed sink.
/// [frameFed] sinks receive frames from [FrameFedWakeWordAdapter]; [native]
/// sinks own their source inside the platform bridge and must never be handed
/// a Dart recorder as well.
enum WakeWordCaptureMode { frameFed, native }

/// Optional declaration used by adapters to enforce mutually-exclusive mic
/// ownership before opening a recorder.
abstract interface class WakeWordCaptureModeAware {
  WakeWordCaptureMode get captureMode;
}

/// Optional platform reservation used by adapters that open a Dart recorder.
/// The reservation must be held before the recorder is created.
abstract interface class WakeWordCaptureSourceReservation {
  Future<void> claimFrameFedCapture();

  Future<void> releaseFrameFedCapture();
}

/// Optional source-timestamp extension used by capture bridges. Existing
/// frame-fed sinks remain compatible with [WakeWordFrameSink].
abstract interface class TimestampedWakeWordFrameSink {
  Future<void> acceptFrameAt(Float32List frame, int captureStartUs);
}

/// Bounded metadata captured alongside a recorder frame.  It contains only
/// monotonic timestamps; PCM never crosses this seam.
final class PcmFrameMetadata {
  const PcmFrameMetadata({
    required this.captureStartUs,
    required this.chunkDeliveredUs,
    this.chunkInterArrivalUs,
  });

  final int captureStartUs;
  final int chunkDeliveredUs;
  final int? chunkInterArrivalUs;
}

/// Optional recorder-stream extension used by the private openWakeWord
/// latency audit.
abstract interface class TelemetryFrameStream {
  PcmFrameMetadata? takeFrameMetadata(Float32List frame);
}

/// Optional sink extension that consumes the bounded recorder metadata.
abstract interface class TelemetryWakeWordFrameSink {
  Future<void> acceptFrameWithTelemetry(
    Float32List frame,
    PcmFrameMetadata metadata,
  );
}

/// Optional stream extension exposing the timestamp recorded when a Float32
/// frame was created, before it waited behind another admitted frame.
abstract interface class TimestampedFrameStream {
  int? takeCaptureStartUs(Float32List frame);
}

/// Bridges a frame-fed [WakeWordFrameSink] to the controller-facing
/// [WakeWordEngine] seam. It owns the mic via the same
/// [PcmStreamFactory] the controller uses for utterance capture, subscribes
/// to the 16 kHz float-PCM frame stream, forwards each frame to the sink,
/// and relays the sink's wake callback for legacy/test frame-fed providers.
/// The canonical personal runtime uses native capture instead.
class FrameFedWakeWordAdapter
    implements WakeWordEngine, WakeWordTerminalNotifier {
  FrameFedWakeWordAdapter({
    required WakeWordFrameSink sink,
    required PcmStreamFactory pcmStreamFactory,
    this.onError,
  }) : _sink = sink,
       _pcmStreamFactory = pcmStreamFactory;

  final WakeWordFrameSink _sink;
  final PcmStreamFactory _pcmStreamFactory;

  /// Receives asynchronous frame/admission failures that cannot be returned
  /// through Stream.listen's synchronous callback. The adapter still stops
  /// and resets the sink so a discontinuous stream is never re-armed.
  final void Function(Object error, StackTrace stack)? onError;

  StreamSubscription<Float32List>? _subscription;
  bool _started = false;
  // In-flight start so stop() can await mic-open instead of racing it.
  // Without this, stop() during start() cancels a still-null subscription and
  // a later re-arm overwrites `_session`, orphaning the first live stream.
  Future<void>? _inflightStart;
  Future<void>? _teardownInFlight;
  _PcmSession? _session;
  void Function()? _terminalHandler;

  @override
  void setTerminalHandler(void Function() handler) {
    _terminalHandler = handler;
  }

  Future<void>? _inflightFrame;
  bool _frameFailure = false;
  TimestampedFrameStream? _timestampedStream;

  @override
  Future<void> start(void Function(int keywordIndex) onWake) async {
    if (_sink is WakeWordCaptureModeAware &&
        (_sink as WakeWordCaptureModeAware).captureMode !=
            WakeWordCaptureMode.frameFed) {
      throw StateError(
        'frame-fed adapter cannot open a recorder for a native capture sink',
      );
    }
    // Idempotent: the controller re-arms from the cooldown/Spotify-gating
    // paths, which can call start() while already listening. A second live
    // AudioRecord on Android fails on many OEMs.
    if (_started) return;
    _started = true;
    final startFuture = _startMic(onWake);
    _inflightStart = startFuture;
    try {
      await startFuture;
    } finally {
      _inflightStart = null;
    }
  }

  Future<void> _startMic(void Function(int keywordIndex) onWake) async {
    var sinkArmed = false;
    try {
      final previousTeardown = _teardownInFlight;
      if (previousTeardown != null) await previousTeardown;

      await _sink.start(onWake);
      sinkArmed = true;
      final stream = await _pcmStreamFactory();
      final session = _PcmSession();
      _session = session;

      _frameFailure = false;
      _timestampedStream = stream is TimestampedFrameStream
          ? stream as TimestampedFrameStream
          : null;

      StreamSubscription<Float32List>? subscription;

      void requestTerminal([Object? error, StackTrace? stack]) {
        session.terminalRequested = true;
        if (error != null && stack != null) {
          _notifyError(error, stack);
        }
        if (subscription == null) return;
        // Terminal source errors are intentionally contained at this boundary:
        // the adapter has no caller to await from a stream callback.
        unawaited(_teardownSession(session, suppressErrors: true));
      }

      subscription = stream.listen(
        (frame) => _onFrame(session, frame),
        onError: (Object error, StackTrace stack) =>
            requestTerminal(error, stack),
        onDone: requestTerminal,
      );
      session.subscription = subscription;
      _subscription = subscription;

      // A synchronous stream may complete before listen() returns. Defer
      // teardown until the subscription has been recorded so the source is
      // still canceled exactly once.
      if (session.terminalRequested) requestTerminal();
    } catch (error, stack) {
      // Roll back the eager flag: a failed start (mic denied/busy) must leave
      // the engine re-armable, not permanently dead.
      _started = false;
      final session = _session;
      if (session != null) {
        await _teardownSession(session, suppressErrors: true);
      } else if (sinkArmed) {
        try {
          await _sink.stop();
        } catch (_) {
          // Preserve the original start failure; the next start can retry.
        }
      }
      if (error is PcmCaptureUnavailableException &&
          error.reason == pcmReasonRouteNotReleased) {
        Error.throwWithStackTrace(const WakeStartNotAdmittedException(), stack);
      }
      rethrow;
    }
  }

  Future<void> _teardownSession(
    _PcmSession session, {
    required bool suppressErrors,
  }) {
    final existing = session.teardown;
    if (existing != null) return existing;

    if (identical(_session, session)) {
      _session = null;
      _subscription = null;
      _timestampedStream = null;
      _started = false;
    }

    final teardown = _releaseSession(session, suppressErrors: suppressErrors);
    session.teardown = teardown;
    _teardownInFlight = teardown;
    teardown.then<void>(
      (_) {
        _clearTeardown(teardown);
        _notifyTerminal(session);
      },
      onError: (Object _, StackTrace _) {
        _clearTeardown(teardown);
        _notifyTerminal(session);
      },
    );
    return teardown;
  }

  void _notifyTerminal(_PcmSession session) {
    if (!session.terminalRequested || session.terminalNotified) return;
    session.terminalNotified = true;
    try {
      _terminalHandler?.call();
    } catch (error) {
      debugPrint('[voice] wake terminal handler failed: $error');
    }
  }

  Future<void> _releaseSession(
    _PcmSession session, {
    required bool suppressErrors,
  }) async {
    Object? firstError;
    StackTrace? firstStackTrace;

    try {
      await session.subscription?.cancel();
    } catch (error, stackTrace) {
      firstError ??= error;
      firstStackTrace ??= stackTrace;
    }

    try {
      await _inflightFrame;
      _inflightFrame = null;
    } catch (error, stackTrace) {
      firstError ??= error;
      firstStackTrace ??= stackTrace;
    }

    try {
      await _sink.stop();
    } catch (error, stackTrace) {
      firstError ??= error;
      firstStackTrace ??= stackTrace;
    }

    final error = firstError;
    final stackTrace = firstStackTrace;
    if (error != null && stackTrace != null && !suppressErrors) {
      Error.throwWithStackTrace(error, stackTrace);
    }
  }

  void _clearTeardown(Future<void> teardown) {
    if (identical(_teardownInFlight, teardown)) _teardownInFlight = null;
  }

  /// A recorder stream does not await an async onData callback. Pause it
  /// around each native admission so at most one frame is in the Dart
  /// crossing; native may still use its own bounded FIFO for direct callers.
  /// Every returned Future is consumed here, preventing unhandled async
  /// errors when native reports backpressure or inference failure.
  void _onFrame(_PcmSession session, Float32List frame) {
    if (!identical(_session, session) || _frameFailure || !_started) return;
    if (_inflightFrame != null) {
      _handleFrameError(
        session,
        const WakeWordException('wake-word frame admission overlapped'),
        StackTrace.current,
      );
      return;
    }
    final subscription = _subscription;
    final frameMetadata = _timestampedStream is TelemetryFrameStream
        ? (_timestampedStream! as TelemetryFrameStream).takeFrameMetadata(frame)
        : null;
    final sourceTimestamp =
        frameMetadata?.captureStartUs ??
        _timestampedStream?.takeCaptureStartUs(frame);
    subscription?.pause();
    final work = _deliverFrame(
      session,
      frame,
      subscription,
      sourceTimestamp,
      frameMetadata,
    );
    _inflightFrame = work;
    unawaited(work);
  }

  Future<void> _deliverFrame(
    _PcmSession session,
    Float32List frame,
    StreamSubscription<Float32List>? subscription,
    int? sourceTimestamp,
    PcmFrameMetadata? frameMetadata,
  ) async {
    try {
      if (_sink is TelemetryWakeWordFrameSink && frameMetadata != null) {
        await (_sink as TelemetryWakeWordFrameSink).acceptFrameWithTelemetry(
          frame,
          frameMetadata,
        );
      } else if (_sink is TimestampedWakeWordFrameSink &&
          sourceTimestamp != null) {
        await (_sink as TimestampedWakeWordFrameSink).acceptFrameAt(
          frame,
          sourceTimestamp,
        );
      } else {
        await _sink.acceptFrame(frame);
      }
    } on Object catch (error, stack) {
      _handleFrameError(session, error, stack);
    } finally {
      _inflightFrame = null;
      if (identical(_session, session) && _started && !_frameFailure) {
        subscription?.resume();
      }
    }
  }

  void _handleFrameError(_PcmSession session, Object error, StackTrace stack) {
    if (_frameFailure) return;
    _frameFailure = true;
    _notifyError(error, stack);
    session.terminalRequested = true;
    // The terminal notifier runs only after cancellation, pending frame
    // delivery, and sink teardown have all completed.
    unawaited(_teardownSession(session, suppressErrors: true));
  }

  void _notifyError(Object error, StackTrace stack) {
    try {
      onError?.call(error, stack);
    } on Object {
      // Error reporting must not turn a handled native failure into an
      // unhandled Future from the recorder callback.
    }
  }

  @override
  Future<void> stop() async {
    // Await any in-flight start before tearing down so stop() never cancels a
    // still-null subscription while start() is mid-open (which would orphan a
    // second, live stream on the next re-arm).
    final inflight = _inflightStart;
    if (inflight != null) {
      try {
        await inflight;
      } on Exception {
        // A failed in-flight start already rolled back `_started`; nothing
        // here to tear down.
      }
    }
    final terminalTeardown = _teardownInFlight;
    if (terminalTeardown != null) {
      await terminalTeardown;
      return;
    }

    final session = _session;
    if (!_started || session == null) return;
    // Fully await recorder teardown (subscription cancel → stop → dispose,
    // pcm_recorder.dart onCancel) so the mic is released BEFORE the
    // controller opens its capture stream — two live AudioRecord instances
    // on Android fail on many OEMs.
    await _teardownSession(session, suppressErrors: false);
  }

  @override
  Future<void> dispose() async {
    _terminalHandler = null;
    await stop();
    await _sink.dispose();
  }
}

final class _PcmSession {
  StreamSubscription<Float32List>? subscription;
  Future<void>? teardown;
  var terminalRequested = false;
  var terminalNotified = false;
}

/// sherpa-onnx KWS stream seam. Abstracts the native
/// [sherpa.OnlineStream] so tests can fake the recognizer without touching
/// native libraries. [SherpaKwsStream] wraps [sherpa.OnlineStream].
abstract interface class KwsStream {
  /// Appends one 16 kHz float-PCM frame to the stream.
  void acceptWaveform(Float32List frame);

  /// Releases the native stream.
  void free();
}

/// sherpa-onnx KWS recognizer seam. Abstracts the native
/// [sherpa.KeywordSpotter] so tests can fake the recognizer. The Sherpa
/// implementation wraps [sherpa.KeywordSpotter].
abstract interface class KwsSpotter {
  /// Creates a fresh detection stream.
  KwsStream createStream();

  /// True when [stream] has enough audio for another decode step.
  bool isReady(KwsStream stream);

  /// Decodes one incremental step for [stream].
  void decode(KwsStream stream);

  /// Returns the current keyword result for [stream] ('' when none).
  String getResult(KwsStream stream);

  /// Resets the internal state for [stream] after a detection.
  void reset(KwsStream stream);

  /// Releases the native spotter.
  void free();
}

/// Sherpa [KwsSpotter] implementation over [sherpa.KeywordSpotter].
class SherpaKwsSpotter implements KwsSpotter {
  SherpaKwsSpotter(this._spotter);

  final sherpa.KeywordSpotter _spotter;

  @override
  KwsStream createStream() => _SherpaKwsStream(_spotter.createStream());

  @override
  bool isReady(KwsStream stream) =>
      _spotter.isReady((stream as _SherpaKwsStream)._stream);

  @override
  void decode(KwsStream stream) =>
      _spotter.decode((stream as _SherpaKwsStream)._stream);

  @override
  String getResult(KwsStream stream) =>
      _spotter.getResult((stream as _SherpaKwsStream)._stream).keyword;

  @override
  void reset(KwsStream stream) =>
      _spotter.reset((stream as _SherpaKwsStream)._stream);

  @override
  void free() => _spotter.free();
}

class _SherpaKwsStream implements KwsStream {
  _SherpaKwsStream(this._stream);

  final sherpa.OnlineStream _stream;

  @override
  void acceptWaveform(Float32List frame) => _stream.acceptWaveform(
    samples: frame,
    sampleRate: AppConfig.voiceSampleRate,
  );

  @override
  void free() => _stream.free();
}

/// sherpa-onnx KWS wake-word engine — frame-fed, English-only.
/// Detects the configured English wake phrase
/// ([AppConfig.sherpaKwsKeywords]) via the zh-en 3M zipformer transducer; the
/// model does not trigger on Polish pronunciations, so the wake word is
/// English-only (Polish still works via tap-to-talk + bilingual STT/parser).
/// Retained only for legacy/test frame-fed coverage; the canonical factory does
/// not construct it.
///
/// The chunk size (160 ms) is baked into the model files, not a runtime knob.
class SherpaKwsWakeWord implements WakeWordFrameSink {
  /// Public so legacy tests can inject a fake [KwsSpotter]; [create] builds
  /// the legacy implementation.
  SherpaKwsWakeWord(this._spotter);

  final KwsSpotter _spotter;
  KwsStream? _stream;
  void Function(int keywordIndex)? _onWake;

  /// Builds the legacy engine from bundled model assets. [spotterFactory] is
  /// injectable so tests never touch native libraries; [create] builds a
  /// [SherpaKwsSpotter] over the extracted chunk-8 model files. Missing
  /// assets are converted to [WakeWordException] (rootBundle throws
  /// FlutterError — an Error — for absent assets).
  static Future<SherpaKwsWakeWord> create({
    String modelAssetDir = AppConfig.sherpaKwsModelAssetDir,
    String keywords = AppConfig.sherpaKwsKeywords,
    KwsSpotterFactory? spotterFactory,
  }) async {
    if (keywords.isEmpty) {
      throw const WakeWordException(
        'sherpa KWS keywords are not configured (SHERPA_KWS_KEYWORDS)',
      );
    }
    final KwsSpotter spotter;
    try {
      final dir = await AssetExtractor.extractDir(modelAssetDir, const <String>[
        AppConfig.sherpaKwsEncoderFile,
        AppConfig.sherpaKwsDecoderFile,
        AppConfig.sherpaKwsJoinerFile,
        AppConfig.sherpaKwsTokensFile,
      ]);
      final config = sherpa.KeywordSpotterConfig(
        model: sherpa.OnlineModelConfig(
          transducer: sherpa.OnlineTransducerModelConfig(
            encoder: p.join(dir, AppConfig.sherpaKwsEncoderFile),
            decoder: p.join(dir, AppConfig.sherpaKwsDecoderFile),
            joiner: p.join(dir, AppConfig.sherpaKwsJoinerFile),
          ),
          tokens: p.join(dir, AppConfig.sherpaKwsTokensFile),
          numThreads: AppConfig.sherpaKwsNumThreads,
          provider: AppConfig.sherpaOnnxProvider,
          debug: false,
        ),
        keywordsBuf: keywords,
        // The native layer reads keywordsBuf only when keywordsBufSize > 0;
        // with size 0 it treats the buffer as empty and errors
        // ("provide either a keywords-file or the keywords-buf"). Size is the
        // UTF-8 byte length of the keywords string.
        keywordsBufSize: utf8.encode(keywords).length,
        keywordsScore: AppConfig.sherpaKwsKeywordsScore,
        keywordsThreshold: AppConfig.sherpaKwsKeywordsThreshold,
      );
      spotter =
          spotterFactory?.call(config) ??
          SherpaKwsSpotter(sherpa.KeywordSpotter(config));
    } on FlutterError catch (e) {
      throw WakeWordException('sherpa KWS model asset missing: ${e.message}');
    } on Exception catch (e) {
      throw WakeWordException('sherpa KWS load failed: $e');
    }
    return SherpaKwsWakeWord(spotter);
  }

  @override
  Future<void> start(void Function(int keywordIndex) onWake) async {
    _onWake = onWake;
    _stream = _spotter.createStream();
  }

  @override
  Future<void> acceptFrame(Float32List frame) async {
    // Runs the decode loop synchronously on the caller's isolate. For the
    // tiny 3M model this is a few ms per frame, so it is acceptable on the
    // main isolate (matching the existing main-isolate pattern). A heavier
    // model could cause jank here — move the decode to a background isolate
    // if that ever becomes a problem.
    final stream = _stream;
    if (stream == null) return;
    stream.acceptWaveform(frame);
    while (_spotter.isReady(stream)) {
      _spotter.decode(stream);
      final keyword = _spotter.getResult(stream);
      if (keyword.isNotEmpty) {
        // Reset the stream right after a detection so the next keyword can
        // fire (sherpa-onnx KWS contract).
        _spotter.reset(stream);
        _onWake?.call(AppConfig.sherpaKwsKeywordIndex);
      }
    }
  }

  @override
  Future<void> stop() async {
    _onWake = null;
    _stream?.free();
    _stream = null;
  }

  @override
  Future<void> dispose() async {
    await stop();
    _spotter.free();
  }
}

/// Factory typedef for [SherpaKwsWakeWord.create]'s injectable recognizer
/// builder (tests fake the spotter without native libraries).
typedef KwsSpotterFactory = KwsSpotter Function(
  sherpa.KeywordSpotterConfig config,
);
