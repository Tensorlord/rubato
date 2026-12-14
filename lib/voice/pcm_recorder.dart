import 'dart:async';
import 'dart:typed_data';

import 'package:record/record.dart';

import '../core/config.dart';
import 'voice_controller.dart';
import 'voice_clock.dart';
import 'wake_word.dart';

/// Production [PcmStreamFactory]: 16 kHz PCM16 mono from the `record`
/// package, reframed into exact [AppConfig.voiceFrameLength]-sample frames
/// (512 samples = 32 ms — VAD frame size; chunk boundaries from
/// the platform are arbitrary, so bytes accumulate until a full frame).
class RecordPcmStreamFactory {
  const RecordPcmStreamFactory();

  /// One 512-sample mono PCM16 frame.  Android's record plugin accepts this
  /// as a byte count, but some devices reject values below their native
  /// minimum; [call] retries with the plugin's platform-derived default.
  static const preferredStreamBufferSize = AppConfig.voiceFrameLength * 2;

  static const preferredConfig = RecordConfig(
    encoder: AudioEncoder.pcm16bits,
    sampleRate: AppConfig.voiceSampleRate,
    numChannels: 1,
    audioInterruption: AudioInterruptionMode.none,
    streamBufferSize: preferredStreamBufferSize,
    // Wake capture always uses the physical microphone. Bluetooth route
    // selection belongs to the headset command capture, while audio focus
    // must remain uninvolved so Spotify route changes cannot pause capture.
    androidConfig: AndroidRecordConfig(
      audioSource: AndroidAudioSource.mic,
      manageBluetooth: false,
    ),
  );

  static const fallbackConfig = RecordConfig(
    encoder: AudioEncoder.pcm16bits,
    sampleRate: AppConfig.voiceSampleRate,
    numChannels: 1,
    audioInterruption: AudioInterruptionMode.none,
    androidConfig: AndroidRecordConfig(
      audioSource: AndroidAudioSource.mic,
      manageBluetooth: false,
    ),
  );

  Future<Stream<Float32List>> call() async {
    var recorder = AudioRecorder();
    late final Stream<Uint8List> byteStream;
    try {
      byteStream = await recorder.startStream(preferredConfig);
    } catch (_) {
      // record_android passes streamBufferSize directly to AudioRecord.  A
      // failed preferred construction is therefore the platform's signal
      // that its minimum is larger; let the plugin calculate that minimum
      // rather than guessing a device-specific value.
      try {
        await recorder.dispose();
      } catch (_) {
        // Preserve the fallback attempt even if the failed recorder is already
        // partially torn down.
      }
      recorder = AudioRecorder();
      byteStream = await recorder.startStream(fallbackConfig);
    }

    return PcmFrameStreamBridge(
      byteStream: byteStream,
      onPause: recorder.pause,
      onResume: recorder.resume,
      onCancel: () async {
        await recorder.stop();
        await recorder.dispose();
      },
    ).stream;
  }

  static Float32List _toFloatFrame(Uint8List bytes, int offset) {
    final frame = Float32List(AppConfig.voiceFrameLength);
    final data = ByteData.sublistView(
      bytes,
      offset,
      offset + AppConfig.voiceFrameLength * 2,
    );
    for (var i = 0; i < AppConfig.voiceFrameLength; i++) {
      frame[i] = data.getInt16(i * 2, Endian.little) / 32768.0;
    }
    return frame;
  }
}

/// Converts arbitrary PCM16 byte chunks into bounded 512-sample frames and
/// propagates downstream pause/resume to both the recorder byte subscription
/// and the production recorder. The wake adapter uses that signal as its
/// admission demand; the recorder-side control is required because a paused
/// EventChannel subscription alone does not stop platform posts.
class PcmFrameStreamBridge {
  // Private fields keep the source stream/cancel hook implementation details
  // out of the public constructor API.
  // ignore: prefer_initializing_formals
  PcmFrameStreamBridge({
    required Stream<Uint8List> byteStream,
    Future<void> Function()? onPause,
    Future<void> Function()? onResume,
    void Function(Object error, StackTrace stack)? onError,
    required Future<void> Function() onCancel,
  }) : _byteStream = byteStream, // ignore: prefer_initializing_formals
       _onPause = onPause, // ignore: prefer_initializing_formals
       _onResume = onResume, // ignore: prefer_initializing_formals
       _onError = onError, // ignore: prefer_initializing_formals
       _onCancel = onCancel; // ignore: prefer_initializing_formals

  final Stream<Uint8List> _byteStream;
  final Future<void> Function()? _onPause;
  final Future<void> Function()? _onResume;
  final void Function(Object error, StackTrace stack)? _onError;
  final Future<void> Function() _onCancel;

  Stream<Float32List> get stream {
    late StreamController<Float32List> controller;
    StreamSubscription<Uint8List>? subscription;
    final pending = BytesBuilder(copy: false);
    final origins = _PcmByteOriginBuffer();
    final metadata = <Float32List, PcmFrameMetadata>{};
    int? previousChunkDeliveredUs;
    var downstreamPaused = false;
    var flushing = false;
    var cancelled = false;
    var sourcePaused = false;
    Future<void>? sourcePauseInFlight;
    Future<void>? sourceResumeInFlight;
    Future<void>? teardownInFlight;
    var controlFailed = false;
    late void Function() flushAvailable;
    const frameBytes = AppConfig.voiceFrameLength * 2;
    const maxBufferedBytes = frameBytes * 8;
    const maxTimestampEntries = 8;

    Future<void> awaitControl(Future<void>? operation) async {
      if (operation == null) return;
      try {
        await operation;
      } catch (_) {
        // The operation already reported through failControl. Teardown must
        // continue through the remaining lifecycle steps.
      }
    }

    Future<void> teardown() => teardownInFlight ??= () async {
      cancelled = true;
      try {
        try {
          await subscription?.cancel();
        } catch (_) {
          // Continue teardown if the source subscription itself failed.
        }
        if (!controlFailed) {
          await awaitControl(sourcePauseInFlight);
          await awaitControl(sourceResumeInFlight);
        }
      } finally {
        origins.clear();
        pending.clear();
        metadata.clear();
        // Recorder stop/dispose is mandatory even when pause/resume or
        // subscription cancellation failed.
        await _onCancel();
      }
    }();

    void failControl(Object error, StackTrace stack) {
      if (cancelled) return;
      controlFailed = true;
      try {
        _onError?.call(error, stack);
      } catch (_) {
        // Error reporting must not prevent teardown.
      }
      controller.addError(error, stack);
      // The output subscription is paused, so cancelling the input alone
      // would never invoke this bridge's onCancel. Start teardown directly;
      // the control Future is allowed to finish and is consumed below.
      scheduleMicrotask(() {
        unawaited(teardown().catchError((Object _, StackTrace _) {}));
      });
    }

    controller = StreamController<Float32List>(
      sync: true,
      onListen: () {
        subscription = _byteStream.listen(
          (chunk) {
            final chunkDeliveredUs = VoiceClock.nowUs();
            final chunkInterArrivalUs = previousChunkDeliveredUs == null
                ? null
                : chunkDeliveredUs - previousChunkDeliveredUs!;
            previousChunkDeliveredUs = chunkDeliveredUs;
            if (pending.length + chunk.length > maxBufferedBytes) {
              controller.addError(
                StateError('PCM frame admission buffer is full'),
              );
              unawaited(subscription?.cancel());
              return;
            }
            pending.add(chunk);
            origins.append(
              chunk.length,
              PcmFrameMetadata(
                captureStartUs: chunkDeliveredUs,
                chunkDeliveredUs: chunkDeliveredUs,
                chunkInterArrivalUs: chunkInterArrivalUs,
              ),
            );
            flushAvailable();
          },
          onError: controller.addError,
          onDone: controller.close,
        );
      },
      onPause: () {
        downstreamPaused = true;
        if (!sourcePaused) {
          sourcePaused = true;
          sourcePauseInFlight = Future<void>(() async {
            try {
              await _onPause?.call();
            } catch (error, stack) {
              failControl(error, stack);
              rethrow;
            } finally {
              sourcePauseInFlight = null;
            }
          });
          // A pause failure must be observed even if no consumer resumes the
          // stream; otherwise it becomes an unhandled asynchronous error.
          unawaited(awaitControl(sourcePauseInFlight));
        }
        // Stop AudioRecord before pausing the Dart subscription. The
        // EventChannel can continue posting while a subscription is paused;
        // the recorder's explicit pause is the producer-side bound.
        subscription?.pause();
      },
      onResume: () {
        downstreamPaused = false;
        final pause = sourcePauseInFlight;
        final resume = () async {
          try {
            await pause;
            if (cancelled || downstreamPaused) return;
            await _onResume?.call();
            sourcePaused = false;
            if (cancelled || downstreamPaused) return;
            // Resume the retained source remainder only after the production
            // recorder has resumed. A delivered frame may pause us again.
            flushAvailable();
            if (!downstreamPaused) subscription?.resume();
          } catch (error, stack) {
            failControl(error, stack);
          } finally {
            sourceResumeInFlight = null;
          }
        }();
        sourceResumeInFlight = resume;
        unawaited(resume);
      },
      onCancel: () async {
        await teardown();
      },
    );

    flushAvailable = () {
      if (flushing) return;
      flushing = true;
      try {
        while (!downstreamPaused && pending.length >= frameBytes) {
          final bytes = pending.takeBytes();
          final frame = RecordPcmStreamFactory._toFloatFrame(bytes, 0);
          if (metadata.length == maxTimestampEntries) {
            metadata.remove(metadata.keys.first);
          }
          final frameMetadata = origins.take(frameBytes);
          metadata[frame] = frameMetadata;
          controller.add(frame);
          final remainder = bytes.length - frameBytes;
          if (remainder > 0) {
            pending.add(Uint8List.sublistView(bytes, frameBytes));
          }
        }
      } finally {
        flushing = false;
      }
    };

    return TimestampedPcmStream(controller.stream, metadata);
  }
}

class _PcmByteOriginBuffer {
  final _chunks = <_PcmByteOrigin>[];
  var _bytes = 0;

  void append(int byteCount, PcmFrameMetadata metadata) {
    if (byteCount == 0) return;
    _chunks.add(_PcmByteOrigin(byteCount, metadata));
    _bytes += byteCount;
  }

  PcmFrameMetadata take(int byteCount) {
    if (byteCount <= 0 || _bytes < byteCount) {
      throw StateError('PCM origin buffer is shorter than the frame');
    }
    final first = _chunks.first;
    var remaining = byteCount;
    while (remaining > 0) {
      final chunk = _chunks.first;
      final consumed = remaining < chunk.byteCount
          ? remaining
          : chunk.byteCount;
      remaining -= consumed;
      _bytes -= consumed;
      _chunks.removeAt(0);
      if (consumed < chunk.byteCount) {
        _chunks.insert(
          0,
          _PcmByteOrigin(
            chunk.byteCount - consumed,
            PcmFrameMetadata(
              captureStartUs:
                  chunk.metadata.captureStartUs + _bytesToUs(consumed),
              chunkDeliveredUs: chunk.metadata.chunkDeliveredUs,
              chunkInterArrivalUs: chunk.metadata.chunkInterArrivalUs,
            ),
          ),
        );
      }
    }
    return PcmFrameMetadata(
      captureStartUs: first.metadata.captureStartUs,
      chunkDeliveredUs: first.metadata.chunkDeliveredUs,
      chunkInterArrivalUs: first.metadata.chunkInterArrivalUs,
    );
  }

  void clear() {
    _chunks.clear();
    _bytes = 0;
  }

  static int _bytesToUs(int bytes) => bytes * 1_000_000 ~/ 32_000;
}

class _PcmByteOrigin {
  const _PcmByteOrigin(this.byteCount, this.metadata);

  final int byteCount;
  final PcmFrameMetadata metadata;
}

/// A normal Float32 stream with a bounded identity map for source timestamps.
/// The adapter removes each timestamp at admission, so this map cannot grow
/// beyond the bridge's eight-frame retained-byte bound.
class TimestampedPcmStream extends Stream<Float32List>
    implements TimestampedFrameStream, TelemetryFrameStream {
  TimestampedPcmStream(this._source, this._metadata);

  final Stream<Float32List> _source;
  final Map<Float32List, PcmFrameMetadata> _metadata;

  @override
  int? takeCaptureStartUs(Float32List frame) =>
      _metadata.remove(frame)?.captureStartUs;

  @override
  PcmFrameMetadata? takeFrameMetadata(Float32List frame) =>
      _metadata.remove(frame);

  @override
  StreamSubscription<Float32List> listen(
    void Function(Float32List)? onData, {
    Function? onError,
    void Function()? onDone,
    bool? cancelOnError,
  }) => _source.listen(
    onData,
    onError: onError,
    onDone: () {
      _metadata.clear();
      onDone?.call();
    },
    cancelOnError: cancelOnError,
  );
}
