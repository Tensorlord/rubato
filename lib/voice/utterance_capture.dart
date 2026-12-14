import 'dart:async';
import 'dart:typed_data';

import 'utterance_buffer.dart';
import 'vad.dart';
import 'voice_run_guard.dart';

/// Produces a fresh 16 kHz mono float-PCM frame stream (the `record`
/// package in production, `Stream.fromIterable` in tests).
typedef PcmStreamFactory = Future<Stream<Float32List>> Function();

/// The open capture source of one utterance. Frames are consumed only once
/// [collect] subscribes; the session can be aborted and released from outside,
/// ahead of the next frame, even before that point.
///
/// Only the spoken-clarification answer capture uses it: the voice activity
/// verdicts and the utterance rules are the selected backend's, the caller only
/// chooses the buffer limits. The command capture (`VoiceController._runCommand`)
/// has its own loop on purpose: it needs the capture summary, the verified-frame
/// notification, the end cause, the same-turn cancellation and an utterance
/// finished at a normal stream end, none of which an answer capture has.
class UtteranceCaptureSession {
  UtteranceCaptureSession(
    this._source, {
    UtteranceBuffer? buffer,
    this.keepListeningAfterDiscard = false,
    this.onFirstFrame,
    this.onBurstDropped,
  }) : _buffer = buffer ?? UtteranceBuffer();

  final Stream<Float32List> _source;
  final UtteranceBuffer _buffer;

  /// When false (the command capture) a burst that is too short ends the
  /// session with no utterance; when true it is dropped and listening goes on
  /// until the source ends or the caller stops waiting.
  final bool keepListeningAfterDiscard;

  /// Called once, when the first frame of the source arrives.
  final void Function()? onFirstFrame;

  /// Called when a burst of speech ended too short to be an utterance and was
  /// dropped (only meaningful with [keepListeningAfterDiscard]).
  final void Function()? onBurstDropped;

  StreamSubscription<Float32List>? _subscription;
  final Completer<Float32List?> _done = Completer<Float32List?>();
  late final VadEngine _vad;
  VoiceRunRetired? _aborted;
  var _collecting = false;
  var _firstFrameSeen = false;
  var _speechInProgress = false;

  /// True while a burst of speech that may become the utterance is going on:
  /// from its first speech frame until the utterance is emitted or the burst
  /// is dropped as too short.
  bool get speechInProgress => _speechInProgress;

  /// Completes with the utterance samples, null when it was discarded or the
  /// source ended, or throws [VoiceRunRetired] once aborted.
  Future<Float32List?> collect(VadEngine vad) {
    final aborted = _aborted;
    if (aborted != null) throw aborted;
    _vad = vad;
    _collecting = true;
    _subscription = _source.listen(
      _onFrame,
      onError: _onError,
      onDone: _onDone,
    );
    return _done.future;
  }

  void _onFrame(Float32List frame) {
    if (_done.isCompleted) return;
    if (!_firstFrameSeen) {
      _firstFrameSeen = true;
      onFirstFrame?.call();
    }
    final speech = _vad.isSpeech(frame);
    if (speech) _speechInProgress = true;
    final result = _buffer.addFrame(frame, isSpeech: speech);
    switch (result) {
      case UtteranceOngoing():
        break;
      case UtteranceComplete(:final samples):
        _done.complete(samples);
      case UtteranceDiscarded():
        _speechInProgress = false;
        if (!keepListeningAfterDiscard) _done.complete(null);
        onBurstDropped?.call();
    }
  }

  void _onError(Object error, StackTrace stack) {
    if (!_done.isCompleted) _done.completeError(error, stack);
  }

  void _onDone() {
    if (!_done.isCompleted) _done.complete(null);
  }

  /// Makes [collect] fail with [reason] (now, or when it is called).
  void abort(VoiceRunRetired reason) {
    _aborted ??= reason;
    if (_collecting && !_done.isCompleted) _done.completeError(reason);
  }

  /// Releases the source and waits for it. A source that was never listened
  /// to is opened and cancelled once so the producer can release its
  /// resources.
  Future<void> close() => (_subscription ??= _source.listen(null)).cancel();
}
