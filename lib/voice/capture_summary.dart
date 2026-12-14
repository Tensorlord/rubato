import 'dart:math' as math;
import 'dart:typed_data';

import '../core/config.dart';
import 'utterance_buffer.dart';

/// What ended one command capture, as the closed token the log line prints.
enum CaptureEndCause {
  /// Speech followed by the trailing-silence tail; the utterance went to STT.
  tail('tail'),

  /// The tail was reached with too little speech; nothing went to STT.
  discard('discard'),

  /// Dart's own utterance cap fired before the stream ended.
  dartCap('dart_cap'),

  /// The stream ended normally (the native utterance cap, for a headset
  /// command) before Dart's rules decided.
  streamEnd('stream_end'),

  /// The command was cancelled while capturing.
  cancelled('cancelled'),

  /// The capture failed (stream error, VAD failure).
  error('error');

  const CaptureEndCause(this.token);

  final String token;

  /// The cause that [reason] and the buffer's verdict (complete or
  /// discarded) amount to.
  static CaptureEndCause of(
    UtteranceEndReason reason, {
    required bool complete,
  }) => switch (reason) {
    UtteranceEndReason.tail => complete ? tail : discard,
    UtteranceEndReason.hardCap => dartCap,
    UtteranceEndReason.streamEnd => streamEnd,
  };
}

/// Which microphone the capture read, as the closed token the log line prints.
enum CaptureRouteLabel {
  sco('sco'),
  builtIn('built_in'),
  fallback('fallback');

  const CaptureRouteLabel(this.token);

  final String token;
}

/// Numbers of one command capture, gathered over the frames Dart received:
/// what the VAD said and how loud the audio was. It keeps counts and levels
/// only, never audio and never a transcript, so its line can go to logcat.
///
/// Counts are in frames (one frame is 32 ms). Frame indices are 0-based.
class CaptureSummary {
  /// The level printed for silence, and the floor of every level: below the
  /// quietest non-zero 16-bit sample (about -90 dBFS) so that an all-zero
  /// capture is distinguishable from a very quiet one.
  static const int levelFloorDbfs = -100;

  var _frames = 0;
  var _speechFrames = 0;
  var _firstSpeech = -1;
  var _lastSpeech = -1;
  var _silenceRun = 0;
  var _maxSilenceRun = 0;
  var _samples = 0;
  var _peak = 0.0;
  var _sumSquares = 0.0;

  /// Frames received when the ready cue arrived; null while no cue was given.
  int? _cueFrame;

  static const int _frameMs =
      AppConfig.voiceFrameLength * 1000 ~/ AppConfig.voiceSampleRate;

  /// The headset ready cue arrived: the frames received so far are the audio
  /// that preceded it. Only the first cue of a capture counts.
  void noteCue() {
    _cueFrame ??= _frames;
  }

  /// Adds the next received frame with the VAD's verdict for it.
  void add(Float32List frame, {required bool isSpeech}) {
    final index = _frames++;
    if (isSpeech) {
      _speechFrames++;
      if (_firstSpeech < 0) _firstSpeech = index;
      _lastSpeech = index;
      _silenceRun = 0;
    } else if (_firstSpeech >= 0) {
      // Only silence after speech counts: that is what the tail rule watches.
      _silenceRun++;
      if (_silenceRun > _maxSilenceRun) _maxSilenceRun = _silenceRun;
    }
    for (final sample in frame) {
      final magnitude = sample.abs();
      if (magnitude > _peak) _peak = magnitude;
      _sumSquares += sample * sample;
    }
    _samples += frame.length;
  }

  /// The closed-format capture-end line (without the `[voice] ` prefix):
  /// fixed tokens and integers only. `first_speech` and `last_speech` are -1
  /// when no frame was speech; `max_silence_run` is the longest run of
  /// non-speech frames after the first speech frame; levels are rounded dBFS.
  /// `ms_cue_to_first_speech` is the time from the ready cue to the first
  /// speech frame, in whole frames of 32 ms (0 when speech began no later than
  /// the cue, the user did not wait for it), and -1 when no cue was given or
  /// no frame was speech.
  String line({
    required CaptureEndCause cause,
    required CaptureRouteLabel route,
  }) =>
      'capture end cause=${cause.token} route=${route.token} '
      'frames=$_frames speech_frames=$_speechFrames '
      'first_speech=$_firstSpeech last_speech=$_lastSpeech '
      'max_silence_run=$_maxSilenceRun '
      'peak_dbfs=${_dbfs(_peak)} '
      'rms_dbfs=${_dbfs(_samples == 0 ? 0.0 : math.sqrt(_sumSquares / _samples))} '
      'ms_cue_to_first_speech=$_cueToFirstSpeechMs';

  int get _cueToFirstSpeechMs {
    final cue = _cueFrame;
    if (cue == null || _firstSpeech < 0) return -1;
    return math.max(0, _firstSpeech - cue) * _frameMs;
  }

  static int _dbfs(double amplitude) {
    if (amplitude <= 0) return levelFloorDbfs;
    final level = (20 * math.log(amplitude) / math.ln10).round();
    return math.max(levelFloorDbfs, math.min(0, level));
  }
}
