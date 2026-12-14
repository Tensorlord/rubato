import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

abstract interface class VoiceFeedback {
  Future<void> speak(String text);

  Future<void> cancel();

  /// Starts best-effort playback and returns without waiting for the cue.
  void playCaptureReady();

  /// Starts best-effort playback and returns without waiting for the cue.
  void playOutcome();

  /// Starts ducking other apps' playback (transient may-duck audio focus)
  /// and returns without waiting, so it never delays a capture. Held from
  /// before the capture-ready cue to the end of a capture, and for the
  /// spoken question and the answer capture of a clarification; the caller
  /// ends it with [restorePlayback] on every path. Best effort: a failure is
  /// reported and changes no outcome. Calling it again while ducking is a
  /// no-op.
  void duckPlayback();

  /// Ends the ducking started by [duckPlayback]; a no-op when none is held.
  void restorePlayback();
}

typedef CueFailureReporter = void Function(String cue, Object error);

class MethodChannelVoiceFeedback implements VoiceFeedback {
  MethodChannelVoiceFeedback({
    this._channel = const MethodChannel('rubato/voice_feedback'),
    CueFailureReporter? onCueFailure,
  }) : _onCueFailure = onCueFailure ?? _reportCueFailure;

  final MethodChannel _channel;
  final CueFailureReporter _onCueFailure;

  @override
  Future<void> speak(String text) =>
      _channel.invokeMethod<void>('speak', {'text': text});

  @override
  Future<void> cancel() => _channel.invokeMethod<void>('cancel');

  @override
  void playCaptureReady() => _playCue('playCaptureReady', 'capture-ready');

  @override
  void playOutcome() => _playCue('playOutcome', 'outcome');

  @override
  void duckPlayback() {
    unawaited(
      _invokeBestEffort(
        'duckPlayback',
        'duck-playback',
        'Playback ducking unavailable',
      ),
    );
  }

  @override
  void restorePlayback() {
    unawaited(_invokeBestEffort('restorePlayback', 'restore-playback', null));
  }

  void _playCue(String method, String cue) {
    unawaited(
      _invokeBestEffort(method, cue, 'Cue playback unavailable'),
    );
  }

  /// Invokes [method] without blocking the caller. When [unavailableMessage]
  /// is set the platform must answer `true`; any other answer, and any error,
  /// is reported under [name].
  Future<void> _invokeBestEffort(
    String method,
    String name,
    String? unavailableMessage,
  ) async {
    try {
      final accepted = await _channel.invokeMethod<bool>(method);
      if (unavailableMessage != null && accepted != true) {
        _reportCueFailureSafely(name, StateError(unavailableMessage));
      }
    } catch (error) {
      _reportCueFailureSafely(name, error);
    }
  }

  void _reportCueFailureSafely(String cue, Object error) {
    try {
      _onCueFailure(cue, error);
    } catch (reportingError) {
      debugPrint('Voice feedback cue reporter failed ($cue): $reportingError');
    }
  }

  static void _reportCueFailure(String cue, Object error) {
    debugPrint('Voice feedback cue failed ($cue): $error');
  }
}

/// Deterministic port fake shared by voice pipeline tests.
class FakeVoiceFeedback implements VoiceFeedback {
  final List<String> spokenText = [];
  int cancelCount = 0;
  int captureReadyCount = 0;
  int outcomeCount = 0;
  int duckCount = 0;
  int restoreCount = 0;
  bool playbackDucked = false;
  Object? speakFailure;

  @override
  Future<void> speak(String text) async {
    spokenText.add(text);
    final failure = speakFailure;
    if (failure != null) throw failure;
  }

  @override
  Future<void> cancel() async {
    cancelCount++;
  }

  @override
  void playCaptureReady() {
    captureReadyCount++;
  }

  @override
  void playOutcome() {
    outcomeCount++;
  }

  @override
  void duckPlayback() {
    duckCount++;
    playbackDucked = true;
  }

  @override
  void restorePlayback() {
    restoreCount++;
    playbackDucked = false;
  }
}
