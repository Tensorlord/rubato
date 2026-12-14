import 'dart:async';

import 'package:flutter/foundation.dart';

import 'agent_policy.dart';
import 'stt_engine.dart';
import 'utterance_buffer.dart';
import 'utterance_capture.dart';
import 'vad.dart';
import 'voice_feedback.dart';
import 'voice_run_guard.dart';
import 'voice_tool_registry.dart';

/// The spoken clarification dialogue: the
/// `ask_user` tool speaks a question, listens for the answer without a wake
/// word and hands the answer text back to the agent as untrusted text.
///
/// It composes the existing capabilities and owns no audio code of its own:
/// speech and cues are the [VoiceFeedback] port, the answer capture is the
/// selected backend's VAD and speech-to-text path ([UtteranceCaptureSession],
/// [SttEngine]), and the run fence is the [VoiceRunGuard].

/// One entry of the dialogue as the presentation shows it. Questions and
/// answers are separate items; the presentation never merges them.
sealed class DialogueItem {
  const DialogueItem(this.text);

  /// The question as the agent wrote it, or the answer as recognised.
  final String text;
}

/// A question of the agent. [spoken] is false when the speech failed and the
/// question is shown instead (typed outcome `question_not_delivered`).
final class DialogueQuestionItem extends DialogueItem {
  const DialogueQuestionItem(super.text, {required this.spoken});

  final bool spoken;
}

/// The user's answer; untrusted recognised text.
final class DialogueAnswerItem extends DialogueItem {
  const DialogueAnswerItem(super.text);
}

/// Receives the dialogue items of a run, in order.
abstract interface class DialogueItemSink {
  void add(DialogueItem item);
}

/// In-memory sink for the session presentation: items live as long as the
/// object does and are never persisted. It notifies its listeners, so the
/// screen shows a question while the run is still going on.
class DialogueItemLog extends ChangeNotifier implements DialogueItemSink {
  final List<DialogueItem> _items = <DialogueItem>[];

  List<DialogueItem> get items => List<DialogueItem>.unmodifiable(_items);

  @override
  void add(DialogueItem item) {
    _items.add(item);
    notifyListeners();
  }

  void clear() {
    if (_items.isEmpty) return;
    _items.clear();
    notifyListeners();
  }
}

/// Stops the wake engine and completes when it released the microphone.
typedef WakeEngineStop = Future<void> Function();

/// Time beyond the longest legitimate capture (no-speech timeout plus maximum
/// answer) after which a capture whose frames stopped arriving is given up.
/// An algorithmic invariant, not a setting.
const Duration _captureStallMargin = Duration(seconds: 2);

class SpokenDialogue implements DialoguePort {
  SpokenDialogue({
    required this.policy,
    required this._feedback,
    required this._guard,
    required this._pcmStreamFactory,
    required this._vadEngineFactory,
    required this._sttEngine,
    required this._stopWakeEngine,
    required this._items,
  });

  final DialoguePolicy policy;
  final VoiceFeedback _feedback;
  final VoiceRunGuard _guard;
  final PcmStreamFactory _pcmStreamFactory;
  final Future<VadEngine> Function() _vadEngineFactory;

  /// Read at every question: a settings swap of the speech-to-text backend
  /// applies to the next question, like it does for a command.
  final SttEngine Function() _sttEngine;
  final WakeEngineStop _stopWakeEngine;
  final DialogueItemSink _items;

  bool _asking = false;

  /// Asks [question] aloud and returns how it ended. Throws [VoiceRunRetired]
  /// when Stop, permission loss or service replacement retired the run; speech
  /// and capture are released before that. The wake engine is stopped before
  /// the question and is never started here: the controller re-arms it only
  /// after the run is terminal.
  ///
  /// A question asked while another is in progress is `answer_unavailable`.
  @override
  Future<DialogueAnswer> ask(String question) async {
    if (_asking) return const AnswerUnavailable();
    _asking = true;
    // The question belongs to the run that is current now; the fence of this
    // ticket is consulted after every await below.
    final exchange = _Exchange(_guard.begin(), _feedback);
    final retirements = _guard.retirements.listen(exchange.retire);
    try {
      // Held from before the question is spoken to the end of the answer
      // capture, without a gap between them; not awaited.
      exchange.duckPlayback();
      return await _run(exchange, question);
    } finally {
      // The stream has no cancel hook, so the subscription ends at once.
      unawaited(retirements.cancel());
      await exchange.release();
      _asking = false;
    }
  }

  Future<DialogueAnswer> _run(_Exchange exchange, String question) async {
    if (!await _wakeEngineStopped(exchange)) return const AnswerUnavailable();

    final delivered = await _speak(exchange, question);
    _items.add(DialogueQuestionItem(question, spoken: delivered));
    if (!delivered) return const QuestionNotDelivered();

    // The completion callback ended the speech; the guard interval covers the
    // tail of the sound still in the air and in the microphone buffer.
    await exchange.step(exchange.pause(policy.speechGuardInterval));

    if (!await _wakeEngineStopped(exchange)) return const AnswerUnavailable();

    final String recognised;
    try {
      recognised = await _listen(exchange);
    } on VoiceRunRetired {
      rethrow;
    } on _NoSpeech {
      return const NoAnswer();
    } on Object catch (error) {
      debugPrint('[voice] spoken answer unavailable: ${error.runtimeType}');
      return const AnswerUnavailable();
    }
    final text = recognised.trim();
    if (text.isEmpty) return const NoAnswer();
    final bounded = _bounded(text);
    _items.add(DialogueAnswerItem(bounded));
    return Answered(bounded);
  }

  /// Stops the wake engine; false when that failed, because then the
  /// microphone cannot be guaranteed free of it.
  Future<bool> _wakeEngineStopped(_Exchange exchange) async {
    try {
      await exchange.step(_stopWakeEngine());
      return true;
    } on VoiceRunRetired {
      rethrow;
    } on Object {
      return false;
    }
  }

  /// Speaks the question; false when the speech failed.
  Future<bool> _speak(_Exchange exchange, String question) async {
    try {
      await exchange.step(_feedback.speak(question));
      return true;
    } on VoiceRunRetired {
      rethrow;
    } on Object {
      return false;
    }
  }

  /// Captures and recognises the answer with the selected backend. Throws
  /// [_NoSpeech] when nobody spoke; any other failure means the answer is
  /// unavailable.
  Future<String> _listen(_Exchange exchange) async {
    final stt = _sttEngine();
    if (stt is LiveListeningSttEngine) {
      // The platform recognizer owns the microphone and endpoints the answer
      // itself; only the overall limit is ours. The engine has no cancel, so
      // a retirement stops the wait and drops its result.
      // The capture-ready cue follows the recognizer's own ready signal when
      // the engine gives one.
      final pending = stt is ListeningSignalSttEngine
          ? stt.transcribeLive(onListening: _feedback.playCaptureReady)
          : stt.transcribe(Float32List(0));
      final result = await exchange.step(
        exchange.within(policy.noSpeechTimeout + policy.maxAnswer, pending),
      );
      if (result == null) throw const _NoSpeech();
      return result.text;
    }

    final samples = await _capture(exchange);
    // The capture is over; the recognition needs no quiet room.
    exchange.restorePlayback();
    final result = await exchange.step(stt.transcribe(samples));
    return result.text;
  }

  /// Records the answer. The microphone is released before this returns, so
  /// it is closed while the audio is being recognised.
  Future<Float32List> _capture(_Exchange exchange) async {
    final stream = await _pcmStreamFactory();
    final ended = Completer<Float32List?>();
    var noSpeechTimeoutElapsed = false;
    final session = UtteranceCaptureSession(
      stream,
      buffer: UtteranceBuffer(maxUtterance: policy.maxAnswer),
      keepListeningAfterDiscard: true,
      onFirstFrame: _feedback.playCaptureReady,
      // A burst that is still going on at the timeout is given its chance to
      // become the answer; if it turns out too short, nobody has spoken.
      onBurstDropped: () {
        if (noSpeechTimeoutElapsed && !ended.isCompleted) {
          ended.completeError(const _NoSpeech());
        }
      },
    );
    // The exchange knows the source from here, so a retirement releases it
    // even while the VAD model is still loading.
    exchange.capture = session;
    Timer? noSpeech;
    Timer? stalled;
    try {
      exchange.ticket.ensureCurrent();
      final vad = await _vadEngineFactory();
      exchange.ticket.ensureCurrent();
      vad.reset();

      unawaited(
        session
            .collect(vad)
            .then<void>(
              (samples) {
                if (!ended.isCompleted) ended.complete(samples);
              },
              onError: (Object error, StackTrace stack) {
                if (!ended.isCompleted) ended.completeError(error, stack);
              },
            ),
      );
      noSpeech = Timer(policy.noSpeechTimeout, () {
        noSpeechTimeoutElapsed = true;
        if (!session.speechInProgress && !ended.isCompleted) {
          ended.completeError(const _NoSpeech());
        }
      });
      stalled = Timer(
        policy.noSpeechTimeout + policy.maxAnswer + _captureStallMargin,
        () {
          if (!ended.isCompleted) {
            ended.completeError(StateError('capture stalled'));
          }
        },
      );
      final samples = await exchange.step(ended.future);
      if (samples == null) throw const _NoSpeech();
      return samples;
    } finally {
      noSpeech?.cancel();
      stalled?.cancel();
      exchange.capture = null;
      await session.close();
    }
  }

  String _bounded(String text) {
    final runes = text.runes;
    if (runes.length <= policy.maxAnswerChars) return text;
    return String.fromCharCodes(runes.take(policy.maxAnswerChars)).trimRight();
  }
}

/// Nobody spoke within the no-speech timeout, or the source ended silent.
final class _NoSpeech implements Exception {
  const _NoSpeech();
}

/// The state of one question: its run ticket, the retirement signal that
/// cancels whatever is in flight, and what must be released at the end.
class _Exchange {
  _Exchange(this.ticket, this._feedback) {
    // A retirement with no step in flight must not surface as an unhandled
    // error; every later step still observes it.
    _retired.future.ignore();
  }

  final VoiceRunTicket ticket;
  final VoiceFeedback _feedback;
  final Completer<Never> _retired = Completer<Never>();
  Timer? _pause;
  bool _playbackDucked = false;

  /// The open answer capture, while there is one.
  UtteranceCaptureSession? capture;

  /// Synchronous reaction to a retirement: nothing keeps speaking or
  /// listening once [VoiceRunGuard.retire] has returned.
  void retire(VoiceRunRetirement reason) {
    if (_retired.isCompleted) return;
    final retired = VoiceRunRetired(reason);
    _pause?.cancel();
    capture?.abort(retired);
    _retired.completeError(retired);
    restorePlayback();
    try {
      _feedback.cancel().catchError((Object error) {
        debugPrint('[voice] cancelling speech failed: ${error.runtimeType}');
      });
    } on Object catch (error) {
      debugPrint('[voice] cancelling speech failed: ${error.runtimeType}');
    }
  }

  /// Awaits [pending] and then checks the fence. A retirement wins over the
  /// pending step the moment it happens.
  Future<T> step<T>(Future<T> pending) async {
    final result = await Future.any<T>(<Future<T>>[pending, _retired.future]);
    ticket.ensureCurrent();
    return result;
  }

  /// Completes after [duration]; a retirement cancels the pause.
  Future<void> pause(Duration duration) {
    if (duration <= Duration.zero) return Future<void>.value();
    final done = Completer<void>();
    _pause = Timer(duration, done.complete);
    return done.future;
  }

  /// Completes with the value of [pending], or with null after [limit].
  Future<T?> within<T>(Duration limit, Future<T> pending) {
    final done = Completer<T?>();
    final timer = Timer(limit, () {
      if (!done.isCompleted) done.complete(null);
    });
    pending.then<void>(
      (value) {
        timer.cancel();
        if (!done.isCompleted) done.complete(value);
      },
      onError: (Object error, StackTrace stack) {
        timer.cancel();
        if (!done.isCompleted) done.completeError(error, stack);
      },
    );
    return done.future;
  }

  /// Ducks other apps' playback for the span of the question and its answer
  /// capture. Best effort: a failure changes no outcome.
  void duckPlayback() {
    if (_playbackDucked) return;
    _playbackDucked = true;
    _bestEffort(_feedback.duckPlayback, 'ducking playback');
  }

  /// Ends the ducking; safe on every path and when none is held.
  void restorePlayback() {
    if (!_playbackDucked) return;
    _playbackDucked = false;
    _bestEffort(_feedback.restorePlayback, 'restoring playback');
  }

  void _bestEffort(void Function() action, String what) {
    try {
      action();
    } on Object catch (error) {
      debugPrint('[voice] $what failed: ${error.runtimeType}');
    }
  }

  /// Releases the capture, the ducking and the pause timer; safe on every
  /// path.
  Future<void> release() async {
    restorePlayback();
    _pause?.cancel();
    final open = capture;
    capture = null;
    if (open != null) await open.close();
  }
}
