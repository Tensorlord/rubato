// Spoken clarification dialogue. Expected outcomes: the
// question is spoken and the speech has ended, plus the guard interval, before
// the microphone opens; the answer comes from the selected backend's VAD and
// speech-to-text path with the wake engine stopped; no speech, a failed
// recognition and a failed question each end in their own typed outcome; Stop,
// permission loss and service replacement cancel speech and capture at once.
import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:fake_async/fake_async.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/agent_policy.dart';
import 'package:rubato/voice/agent_prompts.dart';
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/agent_runner.dart';
import 'package:rubato/voice/model_provider.dart';
import 'package:rubato/voice/spoken_dialogue.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/vad.dart';
import 'package:rubato/voice/voice_feedback.dart';
import 'package:rubato/voice/voice_run_guard.dart';
import 'package:rubato/voice/voice_tool_registry.dart';

import '../helpers/agent_test_support.dart';

const int _frameLength = 512;

Float32List _speechFrame() => Float32List(_frameLength)..[0] = 1;

Float32List _silenceFrame() => Float32List(_frameLength);

/// Speech and feedback fake with an ordered event log shared by all fakes of a
/// harness. A gate holds the speech open until the test releases it; the
/// cancel of the platform ends a held speech with a `cancelled` failure.
class _Feedback implements VoiceFeedback {
  _Feedback(this._events);

  final List<String> _events;
  Completer<void>? speechGate;
  Object? speakFailure;
  int cues = 0;

  @override
  Future<void> speak(String text) async {
    _events.add('speak');
    final gate = speechGate;
    if (gate != null) await gate.future;
    final failure = speakFailure;
    if (failure != null) throw failure;
    _events.add('speech.done');
  }

  @override
  Future<void> cancel() async {
    _events.add('cancel');
    final gate = speechGate;
    if (gate != null && !gate.isCompleted) {
      gate.completeError(PlatformException(code: 'cancelled'));
    }
  }

  @override
  void playCaptureReady() {
    cues++;
    _events.add('cue');
  }

  @override
  void playOutcome() {}

  @override
  void duckPlayback() => _events.add('duck');

  @override
  void restorePlayback() => _events.add('restore');
}

class _Wake {
  _Wake(this._events);

  final List<String> _events;
  int starts = 0;
  int stops = 0;
  Object? stopFailure;

  Future<void> stop() async {
    stops++;
    _events.add('wake.stop');
    final failure = stopFailure;
    if (failure != null) throw failure;
  }
}

/// A capture source the test feeds. Opening and releasing are logged.
class _Pcm {
  _Pcm(this._events);

  final List<String> _events;
  StreamController<Float32List>? source;
  Object? openFailure;
  int opened = 0;

  /// Frames that are added the moment the source opens (real-time tests).
  Iterable<Float32List> onOpen = const <Float32List>[];

  Future<Stream<Float32List>> open() async {
    _events.add('pcm.open');
    opened++;
    final failure = openFailure;
    if (failure != null) throw failure;
    final controller = StreamController<Float32List>(
      // Asynchronous like the production source; a synchronous one would
      // complete its cancel in the root zone, outside the fake clock.
      onCancel: () async => _events.add('pcm.release'),
    );
    source = controller;
    onOpen.forEach(controller.add);
    return controller.stream;
  }

  void speak({int frames = 15}) {
    for (var i = 0; i < frames; i++) {
      source!.add(_speechFrame());
    }
  }

  void silence({int frames = 17}) {
    for (var i = 0; i < frames; i++) {
      source!.add(_silenceFrame());
    }
  }

  /// A complete utterance: speech, then enough silence to end it.
  void say({int speech = 15}) {
    speak(frames: speech);
    silence();
  }
}

class _Vad implements VadEngine {
  @override
  bool isSpeech(Float32List frame) => frame[0] > 0.5;

  @override
  void reset() {}

  @override
  void dispose() {}
}

class _Stt implements SttEngine {
  _Stt(this._events, [this.text = 'Dark Side of the Moon']);

  final List<String> _events;
  String text;
  Object? failure;
  Completer<void>? gate;
  final List<int> sampleCounts = <int>[];

  @override
  Future<SttResult> transcribe(Float32List samples) async {
    _events.add('stt');
    sampleCounts.add(samples.length);
    await gate?.future;
    final error = failure;
    if (error != null) throw error;
    return SttResult(text: text, engine: 'fake', latency: Duration.zero);
  }
}

class _LiveStt implements LiveListeningSttEngine {
  _LiveStt(this._events);

  final List<String> _events;
  Completer<SttResult>? pending;
  String? text = 'Dark Side of the Moon';

  @override
  Future<SttResult> transcribe(Float32List samples) {
    _events.add('stt.live');
    final waiting = pending;
    if (waiting != null) return waiting.future;
    return Future<SttResult>.value(
      SttResult(text: text!, engine: 'live', latency: Duration.zero),
    );
  }
}

/// A platform recognizer that reports when it is listening, as the system
/// engine does.
class _SignallingLiveStt extends _LiveStt implements ListeningSignalSttEngine {
  _SignallingLiveStt(super.events);

  int reports = 1;

  @override
  Future<SttResult> transcribeLive({required void Function() onListening}) {
    _events.add('stt.listening');
    for (var i = 0; i < reports; i++) {
      onListening();
    }
    return transcribe(Float32List(0));
  }
}

/// The outcome of a call that may still be running.
class _Pending<T> {
  _Pending(Future<T> future) {
    future.then<void>(
      (value) => this.value = value,
      onError: (Object error) => this.error = error,
    );
  }

  T? value;
  Object? error;

  bool get isDone => value != null || error != null;
}

DialoguePolicy _policy({
  Duration noSpeechTimeout = const Duration(seconds: 3),
  Duration maxAnswer = const Duration(seconds: 5),
  int maxAnswerChars = 200,
  Duration speechGuardInterval = const Duration(milliseconds: 400),
}) => DialoguePolicy(
  noSpeechTimeout: noSpeechTimeout,
  maxAnswer: maxAnswer,
  maxAnswerChars: maxAnswerChars,
  speechGuardInterval: speechGuardInterval,
);

class _Harness {
  _Harness({DialoguePolicy? policy}) : policy = policy ?? _policy() {
    feedback = _Feedback(events);
    wake = _Wake(events);
    pcm = _Pcm(events);
    stt = _Stt(events);
    dialogue = SpokenDialogue(
      policy: this.policy,
      feedback: feedback,
      guard: guard,
      pcmStreamFactory: pcm.open,
      vadEngineFactory: () async {
        events.add('vad');
        final gate = vadGate;
        if (gate != null) await gate.future;
        final failure = vadFailure;
        if (failure != null) throw failure;
        return _Vad();
      },
      sttEngine: () => engine ?? stt,
      stopWakeEngine: wake.stop,
      items: items,
    );
  }

  final DialoguePolicy policy;
  final List<String> events = <String>[];
  final VoiceRunGuard guard = VoiceRunGuard();
  final DialogueItemLog items = DialogueItemLog();
  late final _Feedback feedback;
  late final _Wake wake;
  late final _Pcm pcm;
  late final _Stt stt;
  late final SpokenDialogue dialogue;

  SttEngine? engine;
  Completer<void>? vadGate;
  Object? vadFailure;

  _Pending<DialogueAnswer> ask(FakeAsync async, [String question = 'Which?']) {
    final pending = _Pending<DialogueAnswer>(dialogue.ask(question));
    async.flushMicrotasks();
    return pending;
  }

  /// Runs the question until the microphone is open.
  _Pending<DialogueAnswer> askUntilListening(FakeAsync async) {
    final pending = ask(async);
    async.elapse(policy.speechGuardInterval);
    return pending;
  }

  int indexOf(String event) => events.indexOf(event);
}

void main() {
  group('an answered question', () {
    test('returns the recognised text and records question and answer', () {
      fakeAsync((async) {
        final h = _Harness();

        final result = h.askUntilListening(async);
        h.pcm.say();
        async.flushMicrotasks();

        expect(result.value, isA<Answered>());
        expect((result.value! as Answered).text, 'Dark Side of the Moon');
        expect(h.items.items, hasLength(2));
        final question = h.items.items[0] as DialogueQuestionItem;
        expect(question.text, 'Which?');
        expect(question.spoken, isTrue);
        expect(h.items.items[1], isA<DialogueAnswerItem>());
        expect(h.items.items[1].text, 'Dark Side of the Moon');
      });
    });

    test('releases the microphone before the audio is recognised', () {
      fakeAsync((async) {
        final h = _Harness();

        h.askUntilListening(async);
        h.pcm.say();
        async.flushMicrotasks();

        expect(h.indexOf('pcm.release'), greaterThan(-1));
        expect(h.indexOf('pcm.release'), lessThan(h.indexOf('stt')));
      });
    });

    test('plays the capture-ready cue once, after the source opened', () {
      fakeAsync((async) {
        final h = _Harness();

        h.askUntilListening(async);
        h.pcm.say();
        async.flushMicrotasks();

        expect(h.feedback.cues, 1);
        expect(h.indexOf('cue'), greaterThan(h.indexOf('pcm.open')));
      });
    });

    test('recognises with the engine selected at the time of the question', () {
      fakeAsync((async) {
        final h = _Harness();
        final first = _Stt(h.events, 'first engine');
        final second = _Stt(h.events, 'second engine');

        h.engine = first;
        var result = h.askUntilListening(async);
        h.pcm.say();
        async.flushMicrotasks();
        expect((result.value! as Answered).text, 'first engine');

        h.engine = second;
        result = h.askUntilListening(async);
        h.pcm.say();
        async.flushMicrotasks();
        expect((result.value! as Answered).text, 'second engine');
      });
    });

    test('cuts an answer text longer than the configured maximum', () {
      fakeAsync((async) {
        final h = _Harness(policy: _policy(maxAnswerChars: 30));
        h.stt.text = 'x' * 100;

        final result = h.askUntilListening(async);
        h.pcm.say();
        async.flushMicrotasks();

        expect((result.value! as Answered).text, 'x' * 30);
        expect(h.items.items.last.text, 'x' * 30);
      });
    });

    test('cuts the recording at the configured maximum answer length', () {
      fakeAsync((async) {
        final h = _Harness(
          policy: _policy(maxAnswer: const Duration(seconds: 2)),
        );

        final result = h.askUntilListening(async);
        h.pcm.speak(frames: 400); // 12.8 s of continuous speech
        async.flushMicrotasks();

        expect(result.value, isA<Answered>());
        // Two seconds are 62.5 frames; the frame that crosses the limit is
        // the last one kept.
        expect(h.stt.sampleCounts.single, lessThanOrEqualTo(63 * _frameLength));
        expect(h.stt.sampleCounts.single, greaterThan(60 * _frameLength));
      });
    });

    test(
      'keeps listening to speech that began before the no-speech timeout',
      () {
        fakeAsync((async) {
          final h = _Harness();

          final result = h.askUntilListening(async);
          async.elapse(const Duration(milliseconds: 2900));
          h.pcm.speak(frames: 5);
          async.elapse(const Duration(seconds: 2)); // past the 3 s timeout
          expect(result.isDone, isFalse);
          h.pcm.speak(frames: 10);
          h.pcm.silence();
          async.flushMicrotasks();

          expect(result.value, isA<Answered>());
        });
      },
    );
  });

  group('the microphone and the question speech', () {
    test('does not open while the question is still being spoken', () {
      fakeAsync((async) {
        final h = _Harness();
        h.feedback.speechGate = Completer<void>();

        h.ask(async);
        async.elapse(const Duration(seconds: 60));

        expect(h.pcm.opened, 0);
        expect(h.events, isNot(contains('vad')));
      });
    });

    test('opens only after the speech ended plus the guard interval', () {
      fakeAsync((async) {
        final h = _Harness();
        final gate = h.feedback.speechGate = Completer<void>();
        h.ask(async);

        gate.complete();
        async.flushMicrotasks();
        async.elapse(const Duration(milliseconds: 399));
        expect(h.pcm.opened, 0);

        async.elapse(const Duration(milliseconds: 1));
        expect(h.pcm.opened, 1);
        expect(h.indexOf('pcm.open'), greaterThan(h.indexOf('speech.done')));
      });
    });

    test('a zero guard interval opens as soon as the speech ended', () {
      fakeAsync((async) {
        final h = _Harness(policy: _policy(speechGuardInterval: Duration.zero));

        h.ask(async);

        expect(h.pcm.opened, 1);
      });
    });
  });

  group('the wake engine', () {
    test('is stopped before the question and before the microphone opens', () {
      fakeAsync((async) {
        final h = _Harness();

        h.askUntilListening(async);

        expect(h.indexOf('wake.stop'), lessThan(h.indexOf('speak')));
        expect(
          h.events.lastIndexOf('wake.stop'),
          lessThan(h.indexOf('pcm.open')),
        );
      });
    });

    test('is never started by a dialogue, across two questions of one run', () {
      fakeAsync((async) {
        final h = _Harness();

        h.askUntilListening(async);
        h.pcm.say();
        async.flushMicrotasks();
        h.askUntilListening(async);
        h.pcm.say();
        async.flushMicrotasks();

        expect(h.wake.starts, 0);
        expect(h.wake.stops, 4);
      });
    });

    test('a wake engine that cannot be stopped ends in answer_unavailable', () {
      fakeAsync((async) {
        final h = _Harness();
        h.wake.stopFailure = StateError('native failure');

        final result = h.ask(async);

        expect(result.value, isA<AnswerUnavailable>());
        expect(h.events, isNot(contains('speak')));
        expect(h.pcm.opened, 0);
      });
    });
  });

  group('typed outcomes', () {
    test('silence ends in no_answer after the no-speech timeout', () {
      fakeAsync((async) {
        final h = _Harness();

        final result = h.askUntilListening(async);
        h.pcm.silence(frames: 10);
        async.elapse(const Duration(milliseconds: 2999));
        expect(result.isDone, isFalse);
        async.elapse(const Duration(milliseconds: 1));

        expect(result.value, isA<NoAnswer>());
        expect(h.events, isNot(contains('stt')));
        expect(h.events, contains('pcm.release'));
        expect(h.items.items, hasLength(1)); // only the question
      });
    });

    test('a noise burst shorter than an utterance is still no_answer', () {
      fakeAsync((async) {
        final h = _Harness();

        final result = h.askUntilListening(async);
        h.pcm.speak(frames: 3);
        h.pcm.silence();
        async.elapse(const Duration(seconds: 3));

        expect(result.value, isA<NoAnswer>());
        expect(h.events, isNot(contains('stt')));
      });
    });

    test(
      'a burst still going on at the timeout, then dropped, is no_answer',
      () {
        fakeAsync((async) {
          final h = _Harness();

          final result = h.askUntilListening(async);
          async.elapse(const Duration(milliseconds: 2950));
          h.pcm.speak(frames: 3);
          async.elapse(const Duration(milliseconds: 100)); // timeout passes
          expect(result.isDone, isFalse);
          h.pcm.silence();
          async.flushMicrotasks();

          expect(result.value, isA<NoAnswer>());
          expect(h.events, isNot(contains('stt')));
        });
      },
    );

    test('text that is empty after recognition is no_answer', () {
      fakeAsync((async) {
        final h = _Harness();
        h.stt.text = '   ';

        final result = h.askUntilListening(async);
        h.pcm.say();
        async.flushMicrotasks();

        expect(result.value, isA<NoAnswer>());
        expect(h.items.items.whereType<DialogueAnswerItem>(), isEmpty);
      });
    });

    test('a recognition failure is answer_unavailable', () {
      for (final failure in <SttException>[
        const SttUnavailableException('offline'),
        const SttRateLimitedException('429'),
        const SttConfigException('no key'),
      ]) {
        fakeAsync((async) {
          final h = _Harness();
          h.stt.failure = failure;

          final result = h.askUntilListening(async);
          h.pcm.say();
          async.flushMicrotasks();

          expect(result.value, isA<AnswerUnavailable>(), reason: '$failure');
          expect(h.items.items.whereType<DialogueAnswerItem>(), isEmpty);
          expect(h.events, contains('pcm.release'));
        });
      }
    });

    test('a microphone that cannot open is answer_unavailable', () {
      fakeAsync((async) {
        final h = _Harness();
        h.pcm.openFailure = StateError('in use');

        final result = h.askUntilListening(async);

        expect(result.value, isA<AnswerUnavailable>());
      });
    });

    test('a voice activity model that cannot load releases the source', () {
      fakeAsync((async) {
        final h = _Harness();
        h.vadFailure = StateError('model missing');

        final result = h.askUntilListening(async);
        async.flushMicrotasks();

        expect(result.value, isA<AnswerUnavailable>());
        expect(h.events, contains('pcm.release'));
      });
    });

    test(
      'a source that stops delivering frames ends in answer_unavailable',
      () {
        fakeAsync((async) {
          final h = _Harness();

          final result = h.askUntilListening(async);
          h.pcm.speak(frames: 5); // speech began, then the frames stop
          async.elapse(const Duration(seconds: 30));

          expect(result.value, isA<AnswerUnavailable>());
          expect(h.events, contains('pcm.release'));
        });
      },
    );

    test(
      'a failed speech is question_not_delivered and shows the question',
      () {
        fakeAsync((async) {
          final h = _Harness();
          h.feedback.speakFailure = PlatformException(code: 'speech_failed');

          final result = h.ask(async, 'Which album?');
          async.elapse(const Duration(seconds: 10));

          expect(result.value, isA<QuestionNotDelivered>());
          final shown = h.items.items.single as DialogueQuestionItem;
          expect(shown.text, 'Which album?');
          expect(shown.spoken, isFalse);
          expect(h.pcm.opened, 0);
          expect(h.events, isNot(contains('stt')));
        });
      },
    );

    test('a second question while one is open is answer_unavailable', () {
      fakeAsync((async) {
        final h = _Harness();
        h.feedback.speechGate = Completer<void>();
        h.ask(async, 'first');

        final second = h.ask(async, 'second');

        expect(second.value, isA<AnswerUnavailable>());
        expect(h.events.where((e) => e == 'speak'), hasLength(1));
      });
    });
  });

  group('a live-listening backend', () {
    test('answers without opening the record capture', () {
      fakeAsync((async) {
        final h = _Harness();
        h.engine = _LiveStt(h.events);

        final result = h.askUntilListening(async);

        expect((result.value! as Answered).text, 'Dark Side of the Moon');
        expect(h.pcm.opened, 0);
        expect(h.indexOf('stt.live'), greaterThan(h.indexOf('speech.done')));
      });
    });

    test('the capture-ready cue follows the recognizer listening signal',
        () {
      fakeAsync((async) {
        final h = _Harness();
        h.engine = _SignallingLiveStt(h.events);

        final result = h.askUntilListening(async);

        expect((result.value! as Answered).text, 'Dark Side of the Moon');
        expect(h.feedback.cues, 1);
        expect(h.indexOf('cue'), greaterThan(h.indexOf('speech.done')));
        expect(h.indexOf('cue'), greaterThan(h.indexOf('stt.listening')));
      });
    });

    test('an engine that never answers ends in no_answer at the limit', () {
      fakeAsync((async) {
        final h = _Harness();
        h.engine = _LiveStt(h.events)..pending = Completer<SttResult>();

        final result = h.askUntilListening(async);
        async.elapse(const Duration(seconds: 7)); // 3 s timeout + 5 s answer

        expect(result.isDone, isFalse);
        async.elapse(const Duration(seconds: 2));
        expect(result.value, isA<NoAnswer>());
      });
    });

    test('an engine that fails is answer_unavailable', () {
      fakeAsync((async) {
        final h = _Harness();
        final live = _LiveStt(h.events)..pending = Completer<SttResult>();
        h.engine = live;

        final result = h.askUntilListening(async);
        live.pending!.completeError(
          const SttConfigException('recognizer unavailable'),
        );
        async.flushMicrotasks();

        expect(result.value, isA<AnswerUnavailable>());
      });
    });
  });

  group('playback ducking', () {
    test('is requested before the question is spoken and held until the answer '
        'capture is over', () {
      fakeAsync((async) {
        final h = _Harness();

        h.askUntilListening(async);
        // The question is spoken, the guard interval passed, the source is
        // open: the music is still ducked, with no restore in between.
        expect(h.events, isNot(contains('restore')));
        h.pcm.say();
        async.flushMicrotasks();

        expect(h.indexOf('duck'), lessThan(h.indexOf('speak')));
        expect(h.indexOf('restore'), greaterThan(h.indexOf('pcm.release')));
        expect(h.indexOf('restore'), lessThan(h.indexOf('stt')));
        expect(h.events.where((e) => e == 'duck'), hasLength(1));
        expect(h.events.where((e) => e == 'restore'), hasLength(1));
      });
    });

    test('is not delayed by anything: the first event of a question', () {
      fakeAsync((async) {
        final h = _Harness();

        h.ask(async);

        expect(h.events.first, 'duck');
      });
    });

    for (final reason in VoiceRunRetirement.values) {
      test('${reason.name} during the question speech ends it once', () {
        fakeAsync((async) {
          final h = _Harness();
          h.feedback.speechGate = Completer<void>();
          h.ask(async);

          h.guard.retire(reason);
          async.flushMicrotasks();

          expect(h.events.where((e) => e == 'duck'), hasLength(1));
          expect(h.events.where((e) => e == 'restore'), hasLength(1));
          expect(h.indexOf('restore'), greaterThan(h.indexOf('duck')));
        });
      });
    }

    test('ends when the capture is retired while the source is open', () {
      fakeAsync((async) {
        final h = _Harness();
        h.askUntilListening(async);
        h.pcm.speak(frames: 5);
        async.flushMicrotasks();

        h.guard.retire(VoiceRunRetirement.permissionLoss);
        async.flushMicrotasks();

        expect(h.events.where((e) => e == 'restore'), hasLength(1));
      });
    });

    test('ends when the question could not be spoken', () {
      fakeAsync((async) {
        final h = _Harness();
        h.feedback.speakFailure = PlatformException(code: 'speech_failed');

        final result = h.ask(async);

        expect(result.value, isA<QuestionNotDelivered>());
        expect(h.events.where((e) => e == 'restore'), hasLength(1));
      });
    });

    test('ends when the microphone cannot open', () {
      fakeAsync((async) {
        final h = _Harness();
        h.pcm.openFailure = StateError('mic busy');

        final result = h.askUntilListening(async);

        expect(result.value, isA<AnswerUnavailable>());
        expect(h.events.where((e) => e == 'restore'), hasLength(1));
      });
    });

    test('a live-listening answer is ducked until the recognizer returned', () {
      fakeAsync((async) {
        final h = _Harness();
        final live = _LiveStt(h.events)..pending = Completer<SttResult>();
        h.engine = live;
        h.askUntilListening(async);
        expect(h.events, isNot(contains('restore')));

        live.pending!.complete(
          SttResult(text: 'Adele', engine: 'live', latency: Duration.zero),
        );
        async.flushMicrotasks();

        expect(h.events.where((e) => e == 'restore'), hasLength(1));
      });
    });
  });

  group('retirement of the run cancels at once', () {
    for (final reason in VoiceRunRetirement.values) {
      test('${reason.name} during the question speech', () {
        fakeAsync((async) {
          final h = _Harness();
          h.feedback.speechGate = Completer<void>();
          final result = h.ask(async);

          h.guard.retire(reason);
          async.flushMicrotasks();

          expect(result.error, isA<VoiceRunRetired>());
          expect((result.error! as VoiceRunRetired).reason, reason);
          expect(h.events, contains('cancel'));
          expect(h.pcm.opened, 0);
          expect(h.items.items, isEmpty);
        });
      });
    }

    test('during the guard interval: the microphone never opens', () {
      fakeAsync((async) {
        final h = _Harness();
        final result = h.ask(async);
        async.elapse(const Duration(milliseconds: 100));

        h.guard.retire(VoiceRunRetirement.stop);
        async.elapse(const Duration(seconds: 5));

        expect(result.error, isA<VoiceRunRetired>());
        expect(h.pcm.opened, 0);
      });
    });

    test('while the capture is open: releases the source, no recognition', () {
      fakeAsync((async) {
        final h = _Harness();
        final result = h.askUntilListening(async);
        h.pcm.speak(frames: 5);
        async.flushMicrotasks();

        h.guard.retire(VoiceRunRetirement.permissionLoss);
        async.flushMicrotasks();

        expect(result.error, isA<VoiceRunRetired>());
        expect(h.events, contains('pcm.release'));
        expect(h.events, isNot(contains('stt')));
        expect(h.events, contains('cancel'));
      });
    });

    test('while the voice activity model is loading: releases the source', () {
      fakeAsync((async) {
        final h = _Harness();
        final gate = h.vadGate = Completer<void>();
        final result = h.askUntilListening(async);

        h.guard.retire(VoiceRunRetirement.serviceReplacement);
        async.flushMicrotasks();
        gate.complete();
        async.flushMicrotasks();

        expect(result.error, isA<VoiceRunRetired>());
        expect(h.events, contains('pcm.release'));
      });
    });

    test('during recognition: the answer is dropped and not recorded', () {
      fakeAsync((async) {
        final h = _Harness();
        final gate = h.stt.gate = Completer<void>();
        final result = h.askUntilListening(async);
        h.pcm.say();
        async.flushMicrotasks();
        expect(h.events, contains('stt'));

        h.guard.retire(VoiceRunRetirement.stop);
        async.flushMicrotasks();
        gate.complete();
        async.flushMicrotasks();

        expect(result.error, isA<VoiceRunRetired>());
        expect(h.items.items.whereType<DialogueAnswerItem>(), isEmpty);
      });
    });

    test(
      'during a live-listening answer: stops waiting and drops the result',
      () {
        fakeAsync((async) {
          final h = _Harness();
          final live = _LiveStt(h.events)..pending = Completer<SttResult>();
          h.engine = live;
          final result = h.askUntilListening(async);

          h.guard.retire(VoiceRunRetirement.stop);
          async.flushMicrotasks();
          live.pending!.complete(
            SttResult(text: 'late', engine: 'live', latency: Duration.zero),
          );
          async.flushMicrotasks();

          expect(result.error, isA<VoiceRunRetired>());
          expect(h.items.items.whereType<DialogueAnswerItem>(), isEmpty);
        });
      },
    );

    test('a run retired before the answer was recognised is not an answer', () {
      fakeAsync((async) {
        final h = _Harness();
        final result = h.askUntilListening(async);
        h.guard.retire(VoiceRunRetirement.stop);
        h.pcm.source?.add(_speechFrame());
        async.flushMicrotasks();

        expect(result.value, isNull);
        expect(result.error, isA<VoiceRunRetired>());
      });
    });
  });

  group('with the agent loop', () {
    const context = HostContext(
      nowPlaying: 'nothing',
      device: 'Phone',
      libraryHints: 'none',
    );

    Future<
      ({
        AgentRunner runner,
        FakeModelProvider provider,
        _Harness harness,
        _Stt stt,
        Map<String, List<Map<String, Object?>>> mutations,
      })
    >
    rig({required List<String> answers}) async {
      final assets = await loadShippedAssets();
      final policy = buildPolicy();
      final harness = _Harness(
        policy: _policy(
          noSpeechTimeout: const Duration(milliseconds: 500),
          maxAnswer: const Duration(seconds: 2),
          speechGuardInterval: const Duration(milliseconds: 5),
        ),
      );
      harness.pcm.onOpen = <Float32List>[
        for (var i = 0; i < 15; i++) _speechFrame(),
        for (var i = 0; i < 17; i++) _silenceFrame(),
      ];
      final queue = List<String>.of(answers);
      final stt = _AnswersStt(queue);
      harness.engine = stt;
      final mutations = <String, List<Map<String, Object?>>>{};
      final registry = VoiceToolRegistry(
        descriptions: assets.toolDescriptions,
        capabilities: <String, ToolCapability>{
          for (final schema in VoiceToolRegistry.schemas.where(
            (s) => s.mutating,
          ))
            schema.name: _CountingCapability(
              mutations.putIfAbsent(schema.name, () => []),
            ),
        },
        dialogue: harness.dialogue,
      );
      final provider = FakeModelProvider(providerId: 'groq');
      final runner = AgentRunner(
        policy: policy,
        provider: policy.providers['groq']!,
        port: provider,
        registry: registry,
        prompts: await AgentPrompts.load(policy.prompt, diskAssetLoader),
        guard: harness.guard,
      );
      return (
        runner: runner,
        provider: provider,
        harness: harness,
        stt: stt.engine,
        mutations: mutations,
      );
    }

    Map<String, Object?> resultAt(
      FakeModelProvider provider,
      int request,
      int i,
    ) =>
        jsonDecode(provider.requests[request].exchanges[i].resultText)
            as Map<String, Object?>;

    test(
      'the answer returns to the agent as text in the typed result',
      () async {
        final r = await rig(answers: <String>['the Pink Floyd one']);
        r.provider
          ..enqueue(callResult('c1', 'ask_user', {'question': 'Which album?'}))
          ..enqueue(callResult('c2', 'finish', {'reason': 'completed'}))
          ..enqueue(const ReplyResult('Okay.'));

        final result = await r.runner.run(
          utterance: 'play the album',
          context: context,
          ticket: r.harness.guard.begin(),
        );

        expect(result.end, AgentRunEnd.replied);
        final answered = resultAt(r.provider, 1, 0);
        expect(answered['tool'], 'ask_user');
        expect(answered['status'], 'answered');
        expect(
          (answered['detail']! as Map<String, Object?>)['text'],
          'the Pink Floyd one',
        );
        expect(r.harness.items.items.map((i) => i.runtimeType), [
          DialogueQuestionItem,
          DialogueAnswerItem,
        ]);
        expect(r.harness.items.items.map((i) => i.text), [
          'Which album?',
          'the Pink Floyd one',
        ]);
      },
    );

    test('the third question gets clarification_limit_reached, unspoken, '
        'and nothing is mutated', () async {
      final r = await rig(answers: <String>['one', 'two', 'three']);
      r.provider
        ..enqueue(callResult('c1', 'ask_user', {'question': 'one?'}))
        ..enqueue(callResult('c2', 'ask_user', {'question': 'two?'}))
        ..enqueue(callResult('c3', 'ask_user', {'question': 'three?'}))
        ..enqueue(callResult('c4', 'finish', {'reason': 'no_action'}))
        ..enqueue(const ReplyResult('I could not decide.'));

      final result = await r.runner.run(
        utterance: 'play something',
        context: context,
        ticket: r.harness.guard.begin(),
      );

      expect(result.outcomes.map((o) => o.outcome.status).take(3), <ToolStatus>[
        ToolStatus.answered,
        ToolStatus.answered,
        ToolStatus.clarificationLimitReached,
      ]);
      expect(r.harness.events.where((e) => e == 'speak'), hasLength(2));
      expect(r.mutations.values.expand((calls) => calls), isEmpty);
    });

    test('silence is reported as no_answer and the loop goes on', () async {
      final r = await rig(answers: <String>[]);
      r.harness.pcm.onOpen = const <Float32List>[];
      r.provider
        ..enqueue(callResult('c1', 'ask_user', {'question': 'Which?'}))
        ..enqueue(callResult('c2', 'finish', {'reason': 'no_action'}))
        ..enqueue(const ReplyResult('Nothing done.'));

      final result = await r.runner.run(
        utterance: 'play something',
        context: context,
        ticket: r.harness.guard.begin(),
      );

      expect(result.outcomes.first.outcome.status, ToolStatus.noAnswer);
      expect(result.end, AgentRunEnd.replied);
    });

    test('Stop while the answer is captured ends the run cancelled', () async {
      final r = await rig(answers: <String>['never used']);
      r.harness.pcm.onOpen = const <Float32List>[];
      r.provider
        ..enqueue(callResult('c1', 'ask_user', {'question': 'Which?'}))
        ..enqueue(callResult('c2', 'finish', {'reason': 'no_action'}))
        ..enqueue(const ReplyResult('x'));
      final running = r.runner.run(
        utterance: 'play something',
        context: context,
        ticket: r.harness.guard.begin(),
      );
      while (r.harness.pcm.opened == 0) {
        await Future<void>.delayed(const Duration(milliseconds: 2));
      }

      r.harness.guard.retire(VoiceRunRetirement.stop);
      final result = await running;

      expect(result.end, AgentRunEnd.cancelled);
      expect(r.provider.requests, hasLength(1));
      expect(r.harness.events, contains('pcm.release'));
      expect(r.harness.wake.starts, 0);
    });
  });
}

/// Answers each recognition from a queue.
class _AnswersStt implements SttEngine {
  _AnswersStt(this._answers) : engine = _Stt(<String>[]);

  final List<String> _answers;
  final _Stt engine;

  @override
  Future<SttResult> transcribe(Float32List samples) async {
    if (_answers.isEmpty) {
      throw const SttUnavailableException('no scripted answer');
    }
    return SttResult(
      text: _answers.removeAt(0),
      engine: 'fake',
      latency: Duration.zero,
    );
  }
}

class _CountingCapability implements ToolCapability {
  _CountingCapability(this._calls);

  final List<Map<String, Object?>> _calls;

  @override
  Future<ToolOutcome> invoke(
    Map<String, Object?> arguments,
    VoiceRunTicket run,
  ) async {
    _calls.add(arguments);
    return const ToolOutcome(ToolStatus.verified);
  }
}
