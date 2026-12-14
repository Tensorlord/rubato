import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:fake_async/fake_async.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/voice/agent_policy.dart';
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/agent_runner.dart';
import 'package:rubato/voice/model_provider.dart';
import 'package:rubato/voice/spoken_dialogue.dart';
import 'package:rubato/voice/stt.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/utterance_language.dart';
import 'package:rubato/voice/utterance_recorder.dart';
import 'package:rubato/voice/vad.dart';
import 'package:rubato/voice/voice_agent.dart';
import 'package:rubato/voice/voice_controller.dart';
import 'package:rubato/voice/voice_feedback.dart';
import 'package:rubato/voice/voice_run_guard.dart';
import 'package:rubato/voice/voice_run_presentation.dart';
import 'package:rubato/voice/voice_run_result.dart';
import 'package:rubato/voice/voice_tool_registry.dart';
import 'package:rubato/voice/wake_word.dart';

import '../helpers/agent_test_support.dart';
import '../helpers/captured_debug_print.dart';

class FakeWakeWord implements WakeWordEngine {
  void Function(int)? onWake;
  var starts = 0;
  var stops = 0;
  var disposed = 0;

  @override
  Future<void> start(void Function(int keywordIndex) cb) async {
    onWake = cb;
    starts++;
  }

  @override
  Future<void> stop() async {
    stops++;
  }

  @override
  Future<void> dispose() async {
    disposed++;
  }

  void trigger() => onWake?.call(0);
}

/// Wake engine whose first [failures] starts fail the way the native personal
/// runtime does: the terminal failure is reported through the bridge and the
/// start throws. [reportThroughBridge] false throws only.
class FailingWakeWord extends FakeWakeWord {
  FailingWakeWord({
    required this.failures,
    this.bridge,
    this.reportThroughBridge = true,
  });

  final int failures;
  final WakeWordErrorBridge? bridge;
  final bool reportThroughBridge;

  @override
  Future<void> start(void Function(int keywordIndex) cb) async {
    onWake = cb;
    starts++;
    if (starts > failures) return;
    if (reportThroughBridge) {
      bridge?.report(StateError('model load'), StackTrace.current);
    }
    throw const WakeWordException('model load');
  }
}

/// Holds native start open so lifecycle transitions can be proven to release
/// a stale arm before the latest eligibility state re-arms it.
class DelayedWakeWord extends FakeWakeWord {
  final started = Completer<void>();
  final releaseStart = Completer<void>();

  @override
  Future<void> start(void Function(int keywordIndex) cb) async {
    onWake = cb;
    starts++;
    if (!started.isCompleted) started.complete();
    await releaseStart.future;
  }
}

/// Frame-fed sink used to prove that controller re-arm follows adapter
/// teardown rather than a lifecycle toggle.
class TerminalWakeSink implements WakeWordFrameSink {
  final startSignals = <Completer<void>>[];
  final stopSignals = <Completer<void>>[];
  void Function(int)? onWake;
  var starts = 0;
  var stops = 0;

  Completer<void> expectNextStart() {
    final signal = Completer<void>();
    startSignals.add(signal);
    return signal;
  }

  Completer<void> expectNextStop() {
    final signal = Completer<void>();
    stopSignals.add(signal);
    return signal;
  }

  @override
  Future<void> start(void Function(int keywordIndex) cb) async {
    onWake = cb;
    starts++;
    if (startSignals.isNotEmpty && !startSignals.first.isCompleted) {
      startSignals.removeAt(0).complete();
    }
  }

  @override
  Future<void> acceptFrame(Float32List frame) async {}

  @override
  Future<void> stop() async {
    stops++;
    if (stopSignals.isNotEmpty && !stopSignals.first.isCompleted) {
      stopSignals.removeAt(0).complete();
    }
  }

  @override
  Future<void> dispose() async {}
}

/// PCM source factory with observable release for controller-level terminal
/// recovery tests. Each stream tracks its own active lifetime.
class TerminalPcmFactory {
  TerminalPcmFactory({this.gateRelease = false});

  final bool gateRelease;
  final controllers = <StreamController<Float32List>>[];
  final cancellationStarts = <Completer<void>>[];
  final releases = <Completer<void>>[];
  final releaseGates = <Completer<void>>[];
  var calls = 0;
  var activeStreams = 0;

  Future<Stream<Float32List>> call() async {
    calls++;
    final cancellationStarted = Completer<void>();
    final released = Completer<void>();
    final releaseGate = Completer<void>();
    var releasedOnce = false;
    final controller = StreamController<Float32List>(
      onCancel: () async {
        if (releasedOnce) return;
        releasedOnce = true;
        cancellationStarted.complete();
        if (gateRelease) await releaseGate.future;
        activeStreams--;
        released.complete();
      },
    );
    controllers.add(controller);
    cancellationStarts.add(cancellationStarted);
    releases.add(released);
    releaseGates.add(releaseGate);
    activeStreams++;
    return controller.stream;
  }

  void releaseLatest() {
    final gate = releaseGates.last;
    if (!gate.isCompleted) gate.complete();
  }
}

class FakeVad implements VadEngine {
  FakeVad(this.verdicts);

  final Iterator<bool> verdicts;
  var observedFrameCount = 0;

  factory FakeVad.script(List<bool> frames) => FakeVad(frames.iterator);

  @override
  bool isSpeech(Float32List frame) {
    observedFrameCount++;
    return verdicts.moveNext() ? verdicts.current : false;
  }

  @override
  void reset() {}

  @override
  void dispose() {}
}


/// Frames as a stream that releases cleanly when cancelled under fake time.
Stream<Float32List> _framesOf(List<Float32List> frames) async* {
  for (final frame in frames) {
    yield frame;
  }
}

class FakeStt implements SttEngine {
  FakeStt(this.text, {this.language});

  final String text;
  final UtteranceLanguage? language;
  var calls = 0;

  /// The buffer of the latest call, as the engine received it.
  Float32List? lastSamples;

  @override
  Future<SttResult> transcribe(Float32List samples) async {
    calls++;
    lastSamples = samples;
    return SttResult(
      text: text,
      engine: 'fake',
      latency: Duration.zero,
      language: language,
    );
  }
}

/// Recognises after the test opens the gate; shows what the controller keeps
/// on screen while a new capture is in progress.
class GatedStt implements SttEngine {
  final gate = Completer<void>();

  @override
  Future<SttResult> transcribe(Float32List samples) async {
    await gate.future;
    return const SttResult(
      text: 'second',
      engine: 'fake',
      latency: Duration.zero,
    );
  }
}

class _ConfigurationFailingStt implements LiveListeningSttEngine {
  const _ConfigurationFailingStt(this.issue);

  final SttConfigurationIssue issue;

  @override
  Future<SttResult> transcribe(Float32List samples) {
    throw SttConfigException('test configuration is unavailable', issue: issue);
  }
}

const sttConfigurationFailureFixture = SttConfigurationIssue.groqApiKey;

/// An engine whose provider cannot be reached.
class _UnreachableStt implements SttEngine {
  const _UnreachableStt();

  @override
  Future<SttResult> transcribe(Float32List samples) async =>
      throw const SttUnavailableException('unreachable');
}

/// Live-listening fake (system-STT marker): owns the mic, so the controller
/// must skip its record+VAD capture stage.
class FakeLiveStt implements LiveListeningSttEngine {
  FakeLiveStt(this.text);

  final String text;
  var calls = 0;

  @override
  Future<SttResult> transcribe(Float32List samples) async {
    calls++;
    return SttResult(text: text, engine: 'system', latency: Duration.zero);
  }
}

/// Live engine whose recognition the test ends.
class GatedLiveStt implements LiveListeningSttEngine {
  final gate = Completer<void>();

  @override
  Future<SttResult> transcribe(Float32List samples) async {
    await gate.future;
    return const SttResult(
      text: 'next',
      engine: 'system',
      latency: Duration.zero,
    );
  }
}

/// Live engine that reports the recognizer's ready signal, here twice, as a
/// platform can.
class SignallingLiveStt implements ListeningSignalSttEngine {
  var calls = 0;

  @override
  Future<SttResult> transcribe(Float32List samples) =>
      throw StateError('the signalling form is used');

  @override
  Future<SttResult> transcribeLive({
    required void Function() onListening,
  }) async {
    calls++;
    onListening();
    onListening();
    return const SttResult(
      text: 'next',
      engine: 'system',
      latency: Duration.zero,
    );
  }
}

/// Records cue order; a cue can be made to throw like a failing channel.
class RecordingFeedback extends FakeVoiceFeedback {
  final events = <String>[];

  /// Cues and playback ducking in the order they were requested.
  final timeline = <String>[];
  bool failCues = false;
  bool failDucking = false;

  @override
  void duckPlayback() {
    timeline.add('duck');
    super.duckPlayback();
    if (failDucking) throw StateError('focus channel down');
  }

  @override
  void restorePlayback() {
    timeline.add('restore');
    super.restorePlayback();
    if (failDucking) throw StateError('focus channel down');
  }

  @override
  void playCaptureReady() {
    events.add('ready');
    timeline.add('ready');
    super.playCaptureReady();
    if (failCues) throw StateError('cue channel down');
  }

  @override
  void playOutcome() {
    events.add('outcome');
    timeline.add('outcome');
    super.playOutcome();
    if (failCues) throw StateError('cue channel down');
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const frame = 512; // samples per frame (32 ms @ 16 kHz)

  late FakeWakeWord wakeWord;
  late FakeStt stt;
  late FakeVoiceAgent agent;
  late RecordingFeedback feedback;
  late DialogueItemLog dialogueItems;
  late VoiceRunGuard guard;

  /// Frames + VAD verdicts for one utterance: [speechFrames] speech then
  /// enough silence to cross the 500 ms tail.
  VoiceController controller({
    required int speechFrames,
    String transcript = 'next',
    UtteranceLanguage? language,
  }) {
    stt = FakeStt(transcript, language: language);
    final frames = <Float32List>[
      for (var i = 0; i < speechFrames + 17; i++) Float32List(frame),
    ];
    final verdicts = <bool>[
      for (var i = 0; i < speechFrames; i++) true,
      for (var i = 0; i < 17; i++) false,
    ];
    return VoiceController(
      wakeWord: wakeWord,
      pcmStreamFactory: () async => _framesOf(frames),
      vadEngineFactory: () async => FakeVad.script(verdicts),
      stt: stt,
      agent: agent,
      feedback: feedback,
      dialogueItems: dialogueItems,
      runGuard: guard,
      authenticated: true,
      microphoneGranted: true,
      foregroundServiceHealthy: true,
    );
  }

  /// A controller whose wake word is absent and whose capture yields an
  /// utterance by itself; for tests that do not care about the stages.
  VoiceController plain({
    SttEngine? engine,
    UtteranceRecorder? debugUtteranceRecorder,
  }) => VoiceController(
    debugUtteranceRecorder: debugUtteranceRecorder,
    wakeWord: wakeWord,
    pcmStreamFactory: () async => Stream.fromIterable(<Float32List>[
      for (var i = 0; i < 32; i++) Float32List(frame),
    ]),
    vadEngineFactory: () async => FakeVad.script(<bool>[
      for (var i = 0; i < 15; i++) true,
      for (var i = 0; i < 17; i++) false,
    ]),
    stt: engine ?? FakeStt('next'),
    agent: agent,
    feedback: feedback,
    dialogueItems: dialogueItems,
    runGuard: guard,
  );

  setUp(() {
    wakeWord = FakeWakeWord();
    agent = FakeVoiceAgent(<AgentRunReport>[agentReport()]);
    feedback = RecordingFeedback();
    dialogueItems = DialogueItemLog();
    guard = VoiceRunGuard();
  });

  VoiceController terminalController(WakeWordEngine adapter) =>
      VoiceController(
        wakeWord: adapter,
        pcmStreamFactory: () async => Stream<Float32List>.empty(),
        vadEngineFactory: () async => FakeVad.script(<bool>[]),
        stt: FakeStt('next'),
        agent: agent,
        feedback: feedback,
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );

  group('wake engine start failure', () {
    VoiceController failureController(
      FakeWakeWord engine, {
      WakeWordErrorBridge? bridge,
    }) {
      final c = VoiceController(
        wakeWord: engine,
        wakeWordErrorBridge: bridge,
        pcmStreamFactory: () async => const Stream<Float32List>.empty(),
        vadEngineFactory: () async => FakeVad.script(const <bool>[]),
        stt: FakeStt('next'),
        agent: agent,
        feedback: feedback,
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );
      addTearDown(c.dispose);
      return c;
    }

    for (final reportThroughBridge in <bool>[true, false]) {
      test(
        'a start that always fails is attempted exactly twice, then the '
        'engine stays unavailable until a visible enable '
        '(bridge report: $reportThroughBridge)',
        () async {
          final bridge = WakeWordErrorBridge();
          final engine = FailingWakeWord(
            failures: 1 << 20,
            bridge: bridge,
            reportThroughBridge: reportThroughBridge,
          );
          final c = failureController(engine, bridge: bridge);

          await c.start();
          await pumpEventQueue();

          expect(engine.starts, 2);
          expect(c.state, VoicePipelineState.idle);
          expect(c.lastResult, isA<VoiceRunUnavailable>());

          // Gate changes and time do not re-arm an engine that stays
          // unavailable.
          await c.setMicrophoneGranted(false);
          await c.setMicrophoneGranted(true);
          await c.setForegroundServiceHealthy(false);
          await c.setForegroundServiceHealthy(true);
          await pumpEventQueue();
          await Future<void>.delayed(const Duration(seconds: 1));
          expect(engine.starts, 2);
          expect(c.state, VoicePipelineState.idle);

          // A visible enable gets a fresh attempt and a fresh retry.
          await c.setListeningWanted(true);
          await pumpEventQueue();
          expect(engine.starts, 4);
          expect(c.state, VoicePipelineState.idle);
          expect(c.lastResult, isA<VoiceRunUnavailable>());
        },
      );
    }

    test('turning the wake setting off and on again retries once more',
        () async {
      final bridge = WakeWordErrorBridge();
      final engine = FailingWakeWord(failures: 1 << 20, bridge: bridge);
      final c = failureController(engine, bridge: bridge);
      await c.start();
      await pumpEventQueue();
      expect(engine.starts, 2);

      await c.setWakeWordEnabled(false);
      await c.setWakeWordEnabled(true);
      await pumpEventQueue();

      expect(engine.starts, 4);
    });

    test('a transient failure followed by success re-arms normally', () async {
      final bridge = WakeWordErrorBridge();
      final engine = FailingWakeWord(failures: 1, bridge: bridge);
      final c = failureController(engine, bridge: bridge);

      await c.start();
      await pumpEventQueue();

      expect(engine.starts, 2);
      expect(c.state, VoicePipelineState.listening);
      expect(c.lastResult, isNull);

      // The budget is restored by the success: a later capture failure gets
      // its own single retry.
      bridge.report(StateError('capture terminated'), StackTrace.current);
      await pumpEventQueue();
      expect(engine.starts, 3);
      expect(c.state, VoicePipelineState.listening);
    });
  });

  test('start() arms the wake word and enters listening', () async {
    final c = controller(speechFrames: 15);
    addTearDown(c.dispose);
    await c.start();
    expect(c.state, VoicePipelineState.listening);
    expect(wakeWord.starts, 1);
  });

  test('missing personal wake configuration leaves tap-to-talk available',
      () async {
    const unavailableReason = 'wake word unavailable; tap-to-talk only';
    final c = VoiceController(
      pcmStreamFactory: () async => const Stream<Float32List>.empty(),
      vadEngineFactory: () async => FakeVad.script(const <bool>[]),
      stt: FakeStt('next'),
      agent: agent,
      feedback: feedback,
      wakeWordUnavailableReason: unavailableReason,
      authenticated: true,
      microphoneGranted: true,
      foregroundServiceHealthy: true,
    );
    addTearDown(c.dispose);

    await c.start();

    expect(c.state, VoicePipelineState.idle);
    expect(
      c.lastResult,
      isA<VoiceRunUnavailable>().having(
        (result) => result.reason,
        'reason',
        unavailableReason,
      ),
    );
  });

  test(
    'terminal PCM completion automatically re-arms through the controller',
    () async {
      final sink = TerminalWakeSink();
      final pcm = TerminalPcmFactory();
      final adapter = FrameFedWakeWordAdapter(
        sink: sink,
        pcmStreamFactory: pcm.call,
      );
      final c = terminalController(adapter);

      final firstStart = sink.expectNextStart();
      await c.start();
      await firstStart.future;
      expect(c.state, VoicePipelineState.listening);

      final terminalStop = sink.expectNextStop();
      final secondStart = sink.expectNextStart();
      unawaited(pcm.controllers.single.close());
      await terminalStop.future;
      await pcm.releases.single.future;
      await secondStart.future;
      await Future<void>.delayed(Duration.zero);

      expect(c.state, VoicePipelineState.listening);
      expect(sink.starts, 2);
      expect(sink.stops, 1);
      expect(pcm.calls, 2);
      expect(pcm.activeStreams, 1);

      c.dispose();
      await pcm.releases.last.future;
    },
  );

  test(
    'terminal PCM completion concurrent with stop does not re-arm',
    () async {
      final sink = TerminalWakeSink();
      final pcm = TerminalPcmFactory(gateRelease: true);
      final adapter = FrameFedWakeWordAdapter(
        sink: sink,
        pcmStreamFactory: pcm.call,
      );
      final c = terminalController(adapter);

      final firstStart = sink.expectNextStart();
      await c.start();
      await firstStart.future;
      expect(c.state, VoicePipelineState.listening);

      unawaited(pcm.controllers.single.close());
      await pcm.cancellationStarts.single.future;
      final stop = c.stop();
      pcm.releaseLatest();

      await stop;
      await pcm.releases.single.future;

      expect(c.state, VoicePipelineState.idle);
      expect(sink.starts, 1);
      expect(sink.stops, 1);
      expect(pcm.calls, 1);
      expect(pcm.activeStreams, 0);

      c.dispose();
    },
  );

  test('terminal PCM error concurrent with stop does not re-arm', () async {
    final sink = TerminalWakeSink();
    final pcm = TerminalPcmFactory(gateRelease: true);
    final adapter = FrameFedWakeWordAdapter(
      sink: sink,
      pcmStreamFactory: pcm.call,
    );
    final c = terminalController(adapter);

    final firstStart = sink.expectNextStart();
    await c.start();
    await firstStart.future;
    expect(c.state, VoicePipelineState.listening);

    pcm.controllers.single.addError(StateError('pcm source failed'));
    await pcm.cancellationStarts.single.future;
    final stop = c.stop();
    pcm.releaseLatest();

    await stop;
    await pcm.releases.single.future;

    expect(c.state, VoicePipelineState.idle);
    expect(sink.starts, 1);
    expect(sink.stops, 1);
    expect(pcm.calls, 1);
    expect(pcm.activeStreams, 0);

    c.dispose();
  });

  test(
    'terminal PCM error automatically re-arms without an async error',
    () async {
      final sink = TerminalWakeSink();
      final pcm = TerminalPcmFactory();
      final adapter = FrameFedWakeWordAdapter(
        sink: sink,
        pcmStreamFactory: pcm.call,
      );
      final c = terminalController(adapter);

      final firstStart = sink.expectNextStart();
      await c.start();
      await firstStart.future;
      expect(c.state, VoicePipelineState.listening);

      final terminalStop = sink.expectNextStop();
      final secondStart = sink.expectNextStart();
      pcm.controllers.single.addError(StateError('pcm source failed'));
      await terminalStop.future;
      await pcm.releases.single.future;
      await secondStart.future;
      await Future<void>.delayed(Duration.zero);

      expect(c.state, VoicePipelineState.listening);
      expect(sink.starts, 2);
      expect(sink.stops, 1);
      expect(pcm.calls, 2);
      expect(pcm.activeStreams, 1);

      c.dispose();
      await pcm.releases.last.future;
    },
  );

  group('a recognised utterance becomes one agent run', () {
    test('wake → capture → stt → agent → feedback; the transcript reaches '
        'the agent and the reply is the result', () async {
      final c = controller(speechFrames: 15, transcript: 'włącz Sanah');
      addTearDown(c.dispose);
      await c.start();

      wakeWord.trigger();
      await Future<void>.delayed(Duration.zero);
      for (var i = 0; i < 100 && c.state != VoicePipelineState.feedback; i++) {
        await Future<void>.delayed(const Duration(milliseconds: 1));
      }

      expect(c.state, VoicePipelineState.feedback);
      expect(c.lastTranscript, 'włącz Sanah');
      expect(agent.utterances, <String>['włącz Sanah']);
      expect(stt.calls, 1);
      final result = c.lastResult;
      expect(result, isA<VoiceRunAgentEnded>());
      expect((result! as VoiceRunAgentEnded).report.result.replyText, 'Done.');

      // The latency record has the stages of the new pipeline.
      expect(c.latencyLog, hasLength(1));
      final record = c.latencyLog.single;
      expect(record.sttEngine, 'fake');
      expect(record.transcript, 'włącz Sanah');
      expect(record.toString(), contains('agent='));
      expect(record.tail, record.stt + record.agent);
    });

    test('the agent run gets the run ticket of this capture', () async {
      final c = controller(speechFrames: 15);
      addTearDown(c.dispose);
      await c.tapToTalk();
      expect(agent.tickets.single.isCurrent, isTrue);
    });

    test('tap-to-talk enters at capture without the wake word', () async {
      final c = controller(speechFrames: 15);
      addTearDown(c.dispose);
      await c.tapToTalk();
      expect(c.state, VoicePipelineState.feedback);
      expect(agent.utterances, hasLength(1));
      expect(wakeWord.starts, 0);
    });

    test('input while a run is in progress is ignored', () async {
      final c = controller(speechFrames: 15);
      addTearDown(c.dispose);
      // Not awaited: the second tap lands while the first pass is busy and
      // must be dropped (state machine: ignore new input while busy).
      final first = c.tapToTalk();
      final second = c.tapToTalk();
      await Future.wait(<Future<void>>[first, second]);
      expect(stt.calls, 1);
      expect(agent.utterances, hasLength(1));
      expect(feedback.outcomeCount, 1);
    });

    test('a too-short burst is discarded: no STT, no agent run, a "nothing '
        'heard" result', () async {
      final c = controller(speechFrames: 3); // 96 ms < 300 ms minimum
      addTearDown(c.dispose);
      await c.start();
      wakeWord.trigger();
      for (var i = 0; i < 100 && c.state != VoicePipelineState.feedback; i++) {
        await Future<void>.delayed(const Duration(milliseconds: 1));
      }
      expect(stt.calls, 0);
      expect(agent.utterances, isEmpty);
      expect(c.lastResult, isA<VoiceRunNoSpeech>());
    });

    test('an empty transcript is not sent to the agent', () async {
      final c = controller(speechFrames: 15, transcript: '   ');
      addTearDown(c.dispose);
      await c.tapToTalk();
      expect(agent.utterances, isEmpty);
      expect(c.lastResult, isA<VoiceRunNoSpeech>());
      expect(c.state, VoicePipelineState.feedback);
    });

    test(
      'tap-to-talk stays in capture while its PCM stream remains open',
      () async {
        final captureEntered = Completer<void>();
        final pcmStreamListening = Completer<void>();
        final pcmInput = StreamController<Float32List>(
          onListen: pcmStreamListening.complete,
          sync: true,
        );
        stt = FakeStt('next');
        final vad = FakeVad.script(const <bool>[false]);
        final c = VoiceController(
          wakeWord: wakeWord,
          pcmStreamFactory: () async => pcmInput.stream,
          vadEngineFactory: () async => vad,
          stt: stt,
          agent: agent,
          feedback: feedback,
        );
        void observeCapture() {
          if (c.state == VoicePipelineState.capture &&
              !captureEntered.isCompleted) {
            captureEntered.complete();
          }
        }

        c.addListener(observeCapture);
        addTearDown(() async {
          c.removeListener(observeCapture);
          await pcmInput.close();
          c.dispose();
        });

        final capturePipeline = c.tapToTalk();
        await captureEntered.future;
        await pcmStreamListening.future;
        pcmInput.add(Float32List(frame));

        expect(c.state, VoicePipelineState.capture);
        expect(c.lastResult, isNull);
        expect(vad.observedFrameCount, greaterThan(0));
        expect(stt.calls, 0);

        await pcmInput.close();
        await capturePipeline;

        expect(c.state, VoicePipelineState.feedback);
        expect(c.lastResult, isA<VoiceRunNoSpeech>());
        expect(stt.calls, 0);
      },
    );
  });

  group('cues', () {
    test('one capture-ready cue after the first frame and one outcome cue '
        'after the terminal result, in that order', () async {
      final c = controller(speechFrames: 15);
      addTearDown(c.dispose);

      await c.tapToTalk();

      // 32 frames were delivered; the cue still plays once.
      expect(feedback.events, <String>['ready', 'outcome']);
    });

    test('the ready cue plays before the speech is recognised, not after',
        () async {
      final gated = GatedStt();
      final c = plain(engine: gated);
      addTearDown(c.dispose);

      final run = c.tapToTalk();
      for (var i = 0; i < 50 && c.state != VoicePipelineState.stt; i++) {
        await Future<void>.delayed(const Duration(milliseconds: 1));
      }
      expect(feedback.events, <String>['ready']);

      gated.gate.complete();
      await run;
      expect(feedback.events, <String>['ready', 'outcome']);
    });

    test('a live-listening engine without a ready signal gets the outcome '
        'cue only', () async {
      final c = VoiceController(
        wakeWord: wakeWord,
        pcmStreamFactory: () async => throw StateError('record touched'),
        vadEngineFactory: () async => throw StateError('vad touched'),
        stt: FakeLiveStt('next'),
        agent: agent,
        feedback: feedback,
      );
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(feedback.events, <String>['outcome']);
    });

    test('a live-listening engine reporting ready gets one capture-ready cue '
        'however often it reports', () async {
      final live = SignallingLiveStt();
      final c = VoiceController(
        wakeWord: wakeWord,
        pcmStreamFactory: () async => throw StateError('record touched'),
        vadEngineFactory: () async => throw StateError('vad touched'),
        stt: live,
        agent: agent,
        feedback: feedback,
      );
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(live.calls, 1);
      expect(feedback.events, <String>['ready', 'outcome']);
    });

    test('a failure ends the run with one outcome cue as well', () async {
      agent = FakeVoiceAgent(<AgentRunReport>[
        agentReport(
          end: AgentRunEnd.providerFailed,
          reply: null,
          fault: const ProviderFault(FaultClass.serverError),
        ),
      ]);
      final c = controller(speechFrames: 15);
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(feedback.outcomeCount, 1);
    });

    test('cue failures never change the outcome of the run', () async {
      feedback.failCues = true;
      final c = controller(speechFrames: 15);
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(c.state, VoicePipelineState.feedback);
      expect(agent.utterances, hasLength(1));
      final result = c.lastResult;
      expect(result, isA<VoiceRunAgentEnded>());
      expect((result! as VoiceRunAgentEnded).report.result.replyText, 'Done.');
    });

    test('a retired run plays no outcome cue', () async {
      agent.whileRunning = () async => guard.retire(VoiceRunRetirement.stop);
      final c = controller(speechFrames: 15);
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(feedback.events, <String>['ready']);
    });
  });

  group('playback ducking', () {
    test('is requested before the ready cue and ends with the capture, before '
        'the speech is recognised', () async {
      final gated = GatedStt();
      final c = plain(engine: gated);
      addTearDown(c.dispose);

      final run = c.tapToTalk();
      for (var i = 0; i < 50 && c.state != VoicePipelineState.stt; i++) {
        await Future<void>.delayed(const Duration(milliseconds: 1));
      }
      expect(feedback.timeline, <String>['duck', 'ready', 'restore']);
      expect(feedback.playbackDucked, isFalse);

      gated.gate.complete();
      await run;
      expect(feedback.timeline, <String>[
        'duck',
        'ready',
        'restore',
        'outcome',
      ]);
    });

    test('a wake word run ducks once and restores once', () async {
      final c = controller(speechFrames: 15);
      addTearDown(c.dispose);
      await c.start();

      wakeWord.trigger();
      for (var i = 0; i < 200 && agent.utterances.isEmpty; i++) {
        await Future<void>.delayed(const Duration(milliseconds: 1));
      }

      expect(feedback.duckCount, 1);
      expect(feedback.restoreCount, 1);
      expect(feedback.playbackDucked, isFalse);
    });

    test('a live-listening engine is ducked until its recognition returned',
        () async {
      final live = GatedLiveStt();
      final c = VoiceController(
        wakeWord: wakeWord,
        pcmStreamFactory: () async => throw StateError('record touched'),
        vadEngineFactory: () async => throw StateError('vad touched'),
        stt: live,
        agent: agent,
        feedback: feedback,
      );
      addTearDown(c.dispose);

      final run = c.tapToTalk();
      await Future<void>.delayed(const Duration(milliseconds: 5));
      expect(feedback.playbackDucked, isTrue);
      expect(feedback.restoreCount, 0);

      live.gate.complete();
      await run;
      expect(feedback.playbackDucked, isFalse);
      expect(feedback.restoreCount, 1);
    });

    test('Stop while a live recognizer still listens restores at once',
        () async {
      final live = GatedLiveStt();
      final c = VoiceController(
        wakeWord: wakeWord,
        pcmStreamFactory: () async => throw StateError('record touched'),
        vadEngineFactory: () async => throw StateError('vad touched'),
        stt: live,
        agent: agent,
        feedback: feedback,
        runGuard: guard,
      );
      addTearDown(c.dispose);

      final run = c.tapToTalk();
      await Future<void>.delayed(const Duration(milliseconds: 5));
      expect(feedback.playbackDucked, isTrue);

      guard.retire(VoiceRunRetirement.stop);
      await Future<void>.delayed(const Duration(milliseconds: 5));

      // The recognizer has not returned and cannot be cancelled; the music
      // is back anyway.
      expect(feedback.playbackDucked, isFalse);
      live.gate.complete();
      await run;
      expect(feedback.restoreCount, 1);
    });

    test('a run without speech restores', () async {
      final c = controller(speechFrames: 1);
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(feedback.duckCount, 1);
      expect(feedback.playbackDucked, isFalse);
    });

    test('a failing capture source restores', () async {
      final c = VoiceController(
        wakeWord: wakeWord,
        pcmStreamFactory: () async => throw StateError('mic busy'),
        vadEngineFactory: () async => FakeVad.script(<bool>[]),
        stt: FakeStt('next'),
        agent: agent,
        feedback: feedback,
      );
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(feedback.duckCount, 1);
      expect(feedback.playbackDucked, isFalse);
    });

    test('a failing focus channel changes no outcome and delays nothing',
        () async {
      feedback.failDucking = true;
      final c = controller(speechFrames: 15);
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(c.state, VoicePipelineState.feedback);
      expect(agent.utterances, hasLength(1));
      expect(c.lastResult, isA<VoiceRunAgentEnded>());
    });
  });

  group('agent assets that do not load', () {
    /// The agent as the composition builds it when the load fails.
    Future<VoiceAgent> agentOverBrokenAssets(
      Map<String, List<int>> files, {
      List<String>? causes,
    }) => composeVoiceAgent(
      loadAssets: () => AgentAssets.load(
        memoryAssetLoader(files),
        providerDescriptors,
        VoiceToolRegistry.schemas,
      ),
      compose: (assets) => fail('the agent must not be composed'),
      onAssetsUnusable: (cause) => causes?.add(cause.message),
    );

    final brokenAssets = <String, Map<String, List<int>>>{
      'an unreadable policy asset': <String, List<int>>{},
      'a policy that is not valid JSON': <String, List<int>>{
        agentPolicyAsset: utf8.encode('{not json'),
      },
    };

    for (final entry in brokenAssets.entries) {
      test(
        'with ${entry.key} the controller is built and a recognised '
        'utterance ends in the typed configuration fault',
        () async {
          final causes = <String>[];
          final composed = await agentOverBrokenAssets(
            entry.value,
            causes: causes,
          );
          final c = VoiceController(
            wakeWord: wakeWord,
            pcmStreamFactory: () async => Stream.fromIterable(<Float32List>[
              for (var i = 0; i < 32; i++) Float32List(frame),
            ]),
            vadEngineFactory: () async => FakeVad.script(<bool>[
              for (var i = 0; i < 15; i++) true,
              for (var i = 0; i < 17; i++) false,
            ]),
            stt: FakeStt('next track'),
            agent: composed,
            feedback: feedback,
            dialogueItems: dialogueItems,
            runGuard: guard,
          );
          addTearDown(c.dispose);

          await c.tapToTalk();

          expect(causes, hasLength(1));
          expect(c.state, VoicePipelineState.feedback);
          final result = c.lastResult! as VoiceRunAgentEnded;
          expect(result.report.result.end, AgentRunEnd.configurationFault);
          expect(
            result.report.result.fault?.kind,
            FaultClass.configuration,
          );
          expect(result.report.result.outcomes, isEmpty);
          expect(result.report.result.replyText, isNull);
          expect(result.report.providerId, isNull);
          expect(feedback.outcomeCount, 1);
        },
      );
    }

    test('the fault is written to the diagnostic log by class only', () async {
      final lines = <String>[];
      final previous = debugPrint;
      debugPrint = (message, {wrapWidth}) => lines.add(message ?? '');
      addTearDown(() => debugPrint = previous);
      final composed = await agentOverBrokenAssets(<String, List<int>>{});
      final c = VoiceController(
        wakeWord: wakeWord,
        pcmStreamFactory: () async => Stream.fromIterable(<Float32List>[
          for (var i = 0; i < 32; i++) Float32List(frame),
        ]),
        vadEngineFactory: () async => FakeVad.script(<bool>[
          for (var i = 0; i < 15; i++) true,
          for (var i = 0; i < 17; i++) false,
        ]),
        stt: FakeStt('next track'),
        agent: composed,
        feedback: feedback,
        runGuard: guard,
      );
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(
        lines,
        contains(
          '[voice] agent run ended: configurationFault '
          'fault=configuration provider=none',
        ),
      );
    });

    test('loadable assets compose the real agent', () async {
      final fake = FakeVoiceAgent();
      final composed = await composeVoiceAgent(
        loadAssets: loadShippedAssets,
        compose: (assets) => fake,
        onAssetsUnusable: (cause) => fail('unexpected: ${cause.message}'),
      );

      expect(composed, same(fake));
    });
  });

  group('state of the previous run', () {
    test('is cleared when a new capture begins', () async {
      agent = FakeVoiceAgent(<AgentRunReport>[
        agentReport(reply: 'first reply'),
        agentReport(reply: 'second reply'),
      ]);
      final c = controller(speechFrames: 15, transcript: 'first');
      addTearDown(c.dispose);
      await c.tapToTalk();
      dialogueItems.add(const DialogueQuestionItem('Which one?', spoken: true));
      expect(c.lastTranscript, 'first');
      expect(c.lastResult, isA<VoiceRunAgentEnded>());

      final gated = GatedStt();
      c.setSttEngine(gated);
      final second = c.tapToTalk();
      for (var i = 0; i < 50 && c.state != VoicePipelineState.stt; i++) {
        await Future<void>.delayed(const Duration(milliseconds: 1));
      }

      expect(c.state, VoicePipelineState.stt);
      expect(c.lastTranscript, isNull);
      expect(c.lastResult, isNull);
      expect(dialogueItems.items, isEmpty);

      gated.gate.complete();
      await second;
      expect(c.lastTranscript, 'second');
    });

    test('is gone from the presentation while the next capture runs', () async {
      agent = FakeVoiceAgent(<AgentRunReport>[
        agentReport(reply: 'first reply'),
        agentReport(reply: 'second reply'),
      ]);
      final c = controller(speechFrames: 15, transcript: 'first');
      addTearDown(c.dispose);
      await c.tapToTalk();
      dialogueItems.add(const DialogueQuestionItem('Which one?', spoken: true));
      expect(c.presentation.heardText, 'first');
      expect((c.presentation.reply as ReplyShown).text, 'first reply');
      expect(c.presentation.dialogue, hasLength(1));

      final gated = GatedStt();
      c.setSttEngine(gated);
      final second = c.tapToTalk();
      for (var i = 0; i < 50 && c.state != VoicePipelineState.stt; i++) {
        await Future<void>.delayed(const Duration(milliseconds: 1));
      }

      expect(c.presentation.isEmpty, isTrue);

      gated.gate.complete();
      await second;
      expect(c.presentation.heardText, 'second');
      expect((c.presentation.reply as ReplyShown).text, 'second reply');
      expect(c.presentation.dialogue, isEmpty);
    });

    test('a question asked during the run reaches the screen at once', () async {
      final c = controller(speechFrames: 15);
      addTearDown(c.dispose);
      var notified = 0;
      c.addListener(() => notified++);

      dialogueItems.add(const DialogueQuestionItem('Which one?', spoken: true));

      expect(notified, 1);
      expect(c.presentation.dialogue.single.text, 'Which one?');
    });
  });

  group('an agent failure ends the run visibly', () {
    for (final variant in RateLimitVariant.values) {
      test('rate limit ${variant.name} is the terminal result, the other '
          'provider is not tried', () async {
        agent = FakeVoiceAgent(<AgentRunReport>[
          agentReport(
            providerId: 'groq',
            end: AgentRunEnd.providerFailed,
            reply: null,
            fault: ProviderFault(
              FaultClass.rateLimited,
              httpStatus: 429,
              rateLimit: variant,
            ),
          ),
        ]);
        final c = controller(speechFrames: 15);
        addTearDown(c.dispose);

        await c.tapToTalk();

        expect(c.state, VoicePipelineState.feedback);
        final result = c.lastResult! as VoiceRunAgentEnded;
        expect(result.report.providerId, 'groq');
        expect(result.report.result.end, AgentRunEnd.providerFailed);
        expect(result.report.result.fault!.rateLimit, variant);
        expect(result.report.result.replyText, isNull);
        expect(agent.utterances, hasLength(1)); // one run, no second attempt
      });
    }

    test('a failure after a verified action keeps that outcome', () async {
      agent = FakeVoiceAgent(<AgentRunReport>[
        agentReport(
          end: AgentRunEnd.replyFailed,
          reply: null,
          fault: const ProviderFault(FaultClass.networkError),
          outcomes: const <OutcomeRecord>[
            OutcomeRecord(
              outcome: ToolOutcome(ToolStatus.verified),
              step: 1,
              callId: 'c1',
              tool: 'skip_to_next',
            ),
          ],
        ),
      ]);
      final c = controller(speechFrames: 15);
      addTearDown(c.dispose);

      await c.tapToTalk();

      final result = c.lastResult! as VoiceRunAgentEnded;
      expect(result.report.result.end, AgentRunEnd.replyFailed);
      expect(result.report.result.outcomes.single.outcome.status,
          ToolStatus.verified);
    });

    test('the wake word re-arms after the cooldown, whatever the failure',
        () {
      fakeAsync((async) {
        agent = FakeVoiceAgent(<AgentRunReport>[
          agentReport(
            end: AgentRunEnd.providerFailed,
            reply: null,
            fault: const ProviderFault(FaultClass.serverError),
          ),
        ]);
        final c = controller(speechFrames: 15);
        addTearDown(c.dispose);
        unawaited(c.start());
        async.flushMicrotasks();
        wakeWord.trigger();
        for (var i = 0; i < 200 && c.state != VoicePipelineState.feedback; i++) {
          async.flushMicrotasks();
          async.elapse(const Duration(milliseconds: 1));
        }
        expect(c.state, VoicePipelineState.feedback);

        async.elapse(AppConfig.voiceCommandCooldown);
        async.flushMicrotasks();

        expect(c.state, VoicePipelineState.listening);
        expect(wakeWord.starts, 2);
      });
    });
  });

  group('cancellation', () {
    test('Stop during the agent run leaves no result, no cue and no re-arm',
        () {
      fakeAsync((async) {
        agent = FakeVoiceAgent(<AgentRunReport>[
          agentReport(end: AgentRunEnd.cancelled, reply: null),
        ])..whileRunning = () async => guard.retire(VoiceRunRetirement.stop);
        final c = controller(speechFrames: 15);
        addTearDown(c.dispose);
        unawaited(c.start());
        async.flushMicrotasks();
        wakeWord.trigger();
        for (var i = 0; i < 200 && agent.utterances.isEmpty; i++) {
          async.flushMicrotasks();
          async.elapse(const Duration(milliseconds: 1));
        }
        async.elapse(AppConfig.voiceCommandCooldown * 3);
        async.flushMicrotasks();

        expect(agent.utterances, hasLength(1));
        expect(c.state, VoicePipelineState.idle);
        expect(c.lastResult, isNull);
        expect(feedback.outcomeCount, 0);
        expect(wakeWord.starts, 1);
      });
    });

    test('a mutation already sent when Stop arrives is still reported, not '
        'cancelled', () async {
      agent = FakeVoiceAgent(<AgentRunReport>[
        agentReport(
          end: AgentRunEnd.cancelled,
          reply: null,
          outcomes: const <OutcomeRecord>[
            OutcomeRecord(
              outcome: ToolOutcome(ToolStatus.unknown),
              step: 1,
              callId: 'c1',
              tool: 'skip_to_next',
            ),
          ],
        ),
      ])..whileRunning = () async => guard.retire(VoiceRunRetirement.stop);
      final c = controller(speechFrames: 15);
      addTearDown(c.dispose);

      await c.tapToTalk();
      // A cancelled command completes without waiting for late work; the
      // agent run that already sent its mutation
      // reports the outcome when it returns.
      await pumpEventQueue();

      expect(c.state, VoicePipelineState.idle);
      final result = c.lastResult! as VoiceRunAgentEnded;
      expect(result.report.result.outcomes.single.outcome.status,
          ToolStatus.unknown);
      expect(feedback.outcomeCount, 0);
    });
  });

  test('Spotify absence does not disarm listening', () async {
    final c = controller(speechFrames: 15);
    addTearDown(c.dispose);
    await c.start();
    expect(c.state, VoicePipelineState.listening);

    // ignore: deprecated_member_use_from_same_package
    await c.setSpotifyActive(false);
    expect(c.state, VoicePipelineState.listening);
    expect(wakeWord.stops, 0);

    // ignore: deprecated_member_use_from_same_package
    await c.setSpotifyActive(true);
    expect(c.state, VoicePipelineState.listening);
    expect(wakeWord.starts, 1);
  });

  test('rapid eligibility changes do not strand wake listening', () async {
    final delayedWake = DelayedWakeWord();
    wakeWord = delayedWake;
    final c = controller(speechFrames: 15);
    addTearDown(c.dispose);

    final initialArm = c.start();
    await delayedWake.started.future;

    // Both changes arrive while native start is still in flight. The stale
    // arm must stop once, then the final eligible state must re-arm.
    final loggedOut = c.setAuthenticated(false);
    final loggedIn = c.setAuthenticated(true);
    delayedWake.releaseStart.complete();
    await Future.wait(<Future<void>>[initialArm, loggedOut, loggedIn]);

    expect(c.state, VoicePipelineState.listening);
    expect(delayedWake.starts, 2);
    expect(delayedWake.stops, 1);
  });

  test(
    'dispose() releases the wake-word engine native resources',
    () async {
      final c = controller(speechFrames: 15);
      await c.start();
      expect(wakeWord.disposed, 0);

      c.dispose();
      expect(
        wakeWord.disposed,
        1,
        reason: 'deleting _wakeWord?.dispose() must fail this test',
      );
    },
  );

  test(
    'wake-word setting off → never listens, tap-to-talk still works',
    () async {
      final c = controller(speechFrames: 15);
      addTearDown(c.dispose);
      await c.setWakeWordEnabled(false);
      await c.start();
      expect(c.state, VoicePipelineState.idle);
      expect(wakeWord.starts, 0);

      await c.tapToTalk();
      expect(agent.utterances, hasLength(1));
    },
  );

  group('debug utterance recording', () {
    late Directory root;

    setUp(() {
      root = Directory.systemTemp.createTempSync('voice_controller_rec_');
    });
    tearDown(() => root.deleteSync(recursive: true));

    UtteranceRecorder recorder({required bool enabled}) => UtteranceRecorder(
      storageRoot: () async => root,
      enabled: () => enabled,
      backend: () => 'groq',
    );

    List<File> filesWithSuffix(String suffix) => root
        .listSync(recursive: true)
        .whereType<File>()
        .where((f) => f.path.endsWith(suffix))
        .toList();

    test('the switch on saves the utterance the engine received', () async {
      final engine = FakeStt('next');
      final c = plain(
        engine: engine,
        debugUtteranceRecorder: recorder(enabled: true),
      );
      addTearDown(c.dispose);

      await c.tapToTalk();

      final wavs = filesWithSuffix('.wav');
      final sidecars = filesWithSuffix('.json');
      expect(wavs, hasLength(1));
      expect(sidecars, hasLength(1));
      final received = engine.lastSamples!;
      expect(wavs.single.readAsBytesSync().length, 44 + received.length * 2);
      final sidecar =
          jsonDecode(sidecars.single.readAsStringSync())
              as Map<String, Object?>;
      expect(sidecar['sample_count'], received.length);
      expect(sidecar['backend'], 'groq');
    });

    test('the switch off writes nothing', () async {
      final c = plain(debugUtteranceRecorder: recorder(enabled: false));
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(root.listSync(recursive: true), isEmpty);
    });

    test('no recorder, no files, and the run is the same', () async {
      final c = plain();
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(agent.utterances, <String>['next']);
    });
  });

  group('failures before the agent run', () {
    test('a pipeline error surfaces as a result, never throws', () async {
      stt = FakeStt('next');
      final c = VoiceController(
        wakeWord: wakeWord,
        pcmStreamFactory: () async =>
            Stream.fromIterable(<Float32List>[Float32List(frame)]),
        vadEngineFactory: () async => throw Exception('vad missing'),
        stt: stt,
        agent: agent,
        feedback: feedback,
      );
      addTearDown(c.dispose);
      await c.tapToTalk();
      expect(c.state, VoicePipelineState.feedback);
      expect(c.lastResult, isA<VoiceRunUnavailable>());
      expect(agent.utterances, isEmpty);
    });

    test('an asset-bundle miss (FlutterError — an Error, not an Exception) '
        'surfaces as a result, never an uncaught Error', () async {
      stt = FakeStt('next');
      final c = VoiceController(
        wakeWord: wakeWord,
        pcmStreamFactory: () async =>
            Stream.fromIterable(<Float32List>[Float32List(frame)]),
        vadEngineFactory: () async =>
            throw FlutterError('Unable to load asset: silero_vad.onnx'),
        stt: stt,
        agent: agent,
        feedback: feedback,
      );
      addTearDown(c.dispose);
      // Awaits cleanly: an uncaught Error would fail this future instead.
      await c.tapToTalk();
      expect(c.state, VoicePipelineState.feedback);
      expect(c.lastResult, isA<VoiceRunUnavailable>());
      expect(agent.utterances, isEmpty);
    });

    test('a programming error in a stage still ends the run visibly', () async {
      stt = FakeStt('next');
      final c = VoiceController(
        wakeWord: wakeWord,
        pcmStreamFactory: () async =>
            Stream.fromIterable(<Float32List>[Float32List(frame)]),
        vadEngineFactory: () async => throw StateError('broken'),
        stt: stt,
        agent: agent,
        feedback: feedback,
      );
      addTearDown(c.dispose);
      await c.tapToTalk();
      expect(c.state, VoicePipelineState.feedback);
      expect(c.lastResult, isA<VoiceRunUnavailable>());
    });

    test('STT configuration failure is typed, actionable, and re-arms wake',
        () {
      fakeAsync((async) {
        final frames = <Float32List>[
          for (var i = 0; i < 32; i++) Float32List(frame),
        ];
        final verdicts = <bool>[
          for (var i = 0; i < 15; i++) true,
          for (var i = 0; i < 17; i++) false,
        ];
        final c = VoiceController(
          wakeWord: wakeWord,
          pcmStreamFactory: () async => Stream.fromIterable(frames),
          vadEngineFactory: () async => FakeVad.script(verdicts),
          stt: const _ConfigurationFailingStt(sttConfigurationFailureFixture),
          agent: agent,
          feedback: feedback,
          authenticated: true,
          microphoneGranted: true,
          foregroundServiceHealthy: true,
        );
        addTearDown(c.dispose);

        unawaited(c.start());
        async.flushMicrotasks();
        expect(c.state, VoicePipelineState.listening);

        wakeWord.trigger();
        for (var i = 0; i < 200 && c.state != VoicePipelineState.feedback; i++) {
          async.flushMicrotasks();
          async.elapse(const Duration(milliseconds: 1));
        }

        expect(c.state, VoicePipelineState.feedback);
        final result = c.lastResult;
        expect(result, isA<VoiceRunSetupRequired>());
        expect(
          (result! as VoiceRunSetupRequired).issue,
          sttConfigurationFailureFixture,
        );
        expect(agent.utterances, isEmpty);

        async.elapse(AppConfig.voiceCommandCooldown);
        async.flushMicrotasks();
        expect(c.state, VoicePipelineState.listening);
        expect(wakeWord.starts, 2);
      });
    });
  });

  group('cloud STT failure', () {
    test('every engine of the chain failing is typed, runs no agent, and '
        're-arms wake listening', () {
      fakeAsync((async) {
        final c = controller(speechFrames: 15)
          ..setSttEngine(
            SttFallbackChain(const <SttChainMember>[
              SttChainMember(id: 'first', engine: _UnreachableStt()),
              SttChainMember(id: 'second', engine: _UnreachableStt()),
            ]),
          );
        addTearDown(c.dispose);
        unawaited(c.start());
        async.flushMicrotasks();
        expect(c.state, VoicePipelineState.listening);

        wakeWord.trigger();
        for (
          var i = 0;
          i < 200 && c.state != VoicePipelineState.feedback;
          i++
        ) {
          async.flushMicrotasks();
          async.elapse(const Duration(milliseconds: 1));
        }

        expect(c.state, VoicePipelineState.feedback);
        expect(c.lastResult, isA<VoiceRunSttFailed>());
        expect(c.lastTranscript, isNull);
        expect(agent.utterances, isEmpty);

        async.elapse(AppConfig.voiceCommandCooldown);
        async.flushMicrotasks();
        expect(c.state, VoicePipelineState.listening);
        expect(wakeWord.starts, 2);
      });
    });
  });

  group('speech-to-text backend', () {
    test('an unusable speech recognition configuration ends the run before '
        'the microphone opens', () async {
      var captureOpened = 0;
      final c = VoiceController(
        wakeWord: wakeWord,
        pcmStreamFactory: () async {
          captureOpened++;
          return const Stream<Float32List>.empty();
        },
        vadEngineFactory: () async => FakeVad.script(<bool>[]),
        stt: const UnconfiguredSttEngine(
          SttConfigException(
            'speech_recognition.json is unusable',
            issue: SttConfigurationIssue.speechRecognitionConfig,
          ),
        ),
        agent: agent,
        feedback: feedback,
        runGuard: guard,
      );
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(captureOpened, 0);
      expect(c.lastResult, isA<VoiceRunSetupRequired>());
      expect(
        (c.lastResult! as VoiceRunSetupRequired).issue,
        SttConfigurationIssue.speechRecognitionConfig,
      );
      expect(agent.utterances, isEmpty);
    });

    test('setSttEngine swaps the engine for the next capture', () async {
      final first = FakeStt('next');
      final second = FakeStt('pauza');
      final c = plain(engine: first);
      addTearDown(c.dispose);

      c.setSttEngine(second);
      await c.tapToTalk();

      expect(first.calls, 0);
      expect(second.calls, 1);
      expect(c.lastTranscript, 'pauza');
      expect(agent.utterances, <String>['pauza']);
    });

    test('a run in progress keeps the engine it started with, and the '
        'dialogue reads that engine', () async {
      final first = GatedStt();
      final c = plain(engine: first);
      addTearDown(c.dispose);
      expect(c.activeSttEngine, same(first));

      final run = c.tapToTalk();
      for (var i = 0; i < 50 && c.state != VoicePipelineState.stt; i++) {
        await Future<void>.delayed(const Duration(milliseconds: 1));
      }
      final swapped = FakeStt('other');
      c.setSttEngine(swapped);
      expect(c.activeSttEngine, same(first));

      first.gate.complete();
      await run;
      expect(c.activeSttEngine, same(swapped));
      expect(swapped.calls, 0);
    });

    test('a live-listening engine skips record+VAD and flows through the '
        'same agent run', () async {
      final live = FakeLiveStt('next');
      final c = VoiceController(
        wakeWord: wakeWord,
        // Both capture-stage seams throw if touched — proves the bypass.
        pcmStreamFactory: () async => throw StateError('record touched'),
        vadEngineFactory: () async => throw StateError('vad touched'),
        stt: live,
        agent: agent,
        feedback: feedback,
      );
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(c.state, VoicePipelineState.feedback);
      expect(c.lastTranscript, 'next');
      expect(live.calls, 1);
      expect(agent.utterances, <String>['next']);
      // Latency log carries the engine tag for the A/B report.
      expect(c.latencyLog.single.sttEngine, 'system');
    });
  });

  group('utterance language', () {
    test('a result with a language reaches the agent as its English name',
        () async {
      final c = controller(
        speechFrames: 15,
        language: UtteranceLanguage.fromReport('polish'),
      );
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(agent.languages.single!.name, 'Polish');
    });

    test('a language other than Polish or English reaches the agent as its '
        'English name', () async {
      final c = controller(
        speechFrames: 15,
        language: UtteranceLanguage.fromReport('de'),
      );
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(agent.languages.single!.name, 'German');
    });

    test('a result without a language reaches the agent without one',
        () async {
      final c = controller(speechFrames: 15);
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(agent.languages.single, isNull);
    });
  });

  group('voice latency log line', () {
    // Grammar of the latency log line: timings, the engine that
    // answered, the tail and the reported language; metadata only.
    String latencyLine(List<String> lines) =>
        lines.singleWhere((l) => l.startsWith('[voice] voice latency:'));

    test('names the reported language from the fixed table', () async {
      final lines = captureDebugPrint();
      final c = controller(
        speechFrames: 15,
        transcript: 'puść Metallica',
        language: UtteranceLanguage.fromReport('pol'),
      );
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(
        latencyLine(lines),
        matches(
          RegExp(
            r'^\[voice\] voice latency: capture=\d+ms stt=\d+ms\(fake\) '
            r'agent=\d+ms tail=\d+ms lang=Polish$',
          ),
        ),
      );
    });

    test('says none when the backend reported no language', () async {
      final lines = captureDebugPrint();
      final c = controller(speechFrames: 15, transcript: 'puść Metallica');
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(
        latencyLine(lines),
        matches(
          RegExp(
            r'^\[voice\] voice latency: capture=\d+ms stt=\d+ms\(fake\) '
            r'agent=\d+ms tail=\d+ms lang=none$',
          ),
        ),
      );
    });
  });
}
