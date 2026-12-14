import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/voice/android_pcm_stream.dart';
import 'package:rubato/voice/openwakeword.dart';
import 'package:rubato/voice/pcm_recorder.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/vad.dart';
import 'package:rubato/voice/voice_agent.dart';
import 'package:rubato/voice/voice_controller.dart';
import 'package:rubato/voice/voice_feedback.dart';
import 'package:rubato/voice/wake_word.dart';

import '../helpers/agent_test_support.dart';

class FakeVad implements VadEngine {
  FakeVad(this.verdicts);

  final Iterator<bool> verdicts;

  @override
  bool isSpeech(Float32List frame) =>
      verdicts.moveNext() ? verdicts.current : false;

  @override
  void reset() {}

  @override
  void dispose() {}
}

class FakeStt implements SttEngine {
  FakeStt(this.text);

  final String text;
  var calls = 0;

  @override
  Future<SttResult> transcribe(Float32List samples) async {
    calls++;
    return SttResult(text: text, engine: 'fake', latency: Duration.zero);
  }
}

/// Fake frame-fed sink capturing the frames pushed in and the onWake callback.
class FakeFrameSink implements WakeWordFrameSink, TimestampedWakeWordFrameSink {
  final List<Float32List> accepted = <Float32List>[];
  final List<Completer<void>> stopCompletions = <Completer<void>>[];
  Object? acceptError;
  int? sourceTimestampUs;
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
  Future<void> acceptFrame(Float32List frame) async {
    if (acceptError != null) throw acceptError!;
    accepted.add(frame);
  }

  @override
  Future<void> acceptFrameAt(Float32List frame, int captureStartUs) async {
    sourceTimestampUs = captureStartUs;
    await acceptFrame(frame);
  }

  @override
  Future<void> stop() async {
    stops++;
    if (stopCompletions.isNotEmpty && !stopCompletions.last.isCompleted) {
      stopCompletions.last.complete();
    }
  }

  @override
  Future<void> dispose() async {
    disposed++;
  }

  void trigger(int keywordIndex) => onWake?.call(keywordIndex);
}

class BlockingTimestampedSink extends FakeFrameSink {
  final firstFrameReleased = Completer<void>();
  final sourceTimestampsUs = <int>[];
  var active = 0;
  var overlapped = false;

  @override
  Future<void> acceptFrameAt(Float32List frame, int captureStartUs) async {
    active++;
    if (active > 1) overlapped = true;
    try {
      sourceTimestampUs = captureStartUs;
      sourceTimestampsUs.add(captureStartUs);
      accepted.add(frame);
      if (accepted.length == 1) await firstFrameReleased.future;
    } finally {
      active--;
    }
  }
}

/// A frame source whose recorder-teardown (stream `onCancel`) is observable
/// and gated on a caller-released completer — proves stop() awaits teardown.
/// Duck-types the [PcmStreamFactory] typedef (callable) so the adapter can
/// invoke it without the typedef implementing an interface.
class GatedMicFactory {
  GatedMicFactory(List<Float32List> frames) : _frames = frames;

  final List<Float32List> _frames;
  StreamController<Float32List>? controller;
  final teardownStarted = Completer<void>();
  final releaseTeardown = Completer<void>();
  var teardownCompleted = false;
  var factoryCalls = 0;

  Future<Stream<Float32List>> call() async {
    factoryCalls++;
    final streamController = StreamController<Float32List>(
      onCancel: () async {
        if (!teardownStarted.isCompleted) teardownStarted.complete();
        await releaseTeardown.future;
        teardownCompleted = true;
      },
    );
    controller = streamController;
    for (final frame in _frames) {
      streamController.add(frame);
    }
    return streamController.stream;
  }
}

/// Mic-open is gated on a caller-released completer so start() can be raced
/// mid-open. Tracks the number of live (not yet torn down) streams to prove
/// a re-arm never stacks a second live recorder on top of an orphaned one.
/// Each stream gets its OWN teardown completer (a shared one would complete
/// a second time on the re-arm's cancel).
class GatedOpenMicFactory {
  final openGate = Completer<void>();
  final teardowns = <Completer<void>>[];
  var calls = 0;
  var liveStreams = 0;

  Future<Stream<Float32List>> call() async {
    calls++;
    await openGate.future;
    liveStreams++;
    final teardown = Completer<void>();
    teardowns.add(teardown);
    final streamController = StreamController<Float32List>(
      onCancel: () async {
        liveStreams--;
        await teardown.future;
      },
    );
    return streamController.stream;
  }
}

/// A finite PCM source whose cancellation is observable and optionally gated.
/// The gate proves that a re-arm waits for the terminal stream's recorder
/// release instead of opening a second live source.
class TerminalMicFactory {
  TerminalMicFactory({required this.gateCancellation});

  final bool gateCancellation;
  final controllers = <StreamController<Float32List>>[];
  final cancelStarted = <Completer<void>>[];
  final cancelCompleted = <Completer<void>>[];
  final releaseCancellation = <Completer<void>>[];
  var calls = 0;
  var activeStreams = 0;

  Future<Stream<Float32List>> call() async {
    calls++;
    final started = Completer<void>();
    final completed = Completer<void>();
    final release = Completer<void>();
    final controller = StreamController<Float32List>(
      onCancel: () async {
        if (!started.isCompleted) started.complete();
        if (gateCancellation) await release.future;
        activeStreams--;
        if (!completed.isCompleted) completed.complete();
      },
    );
    controllers.add(controller);
    cancelStarted.add(started);
    cancelCompleted.add(completed);
    releaseCancellation.add(release);
    activeStreams++;
    return controller.stream;
  }

  void releaseLastCancellation() {
    final release = releaseCancellation.last;
    if (!release.isCompleted) release.complete();
  }
}

void main() {
  test(
    'route refusal resets the sink and leaves wake start retriable',
    () async {
      final fixture = jsonDecode(
        File('test/fixtures/route_refusal.json').readAsStringSync(),
      ) as Map<String, dynamic>;
      final scenario = fixture['wakeOpen'] as Map<String, dynamic>;
      final sink = FakeFrameSink();
      var reason = scenario['routePending'] as String;
      final adapter = FrameFedWakeWordAdapter(
        sink: sink,
        pcmStreamFactory: () async =>
            throw PcmCaptureUnavailableException(reason),
      );
      await expectLater(
        adapter.start((_) {}),
        throwsA(isA<WakeStartNotAdmittedException>()),
      );
      expect(sink.stops, 1);
      reason = scenario['otherFailure'] as String;
      await expectLater(
        adapter.start((_) {}),
        throwsA(
          isA<PcmCaptureUnavailableException>().having(
            (e) => e.reason,
            'reason',
            reason,
          ),
        ),
      );
      expect(sink.stops, 2);
      await adapter.dispose();
    },
  );
  TestWidgetsFlutterBinding.ensureInitialized();

  const frame = AppConfig.voiceFrameLength;

  test('start() forwards produced frames to the sink', () async {
    final frames = <Float32List>[
      Float32List(frame),
      Float32List(frame),
      Float32List(frame),
    ];
    final sink = FakeFrameSink();
    final factory = GatedMicFactory(frames);
    final adapter = FrameFedWakeWordAdapter(
      sink: sink,
      pcmStreamFactory: factory.call,
    );

    await adapter.start((_) {});
    // Let the stream subscription deliver the already-buffered frames.
    for (var i = 0; i < 100 && sink.accepted.length < frames.length; i++) {
      await Future<void>.delayed(const Duration(milliseconds: 1));
    }

    expect(sink.starts, 1);
    expect(sink.accepted, hasLength(frames.length));

    // Idempotent start (controller re-arms): a second start is a no-op and
    // does not open a second mic.
    await adapter.start((_) {});
    expect(factory.factoryCalls, 1);
    expect(sink.starts, 1);

    await _cleanup(adapter, factory);
  });

  test('onWake from the sink propagates to the adapter callback', () async {
    final sink = FakeFrameSink();
    final factory = GatedMicFactory(<Float32List>[]);
    final adapter = FrameFedWakeWordAdapter(
      sink: sink,
      pcmStreamFactory: factory.call,
    );

    final wakes = <int>[];
    await adapter.start(wakes.add);
    sink.trigger(1);
    expect(wakes, <int>[1]);

    await _cleanup(adapter, factory);
  });

  test('stop() fully awaits recorder teardown (stream onCancel) before '
      'resolving', () async {
    final sink = FakeFrameSink();
    final factory = GatedMicFactory(<Float32List>[]);
    final adapter = FrameFedWakeWordAdapter(
      sink: sink,
      pcmStreamFactory: factory.call,
    );
    await adapter.start((_) {});

    final stopFuture = adapter.stop();
    // stop() must block on the mic teardown (cancel → recorder.stop →
    // recorder.dispose), not resolve before it completes.
    var stopResolved = false;
    stopFuture.then((_) => stopResolved = true);
    await factory.teardownStarted.future;
    await Future<void>.delayed(const Duration(milliseconds: 20));
    expect(stopResolved, isFalse, reason: 'stop() resolved before teardown');

    factory.releaseTeardown.complete();
    await stopFuture;
    expect(stopResolved, isTrue);
    expect(factory.teardownCompleted, isTrue);
    expect(sink.stops, 1);
  });

  test('dispose() stops the mic and disposes the sink', () async {
    final sink = FakeFrameSink();
    final factory = GatedMicFactory(<Float32List>[]);
    final adapter = FrameFedWakeWordAdapter(
      sink: sink,
      pcmStreamFactory: factory.call,
    );
    await adapter.start((_) {});

    final disposeFuture = adapter.dispose();
    await factory.teardownStarted.future;
    factory.releaseTeardown.complete();
    await disposeFuture;

    expect(sink.stops, 1);
    expect(sink.disposed, 1);
  });

  test(
    'stop() is a no-op when never started (no dangling subscription)',
    () async {
      final sink = FakeFrameSink();
      final factory = GatedMicFactory(<Float32List>[]);
      final adapter = FrameFedWakeWordAdapter(
        sink: sink,
        pcmStreamFactory: factory.call,
      );

      await adapter.stop();
      expect(sink.stops, 0);
      expect(factory.factoryCalls, 0);
    },
  );

  test('consumes asynchronous admission failure and resets the sink', () async {
    final sink = FakeFrameSink()
      ..acceptError = const OpenWakeWordException(
        OpenWakeWordCode.backpressure,
        'queue full',
      );
    final factory = GatedMicFactory(<Float32List>[Float32List(frame)]);
    final errors = <Object>[];
    final adapter = FrameFedWakeWordAdapter(
      sink: sink,
      pcmStreamFactory: factory.call,
      onError: (error, _) => errors.add(error),
    );

    await adapter.start((_) {});
    for (var i = 0; i < 100 && errors.isEmpty; i++) {
      await Future<void>.delayed(const Duration(milliseconds: 1));
    }

    expect(errors.single, isA<OpenWakeWordException>());
    // The fake recorder's cancellation is deliberately gated; release it so
    // the adapter's reset-stop can finish before asserting the sink reset.
    factory.releaseTeardown.complete();
    for (var i = 0; i < 100 && sink.stops == 0; i++) {
      await Future<void>.delayed(const Duration(milliseconds: 1));
    }
    expect(sink.stops, 1);
    await _cleanup(adapter, factory);
  });

  test(
    'forwards the source-created timestamp to timestamp-aware sinks',
    () async {
      final source = StreamController<Uint8List>();
      var cancelled = false;
      final bridge = PcmFrameStreamBridge(
        byteStream: source.stream,
        onCancel: () async => cancelled = true,
      );
      final sink = FakeFrameSink();
      final adapter = FrameFedWakeWordAdapter(
        sink: sink,
        pcmStreamFactory: () async => bridge.stream,
      );

      await adapter.start((_) {});
      source.add(Uint8List(1024));
      for (var i = 0; i < 100 && sink.sourceTimestampUs == null; i++) {
        await Future<void>.delayed(const Duration(milliseconds: 1));
      }

      expect(sink.accepted, hasLength(1));
      expect(sink.sourceTimestampUs, isNotNull);
      await adapter.stop();
      expect(cancelled, isTrue);
      await source.close();
    },
  );

  test(
    'serializes a multi-frame recorder chunk across adapter demand',
    () async {
      final source = StreamController<Uint8List>();
      final bridge = PcmFrameStreamBridge(
        byteStream: source.stream,
        onCancel: () async {},
      );
      final sink = BlockingTimestampedSink();
      final adapter = FrameFedWakeWordAdapter(
        sink: sink,
        pcmStreamFactory: () async => bridge.stream,
      );

      await adapter.start((_) {});
      // Simulates record_android's platform-default fallback returning two
      // frames in one read. The adapter must not see the second frame until
      // its first native admission has completed.
      source.add(Uint8List(2 * 1024));
      await Future<void>.delayed(Duration.zero);
      expect(sink.accepted, hasLength(1));
      expect(sink.overlapped, isFalse);

      // The second frame is retained while the first admission is delayed.
      // Its origin must remain the second 32 ms frame in the same source
      // chunk, rather than the later flush time.
      await Future<void>.delayed(const Duration(milliseconds: 60));
      sink.firstFrameReleased.complete();
      for (var i = 0; i < 100 && sink.accepted.length < 2; i++) {
        await Future<void>.delayed(const Duration(milliseconds: 1));
      }
      expect(sink.accepted, hasLength(2));
      expect(sink.overlapped, isFalse);
      expect(sink.sourceTimestampsUs[1] - sink.sourceTimestampsUs[0], 32_000);

      await adapter.stop();
      await source.close();
    },
  );

  test('start/stop interleaved during mic-open does not orphan a live stream '
      'on the next re-arm', () async {
    final sink = FakeFrameSink();
    final factory = GatedOpenMicFactory();
    final adapter = FrameFedWakeWordAdapter(
      sink: sink,
      pcmStreamFactory: factory.call,
    );

    // start() awaits mic-open; stop() fires mid-open.
    final startFuture = adapter.start((_) {});
    final stopFuture = adapter.stop();

    // stop() must block on the in-flight start (not resolve against a
    // still-null subscription), so the mic is fully torn down before any
    // re-arm reopens it.
    var stopResolved = false;
    stopFuture.then((_) => stopResolved = true);
    await Future<void>.delayed(const Duration(milliseconds: 20));
    expect(stopResolved, isFalse, reason: 'stop() resolved mid-mic-open');

    factory.openGate.complete();
    await startFuture;
    await Future<void>.delayed(Duration.zero);

    // stop() awaited the in-flight start, then cancels that stream's
    // subscription and awaits ITS teardown.
    expect(factory.teardowns, hasLength(1));
    factory.teardowns.single.complete();
    await stopFuture;
    expect(
      factory.liveStreams,
      0,
      reason: 'first stream cancelled by stop(), not orphaned',
    );

    // Re-arm opens a fresh stream — and only one live at a time.
    await adapter.start((_) {});
    expect(factory.calls, 2);
    expect(
      factory.liveStreams,
      1,
      reason: 're-arm must not stack a second live stream',
    );

    expect(factory.teardowns, hasLength(2));
    final stopAgain = adapter.stop();
    factory.teardowns.last.complete();
    await stopAgain;
    expect(factory.liveStreams, 0);
  });

  test('a throwing start rolls back and leaves the engine re-armable', () async {
    final sink = FakeFrameSink();
    final factory = GatedMicFactory(<Float32List>[]);
    var throwOnNext = true;
    final adapter = FrameFedWakeWordAdapter(
      sink: sink,
      pcmStreamFactory: () async {
        if (throwOnNext) {
          throwOnNext = false;
          throw StateError('mic busy');
        }
        return factory.call();
      },
    );

    // Mic factory throws (denied/busy): start surfaces the failure...
    try {
      await adapter.start((_) {});
      fail('expected a mic-busy start to throw');
    } on StateError {
      // expected — the error is consumed here, not leaked.
    }

    // ...and a re-arm must NOT be a silent no-op — the engine recovers.
    await adapter.start((_) {});
    expect(sink.starts, 2);
    expect(factory.factoryCalls, 1);
    expect(factory.controller, isNotNull);

    await _cleanup(adapter, factory);
  });

  test('source done releases the mic once and permits a safe re-arm', () async {
    final sink = FakeFrameSink();
    final factory = TerminalMicFactory(gateCancellation: true);
    final adapter = FrameFedWakeWordAdapter(
      sink: sink,
      pcmStreamFactory: factory.call,
    );

    await adapter.start((_) {});
    final firstStop = Completer<void>();
    sink.stopCompletions.add(firstStop);
    unawaited(factory.controllers.single.close());
    await factory.cancelStarted.single.future;
    expect(factory.calls, 1);
    expect(factory.activeStreams, 1);
    expect(firstStop.isCompleted, isFalse);

    factory.releaseLastCancellation();
    await firstStop.future;

    // A new start after terminal cleanup opens only a fresh source.
    final rearm = adapter.start((_) {});
    await rearm;
    expect(factory.calls, 2);
    expect(factory.activeStreams, 1);
    expect(sink.stops, 1);

    final secondStop = Completer<void>();
    sink.stopCompletions.add(secondStop);
    final stop = adapter.stop();
    await factory.cancelStarted.last.future;
    factory.releaseLastCancellation();
    await stop;
    await secondStop.future;
    expect(factory.activeStreams, 0);
    expect(sink.stops, 2);
  });

  test(
    'source error is contained, releases once, and permits a safe re-arm',
    () async {
      final sink = FakeFrameSink();
      final factory = TerminalMicFactory(gateCancellation: false);
      final adapter = FrameFedWakeWordAdapter(
        sink: sink,
        pcmStreamFactory: factory.call,
      );

      await adapter.start((_) {});
      final firstStop = Completer<void>();
      sink.stopCompletions.add(firstStop);
      factory.controllers.single.addError(StateError('pcm source failed'));
      await firstStop.future;
      await factory.cancelCompleted.single.future;

      expect(factory.activeStreams, 0);
      expect(factory.calls, 1);
      expect(sink.stops, 1);

      await adapter.start((_) {});
      expect(factory.calls, 2);
      expect(factory.activeStreams, 1);

      final secondStop = Completer<void>();
      sink.stopCompletions.add(secondStop);
      await adapter.stop();
      await secondStop.future;
      expect(factory.activeStreams, 0);
      expect(sink.stops, 2);
    },
  );

  test('adapter wired through VoiceController: wake on a produced frame '
      'drives the mic handoff into capture (frames forwarded → sink.onWake '
      '→ controller _beginCapture)', () async {
    final agent = FakeVoiceAgent(<AgentRunReport>[agentReport()]);

    final sink = FakeFrameSink();
    final micFactory = GatedMicFactory(<Float32List>[]);
    final adapter = FrameFedWakeWordAdapter(
      sink: sink,
      pcmStreamFactory: micFactory.call,
    );

    // Controller capture stage: the same production RecordPcmStreamFactory
    // seam, faked as a finite utterance stream here.
    final captureFrames = <Float32List>[
      for (var i = 0; i < 32; i++) Float32List(frame),
    ];
    final verdicts = <bool>[
      for (var i = 0; i < 15; i++) true,
      for (var i = 0; i < 17; i++) false,
    ];

    final stt = FakeStt('next');
    final controller = VoiceController(
      wakeWord: adapter,
      pcmStreamFactory: () async => Stream.fromIterable(captureFrames),
      vadEngineFactory: () async => FakeVad(verdicts.iterator),
      stt: stt,
      agent: agent,
      feedback: FakeVoiceFeedback(),
      authenticated: true,
      microphoneGranted: true,
      foregroundServiceHealthy: true,
    );

    await controller.start();
    expect(controller.state, VoicePipelineState.listening);
    // Let the controller's capture-phase stop() (mic handoff) proceed — the
    // gating here only proves sequencing in the unit tests above.
    micFactory.releaseTeardown.complete();

    // Sink detects a keyword → adapter onWake → controller capture.
    sink.trigger(0);
    for (
      var i = 0;
      i < 100 && controller.state != VoicePipelineState.feedback;
      i++
    ) {
      await Future<void>.delayed(const Duration(milliseconds: 1));
    }

    expect(controller.state, VoicePipelineState.feedback);
    expect(stt.calls, 1);
    expect(agent.utterances, <String>['next']);

    // After the cooldown the controller re-arms → the adapter reopens the mic
    // (a fresh stream) and forwards wake frames again — the handoff loop.
    // Wide margin (8× the 500 ms cooldown) so CI scheduling jitter can't flake
    // the re-arm wait.
    for (
      var i = 0;
      i < 400 && controller.state != VoicePipelineState.listening;
      i++
    ) {
      await Future<void>.delayed(const Duration(milliseconds: 10));
    }
    expect(controller.state, VoicePipelineState.listening);
    expect(micFactory.factoryCalls, greaterThanOrEqualTo(2));

    await _cleanup(adapter, micFactory);
    controller.dispose();
  });
}

/// Awaits recorder teardown so a mid-test start() leaves no live recorder.
Future<void> _cleanup(
  FrameFedWakeWordAdapter adapter,
  GatedMicFactory factory,
) async {
  final stopFuture = adapter.stop();
  if (!factory.releaseTeardown.isCompleted) factory.releaseTeardown.complete();
  await stopFuture;
}
