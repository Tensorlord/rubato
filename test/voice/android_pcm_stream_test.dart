import 'dart:async';
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/voice/android_pcm_stream.dart';
import 'package:rubato/voice/wake_word.dart';

import '../helpers/fake_native_transport.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late FakeNativeTransport native;
  late AndroidPcmTransport transport;

  setUp(() {
    native = FakeNativeTransport()..install();
    transport = AndroidPcmTransport();
  });

  tearDown(() async {
    await transport.dispose();
    native.uninstall();
  });

  Future<AndroidPcmCapture> open({
    PcmPurpose purpose = PcmPurpose.command,
    PcmStartTrigger trigger = PcmStartTrigger.explicit,
  }) async {
    final result = await transport.open(purpose: purpose, trigger: trigger);
    return (result as PcmOpened).capture;
  }

  const frame = AppConfig.voiceFrameLength;

  test(
    'open sends the contract request and returns the actual route',
    () async {
      final capture = await open(trigger: PcmStartTrigger.wake);
      expect(native.opens.single, {
        'schemaVersion': 1,
        'purpose': 'command',
        'trigger': 'wake',
        'utteranceMaxMs': 10000,
      });
      expect(capture.generation, 1);
      expect(capture.route.kind, PcmRouteKind.bluetoothSco);
      expect(capture.route.phoneFallback, isFalse);
      expect(capture.route.inputVerified, isTrue);
      await capture.cancel();
    },
  );

  test('split batches reframe into exact frames and a batch is acknowledged '
      'only after the last of its samples was consumed', () async {
    final capture = await open();
    final received = <Float32List>[];
    final sub = capture.frames.listen(received.add);
    await pumpEventQueue();

    native.batch(1, first: 0); // samples 0..1279
    await pumpEventQueue();
    // Frames 0 and 1 are complete; 256 samples of batch 0 wait for frame 2.
    expect(received.length, 2);
    expect(received[0][0], 0 / 32768);
    expect(received[1][frame - 1], (2 * frame - 1) / 32768);
    expect(native.acksFor(1), isEmpty);

    native.batch(1, first: 1280); // samples 1280..2559
    await pumpEventQueue();
    // Both batches are consumed whole: frame 2 spans them and frames 3 and 4 finish the second.
    expect(received.length, 5);
    expect(received[2][0], 1024 / 32768);
    expect(received[2][frame - 1], 1535 / 32768);
    expect(native.acksFor(1), [0, 1]);

    native.batch(1, first: 2560); // frames 5 and 6 and 256 samples more
    await pumpEventQueue();
    expect(received.length, 7);
    expect(native.acksFor(1), [0, 1]);

    // The utterance ends: the 256 trailing samples are not a frame and are discarded.
    native.end(1);
    await pumpEventQueue();
    expect(native.acksFor(1), [0, 1, 2]);
    await sub.cancel();
  });

  test('a delayed asynchronous consumer holds the credit of the batch it is '
      'still working on', () async {
    final capture = await open();
    final received = <Float32List>[];
    late StreamSubscription<Float32List> sub;
    sub = capture.frames.listen((frameData) {
      received.add(frameData);
      sub.pause(); // as the frame-fed adapter does while the sink works
    });
    await pumpEventQueue();
    native.batch(1, first: 0);
    native.batch(1, first: 1280);
    await pumpEventQueue();

    expect(received.length, 1);
    expect(native.acksFor(1), isEmpty);
    expect(native.outstanding.length, 2);

    sub.resume(); // frame 0 consumed; frame 1 is delivered and paused again
    await pumpEventQueue();
    expect(received.length, 2);
    expect(native.acksFor(1), isEmpty);
    sub.resume(); // frame 1 consumed; frame 2 spans both batches
    await pumpEventQueue();
    expect(received.length, 3);
    expect(native.acksFor(1), isEmpty);
    sub.resume(); // frame 2 consumed: the last samples of batch 0
    await pumpEventQueue();
    expect(received.length, 4);
    expect(native.acksFor(1), [0]);
    await sub.cancel();
  });

  test('a paused consumer exhausts native credits and the stream ends with a '
      'typed discontinuity that discards the queued audio', () async {
    final capture = await open();
    final received = <Float32List>[];
    final errors = <Object>[];
    final done = Completer<void>();
    late StreamSubscription<Float32List> sub;
    sub = capture.frames.listen(
      (data) {
        received.add(data);
        sub.pause();
      },
      onError: errors.add,
      onDone: done.complete,
    );
    await pumpEventQueue();
    for (var i = 0; i < 9; i++) {
      native.batch(1, first: i * 1280);
    }
    await pumpEventQueue();
    // Events wait behind the paused subscription; the consumer finishes its frame.
    sub.resume();
    await done.future;

    expect(received.length, 1);
    expect(errors.single, isA<PcmDiscontinuityException>());
    expect(
      (errors.single as PcmDiscontinuityException).reason,
      PcmDiscontinuityReason.noCredit,
    );
    // Everything queued or in flight was discarded, so every credit came back.
    expect(native.acksFor(1).toSet(), {for (var i = 0; i < 8; i++) i});
    expect(native.outstanding, isEmpty);
    expect(capture.closed, isTrue);
  });

  Future<PcmDiscontinuityException> nativeFailureWith(
    Object? detail, {
    Object? metrics,
  }) async {
    final capture = await open();
    final errors = <Object>[];
    final done = Completer<void>();
    capture.frames.listen((_) {}, onError: errors.add, onDone: done.complete);
    await pumpEventQueue();
    native.send({
      'type': 'discontinuity',
      'schemaVersion': 1,
      'purpose': 'command',
      'generation': capture.generation,
      'reason': 'native_failure',
      'detail': ?detail,
      'metrics': ?metrics,
    });
    await done.future;
    return errors.single as PcmDiscontinuityException;
  }

  test('a native failure discontinuity keeps the stop-reason token native '
      'names for the reader', () async {
    final error = await nativeFailureWith('timestamp_invalid');

    expect(error.reason, PcmDiscontinuityReason.nativeFailure);
    expect(error.detail, 'timestamp_invalid');
  });

  test('a native failure without a token carries no detail', () async {
    expect((await nativeFailureWith(null)).detail, isNull);
  });

  test('numeric diagnostics that follow the key=integer grammar are kept '
      'with the token', () async {
    const metrics = 'reads=5 rej_behind_read=1 ahead=-1536 lag_us=0';
    final error = await nativeFailureWith(
      'timestamp_invalid',
      metrics: metrics,
    );

    expect(error.detail, 'timestamp_invalid');
    expect(error.metrics, metrics);
  });

  test('the pair bound is 28: a 28-pair text is kept and a 29th pair drops '
      'it', () async {
    String pairs(int count) => List.generate(count, (i) => 'key=$i').join(' ');

    final kept = await nativeFailureWith('timestamp_invalid', metrics: pairs(28));
    final dropped = await nativeFailureWith(
      'timestamp_invalid',
      metrics: pairs(29),
    );

    expect(kept.metrics, pairs(28));
    expect(dropped.metrics, isNull);
  });

  for (final (index, bad) in [
    'reads=5 note=hello',
    'reads=5.5',
    'Reads=5',
    'reads=5  ahead=1',
    'reads=5\nahead=1',
    '',
  ].indexed) {
    test('diagnostics outside the key=integer grammar are dropped '
        '(case $index)', () async {
      final error = await nativeFailureWith('timestamp_invalid', metrics: bad);

      expect(error.detail, 'timestamp_invalid');
      expect(error.metrics, isNull);
    });
  }

  test('diagnostics without a stop-reason token are dropped', () async {
    final error = await nativeFailureWith(null, metrics: 'reads=5');

    expect(error.detail, isNull);
    expect(error.metrics, isNull);
  });

  test('a stop-reason token with spaces or digits is not logged', () async {
    final error = await nativeFailureWith('read failed at 12');

    expect(error.reason, PcmDiscontinuityReason.nativeFailure);
    expect(error.detail, isNull);
  });

  test('pending cancel discards queued audio, acknowledges it and waits for '
      'the native microphone release', () async {
    final capture = await open();
    late StreamSubscription<Float32List> sub;
    sub = capture.frames.listen((_) => sub.pause());
    await pumpEventQueue();
    native.batch(1, first: 0);
    native.batch(1, first: 1280);
    await pumpEventQueue();
    expect(native.acksFor(1), isEmpty);

    await sub.cancel();
    expect(native.cancels, [1]);
    expect(native.acksFor(1).toSet(), {0, 1});
    expect(native.outstanding, isEmpty);

    // A batch that was already on its way arrives after the cancel: drained, never delivered.
    native.sink!.success({
      'type': 'batch',
      'schemaVersion': 1,
      'purpose': 'command',
      'generation': 1,
      'sequence': 2,
      'route': 'bluetooth_sco',
      'phoneFallback': false,
      'inputVerified': true,
      'captureStartUs': 5,
      'samples': 4,
      'pcm': Uint8List(8),
    });
    await pumpEventQueue();
    expect(native.acksFor(1).toSet(), {0, 1, 2});
  });

  test(
    'cancel fails when native does not confirm the microphone release',
    () async {
      final capture = await open();
      native.released = false;
      await expectLater(
        capture.cancel(),
        throwsA(isA<PcmMicrophoneReleaseException>()),
      );
    },
  );

  test(
    'a duplicate delivery is ignored and a sequence gap stops the capture',
    () async {
      final capture = await open();
      final received = <Float32List>[];
      final errors = <Object>[];
      capture.frames.listen(received.add, onError: errors.add);
      await pumpEventQueue();
      native.batch(1, first: 0, sequence: 0);
      await pumpEventQueue();
      native.send({
        'type': 'batch',
        'schemaVersion': 1,
        'purpose': 'command',
        'generation': 1,
        'sequence': 0,
        'route': 'bluetooth_sco',
        'phoneFallback': false,
        'inputVerified': true,
        'captureStartUs': 0,
        'samples': 1280,
        'pcm': Uint8List(2560),
      });
      await pumpEventQueue();
      expect(received.length, 2);

      native.batch(1, first: 1280, sequence: 5);
      await pumpEventQueue();
      expect(
        (errors.single as PcmDiscontinuityException).reason,
        PcmDiscontinuityReason.sequenceGap,
      );
      // Dart-detected loss stops the native capture as well.
      expect(native.cancels, [1]);
    },
  );

  test('a wake batch cannot enter a command capture of the same number and is '
      'acknowledged under its own purpose', () async {
    final command = await open();
    final received = <Float32List>[];
    command.frames.listen(received.add);
    await pumpEventQueue();
    native.batch(1, purpose: 'wake', first: 7000);
    await pumpEventQueue();
    expect(received, isEmpty);
    expect(native.acksFor(1, purpose: 'wake'), [0]);
    expect(native.acksFor(1), isEmpty);
    await command.cancel();
  });

  test('rapid restart: late events of the retired capture are drained and do '
      'not reach the next capture', () async {
    final first = await open();
    first.frames.listen((_) {});
    await pumpEventQueue();
    native.batch(1, first: 0);
    await pumpEventQueue();
    await first.cancel();

    final second = await open();
    expect(second.generation, 2);
    final received = <Float32List>[];
    second.frames.listen(received.add);
    await pumpEventQueue();
    // The retired generation still delivers; the new one starts at its own sequence 0.
    native.send({
      'type': 'batch',
      'schemaVersion': 1,
      'purpose': 'command',
      'generation': 1,
      'sequence': 1,
      'route': 'bluetooth_sco',
      'phoneFallback': false,
      'inputVerified': true,
      'captureStartUs': 0,
      'samples': 1280,
      'pcm': Uint8List(2560),
    });
    native.batch(2, first: 100);
    await pumpEventQueue();
    expect(received.length, 2);
    expect(received.first[0], 100 / 32768);
    expect(native.acksFor(1).toSet(), containsAll([1]));
    expect(native.cancels, [1]);
    await second.cancel();
  });

  test(
    'events that overtake the open reply are delivered to the new capture',
    () async {
      native.holdOpen = Completer<void>();
      final opening = transport.open(purpose: PcmPurpose.command);
      await pumpEventQueue();
      native.batch(1, first: 0);
      await pumpEventQueue();
      native.holdOpen!.complete();
      final capture = ((await opening) as PcmOpened).capture;
      final received = <Float32List>[];
      capture.frames.listen(received.add);
      await pumpEventQueue();
      expect(received.length, 2);
      expect(native.acksFor(1), isEmpty);
      await capture.cancel();
    },
  );

  test('a captured end closes the stream after the last whole frame and '
      'discards the trailing partial one', () async {
    final capture = await open();
    final received = <Float32List>[];
    final done = Completer<void>();
    capture.frames.listen(received.add, onDone: done.complete);
    await pumpEventQueue();
    native.batch(1, first: 0, samples: 700);
    native.end(1);
    await done.future;
    expect(received.length, 1);
    expect(native.acksFor(1), [0]);
  });

  test(
    'a native end without a utterance is a typed unavailable error',
    () async {
      final capture = await open();
      final errors = <Object>[];
      capture.frames.listen((_) {}, onError: errors.add);
      await pumpEventQueue();
      native.send({
        'type': 'end',
        'schemaVersion': 1,
        'purpose': 'command',
        'generation': 1,
        'reason': 'unavailable',
        'unavailableReason': 'no_live_audio',
      });
      await pumpEventQueue();
      expect(
        (errors.single as PcmCaptureUnavailableException).reason,
        'no_live_audio',
      );
    },
  );

  test('the first verified frame with data is reported as the ready cue', () async {
    final capture = await open();
    var cues = 0;
    capture.onReadyCue = () => cues++;
    capture.frames.listen((_) {});
    await pumpEventQueue();
    native.send({
      'type': 'ready',
      'schemaVersion': 1,
      'purpose': 'command',
      'generation': 1,
    });
    await pumpEventQueue();
    expect(cues, 1);
  });

  test('a labelled phone fallback arrives as a new capture with built-in route metadata', () async {
    final offers = <AndroidPcmCapture>[];
    transport.fallbackCaptures.listen(offers.add);
    await open(); // starts listening on the event channel
    native.send({
      'type': 'captureOpened',
      'schemaVersion': 1,
      'purpose': 'command',
      'generation': 2,
      'route': 'built_in',
      'phoneFallback': true,
      'inputVerified': true,
      'batchSamples': 1280,
      'maxOutstandingCredits': 8,
    });
    await pumpEventQueue();
    expect(offers.single.generation, 2);
    expect(offers.single.route.kind, PcmRouteKind.builtIn);
    expect(offers.single.route.phoneFallback, isTrue);
  });

  group('AndroidPcmStreamFactory', () {
    test('a per-capture trigger replaces the fixed one on the wire', () async {
      var fromWake = false;
      final factory = AndroidPcmStreamFactory(
        transport: transport,
        fallback: () async => const Stream<Float32List>.empty(),
        triggerProvider: () =>
            fromWake ? PcmStartTrigger.wake : PcmStartTrigger.explicit,
      );
      (await factory()).listen((_) {});
      fromWake = true;
      (await factory()).listen((_) {});
      expect(native.opens.map((open) => open['trigger']), ['explicit', 'wake']);
    });

    test('the end of a busy span reports the wake intent', () async {
      await transport.commandFinished(wakeWanted: true);
      await transport.commandFinished(wakeWanted: false);
      expect(native.finished, [true, false]);
    });

    test('tags the open with the active lease generation', () async {
      final factory = AndroidPcmStreamFactory(
        transport: transport,
        fallback: () async => const Stream<Float32List>.empty(),
        captureGeneration: () => 17,
      );
      (await factory()).listen((_) {});
      expect(native.opens.single['captureGeneration'], 17);
    });

    test(
      'uses the native capture and never the fallback when native started one',
      () async {
        var fallbackCalls = 0;
        final factory = AndroidPcmStreamFactory(
          transport: transport,
          fallback: () async {
            fallbackCalls++;
            return const Stream<Float32List>.empty();
          },
        );
        final stream = await factory();
        stream.listen((_) {});
        expect(fallbackCalls, 0);
        expect(factory.lastRoute?.kind, PcmRouteKind.bluetoothSco);
      },
    );

    for (final reply in <Map<String, Object?>>[
      {'status': 'not_in_use', 'reason': 'rollout_disabled'},
      {'status': 'built_in_path'},
    ]) {
      test(
        '${reply['status']} serves the capture with the fallback factory only',
        () async {
          native.openReply = reply;
          var fallbackCalls = 0;
          final fallbackStream = StreamController<Float32List>().stream;
          final factory = AndroidPcmStreamFactory(
            transport: transport,
            fallback: () async {
              fallbackCalls++;
              return fallbackStream;
            },
          );
          final stream = await factory();
          expect(identical(stream, fallbackStream), isTrue);
          expect(fallbackCalls, 1);
          expect(factory.lastRoute, isNull);
        },
      );
    }

    test(
      'an unavailable capture is an error, never a silent re-recording',
      () async {
        native.openReply = {
          'status': 'unavailable',
          'reason': 'route_not_released',
        };
        var fallbackCalls = 0;
        final factory = AndroidPcmStreamFactory(
          transport: transport,
          fallback: () async {
            fallbackCalls++;
            return const Stream<Float32List>.empty();
          },
        );
        await expectLater(
          factory(),
          throwsA(
            isA<PcmCaptureUnavailableException>().having(
              (error) => error.reason,
              'reason',
              'route_not_released',
            ),
          ),
        );
        expect(fallbackCalls, 0);
      },
    );

    test(
      'without a native transport the fallback serves the capture',
      () async {
        native.messenger.setMockMethodCallHandler(
          const MethodChannel(AndroidPcmTransport.channelName),
          null,
        );
        var fallbackCalls = 0;
        final factory = AndroidPcmStreamFactory(
          transport: transport,
          fallback: () async {
            fallbackCalls++;
            return const Stream<Float32List>.empty();
          },
        );
        await factory();
        expect(fallbackCalls, 1);
      },
    );
  });

  group('command routing query and route settlement ownership', () {
    Future<void> openThroughFactory({
      required void Function(int) onNotHeld,
      int? tag = 7,
    }) async {
      final factory = AndroidPcmStreamFactory(
        transport: transport,
        fallback: () async => const Stream<Float32List>.empty(),
        captureGeneration: () => tag,
        onRouteNotHeld: onNotHeld,
      );
      await factory();
    }

    test('routing is off until native says it is in use', () async {
      expect(transport.commandRoutingInUse, isFalse);
      native.routingInUse = true;
      expect(await transport.queryCommandRouting(), isTrue);
      expect(transport.commandRoutingInUse, isTrue);
      expect(native.routingQueries.single, {'utteranceMaxMs': 10000});
    });

    test(
      'a refused query or an absent native side keeps the built-in path',
      () async {
        native.routingInUse = false;
        expect(await transport.queryCommandRouting(), isFalse);
        native.messenger.setMockMethodCallHandler(
          const MethodChannel(AndroidPcmTransport.channelName),
          (call) async => throw PlatformException(code: 'invalid_argument'),
        );
        expect(await transport.queryCommandRouting(), isFalse);
        native.messenger.setMockMethodCallHandler(
          const MethodChannel(AndroidPcmTransport.channelName),
          null,
        );
        expect(await transport.queryCommandRouting(), isFalse);
      },
    );

    test(
      'a started capture and a lifecycle answer leave the settlement to native',
      () async {
        final notHeld = <int>[];
        await openThroughFactory(onNotHeld: notHeld.add);
        native.openReply = {'status': 'built_in_path'};
        await openThroughFactory(onNotHeld: notHeld.add);
        native.openReply = {
          'status': 'unavailable',
          'reason': 'route_not_acquired',
        };
        await expectLater(
          openThroughFactory(onNotHeld: notHeld.add),
          throwsA(isA<PcmCaptureUnavailableException>()),
        );
        expect(notHeld, isEmpty);
      },
    );

    test(
      'an open native never routed or could not process holds no route',
      () async {
        final notHeld = <int>[];
        native.openReply = {'status': 'not_in_use', 'reason': 'no_listener'};
        await openThroughFactory(onNotHeld: notHeld.add, tag: 11);
        native.messenger.setMockMethodCallHandler(
          const MethodChannel(AndroidPcmTransport.channelName),
          (call) async => throw PlatformException(code: 'invalid_argument'),
        );
        await expectLater(
          openThroughFactory(onNotHeld: notHeld.add, tag: 12),
          throwsA(isA<PlatformException>()),
        );
        expect(notHeld, [11, 12]);
      },
    );

    test('an untagged open reports nothing', () async {
      final notHeld = <int>[];
      native.openReply = {'status': 'not_in_use', 'reason': 'rollout_disabled'};
      await openThroughFactory(onNotHeld: notHeld.add, tag: null);
      expect(notHeld, isEmpty);
    });
  });

  group('frame-fed wake adapter over the native capture', () {
    test('a discontinuity resets the sink before a fresh capture opens and the '
        'stale capture delivers nothing more', () async {
      final sink = _RecordingWakeSink(native);
      final adapter = FrameFedWakeWordAdapter(
        sink: sink,
        pcmStreamFactory: AndroidPcmStreamFactory(
          transport: transport,
          fallback: () async => const Stream<Float32List>.empty(),
          purpose: PcmPurpose.wake,
        ).call,
        onError: (_, _) {},
      );
      final terminated = Completer<void>();
      adapter.setTerminalHandler(terminated.complete);
      await adapter.start((_) {});
      await pumpEventQueue();
      native.batch(1, purpose: 'wake', first: 0);
      await pumpEventQueue();
      expect(sink.frames, 2);
      expect(native.opens.single['purpose'], 'wake');

      // Credits run out: the wake history is no longer contiguous.
      native.send({
        'type': 'discontinuity',
        'schemaVersion': 1,
        'purpose': 'wake',
        'generation': 1,
        'reason': 'no_credit',
      });
      await terminated.future;
      expect(sink.events, ['start', 'frame', 'frame', 'stop']);

      // Re-arming opens a new capture only after the reset, and old frames never reach the sink.
      await adapter.start((_) {});
      await pumpEventQueue();
      expect(sink.events.sublist(4), ['start']);
      expect(native.opens.length, 2);
      native.batch(1, purpose: 'wake', sequence: 9);
      native.batch(2, purpose: 'wake', first: 0);
      await pumpEventQueue();
      expect(sink.frames, 4);
      await adapter.stop();
    });
  });
}

class _RecordingWakeSink implements WakeWordFrameSink {
  _RecordingWakeSink(this.native);

  final FakeNativeTransport native;
  final events = <String>[];
  var frames = 0;

  @override
  Future<void> start(void Function(int keywordIndex) onWake) async =>
      events.add('start');

  @override
  Future<void> acceptFrame(Float32List frame) async {
    frames++;
    events.add('frame');
  }

  @override
  Future<void> stop() async => events.add('stop');

  @override
  Future<void> dispose() async {}
}
