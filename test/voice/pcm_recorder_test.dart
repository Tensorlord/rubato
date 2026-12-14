import 'dart:async';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:record/record.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/voice/pcm_recorder.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('wake capture uses the direct microphone without audio focus', () {
    for (final config in <RecordConfig>[
      RecordPcmStreamFactory.preferredConfig,
      RecordPcmStreamFactory.fallbackConfig,
    ]) {
      expect(config.encoder, AudioEncoder.pcm16bits);
      expect(config.sampleRate, AppConfig.voiceSampleRate);
      expect(config.numChannels, 1);
      expect(config.audioInterruption, AudioInterruptionMode.none);
      expect(config.androidConfig.audioSource, AndroidAudioSource.mic);
      expect(config.androidConfig.manageBluetooth, isFalse);
    }
  });

  test('requests one PCM16 frame and disables audio-focus pausing', () {
    final expectedFrameBytes = AppConfig.voiceFrameLength * 2;
    expect(RecordPcmStreamFactory.preferredStreamBufferSize, expectedFrameBytes);
    expect(
      RecordPcmStreamFactory.preferredConfig.streamBufferSize,
      expectedFrameBytes,
    );
    expect(
      RecordPcmStreamFactory.preferredConfig.audioInterruption,
      AudioInterruptionMode.none,
    );
    expect(RecordPcmStreamFactory.fallbackConfig.streamBufferSize, isNull);
  });

  test(
    'PcmFrameStreamBridge propagates downstream pause to byte source',
    () async {
      var sourcePaused = false;
      var sourceResumed = false;
      var cancelled = false;
      final source = StreamController<Uint8List>(
        onPause: () => sourcePaused = true,
        onResume: () => sourceResumed = true,
      );
      final bridge = PcmFrameStreamBridge(
        byteStream: source.stream,
        onCancel: () async => cancelled = true,
      );
      final output = bridge.stream;
      final timestamped = output as TimestampedPcmStream;
      late StreamSubscription<Float32List> subscription;
      final frames = <Float32List>[];
      subscription = output.listen((frame) {
        frames.add(frame);
        subscription.pause();
      });

      source.add(Uint8List(1024));
      await Future<void>.delayed(Duration.zero);

      expect(frames, hasLength(1));
      expect(frames.single.length, 512);
      expect(
        timestamped.takeCaptureStartUs(frames.single),
        isNotNull,
        reason: 'timestamp must be captured before downstream admission wait',
      );
      expect(
        sourcePaused,
        isTrue,
        reason: 'paused frame consumer must pause record byte source',
      );
      expect(sourceResumed, isFalse);

      subscription.resume();
      await Future<void>.delayed(Duration.zero);
      expect(sourceResumed, isTrue);

      await subscription.cancel();
      expect(cancelled, isTrue);
      await source.close();
    },
  );

  test(
    'captures bounded chunk inter-arrival metadata with each frame',
    () async {
      final source = StreamController<Uint8List>();
      final bridge = PcmFrameStreamBridge(
        byteStream: source.stream,
        onCancel: () async {},
      );
      final output = bridge.stream;
      final timestamped = output as TimestampedPcmStream;
      final frames = <Float32List>[];
      final subscription = output.listen(frames.add);

      source.add(Uint8List(1024));
      await Future<void>.delayed(Duration.zero);
      source.add(Uint8List(1024));
      await Future<void>.delayed(Duration.zero);

      expect(frames, hasLength(2));
      final first = timestamped.takeFrameMetadata(frames[0]);
      final second = timestamped.takeFrameMetadata(frames[1]);
      expect(first?.chunkInterArrivalUs, isNull);
      expect(second?.chunkInterArrivalUs, isNotNull);
      expect(second!.chunkInterArrivalUs, greaterThanOrEqualTo(0));

      await subscription.cancel();
      await source.close();
    },
  );

  test('bounds an event producer with explicit source flow control', () async {
    final source = StreamController<Uint8List>();
    var producerRunning = true;
    var pauseCalls = 0;
    var resumeCalls = 0;
    var emitAttempts = 0;
    var emitted = 0;

    // EventChannel delivery is represented by source.add, which can still
    // queue events after the Dart subscription pauses. Only the explicit
    // producer callback gates this producer, like record_android's
    // AudioRecorder.pause/resume -> RecordThread pause/resume path.
    void emitProducerFrame() {
      emitAttempts++;
      if (!producerRunning) return;
      emitted++;
      source.add(Uint8List(1024));
    }

    final bridge = PcmFrameStreamBridge(
      byteStream: source.stream,
      onPause: () async {
        pauseCalls++;
        producerRunning = false;
      },
      onResume: () async {
        resumeCalls++;
        producerRunning = true;
      },
      onCancel: () async {},
    );
    final output = bridge.stream;
    late StreamSubscription<Float32List> subscription;
    final frames = <Float32List>[];
    subscription = output.listen((frame) {
      frames.add(frame);
      subscription.pause();
    });

    emitProducerFrame();
    await Future<void>.delayed(Duration.zero);
    expect(frames, hasLength(1));
    for (var i = 0; i < 10 && pauseCalls == 0; i++) {
      await Future<void>.delayed(Duration.zero);
    }
    expect(pauseCalls, 1);

    // Repeated platform posts during the pending admission are rejected by
    // the producer gate; they never accumulate outside the bridge's bound.
    for (var i = 0; i < 100; i++) {
      emitProducerFrame();
    }
    expect(emitAttempts, 101);
    expect(emitted, 1);

    subscription.resume();
    await Future<void>.delayed(Duration.zero);
    for (var i = 0; i < 10 && resumeCalls == 0; i++) {
      await Future<void>.delayed(Duration.zero);
    }
    expect(resumeCalls, 1);

    emitProducerFrame();
    await Future<void>.delayed(Duration.zero);
    expect(frames, hasLength(2));
    for (var i = 0; i < 10 && pauseCalls < 2; i++) {
      await Future<void>.delayed(Duration.zero);
    }
    expect(pauseCalls, 2);

    await subscription.cancel();
    await source.close();
  });

  test(
    'pause failure reports immediately and still releases the source',
    () async {
      final source = StreamController<Uint8List>();
      final errors = <Object>[];
      var stopped = 0;
      final bridge = PcmFrameStreamBridge(
        byteStream: source.stream,
        onPause: () async => throw StateError('pause failed'),
        onError: (Object error, StackTrace _) => errors.add(error),
        onCancel: () async => stopped++,
      );
      late StreamSubscription<Float32List> subscription;
      subscription = bridge.stream.listen(
        (_) => subscription.pause(),
        onError: (Object _, StackTrace _) {},
      );

      source.add(Uint8List(1024));
      for (var i = 0; i < 20 && stopped == 0; i++) {
        await Future<void>.delayed(Duration.zero);
      }
      expect(errors.single, isA<StateError>());
      expect(stopped, 1);
      await subscription.cancel();
      await source.close();
    },
  );

  test(
    'resume failure reports immediately and still releases the source',
    () async {
      final source = StreamController<Uint8List>();
      final errors = <Object>[];
      var resumeCalls = 0;
      var stopped = 0;
      final bridge = PcmFrameStreamBridge(
        byteStream: source.stream,
        onPause: () async {},
        onResume: () async {
          resumeCalls++;
          throw StateError('resume failed');
        },
        onError: (Object error, StackTrace _) => errors.add(error),
        onCancel: () async => stopped++,
      );
      late StreamSubscription<Float32List> subscription;
      subscription = bridge.stream.listen(
        (_) => subscription.pause(),
        onError: (Object _, StackTrace _) {},
      );

      source.add(Uint8List(1024));
      for (var i = 0; i < 20 && resumeCalls == 0; i++) {
        await Future<void>.delayed(Duration.zero);
      }
      subscription.resume();
      for (var i = 0; i < 20 && stopped == 0; i++) {
        await Future<void>.delayed(Duration.zero);
      }
      expect(resumeCalls, 1);
      expect(errors.single, isA<StateError>());
      expect(stopped, 1);
      await subscription.cancel();
      await source.close();
    },
  );
  }
