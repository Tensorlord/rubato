import 'dart:async';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:flutter/services.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/voice/openwakeword.dart';
import 'package:rubato/voice/wake_word.dart';

import '../fixtures/personal_wake_word_fixture.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('OpenWakeWordDetector boundary', () {
    test(
      'uses exact saturated PCM16 conversion for finite and non-finite input',
      () {
        final pcm = OpenWakeWordDetector.toPcm16(
          Float32List.fromList(<double>[
            -2,
            -1,
            -0.5,
            0,
            0.5,
            1,
            2,
            double.nan,
            double.infinity,
            double.negativeInfinity,
          ]),
        );
        expect(pcm.toList(), <int>[
          -32768,
          -32768,
          -16384,
          0,
          16384,
          32767,
          32767,
          0,
          0,
          0,
        ]);
      },
    );

    test(
      'rejects a frame with the wrong shape before platform crossing',
      () async {
        final detector = OpenWakeWordDetector(
          modelConfiguration: personalWakeWordFixture,
        );
        await expectLater(
          detector.acceptFrame(Float32List(AppConfig.voiceFrameLength - 1)),
          throwsA(
            isA<OpenWakeWordException>().having(
              (error) => error.code,
              'code',
              OpenWakeWordCode.badFrame,
            ),
          ),
        );
        await detector.dispose();
      },
    );

    test('rejects use after dispose with a typed failure', () async {
      final detector = OpenWakeWordDetector(
        modelConfiguration: personalWakeWordFixture,
      );
      await detector.dispose();
      await expectLater(
        detector.acceptFrame(Float32List(AppConfig.voiceFrameLength)),
        throwsA(
          isA<OpenWakeWordException>().having(
            (error) => error.code,
            'code',
            OpenWakeWordCode.disposed,
          ),
        ),
      );
    });

    test('score parsing retains bounded metadata and ignores audio fields', () {
      final score = OpenWakeWordScore.tryParse(<String, Object?>{
        'type': 'score',
        'sequence': 4,
        'step': 2,
        'windowStartUs': 1000,
        'captureEndUs': 123,
        'score': 0.75,
        'inferenceMs': 11.5,
        'admissionToScoreMs': 15.0,
        'chunkInterArrivalMs': 32.0,
        'captureTimestampUs': 1500,
        'nativeScoreUs': 2000,
        'mainDispatchDelayMs': 1.5,
        'wake': true,
        'pcm': Uint8List(3),
      });
      expect(score, isNotNull);
      expect(score!.score, 0.75);
      expect(score.windowStartUs, 1000);
      expect(score.chunkInterArrivalMs, 32.0);
      expect(score.captureTimestampUs, 1500);
      expect(score.nativeScoreUs, 2000);
      expect(score.mainDispatchDelayMs, 1.5);
      // The public score object has no PCM field; only bounded metadata is
      // retained for diagnostics and wake routing.
      expect(score.toString(), isNot(contains('pcm')));
    });

    test(
      'score callback retains the native window origin for timing audits',
      () async {
        final messenger =
            TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
        late MockStreamHandlerEventSink eventSink;
        messenger.setMockStreamHandler(
          const EventChannel(OpenWakeWordDetector.eventChannelName),
          MockStreamHandler.inline(
            onListen: (_, events) => eventSink = events,
            onCancel: (_) {},
          ),
        );
        messenger.setMockMethodCallHandler(
          const MethodChannel(OpenWakeWordDetector.channelName),
          (call) async => null,
        );
        final scores = <OpenWakeWordScore>[];
        final detector = OpenWakeWordDetector(
          modelConfiguration: personalWakeWordFixture,
          onScore: scores.add,
        );
        try {
          await detector.start((_) {});
          eventSink.success(<String, Object?>{
            'type': 'score',
            'sequence': 1,
            'step': 2,
            'windowStartUs': 0,
            'captureEndUs': 80_000,
            'score': 0.1,
            'inferenceMs': 2,
            'admissionToScoreMs': 3,
            'wake': false,
          });
          await pumpEventQueue();
          expect(scores.single.windowStartUs, 0);
        } finally {
          await detector.dispose();
          messenger.setMockStreamHandler(
            const EventChannel(OpenWakeWordDetector.eventChannelName),
            null,
          );
          messenger.setMockMethodCallHandler(
            const MethodChannel(OpenWakeWordDetector.channelName),
            null,
          );
        }
      },
    );

    test('full-window timing uses one event-receipt clock snapshot', () async {
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      late MockStreamHandlerEventSink eventSink;
      messenger.setMockStreamHandler(
        const EventChannel(OpenWakeWordDetector.eventChannelName),
        MockStreamHandler.inline(
          onListen: (_, events) => eventSink = events,
          onCancel: (_) {},
        ),
      );
      messenger.setMockMethodCallHandler(
        const MethodChannel(OpenWakeWordDetector.channelName),
        (call) async => null,
      );
      var clockCalls = 0;
      final scores = <OpenWakeWordScore>[];
      final detector = OpenWakeWordDetector(
        modelConfiguration: personalWakeWordFixture,
        onScore: scores.add,
        nowUs: () {
          clockCalls++;
          return 123_456;
        },
      );
      try {
        await detector.start((_) {});
        eventSink.success(<String, Object?>{
          'type': 'score',
          'sequence': 1,
          'step': 2,
          'windowStartUs': 100_000,
          'captureEndUs': 180_000,
          'captureTimestampUs': 120_000,
          'score': 0.1,
          'inferenceMs': 2,
          'admissionToScoreMs': 3,
          'wake': false,
        });
        await pumpEventQueue();
        expect(clockCalls, 1);
        expect(scores.single.fullWindowMs, 23.456);
        expect(scores.single.dartReceiptDelayMs, 3.456);
      } finally {
        await detector.dispose();
        messenger.setMockStreamHandler(
          const EventChannel(OpenWakeWordDetector.eventChannelName),
          null,
        );
        messenger.setMockMethodCallHandler(
          const MethodChannel(OpenWakeWordDetector.channelName),
          null,
        );
      }
    });

    test(
      'native wake eligibility is edge-gated without a Dart threshold',
      () async {
        final messenger =
            TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
        late MockStreamHandlerEventSink eventSink;
        messenger.setMockStreamHandler(
          const EventChannel(OpenWakeWordDetector.eventChannelName),
          MockStreamHandler.inline(
            onListen: (_, events) => eventSink = events,
            onCancel: (_) {},
          ),
        );
        messenger.setMockMethodCallHandler(
          const MethodChannel(OpenWakeWordDetector.channelName),
          (_) async => null,
        );
        var wakes = 0;
        final detector = OpenWakeWordDetector(
          modelConfiguration: personalWakeWordFixture,
        );
        const high = <String, Object?>{
          'type': 'score',
          'score': 0.01,
          'wake': true,
        };
        const low = <String, Object?>{
          'type': 'score',
          'score': 0.99,
          'wake': false,
        };
        try {
          await detector.start((_) => wakes++);
          eventSink.success(high);
          eventSink.success(high);
          eventSink.success(low);
          eventSink.success(high);
          await pumpEventQueue();
          expect(wakes, 2);
        } finally {
          await detector.dispose();
          messenger.setMockStreamHandler(
            const EventChannel(OpenWakeWordDetector.eventChannelName),
            null,
          );
          messenger.setMockMethodCallHandler(
            const MethodChannel(OpenWakeWordDetector.channelName),
            null,
          );
        }
      },
    );

    test(
      'native capture mode starts the app-owned source after initialization',
      () async {
        final messenger =
            TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
        final calls = <String>[];
        messenger.setMockStreamHandler(
          const EventChannel(OpenWakeWordDetector.eventChannelName),
          MockStreamHandler.inline(onListen: (_, _) {}, onCancel: (_) {}),
        );
        messenger.setMockMethodCallHandler(
          const MethodChannel(OpenWakeWordDetector.channelName),
          (call) async {
            calls.add(call.method);
            return null;
          },
        );
        final detector = OpenWakeWordDetector(
          modelConfiguration: personalWakeWordFixture,
          nativeCapture: true,
        );
        try {
          await detector.start((_) {});
          expect(calls, <String>['initialize', 'startCapture']);
        } finally {
          await detector.dispose();
          messenger.setMockStreamHandler(
            const EventChannel(OpenWakeWordDetector.eventChannelName),
            null,
          );
          messenger.setMockMethodCallHandler(
            const MethodChannel(OpenWakeWordDetector.channelName),
            null,
          );
        }
      },
    );

    test(
      'native current SCO route is passed as bounded request metadata',
      () async {
        final messenger =
            TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
        Map<Object?, Object?>? startArguments;
        messenger.setMockStreamHandler(
          const EventChannel(OpenWakeWordDetector.eventChannelName),
          MockStreamHandler.inline(onListen: (_, _) {}, onCancel: (_) {}),
        );
        messenger.setMockMethodCallHandler(
          const MethodChannel(OpenWakeWordDetector.channelName),
          (call) async {
            if (call.method == 'startCapture') {
              startArguments = Map<Object?, Object?>.from(
                call.arguments as Map,
              );
            }
            return null;
          },
        );
        final detector = OpenWakeWordDetector(
          modelConfiguration: personalWakeWordFixture,
          nativeCapture: true,
          inputRoute: const OpenWakeWordInputRoute.bluetoothSco(deviceId: 42),
        );
        try {
          await detector.start((_) {});
          expect(startArguments?['inputRoute'], <String, Object?>{
            'kind': 'bluetoothSco',
            'deviceId': 42,
            'sampleRate': 16000,
          });
        } finally {
          await detector.dispose();
          messenger.setMockStreamHandler(
            const EventChannel(OpenWakeWordDetector.eventChannelName),
            null,
          );
          messenger.setMockMethodCallHandler(
            const MethodChannel(OpenWakeWordDetector.channelName),
            null,
          );
        }
      },
    );

    test('native capture mode rejects Dart frame admission', () async {
      final detector = OpenWakeWordDetector(
        modelConfiguration: personalWakeWordFixture,
        captureMode: WakeWordCaptureMode.native,
      );
      try {
        await expectLater(
          detector.acceptFrame(Float32List(AppConfig.voiceFrameLength)),
          throwsA(
            isA<OpenWakeWordException>().having(
              (error) => error.code,
              'code',
              OpenWakeWordCode.capture,
            ),
          ),
        );
      } finally {
        await detector.dispose();
      }
    });

    test(
      'conflicting source mode arguments fail with a typed config error',
      () {
        expect(
          () => OpenWakeWordDetector(
            modelConfiguration: personalWakeWordFixture,
            captureMode: WakeWordCaptureMode.native,
            nativeCapture: false,
          ),
          throwsA(
            isA<OpenWakeWordException>().having(
              (error) => error.code,
              'code',
              OpenWakeWordCode.capture,
            ),
          ),
        );
      },
    );

    test(
      'frame-fed adapter refuses a native capture sink before mic open',
      () async {
        final detector = OpenWakeWordDetector(
          modelConfiguration: personalWakeWordFixture,
          captureMode: WakeWordCaptureMode.native,
        );
        var opened = false;
        final adapter = FrameFedWakeWordAdapter(
          sink: detector,
          pcmStreamFactory: () async {
            opened = true;
            return const Stream<Float32List>.empty();
          },
        );
        try {
          await expectLater(adapter.start((_) {}), throwsA(isA<StateError>()));
          expect(opened, isFalse);
        } finally {
          await adapter.dispose();
        }
      },
    );

    test(
      'frame-fed mode claims platform source before two frames are admitted',
      () async {
        final messenger =
            TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
        final calls = <String>[];
        messenger.setMockStreamHandler(
          const EventChannel(OpenWakeWordDetector.eventChannelName),
          MockStreamHandler.inline(onListen: (_, _) {}, onCancel: (_) {}),
        );
        messenger.setMockMethodCallHandler(
          const MethodChannel(OpenWakeWordDetector.channelName),
          (call) async {
            calls.add(call.method);
            return null;
          },
        );
        final detector = OpenWakeWordDetector(
          modelConfiguration: personalWakeWordFixture,
        );
        final frames = <Float32List>[
          Float32List(AppConfig.voiceFrameLength),
          Float32List(AppConfig.voiceFrameLength),
        ];
        final adapter = FrameFedWakeWordAdapter(
          sink: detector,
          pcmStreamFactory: () async {
            expect(calls, <String>['initialize', 'claimFrameFedCapture']);
            return Stream.fromIterable(frames);
          },
        );
        try {
          await adapter.start((_) {});
          await pumpEventQueue();
          expect(calls.where((call) => call == 'acceptFrame'), hasLength(2));
          await adapter.stop();
          expect(calls, contains('reset'));
        } finally {
          await adapter.dispose();
          messenger.setMockStreamHandler(
            const EventChannel(OpenWakeWordDetector.eventChannelName),
            null,
          );
          messenger.setMockMethodCallHandler(
            const MethodChannel(OpenWakeWordDetector.channelName),
            null,
          );
        }
      },
    );

    test(
      'terminal native EventSink error cleans up before detector restart',
      () async {
        final messenger =
            TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
        late MockStreamHandlerEventSink eventSink;
        final calls = <String>[];
        messenger.setMockStreamHandler(
          const EventChannel(OpenWakeWordDetector.eventChannelName),
          MockStreamHandler.inline(
            onListen: (_, events) => eventSink = events,
            onCancel: (_) {},
          ),
        );
        messenger.setMockMethodCallHandler(
          const MethodChannel(OpenWakeWordDetector.channelName),
          (call) async {
            calls.add(call.method);
            return null;
          },
        );
        final detector = OpenWakeWordDetector(
          modelConfiguration: personalWakeWordFixture,
          nativeCapture: true,
        );
        try {
          await detector.start((_) {});
          eventSink.error(
            code: OpenWakeWordCode.capture,
            message: 'timestamp unavailable',
          );
          await pumpEventQueue();
          await detector.start((_) {});
          expect(calls, <String>[
            'initialize',
            'startCapture',
            'reset',
            'awaitCaptureReaderExit',
            'initialize',
            'startCapture',
          ]);
        } finally {
          await detector.dispose();
          messenger.setMockStreamHandler(
            const EventChannel(OpenWakeWordDetector.eventChannelName),
            null,
          );
          messenger.setMockMethodCallHandler(
            const MethodChannel(OpenWakeWordDetector.channelName),
            null,
          );
        }
      },
    );

    test(
      'terminal recovery waits for the native reader exit receipt',
      () async {
        final messenger =
            TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
        late MockStreamHandlerEventSink eventSink;
        final release = Completer<void>();
        final waiting = Completer<void>();
        final calls = <String>[];
        messenger.setMockStreamHandler(
          const EventChannel(OpenWakeWordDetector.eventChannelName),
          MockStreamHandler.inline(
            onListen: (_, events) => eventSink = events,
            onCancel: (_) {},
          ),
        );
        messenger.setMockMethodCallHandler(
          const MethodChannel(OpenWakeWordDetector.channelName),
          (call) async {
            calls.add(call.method);
            if (call.method == 'awaitCaptureReaderExit') {
              if (!waiting.isCompleted) waiting.complete();
              await release.future;
            }
            return null;
          },
        );
        final detector = OpenWakeWordDetector(
          modelConfiguration: personalWakeWordFixture,
          captureMode: WakeWordCaptureMode.native,
        );
        final states = <WakeRecorderState>[];
        detector.nativeRecorderObserver = states.add;
        try {
          await detector.start((_) {});
          expect(states, isEmpty);
          eventSink.success(<String, Object?>{'event': 'nativeCaptureActive'});
          await pumpEventQueue();
          expect(states, <WakeRecorderState>[WakeRecorderState.active]);
          eventSink.error(
            code: OpenWakeWordCode.capture,
            message: 'capture failed',
          );
          await waiting.future;
          final restarting = detector.start((_) {});
          await pumpEventQueue();
          expect(calls.where((call) => call == 'startCapture'), hasLength(1));
          expect(states, <WakeRecorderState>[WakeRecorderState.active]);
          release.complete();
          await restarting;
          expect(states, <WakeRecorderState>[
            WakeRecorderState.active,
            WakeRecorderState.exited,
          ]);
          expect(calls.where((call) => call == 'startCapture'), hasLength(2));
        } finally {
          if (!release.isCompleted) release.complete();
          await detector.dispose();
          messenger.setMockStreamHandler(
            const EventChannel(OpenWakeWordDetector.eventChannelName),
            null,
          );
          messenger.setMockMethodCallHandler(
            const MethodChannel(OpenWakeWordDetector.channelName),
            null,
          );
        }
      },
    );

    test('failed terminal reset refuses a new native capture', () async {
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      late MockStreamHandlerEventSink eventSink;
      final calls = <String>[];
      messenger.setMockStreamHandler(
        const EventChannel(OpenWakeWordDetector.eventChannelName),
        MockStreamHandler.inline(
          onListen: (_, events) => eventSink = events,
          onCancel: (_) {},
        ),
      );
      messenger.setMockMethodCallHandler(
        const MethodChannel(OpenWakeWordDetector.channelName),
        (call) async {
          calls.add(call.method);
          if (call.method == 'reset') {
            throw PlatformException(code: 'capture', message: 'reset failed');
          }
          return null;
        },
      );
      final detector = OpenWakeWordDetector(
        modelConfiguration: personalWakeWordFixture,
        captureMode: WakeWordCaptureMode.native,
      );
      try {
        await detector.start((_) {});
        eventSink.error(
          code: OpenWakeWordCode.capture,
          message: 'capture failed',
        );
        await pumpEventQueue();
        await expectLater(
          detector.start((_) {}),
          throwsA(isA<OpenWakeWordException>()),
        );
        expect(calls.where((call) => call == 'startCapture'), hasLength(1));
      } finally {
        await detector.dispose();
        messenger.setMockStreamHandler(
          const EventChannel(OpenWakeWordDetector.eventChannelName),
          null,
        );
        messenger.setMockMethodCallHandler(
          const MethodChannel(OpenWakeWordDetector.channelName),
          null,
        );
      }
    });

    test('ninth unresolved admission reports bounded queue metadata', () async {
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      final pending = <Completer<Object?>>[];
      final acceptedTimestamps = <int>[];
      messenger.setMockStreamHandler(
        const EventChannel(OpenWakeWordDetector.eventChannelName),
        MockStreamHandler.inline(onListen: (_, _) {}, onCancel: (_) {}),
      );
      messenger.setMockMethodCallHandler(
        const MethodChannel(OpenWakeWordDetector.channelName),
        (call) async {
          if (call.method == 'acceptFrame') {
            final arguments = call.arguments as Map<Object?, Object?>;
            acceptedTimestamps.add(arguments['captureTimestampUs']! as int);
            final completer = Completer<Object?>();
            pending.add(completer);
            return completer.future;
          }
          return null;
        },
      );
      final detector = OpenWakeWordDetector(
        modelConfiguration: personalWakeWordFixture,
      );
      final calls = <Future<void>>[];
      try {
        await detector.start((_) {});
        calls.addAll(
          List<Future<void>>.generate(
            AppConfig.openWakeWordMaxPendingAdmissions,
            (_) =>
                detector.acceptFrame(Float32List(AppConfig.voiceFrameLength)),
          ),
        );
        OpenWakeWordException? rejected;
        try {
          await detector.acceptFrame(Float32List(AppConfig.voiceFrameLength));
          fail('the ninth unresolved frame must be rejected');
        } on OpenWakeWordException catch (error) {
          rejected = error;
        }
        await pumpEventQueue();
        expect(pending, hasLength(AppConfig.openWakeWordMaxPendingAdmissions));
        final error = rejected;
        expect(error.code, OpenWakeWordCode.backpressure);
        expect(
          error.details?['queueDepth'],
          AppConfig.openWakeWordMaxPendingAdmissions,
        );
        expect(error.details?['oldestTimestampUs'], acceptedTimestamps.first);
      } finally {
        for (final completer in pending) {
          if (!completer.isCompleted) completer.complete(null);
        }
        if (calls.length >= AppConfig.openWakeWordMaxPendingAdmissions) {
          await Future.wait(
            calls.take(AppConfig.openWakeWordMaxPendingAdmissions),
          );
        }
        await detector.dispose();
        messenger.setMockStreamHandler(
          const EventChannel(OpenWakeWordDetector.eventChannelName),
          null,
        );
        messenger.setMockMethodCallHandler(
          const MethodChannel(OpenWakeWordDetector.channelName),
          null,
        );
      }
    });

    test(
      'personal runtime forwards its opaque native trigger contract',
      () async {
        final messenger =
            TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
        late MockStreamHandlerEventSink eventSink;
        Map<Object?, Object?>? initialization;
        messenger.setMockStreamHandler(
          const EventChannel(OpenWakeWordDetector.eventChannelName),
          MockStreamHandler.inline(
            onListen: (_, events) => eventSink = events,
            onCancel: (_) {},
          ),
        );
        messenger.setMockMethodCallHandler(
          const MethodChannel(OpenWakeWordDetector.channelName),
          (call) async {
            if (call.method == 'initialize') {
              initialization = Map<Object?, Object?>.from(
                call.arguments as Map,
              );
            }
            return null;
          },
        );
        final detector = OpenWakeWordDetector(
          modelConfiguration: personalWakeWordFixture,
        );
        try {
          await detector.start((_) {});
          expect(initialization, personalWakeWordFixture);
          eventSink.success(<String, Object?>{'type': 'score', 'wake': false});
        } finally {
          await detector.dispose();
          messenger.setMockStreamHandler(
            const EventChannel(OpenWakeWordDetector.eventChannelName),
            null,
          );
          messenger.setMockMethodCallHandler(
            const MethodChannel(OpenWakeWordDetector.channelName),
            null,
          );
        }
      },
    );

    test(
      'stop closes the admission boundary before native reset completes',
      () async {
        final messenger =
            TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
        final resetCompleter = Completer<Object?>();
        var resetCalls = 0;
        var acceptCalls = 0;
        messenger.setMockStreamHandler(
          const EventChannel(OpenWakeWordDetector.eventChannelName),
          MockStreamHandler.inline(onListen: (_, _) {}, onCancel: (_) {}),
        );
        messenger.setMockMethodCallHandler(
          const MethodChannel(OpenWakeWordDetector.channelName),
          (call) async {
            if (call.method == 'reset') {
              resetCalls++;
              return resetCompleter.future;
            }
            if (call.method == 'acceptFrame') {
              acceptCalls++;
            }
            return null;
          },
        );
        final detector = OpenWakeWordDetector(
          modelConfiguration: personalWakeWordFixture,
        );
        Future<void>? stop;
        try {
          await detector.start((_) {});
          stop = detector.stop();

          OpenWakeWordException? rejected;
          try {
            await detector.acceptFrame(Float32List(AppConfig.voiceFrameLength));
            fail('a frame during reset must be rejected');
          } on OpenWakeWordException catch (error) {
            rejected = error;
          }
          await pumpEventQueue();
          final error = rejected;
          expect(error.code, OpenWakeWordCode.backpressure);
          expect(error.details?['queueDepth'], 0);
          expect(error.details?['oldestTimestampUs'], isNull);
          expect(resetCalls, 1);
          expect(acceptCalls, 0);

          resetCompleter.complete(null);
          await stop;
        } finally {
          if (!resetCompleter.isCompleted) resetCompleter.complete(null);
          if (stop != null) await stop;
          await detector.dispose();
          messenger.setMockStreamHandler(
            const EventChannel(OpenWakeWordDetector.eventChannelName),
            null,
          );
          messenger.setMockMethodCallHandler(
            const MethodChannel(OpenWakeWordDetector.channelName),
            null,
          );
        }
      },
    );

    test('full-window percentile uses completed score windows only', () {
      expect(OpenWakeWordTiming.percentile(<double>[5, 1, 9, 3], 0.95), 5);
      expect(OpenWakeWordTiming.percentile(const <double>[], 0.95), 0);
    });
  });
}
