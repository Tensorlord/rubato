import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/voice_feedback.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('VoiceFeedback fake', () {
    test('records speech, cancellation, and both cues', () async {
      final feedback = FakeVoiceFeedback();

      await feedback.speak('Which album?');
      await feedback.cancel();
      feedback.playCaptureReady();
      feedback.playOutcome();

      expect(feedback.spokenText, ['Which album?']);
      expect(feedback.cancelCount, 1);
      expect(feedback.captureReadyCount, 1);
      expect(feedback.outcomeCount, 1);
    });

    test('records ducking and restoring', () {
      final feedback = FakeVoiceFeedback();

      feedback.duckPlayback();
      expect(feedback.playbackDucked, isTrue);
      feedback.restorePlayback();

      expect(feedback.duckCount, 1);
      expect(feedback.restoreCount, 1);
      expect(feedback.playbackDucked, isFalse);
    });

    test('speech failure is observable by the caller', () async {
      final feedback = FakeVoiceFeedback()
        ..speakFailure = StateError('unavailable');

      await expectLater(feedback.speak('Hello'), throwsA(isA<StateError>()));
    });
  });

  group('MethodChannelVoiceFeedback', () {
    const channel = MethodChannel('test/voice_feedback');
    final messenger =
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;

    tearDown(() {
      messenger.setMockMethodCallHandler(channel, null);
    });

    test('speech completion and failure follow the channel result', () async {
      final feedback = MethodChannelVoiceFeedback(channel: channel);
      messenger.setMockMethodCallHandler(channel, (call) async {
        expect(call.method, 'speak');
        expect(call.arguments, {'text': 'Hello'});
        return null;
      });
      await feedback.speak('Hello');

      messenger.setMockMethodCallHandler(channel, (call) async {
        throw PlatformException(code: 'speech_failed');
      });
      await expectLater(
        feedback.speak('Hello'),
        throwsA(isA<PlatformException>()),
      );
    });

    test(
      'cue failure is reported asynchronously and does not delay the caller',
      () async {
        final pending = Completer<Object?>();
        final failures = <String>[];
        final feedback = MethodChannelVoiceFeedback(
          channel: channel,
          onCueFailure: (cue, _) => failures.add(cue),
        );
        messenger.setMockMethodCallHandler(channel, (_) => pending.future);

        expect(() => feedback.playOutcome(), returnsNormally);
        expect(failures, isEmpty);
        pending.complete(false);
        await Future<void>.delayed(Duration.zero);

        expect(failures, ['outcome']);
      },
    );

    test('ducking and restoring call the platform without waiting for it',
        () async {
      final calls = <String>[];
      final pending = Completer<Object?>();
      final feedback = MethodChannelVoiceFeedback(channel: channel);
      messenger.setMockMethodCallHandler(channel, (call) {
        calls.add(call.method);
        return pending.future;
      });

      feedback.duckPlayback();
      feedback.restorePlayback();
      await Future<void>.delayed(Duration.zero);

      // Both were sent in order although the platform has not answered.
      expect(calls, ['duckPlayback', 'restorePlayback']);
      pending.complete(true);
    });

    test('a refused or failing ducking is reported and throws nowhere',
        () async {
      final failures = <String>[];
      final feedback = MethodChannelVoiceFeedback(
        channel: channel,
        onCueFailure: (name, _) => failures.add(name),
      );
      messenger.setMockMethodCallHandler(channel, (call) async {
        if (call.method == 'duckPlayback') return false;
        throw PlatformException(code: 'unavailable');
      });

      feedback.duckPlayback();
      feedback.restorePlayback();
      await Future<void>.delayed(Duration.zero);

      expect(failures, ['duck-playback', 'restore-playback']);
    });

    test('a restore answered with nothing is not a failure', () async {
      final failures = <String>[];
      final feedback = MethodChannelVoiceFeedback(
        channel: channel,
        onCueFailure: (name, _) => failures.add(name),
      );
      messenger.setMockMethodCallHandler(channel, (call) async => null);

      feedback.restorePlayback();
      await Future<void>.delayed(Duration.zero);

      expect(failures, isEmpty);
    });
  });
}
