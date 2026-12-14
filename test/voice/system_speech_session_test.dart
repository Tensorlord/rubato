import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:fake_async/fake_async.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/system_speech_session.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  const channel = MethodChannel('rubato/system_speech');
  final messenger =
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
  final fixture = jsonDecode(
    File('test/voice/fixtures/system_speech_session.json').readAsStringSync(),
  ) as Map<String, dynamic>;
  final scenarios = fixture['scenarios'] as Map<String, dynamic>;

  tearDown(() => messenger.setMockMethodCallHandler(channel, null));

  test('cancelBeforeStart does not open a recognizer', () async {
    final scenario = scenarios['cancelBeforeStart'] as Map<String, dynamic>;
    var starts = 0;
    messenger.setMockMethodCallHandler(channel, (call) async {
      starts++;
      return null;
    });
    final session = SystemSpeechSession();
    final result = expectLater(
      session.result,
      throwsA(isA<SttUnavailableException>()),
    );
    await session.cancel();
    await result;
    expect(await session.clientClosed, true);
    expect(await session.microphoneReleased, scenario['released']);
    expect(starts, scenario['starts']);
  });

  test(
    'cancelWhileListening suppresses delayedCallbacks and repeatedCancellation',
    () async {
      final scenario =
          scenarios['cancelWhileListening'] as Map<String, dynamic>;
      final late = scenarios['delayedCallbacks'] as Map<String, dynamic>;
      final repeated =
          scenarios['repeatedCancellation'] as Map<String, dynamic>;
      final nativeResult = Completer<String?>();
      final cancelAck = Completer<void>();
      var starts = 0;
      var cancels = 0;
      messenger.setMockMethodCallHandler(channel, (call) {
        if (call.method == 'recognize') {
          starts++;
          return nativeResult.future;
        }
        cancels++;
        return cancelAck.future;
      });
      final session = SystemSpeechSession();
      final result = expectLater(
        session.result,
        throwsA(isA<SttUnavailableException>()),
      );
      await Future<void>.delayed(Duration.zero);
      final cancellation = session.cancel();
      final again = session.cancel();
      nativeResult.complete(late['transcript'] as String);
      cancelAck.complete();
      await Future.wait([cancellation, again, result]);
      expect(starts, scenario['starts']);
      expect(cancels, repeated['cancels']);
      expect(await session.clientClosed, true);
      expect(await session.microphoneReleased, scenario['released']);
    },
  );

  test(
    'normalCompletion reports text and unconfirmed release separately',
    () async {
      final scenario = scenarios['normalCompletion'] as Map<String, dynamic>;
      messenger.setMockMethodCallHandler(
        channel,
        (call) async => scenario['transcript'],
      );
      final session = SystemSpeechSession();
      expect((await session.result).text, scenario['transcript']);
      expect(await session.clientClosed, true);
      expect(await session.microphoneReleased, scenario['released']);
    },
  );

  test('capabilityDisabled remains fail closed', () async {
    expect(fixture['version'], 1);
    expect(await systemSpeechHandoffSupported(), false);
  });

  test('timerAfterCompletion does not cancel an already closed client', () {
    final scenario = scenarios['timerAfterCompletion'] as Map<String, dynamic>;
    fakeAsync((clock) {
      var cancels = 0;
      messenger.setMockMethodCallHandler(channel, (call) async {
        if (call.method == 'cancel') {
          cancels++;
          return null;
        }
        return scenario['transcript'];
      });
      final session = SystemSpeechSession();
      String? text;
      session.result.then((value) => text = value.text);
      clock.flushMicrotasks();
      clock.elapse(AppConfig.systemSttMaxListen * 2);
      expect(text, scenario['transcript']);
      expect(cancels, scenario['cancels']);
    });
  });

  test('listenDeadline cancels rather than returning partial speech', () {
    final scenario = scenarios['listenDeadline'] as Map<String, dynamic>;
    fakeAsync((clock) {
      final native = Completer<String?>();
      var cancels = 0;
      messenger.setMockMethodCallHandler(channel, (call) {
        if (call.method == 'recognize') return native.future;
        cancels++;
        return Future<void>.value();
      });
      final session = SystemSpeechSession();
      Object? error;
      bool? released;
      session.result.catchError((Object value) {
        error = value;
        return const SttResult(text: '', engine: '', latency: Duration.zero);
      });
      session.microphoneReleased.then((value) => released = value);
      clock.flushMicrotasks();
      clock.elapse(AppConfig.systemSttMaxListen);
      clock.flushMicrotasks();
      expect(error, isA<SttUnavailableException>());
      expect(cancels, scenario['cancels']);
      expect(released, scenario['released']);
      native.complete(null);
      clock.flushMicrotasks();
    });
  });
}
