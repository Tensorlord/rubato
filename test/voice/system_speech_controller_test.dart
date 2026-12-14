import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/stt_backends.dart';
import 'package:rubato/voice/system_speech_session.dart';
import 'package:rubato/voice/voice_controller.dart';
import 'package:rubato/voice/voice_agent.dart';
import 'package:rubato/voice/voice_feedback.dart';
import 'package:rubato/voice/voice_run_result.dart';


class SessionEngine implements CancellableLiveSttEngine {
  final started = Completer<void>();
  @override
  CancellableLiveRecognition startRecognition() {
    started.complete();
    return SystemSpeechSession();
  }

  @override
  Future<SttResult> transcribe(Float32List samples) =>
      throw StateError('session required');
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  const channel = MethodChannel('rubato/system_speech');
  final messenger =
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
  final fixture = jsonDecode(
    File('test/voice/fixtures/system_speech_session.json').readAsStringSync(),
  ) as Map<String, dynamic>;
  final scenarios = fixture['scenarios'] as Map<String, dynamic>;

  tearDown(() {
    debugDefaultTargetPlatformOverride = null;
    messenger.setMockMethodCallHandler(channel, null);
  });

  test(
    'capabilityDisabled fences the selected Android backend before start',
    () async {
      debugDefaultTargetPlatformOverride = TargetPlatform.android;
      final scenario = scenarios['capabilityDisabled'] as Map<String, dynamic>;
      var starts = 0;
      var recorderStarts = 0;
      messenger.setMockMethodCallHandler(channel, (call) async {
        starts++;
        return null;
      });
      final controller = VoiceController(
        stt: SystemSttEngine(),
        pcmStreamFactory: () async {
          recorderStarts++;
          return const Stream.empty();
        },
        vadEngineFactory: () async => throw StateError('unexpected VAD'),
        agent: FakeVoiceAgent(),
        feedback: FakeVoiceFeedback(),
      );
      addTearDown(controller.dispose);
      await controller.tapToTalk();
      expect(starts, scenario['starts']);
      expect(recorderStarts, scenario['starts']);
      expect(controller.lastResult, isA<VoiceRunUnavailable>());
    },
  );

  test('releaseUnconfirmed blocks retry and another recorder after real session cancel', () async {
    final scenario = scenarios['cancelWhileListening'] as Map<String, dynamic>;
    final engine = SessionEngine();
    final nativeResult = Completer<String?>();
    var starts = 0;
    var recorderStarts = 0;
    messenger.setMockMethodCallHandler(channel, (call) {
      if (call.method == 'recognize') {
        starts++;
        return nativeResult.future;
      }
      return Future<void>.value();
    });
    final controller = VoiceController(
      stt: engine,
      pcmStreamFactory: () async {
        recorderStarts++;
        return const Stream.empty();
      },
      vadEngineFactory: () async => throw StateError('unexpected VAD'),
      agent: FakeVoiceAgent(),
      feedback: FakeVoiceFeedback(),
    );
    addTearDown(controller.dispose);
    final command = controller.tapToTalk();
    await engine.started.future;
    await Future<void>.delayed(Duration.zero);
    final stop = controller.stop();
    await command;
    await stop;
    controller.setSttEngine(_PcmEngine());
    await controller.tapToTalk();
    expect(starts, scenario['starts']);
    expect(recorderStarts, 0);
    expect(controller.lastResult, isA<VoiceRunUnavailable>());
    nativeResult.complete(null);
  });
}

class _PcmEngine implements SttEngine {
  @override
  Future<SttResult> transcribe(Float32List samples) =>
      throw StateError('unexpected STT');
}
