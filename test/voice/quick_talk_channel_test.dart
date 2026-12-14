// Quick Settings tile / FGS "Talk" routing: the native
// side (QuickTalk.kt, which these host tests do not run) delivers a
// `talk` call + a pending flag on `rubato/quick_talk`; these tests
// exercise the Dart half for real — a tile tap must route into the SAME
// tap-to-talk capture path as the Home mic button.
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/quick_talk_channel.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/vad.dart';
import 'package:rubato/voice/voice_agent.dart';
import 'package:rubato/voice/voice_controller.dart';
import 'package:rubato/voice/voice_feedback.dart';

import '../helpers/agent_test_support.dart';

class FakeStt implements SttEngine {
  FakeStt(this.text);

  final String text;

  @override
  Future<SttResult> transcribe(Float32List samples) async =>
      SttResult(text: text, engine: 'fake', latency: Duration.zero);
}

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

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const channel = MethodChannel(QuickTalkChannel.channelName);
  const codec = StandardMethodCodec();

  late FakeVoiceAgent agent;

  setUp(() {
    agent = FakeVoiceAgent(<AgentRunReport>[agentReport()]);
  });

  tearDown(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, null);
  });

  /// Installs the native-side mock: [pending] is what
  /// `consumePendingTalk` returns (and then clears, like QuickTalk.kt).
  int installNativeMock({required bool pending}) {
    var pendingNow = pending;
    var consumes = 0;
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, (call) async {
          if (call.method == 'consumePendingTalk') {
            consumes++;
            final was = pendingNow;
            pendingNow = false; // native clears on consume
            return was;
          }
          return null;
        });
    return consumes;
  }

  /// Simulates native → Dart `talk` (tile tap while the app is running).
  Future<void> simulateNativeTalk() async {
    await TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .handlePlatformMessage(
          QuickTalkChannel.channelName,
          codec.encodeMethodCall(const MethodCall('talk')),
          (_) {},
        );
  }

  VoiceController buildController() => VoiceController(
        pcmStreamFactory: () async => Stream.fromIterable(<Float32List>[
          for (var i = 0; i < 32; i++) Float32List(512),
        ]),
        vadEngineFactory: () async => FakeVad(
          <bool>[for (var i = 0; i < 15; i++) true,
            for (var i = 0; i < 17; i++) false].iterator,
        ),
        stt: FakeStt('next'),
        agent: agent,
        feedback: FakeVoiceFeedback(),
      );

  test('tile tap with a pending intent routes into capture mode and '
      'executes the command (same path as notification "Talk")', () async {
    installNativeMock(pending: true);
    final controller = buildController();
    addTearDown(controller.dispose);
    QuickTalkChannel(channel: channel).attach(controller.tapToTalk);

    await simulateNativeTalk();
    for (
      var i = 0;
      i < 100 && controller.state != VoicePipelineState.feedback;
      i++
    ) {
      await Future<void>.delayed(const Duration(milliseconds: 1));
    }

    expect(controller.state, VoicePipelineState.feedback);
    expect(controller.lastTranscript, 'next');
    expect(agent.utterances, <String>['next']);
  });

  test(
    'talk call without a pending intent is a no-op (dedupe guard)',
    () async {
      installNativeMock(pending: false);
      var talks = 0;
      QuickTalkChannel(channel: channel).attach(() async => talks++);

      await simulateNativeTalk();

      expect(talks, 0);
    },
  );

  test('startup consume fires onTalk once and clears the flag (cold start '
      'from the tile)', () async {
    installNativeMock(pending: true);
    var talks = 0;
    final quickTalk = QuickTalkChannel(channel: channel)
      ..attach(() async => talks++);

    expect(await quickTalk.consumePendingTalk(), isTrue);
    expect(await quickTalk.consumePendingTalk(), isFalse); // cleared
  });

  test('missing channel fails open (off-Android / unregistered)', () async {
    final quickTalk = QuickTalkChannel(channel: channel);
    expect(await quickTalk.consumePendingTalk(), isFalse);
  });
}
