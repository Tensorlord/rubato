import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/vad.dart';
import 'package:rubato/voice/voice_agent.dart';
import 'package:rubato/voice/voice_controller.dart';
import 'package:rubato/voice/voice_feedback.dart';
import 'package:rubato/voice/wake_word.dart';

class FakeWakeWord implements WakeWordEngine {
  var starts = 0;

  @override
  Future<void> start(void Function(int keywordIndex) onWake) async {
    starts++;
  }

  @override
  Future<void> stop() async {}

  @override
  Future<void> dispose() async {}
}

class FakeStt implements SttEngine {
  @override
  Future<SttResult> transcribe(Float32List samples) async =>
      const SttResult(text: 'next', engine: 'fixture', latency: Duration.zero);
}

class FakeVad implements VadEngine {
  @override
  bool isSpeech(Float32List frame) => false;

  @override
  void reset() {}

  @override
  void dispose() {}
}

class _EligibilityFixture {
  const _EligibilityFixture({
    required this.name,
    required this.authenticated,
    required this.wakeWordEnabled,
    required this.microphoneGranted,
    required this.foregroundServiceHealthy,
    required this.modelAvailable,
  });

  final String name;
  final bool authenticated;
  final bool wakeWordEnabled;
  final bool microphoneGranted;
  final bool foregroundServiceHealthy;
  final bool modelAvailable;
}

const _ineligibleFixtures = <_EligibilityFixture>[
  _EligibilityFixture(
    name: 'logged out',
    authenticated: false,
    wakeWordEnabled: true,
    microphoneGranted: true,
    foregroundServiceHealthy: true,
    modelAvailable: true,
  ),
  _EligibilityFixture(
    name: 'wake setting disabled',
    authenticated: true,
    wakeWordEnabled: false,
    microphoneGranted: true,
    foregroundServiceHealthy: true,
    modelAvailable: true,
  ),
  _EligibilityFixture(
    name: 'microphone permission denied',
    authenticated: true,
    wakeWordEnabled: true,
    microphoneGranted: false,
    foregroundServiceHealthy: true,
    modelAvailable: true,
  ),
  _EligibilityFixture(
    name: 'microphone FGS unhealthy',
    authenticated: true,
    wakeWordEnabled: true,
    microphoneGranted: true,
    foregroundServiceHealthy: false,
    modelAvailable: true,
  ),
  _EligibilityFixture(
    name: 'wake model unavailable',
    authenticated: true,
    wakeWordEnabled: true,
    microphoneGranted: true,
    foregroundServiceHealthy: true,
    modelAvailable: false,
  ),
];

VoiceController _buildController(
  _EligibilityFixture fixture,
  FakeWakeWord wake,
) {
  return VoiceController(
    wakeWord: fixture.modelAvailable ? wake : null,
    pcmStreamFactory: () async => const Stream<Float32List>.empty(),
    vadEngineFactory: () async => FakeVad(),
    stt: FakeStt(),
    agent: FakeVoiceAgent(const []),
    feedback: FakeVoiceFeedback(),
    authenticated: fixture.authenticated,
    wakeWordEnabled: fixture.wakeWordEnabled,
    microphoneGranted: fixture.microphoneGranted,
    foregroundServiceHealthy: fixture.foregroundServiceHealthy,
  );
}

void main() {
  for (final fixture in _ineligibleFixtures) {
    test('${fixture.name} fails closed to tap-to-talk', () async {
      final wake = FakeWakeWord();
      final controller = _buildController(fixture, wake);
      addTearDown(controller.dispose);

      expect(controller.wakeEligible, isFalse);
      await controller.start();

      expect(controller.state, VoicePipelineState.idle);
      expect(wake.starts, 0);
    });
  }

  test('all gates arm without a Spotify playback/session', () async {
    const fixture = _EligibilityFixture(
      name: 'healthy',
      authenticated: true,
      wakeWordEnabled: true,
      microphoneGranted: true,
      foregroundServiceHealthy: true,
      modelAvailable: true,
    );
    final wake = FakeWakeWord();
    final controller = _buildController(fixture, wake);
    addTearDown(controller.dispose);

    await controller.start();
    await controller.setSpotifyActive(false);

    expect(controller.wakeEligible, isTrue);
    expect(controller.state, VoicePipelineState.listening);
    expect(wake.starts, 1);
  });
}
