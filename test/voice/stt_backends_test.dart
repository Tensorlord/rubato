import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/groq_stt_engine.dart';
import 'package:rubato/voice/speech_recognition_config.dart';
import 'package:rubato/voice/stt.dart';
import 'package:rubato/voice/stt_backends.dart';
import 'package:rubato/voice/stt_engine.dart';

import '../helpers/speech_recognition_test_support.dart';

class FakeSystemSpeechRecognizer implements SystemSpeechRecognizer {
  FakeSystemSpeechRecognizer({
    this.initResult = true,
    this.listenResult,
    this.readySignals = 0,
  });

  final bool initResult;
  final String? listenResult;

  /// How many times the fake reports "listening" while a session is open.
  final int readySignals;
  var initCalls = 0;
  var listenCalls = 0;

  @override
  Future<bool> initialize() async {
    initCalls++;
    return initResult;
  }

  @override
  Future<String?> listenOnce({void Function()? onReady}) async {
    listenCalls++;
    for (var i = 0; i < readySignals; i++) {
      onReady?.call();
    }
    return listenResult;
  }
}

class FakeStt implements SttEngine {
  @override
  Future<SttResult> transcribe(Float32List samples) async =>
      SttResult(text: 'fake', engine: 'fake', latency: Duration.zero);
}

class _SttConfigurationFixture {
  const _SttConfigurationFixture({required this.issue});

  final SttConfigurationIssue issue;
}

const missingGroqConfigurationFixture = _SttConfigurationFixture(
  issue: SttConfigurationIssue.groqApiKey,
);

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('SttBackend codec (settings persistence)', () {
    test('storedName round-trips every value', () {
      for (final backend in SttBackend.values) {
        expect(SttBackend.byStoredName(backend.storedName), backend);
      }
    });

    test('unknown/legacy values decode to null (caller keeps default)', () {
      expect(SttBackend.byStoredName('whisper-tiny'), isNull);
      expect(SttBackend.byStoredName(''), isNull);
      expect(SttBackend.byStoredName(null), isNull);
    });

    test('cloud backends name the provider section and the key define', () {
      expect(SttBackend.elevenLabs.providerId, 'elevenlabs');
      expect(SttBackend.elevenLabs.apiKeyDefine, 'ELEVENLABS_API_KEY');
      expect(SttBackend.groq.providerId, 'groq');
      expect(SttBackend.groq.apiKeyDefine, 'GROQ_API_KEY');
      for (final backend in <SttBackend>[
        SttBackend.ctc,
        SttBackend.whisperBaseInt8,
        SttBackend.system,
      ]) {
        expect(backend.isCloud, isFalse);
        expect(backend.apiKeyDefine, isNull);
      }
    });
  });

  group('SystemSttEngine (speech_to_text fallback)', () {
    test('is a live-listening engine (owns the mic, skips record+VAD)', () {
      expect(
        SystemSttEngine(recognizer: FakeSystemSpeechRecognizer()),
        isA<LiveListeningSttEngine>(),
      );
    });

    test(
      'reports the listening signal once, however often the plugin does',
      () async {
        final recognizer = FakeSystemSpeechRecognizer(
          listenResult: 'next',
          readySignals: 3,
        );
        var signals = 0;

        final result = await SystemSttEngine(recognizer: recognizer)
            .transcribeLive(onListening: () => signals++);

        expect(signals, 1);
        expect(result.text, 'next');
      },
    );

    test('the buffer-based entry point asks for no listening signal', () async {
      final recognizer = FakeSystemSpeechRecognizer(
        listenResult: 'next',
        readySignals: 2,
      );

      final result = await SystemSttEngine(recognizer: recognizer)
          .transcribe(Float32List(0));

      expect(result.text, 'next');
    });

    test('a recognizer that never listens ends with the unavailable error '
        'and no signal', () async {
      var signals = 0;

      await expectLater(
        SystemSttEngine(recognizer: FakeSystemSpeechRecognizer())
            .transcribeLive(onListening: () => signals++),
        throwsA(isA<SttUnavailableException>()),
      );
      expect(signals, 0);
    });

    test('success → trimmed text, engine tag "system"', () async {
      final recognizer = FakeSystemSpeechRecognizer(
        listenResult: '  następny utwór  ',
      );
      final engine = SystemSttEngine(recognizer: recognizer);

      final result = await engine.transcribe(Float32List(0));

      expect(result.text, 'następny utwór');
      expect(result.engine, 'system');
      expect(recognizer.initCalls, 1);
      expect(recognizer.listenCalls, 1);
    });

    test('recognizer unavailable → SttConfigException', () async {
      final engine = SystemSttEngine(
        recognizer: FakeSystemSpeechRecognizer(initResult: false),
      );
      await expectLater(
        engine.transcribe(Float32List(0)),
        throwsA(
          isA<SttConfigException>().having(
            (error) => error.issue,
            'issue',
            SttConfigurationIssue.systemRecognizer,
          ),
        ),
      );
    });

    test('silence/no result → SttUnavailableException (never hangs)', () async {
      final engine = SystemSttEngine(
        recognizer: FakeSystemSpeechRecognizer(listenResult: null),
      );
      await expectLater(
        engine.transcribe(Float32List(0)),
        throwsA(isA<SttUnavailableException>()),
      );
    });

    test('blank result → SttUnavailableException', () async {
      final engine = SystemSttEngine(
        recognizer: FakeSystemSpeechRecognizer(listenResult: '   '),
      );
      await expectLater(
        engine.transcribe(Float32List(0)),
        throwsA(isA<SttUnavailableException>()),
      );
    });
  });

  group('typed STT configuration outcomes', () {
    test(
      'missing Groq credential identifies the actionable setup issue',
      () async {
        final engine = GroqSttEngine(
          settings: _config().groq,
          apiKey: '',
          backoffLadder: const <Duration>[],
          retryAfterCap: Duration.zero,
        );

        await expectLater(
          engine.transcribe(Float32List(0)),
          throwsA(
            isA<SttConfigException>().having(
              (error) => error.issue,
              'issue',
              missingGroqConfigurationFixture.issue,
            ),
          ),
        );
      },
    );
  });

  group('SherpaWhisperSttEngine (opt-in model)', () {
    test('missing model assets convert to SttConfigException (no crash on '
        'FlutterError from rootBundle)', () async {
      await expectLater(
        SherpaWhisperSttEngine.load(
          modelAssetDir: 'assets/models/definitely-not-bundled',
        ),
        throwsA(isA<SttConfigException>()),
      );
    });
  });

  group('buildSttEngine (selector → engine)', () {
    test('groq → a chain of Groq alone: no offline fallback', () {
      final engine = buildSttEngine(
        SttBackend.groq,
        config: _config(),
        apiKeys: const <String, String>{'groq': 'test-key'},
        groq: _fakeGroq(),
      );
      expect(engine, isA<SttFallbackChain>());
      expect((engine as SttFallbackChain).members.map((m) => m.id), <String>[
        'groq',
      ]);
    });

    test('ctc → the injected offline engine, no Groq wrapper', () {
      final ctc = FakeStt();
      expect(
        buildSttEngine(
          SttBackend.ctc,
          config: _config(),
          apiKeys: const <String, String>{},
          ctc: ctc,
        ),
        same(ctc),
      );
    });

    test('whisperBaseInt8 → the injected whisper engine', () {
      final whisper = FakeStt();
      expect(
        buildSttEngine(
          SttBackend.whisperBaseInt8,
          config: _config(),
          apiKeys: const <String, String>{},
          whisperBase: whisper,
        ),
        same(whisper),
      );
    });

    test('system → the injected engine; default builds SystemSttEngine', () {
      final system = FakeStt();
      expect(
        buildSttEngine(
          SttBackend.system,
          config: _config(),
          apiKeys: const <String, String>{},
          system: system,
        ),
        same(system),
      );
      expect(
        buildSttEngine(
          SttBackend.system,
          config: _config(),
          apiKeys: const <String, String>{},
        ),
        isA<SystemSttEngine>(),
      );
    });
  });
}

SpeechRecognitionConfig _config() =>
    parseSpeechRecognition(speechRecognitionDocument());

GroqSttEngine _fakeGroq() => GroqSttEngine(
  settings: _config().groq,
  apiKey: 'test-key',
  backoffLadder: const <Duration>[Duration(seconds: 1)],
  retryAfterCap: const Duration(seconds: 30),
);
