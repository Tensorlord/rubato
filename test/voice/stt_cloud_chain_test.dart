import 'dart:async';
import 'dart:typed_data';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/speech_recognition_config.dart';
import 'package:rubato/voice/stt.dart';
import 'package:rubato/voice/stt_backends.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/wav_pcm16.dart';

import '../helpers/fake_dio_adapter.dart';
import '../helpers/speech_recognition_test_support.dart';

// The cloud chain as the backend factory builds it: winner -> Groq -> typed failure, over the real engines with a fake
// HTTP adapter. The expected outcomes are the listed failure kinds.

const Map<String, String> _bothKeys = <String, String>{
  groqProviderId: 'groq-test-key',
  elevenLabsProviderId: 'elevenlabs-test-key',
};

/// One recorded request: which provider's endpoint, and the encoded body.
class _Request {
  _Request(this.provider, this.body);

  final String provider;
  final Uint8List body;
}

/// Answers per provider and records every request with its encoded body.
class _Providers implements HttpClientAdapter {
  _Providers({required this.elevenLabs, required this.groq});

  final Future<ResponseBody> Function(int call) elevenLabs;
  final Future<ResponseBody> Function(int call) groq;
  final List<_Request> requests = <_Request>[];

  int callsTo(String provider) =>
      requests.where((r) => r.provider == provider).length;

  @override
  Future<ResponseBody> fetch(
    RequestOptions options,
    Stream<Uint8List>? requestStream,
    Future<void>? cancelFuture,
  ) async {
    final chunks = await requestStream!.toList();
    final provider = options.uri.path.contains('elevenlabs')
        ? elevenLabsProviderId
        : groqProviderId;
    requests.add(
      _Request(
        provider,
        Uint8List.fromList(<int>[for (final c in chunks) ...c]),
      ),
    );
    final call = callsTo(provider);
    return provider == elevenLabsProviderId ? elevenLabs(call) : groq(call);
  }

  @override
  void close({bool force = false}) {}
}

ResponseBody _elevenLabsText(String text) =>
    FakeDioAdapter.json(200, {'text': text, 'language_code': 'pol'});

ResponseBody _groqText(String text) =>
    FakeDioAdapter.json(200, {'text': text, 'language': 'Polish'});

SpeechRecognitionConfig _config([
  void Function(Map<String, Object?> json)? change,
]) => parseSpeechRecognition(
  speechRecognitionDocument((json) {
    useElevenLabsAsDefault(json);
    change?.call(json);
  }),
);

SttEngine _build(
  SttBackend backend, {
  required _Providers providers,
  SpeechRecognitionConfig? config,
  Map<String, String> apiKeys = _bothKeys,
}) {
  final dio = Dio()..httpClientAdapter = providers;
  return buildSttEngine(
    backend,
    config: config ?? _config(),
    apiKeys: apiKeys,
    httpClients: <String, Dio>{groqProviderId: dio, elevenLabsProviderId: dio},
    delay: (_) async {},
  );
}

/// Providers that both answer with a fixed text.
_Providers _answering() => _Providers(
  elevenLabs: (_) async => _elevenLabsText('x'),
  groq: (_) async => _groqText('x'),
);

bool _contains(Uint8List haystack, Uint8List needle) {
  for (var i = 0; i + needle.length <= haystack.length; i++) {
    var match = true;
    for (var j = 0; j < needle.length && match; j++) {
      match = haystack[i + j] == needle[j];
    }
    if (match) return true;
  }
  return false;
}

void main() {
  // Distinct, non-silent samples: the same audio must reach both providers.
  final samples = Float32List.fromList(<double>[
    for (var i = 0; i < 1600; i++) ((i % 97) - 48) / 100,
  ]);

  group('winner first, Groq second', () {
    test('the chain is ElevenLabs then Groq, and holds no offline engine', () {
      final chain =
          _build(SttBackend.elevenLabs, providers: _answering())
              as SttFallbackChain;

      expect(chain.members.map((m) => m.id), <String>['elevenlabs', 'groq']);
      expect(
        chain.members.map((m) => m.engine),
        everyElement(isNot(isA<LazySttEngine>())),
      );
    });

    test('the winner answers: Groq gets no request', () async {
      final providers = _Providers(
        elevenLabs: (_) async => _elevenLabsText('puść Metallica'),
        groq: (_) async => _groqText('from groq'),
      );
      final engine = _build(SttBackend.elevenLabs, providers: providers);

      final result = await engine.transcribe(samples);

      expect(result.text, 'puść Metallica');
      expect(result.engine, 'elevenlabs');
      expect(providers.callsTo(groqProviderId), 0);
    });

    // Each listed failure kind: the same audio goes to Groq and Groq's
    // answer is the result, which names Groq as the engine.
    final failures = <String, Future<ResponseBody> Function(int)>{
      'network error': (_) async => throw DioException.connectionError(
        requestOptions: RequestOptions(),
        reason: 'offline',
      ),
      'HTTP 500': (_) async => FakeDioAdapter.json(500, {'detail': 'boom'}),
      'HTTP 502': (_) async => FakeDioAdapter.json(502, {'detail': 'boom'}),
      'HTTP 401': (_) async => FakeDioAdapter.json(401, {'detail': 'key'}),
      'HTTP 403': (_) async => FakeDioAdapter.json(403, {'detail': 'key'}),
      'HTTP 429 after the whole ladder': (_) async => FakeDioAdapter.empty(429),
      'a response without text': (_) async =>
          FakeDioAdapter.json(200, {'language_code': 'pol'}),
      'an empty body': (_) async => FakeDioAdapter.empty(200),
    };
    for (final entry in failures.entries) {
      test('${entry.key}: Groq answers with the same samples', () async {
        final providers = _Providers(
          elevenLabs: entry.value,
          groq: (_) async => _groqText('z groq'),
        );
        final engine = _build(SttBackend.elevenLabs, providers: providers);

        final result = await engine.transcribe(samples);

        expect(result.text, 'z groq');
        expect(result.engine, 'groq');
        expect(providers.callsTo(groqProviderId), 1);
        // The raw PCM of the same samples is in every upload (Groq wraps it in
        // a WAV header).
        final pcm = encodeRawPcm16(samples);
        for (final request in providers.requests) {
          expect(
            _contains(request.body, pcm),
            isTrue,
            reason: request.provider,
          );
        }
      });
    }

    test('a 429 walks the whole ladder before Groq is asked', () async {
      final providers = _Providers(
        elevenLabs: (_) async => FakeDioAdapter.empty(429),
        groq: (_) async => _groqText('ok'),
      );
      final engine = _build(SttBackend.elevenLabs, providers: providers);

      await engine.transcribe(samples);

      // The first attempt and one retry per step of the ladder.
      expect(providers.callsTo(elevenLabsProviderId), 6);
    });

    test('a winner that never answers is cut at its request time and Groq '
        'answers', () async {
      final providers = _Providers(
        elevenLabs: (_) => Completer<ResponseBody>().future,
        groq: (_) async => _groqText('z groq'),
      );
      final engine = _build(
        SttBackend.elevenLabs,
        providers: providers,
        config: _config((json) {
          final sections = json['providers']! as Map<String, Object?>;
          final winner = sections['elevenlabs']! as Map<String, Object?>;
          winner['request_timeout_s'] = 0.05;
        }),
      );

      final result = await engine.transcribe(samples);

      expect(result.engine, 'groq');
    });

    test(
      'both failing ends with the typed failure; no offline engine runs',
      () async {
        final providers = _Providers(
          elevenLabs: (_) async => FakeDioAdapter.json(500, {'detail': 'x'}),
          groq: (_) async => FakeDioAdapter.json(503, {'error': 'x'}),
        );
        final engine = _build(SttBackend.elevenLabs, providers: providers);

        await expectLater(
          engine.transcribe(samples),
          throwsA(isA<SttChainFailedException>()),
        );
        expect(providers.callsTo(elevenLabsProviderId), 1);
        expect(providers.callsTo(groqProviderId), 1);
      },
    );

    test('an empty transcript is nothing heard: Groq is not asked', () async {
      final providers = _Providers(
        elevenLabs: (_) async => _elevenLabsText(''),
        groq: (_) async => _groqText('from groq'),
      );
      final engine = _build(SttBackend.elevenLabs, providers: providers);

      final result = await engine.transcribe(samples);

      expect(result.text, isEmpty);
      expect(providers.callsTo(groqProviderId), 0);
    });
  });

  group('Groq selected explicitly', () {
    test('the chain is Groq alone', () {
      final chain =
          _build(SttBackend.groq, providers: _answering()) as SttFallbackChain;

      expect(chain.members.map((m) => m.id), <String>['groq']);
    });

    test('a failing Groq ends with the typed failure; ElevenLabs is not asked '
        'and no offline engine runs', () async {
      final providers = _Providers(
        elevenLabs: (_) async => _elevenLabsText('from elevenlabs'),
        groq: (_) async => FakeDioAdapter.json(500, {'error': 'x'}),
      );
      final engine = _build(SttBackend.groq, providers: providers);

      await expectLater(
        engine.transcribe(samples),
        throwsA(isA<SttChainFailedException>()),
      );
      expect(providers.callsTo(elevenLabsProviderId), 0);
    });

    test('Groq answering is the result', () async {
      final providers = _Providers(
        elevenLabs: (_) async => _elevenLabsText('x'),
        groq: (_) async => _groqText('z groq'),
      );
      final engine = _build(SttBackend.groq, providers: providers);

      expect((await engine.transcribe(samples)).text, 'z groq');
    });
  });

  group('keys of the build', () {
    test('ElevenLabs selected without its key reports the setup issue before '
        'any request', () async {
      final providers = _answering();
      final engine = _build(
        SttBackend.elevenLabs,
        providers: providers,
        apiKeys: const <String, String>{groqProviderId: 'groq-test-key'},
      );

      expect(
        (engine as UnconfiguredSttEngine).fault.issue,
        SttConfigurationIssue.elevenLabsApiKey,
      );
      expect(providers.requests, isEmpty);
    });

    test('a fallback without a key is left out of the chain', () {
      final chain =
          _build(
                SttBackend.elevenLabs,
                providers: _answering(),
                apiKeys: const <String, String>{elevenLabsProviderId: 'k'},
              )
              as SttFallbackChain;

      expect(chain.members.map((m) => m.id), <String>['elevenlabs']);
    });

    test('Groq selected without its key reports the Groq setup issue', () {
      final engine = _build(
        SttBackend.groq,
        providers: _answering(),
        apiKeys: const <String, String>{elevenLabsProviderId: 'k'},
      );

      expect(
        (engine as UnconfiguredSttEngine).fault.issue,
        SttConfigurationIssue.groqApiKey,
      );
    });

    test('a configuration without the selected provider is a configuration '
        'issue', () {
      final engine = _build(
        SttBackend.elevenLabs,
        providers: _answering(),
        config: parseSpeechRecognition(speechRecognitionDocument()),
      );

      expect(
        (engine as UnconfiguredSttEngine).fault.issue,
        SttConfigurationIssue.speechRecognitionConfig,
      );
    });
  });
}
