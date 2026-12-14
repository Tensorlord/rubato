import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/bake_off_engine_factory.dart';
import 'package:rubato/voice/speech_vocabulary.dart';
import 'package:rubato/voice/stt_bake_off.dart';
import 'package:rubato/voice/stt_engine.dart';

/// The committed bake-off candidate list.
const String _candidatesFile = 'tool/stt_bake_off_candidates.json';

const List<Duration> _noWaits = <Duration>[];
const Duration _noRetryAfter = Duration.zero;

String _candidatesText() => File(_candidatesFile).readAsStringSync();

BakeOffCandidate _candidate(List<BakeOffCandidate> all, String id) =>
    all.singleWhere((c) => c.id == id);

/// The candidates with the ElevenLabs endpoint replaced, so the engine talks
/// to a local server instead of the provider.
List<BakeOffCandidate> _candidatesWithElevenLabsEndpoint(String endpoint) {
  final json = jsonDecode(_candidatesText()) as Map<String, dynamic>;
  for (final candidate in json['candidates'] as List<dynamic>) {
    final document =
        (candidate as Map<String, dynamic>)['speech_recognition']
            as Map<String, dynamic>?;
    if (document == null) continue; // a candidate that runs on the phone
    final providers = document['providers'] as Map<String, dynamic>;
    (providers['elevenlabs'] as Map<String, dynamic>)['endpoint'] = endpoint;
  }
  return parseBakeOffConfig(jsonEncode(json));
}

class _Terms implements SpeechVocabulary {
  const _Terms(this.terms);

  final List<String> terms;

  @override
  List<String> currentTerms() => terms;
}

void main() {
  group('provider key names', () {
    test('each provider reads its own variable', () {
      expect(bakeOffProviderKeyNames, <String, String>{
        'groq': 'GROQ_API_KEY',
        'elevenlabs': 'ELEVENLABS_API_KEY',
      });
    });
  });

  group('committed candidate list', () {
    test('holds the five bake-off candidates, valid for the loader', () {
      final candidates = parseBakeOffConfig(_candidatesText());

      expect(candidates.map((c) => c.id), <String>[
        'groq-turbo',
        'groq-v3-auto',
        'groq-v3-pl',
        'elevenlabs-scribe-v3',
        'android-system',
      ]);
      final turbo = _candidate(candidates, 'groq-turbo');
      expect(turbo.providerId, 'groq');
      expect(turbo.config.groq.model, 'whisper-large-v3-turbo');
      expect(turbo.config.groq.language, isNull);
      expect(turbo.useVocabulary, isFalse, reason: 'baseline = today');
      final auto = _candidate(candidates, 'groq-v3-auto');
      expect(auto.config.groq.model, 'whisper-large-v3');
      expect(auto.config.groq.language, isNull);
      expect(auto.useVocabulary, isTrue);
      final pl = _candidate(candidates, 'groq-v3-pl');
      expect(pl.config.groq.model, 'whisper-large-v3');
      expect(pl.config.groq.language, 'pl');
      expect(pl.useVocabulary, isTrue);
      final eleven = _candidate(candidates, 'elevenlabs-scribe-v3');
      expect(eleven.providerId, 'elevenlabs');
      expect(eleven.config.elevenLabs!.model, 'scribe_v3');
      expect(eleven.useVocabulary, isTrue);
      expect(candidates.every((c) => c.pricePerAudioHour != null), isTrue);
    });

    test('the Android system recognizer is a free phone-side candidate', () {
      final android = _candidate(
        parseBakeOffConfig(_candidatesText()),
        'android-system',
      );

      expect(android.isDeviceRecognizer, isTrue);
      expect(android.pricePerAudioHour, 0);
      expect(android.useVocabulary, isTrue, reason: 'bias strings, same terms');
      final settings = android.deviceRecognizer!;
      expect(settings.mode, DeviceRecognizerSettings.modeDefault);
      expect(settings.languageTag, 'pl-PL');
      expect(settings.detectLanguages, <String>['pl-PL', 'en-US']);
      expect(
        settings.vocabularyLimit,
        _candidate(
          parseBakeOffConfig(_candidatesText()),
          'elevenlabs-scribe-v3',
        ).config.elevenLabs!.vocabularyLimit,
        reason: 'the same number of terms as the cloud candidates',
      );
    });
  });

  group('ElevenLabs candidate', () {
    late HttpServer server;
    late List<String> methods;
    late List<String> keyHeaders;
    late List<String> bodies;

    setUp(() async {
      methods = <String>[];
      keyHeaders = <String>[];
      bodies = <String>[];
      server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      unawaited(
        server.forEach((request) async {
          final bytes = await request.fold<List<int>>(
            <int>[],
            (all, chunk) => all..addAll(chunk),
          );
          methods.add(request.method);
          keyHeaders.add(request.headers.value('xi-api-key') ?? '');
          bodies.add(latin1.decode(bytes));
          request.response
            ..statusCode = 200
            ..headers.contentType = ContentType.json
            ..write(
              jsonEncode({'text': 'Puść Metallica', 'language_code': 'pol'}),
            );
          await request.response.close();
        }),
      );
    });

    tearDown(() => server.close(force: true));

    SttEngine engineFor(String id, Map<String, String> environment) {
      final candidates = _candidatesWithElevenLabsEndpoint(
        'http://127.0.0.1:${server.port}/v1/speech-to-text',
      );
      final candidate = _candidate(candidates, id);
      return buildBakeOffEngine(
        candidate: candidate,
        vocabulary: candidate.useVocabulary
            ? const _Terms(<String>['Metallica', 'Daft Punk'])
            : const EmptySpeechVocabulary(),
        environment: environment,
        backoffLadder: _noWaits,
        retryAfterCap: _noRetryAfter,
      );
    }

    test(
      'sends the key header, the model, the keyterms and no language',
      () async {
        final engine = engineFor('elevenlabs-scribe-v3', const {
          'ELEVENLABS_API_KEY': 'test-eleven-key',
        });

        final result = await engine.transcribe(Float32List(1600));

        expect(result.text, 'Puść Metallica');
        expect(result.engine, 'elevenlabs');
        expect(result.language?.name, 'Polish');
        expect(methods, <String>['POST']);
        expect(keyHeaders, <String>['test-eleven-key']);
        final body = bodies.single;
        expect(body, contains('name="model_id"'));
        expect(body, contains('scribe_v3'));
        expect(body, contains('name="tag_audio_events"'));
        expect(RegExp(r'name="keyterms"').allMatches(body).length, 2);
        expect(body, contains('Metallica'));
        expect(body, contains('Daft Punk'));
        expect(body, isNot(contains('name="language_code"')));
      },
    );

    test('a missing key is a configuration failure, sent nowhere', () async {
      final engine = engineFor('elevenlabs-scribe-v3', const {});

      await expectLater(
        engine.transcribe(Float32List(1600)),
        throwsA(isA<SttConfigException>()),
      );
      expect(methods, isEmpty);
    });
  });
}
