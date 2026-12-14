import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/groq_stt_engine.dart';
import 'package:rubato/voice/speech_recognition_config.dart';
import 'package:rubato/voice/speech_vocabulary.dart';
import 'package:rubato/voice/stt_engine.dart';

import '../helpers/fake_dio_adapter.dart';
import '../helpers/speech_recognition_test_support.dart';

class _Terms implements SpeechVocabulary {
  const _Terms(this.terms);

  final List<String> terms;

  @override
  List<String> currentTerms() => terms;
}

class _MutableTerms implements SpeechVocabulary {
  _MutableTerms(this.terms);

  List<String> terms;

  @override
  List<String> currentTerms() => terms;
}

// The shared backoff ladder and Retry-After cap, as the app passes them.
const _ladder = <Duration>[
  Duration(seconds: 1),
  Duration(seconds: 2),
  Duration(seconds: 4),
  Duration(seconds: 8),
  Duration(seconds: 30),
];
const _retryAfterCap = Duration(seconds: 30);

GroqSttEngine _engineWith(
  Future<ResponseBody> Function(RequestOptions) handler, {
  List<Duration>? delays,
  GroqSttSettings? settings,
  SpeechVocabulary vocabulary = const EmptySpeechVocabulary(),
  String apiKey = 'test-key',
}) {
  final dio = Dio()..httpClientAdapter = FakeDioAdapter(handler);
  return GroqSttEngine(
    settings: settings ?? groqSettingsFor(),
    dio: dio,
    apiKey: apiKey,
    backoffLadder: _ladder,
    retryAfterCap: _retryAfterCap,
    vocabulary: vocabulary,
    delay: (d) async => delays?.add(d),
  );
}

String? _field(FormData form, String key) {
  final matches = form.fields.where((f) => f.key == key);
  return matches.isEmpty ? null : matches.single.value;
}

/// Sends one utterance and returns the multipart form the engine posted.
Future<FormData> _sentForm({
  GroqSttSettings? settings,
  SpeechVocabulary vocabulary = const EmptySpeechVocabulary(),
}) async {
  RequestOptions? seen;
  final engine = _engineWith(
    (options) async {
      seen = options;
      return FakeDioAdapter.json(200, {'text': 'x'});
    },
    settings: settings,
    vocabulary: vocabulary,
  );
  await engine.transcribe(Float32List(16000));
  return seen!.data as FormData;
}

void main() {
  final samples = Float32List(16000); // 1 s of silence

  group('GroqSttEngine', () {
    test(
      'transcribes: multipart upload, bearer auth, configured endpoint',
      () async {
        RequestOptions? seen;
        final engine = _engineWith((options) async {
          seen = options;
          return FakeDioAdapter.json(200, {'text': 'następny utwór'});
        });
        final result = await engine.transcribe(samples);

        expect(result.text, 'następny utwór');
        expect(result.engine, 'groq');
        expect(
          seen!.uri.toString(),
          'http://fake/openai/v1/audio/transcriptions',
        );
        expect(seen!.headers['Authorization'], 'Bearer test-key');
        final form = seen!.data as FormData;
        expect(form.files.single.key, 'file');
      },
    );

    test('429 → Retry-After-aware retry, then success', () async {
      final delays = <Duration>[];
      var calls = 0;
      final engine = _engineWith((options) async {
        calls++;
        if (calls == 1) {
          return FakeDioAdapter.empty(429, headers: {'retry-after': '2'});
        }
        return FakeDioAdapter.json(200, {'text': 'play'});
      }, delays: delays);

      final result = await engine.transcribe(samples);
      expect(result.text, 'play');
      expect(calls, 2);
      expect(delays, [const Duration(seconds: 2)]); // Retry-After honored
    });

    test('429 without Retry-After walks the backoff ladder', () async {
      final delays = <Duration>[];
      var calls = 0;
      final engine = _engineWith((options) async {
        calls++;
        if (calls <= 2) return FakeDioAdapter.empty(429);
        return FakeDioAdapter.json(200, {'text': 'dalej'});
      }, delays: delays);

      final result = await engine.transcribe(samples);
      expect(result.text, 'dalej');
      expect(delays, [const Duration(seconds: 1), const Duration(seconds: 2)]);
    });

    test('429 ladder exhausted → SttRateLimitedException', () async {
      final engine = _engineWith((options) async => FakeDioAdapter.empty(429));
      expect(
        () => engine.transcribe(samples),
        throwsA(isA<SttRateLimitedException>()),
      );
    });

    test('huge Retry-After is capped to the ladder step', () async {
      final delays = <Duration>[];
      var calls = 0;
      final engine = _engineWith((options) async {
        calls++;
        if (calls == 1) {
          return FakeDioAdapter.empty(429, headers: {'retry-after': '3600'});
        }
        return FakeDioAdapter.json(200, {'text': 'ok'});
      }, delays: delays);
      await engine.transcribe(samples);
      // 3600 s exceeds the Retry-After cap → ladder step (1 s) instead.
      expect(delays, [const Duration(seconds: 1)]);
    });

    test('non-429 failure → SttUnavailableException', () async {
      final engine = _engineWith(
        (options) async => FakeDioAdapter.json(500, {'error': 'boom'}),
      );
      expect(
        () => engine.transcribe(samples),
        throwsA(isA<SttUnavailableException>()),
      );
    });

    test('an answer that never arrives ends at the configured request time '
        'as SttUnavailableException', () async {
      final engine = _engineWith(
        (options) => Completer<ResponseBody>().future,
        settings: groqSettingsFor((section) {
          section['request_timeout_s'] = 0.05;
        }),
      );
      await expectLater(
        engine.transcribe(samples),
        throwsA(isA<SttUnavailableException>()),
      );
    });

    test('a JSON answer without text → SttUnavailableException', () async {
      final engine = _engineWith(
        (options) async => FakeDioAdapter.json(200, {'language': 'Polish'}),
      );
      await expectLater(
        engine.transcribe(samples),
        throwsA(isA<SttUnavailableException>()),
      );
    });

    test('missing API key → SttConfigException before any request', () async {
      var calls = 0;
      final engine = _engineWith((options) async {
        calls++;
        return FakeDioAdapter.json(200, {'text': 'x'});
      }, apiKey: '');
      expect(
        () => engine.transcribe(samples),
        throwsA(isA<SttConfigException>()),
      );
      expect(calls, 0);
    });
  });

  group('GroqSttEngine request fields', () {
    test('asks for the response form that carries the language, with '
        'temperature 0', () async {
      final form = await _sentForm();
      expect(_field(form, 'response_format'), 'verbose_json');
      expect(_field(form, 'temperature'), '0');
    });

    test('the model is the configured one', () async {
      final form = await _sentForm(
        settings: groqSettingsFor((s) => s['model'] = 'whisper-large-v3'),
      );
      expect(_field(form, 'model'), 'whisper-large-v3');
    });

    test('no language configured: no language field', () async {
      final form = await _sentForm();
      expect(_field(form, 'language'), isNull);
    });

    test('language configured: the language field carries it', () async {
      final form = await _sentForm(
        settings: groqSettingsFor((s) => s['language'] = 'pl'),
      );
      expect(_field(form, 'language'), 'pl');
    });

    test('an empty vocabulary sends no prompt', () async {
      final form = await _sentForm();
      expect(_field(form, 'prompt'), isNull);
    });

    test('terms within the budget go out in order, comma separated', () async {
      final form = await _sentForm(
        vocabulary: const _Terms(<String>['Taylor Swift', 'Dawid Podsiadło']),
      );
      expect(_field(form, 'prompt'), 'Taylor Swift, Dawid Podsiadło');
    });

    test(
      'terms over the 224-token budget are cut and never exceed it',
      () async {
        // 60 names of 10 ASCII letters: 60 * 10 + 59 * 2 = 718 bytes.
        final terms = <String>[
          for (var i = 0; i < 60; i++) 'Name${i.toString().padLeft(6, '0')}',
        ];
        final form = await _sentForm(
          settings: groqSettingsFor((s) => s['vocabulary_limit'] = 1000),
          vocabulary: _Terms(terms),
        );
        final prompt = _field(form, 'prompt')!;
        // Whisper needs at most one token per UTF-8 byte of the prompt.
        expect(utf8.encode(prompt).length, lessThanOrEqualTo(224));
        // The best-ranked terms stay, in order.
        final sent = prompt.split(', ');
        expect(sent, terms.take(sent.length).toList());
        expect(sent.length, greaterThan(1));
      },
    );

    test(
      'the vocabulary limit of the configuration caps the term count',
      () async {
        final form = await _sentForm(
          settings: groqSettingsFor((s) => s['vocabulary_limit'] = 2),
          vocabulary: const _Terms(<String>['A', 'B', 'C', 'D']),
        );
        expect(_field(form, 'prompt'), 'A, B');
      },
    );

    test('the vocabulary is read at each request', () async {
      final vocabulary = _MutableTerms(<String>[]);
      final prompts = <String?>[];
      final engine = _engineWith((options) async {
        prompts.add(_field(options.data as FormData, 'prompt'));
        return FakeDioAdapter.json(200, {'text': 'x'});
      }, vocabulary: vocabulary);
      await engine.transcribe(samples);
      vocabulary.terms = <String>['Adele'];
      await engine.transcribe(samples);
      expect(prompts, <String?>[null, 'Adele']);
    });
  });

  group('buildGroqPrompt', () {
    test('a prompt of exactly 224 bytes fits', () {
      final prompt = buildGroqPrompt(<String>['a' * 100, 'b' * 122], limit: 10);
      expect(prompt, '${'a' * 100}, ${'b' * 122}');
      expect(utf8.encode(prompt!).length, 224);
    });

    test('a term that would pass 224 is skipped and a later short one is '
        'used', () {
      final prompt = buildGroqPrompt(<String>[
        'a' * 100,
        'b' * 123,
        'c',
      ], limit: 10);
      expect(prompt, '${'a' * 100}, c');
    });

    test('a Polish letter can cost two tokens: 120 of them do not fit', () {
      expect(buildGroqPrompt(<String>['ł' * 120], limit: 10), isNull);
      expect(buildGroqPrompt(<String>['ł' * 112], limit: 10), 'ł' * 112);
    });

    test('blank terms are ignored and no term left gives no prompt', () {
      expect(buildGroqPrompt(<String>['', '  '], limit: 10), isNull);
      expect(buildGroqPrompt(<String>[' A ', '', 'B'], limit: 10), 'A, B');
    });
  });

  group('GroqSttEngine recorded responses', () {
    final recordings =
        (jsonDecode(
              File('test/voice/fixtures/groq_transcription_responses.json')
                  .readAsStringSync(),
            ) as Map<String, dynamic>)['recordings']
            as Map<String, dynamic>;

    Map<String, dynamic> recorded(String language, String format) =>
        (recordings[language] as Map<String, dynamic>)[format]
            as Map<String, dynamic>;

    // Expected values come from what the clips said and the fixed language
    // table, not from the engine.
    const expectations = <String, ({String text, String language})>{
      'pl': (text: 'Włącz następny utwór.', language: 'Polish'),
      'en': (text: 'Play the next track.', language: 'English'),
    };

    for (final entry in expectations.entries) {
      test('${entry.key}: the verbose response gives the text and the mapped '
          'language', () async {
        final engine = _engineWith(
          (options) async =>
              FakeDioAdapter.json(200, recorded(entry.key, 'verbose_json')),
        );

        final result = await engine.transcribe(samples);

        expect(result.text, entry.value.text);
        expect(result.language?.name, entry.value.language);
      });

      test('${entry.key}: a response without the language field gives the text '
          'and no language', () async {
        final engine = _engineWith(
          (options) async =>
              FakeDioAdapter.json(200, recorded(entry.key, 'json')),
        );

        final result = await engine.transcribe(samples);

        expect(result.text, entry.value.text);
        expect(result.language, isNull);
      });
    }

    test('a language outside the table gives no language', () async {
      final body = recorded('pl', 'verbose_json')..['language'] = 'Klingon';
      final engine = _engineWith(
        (options) async => FakeDioAdapter.json(200, body),
      );

      final result = await engine.transcribe(samples);

      expect(result.text, 'Włącz następny utwór.');
      expect(result.language, isNull);
    });

    test('a language that is not a string gives no language', () async {
      final body = recorded('pl', 'verbose_json')..['language'] = 7;
      final engine = _engineWith(
        (options) async => FakeDioAdapter.json(200, body),
      );

      expect((await engine.transcribe(samples)).language, isNull);
    });

    test('a response that is not a JSON object still fails', () async {
      final engine = _engineWith(
        (options) async => ResponseBody.fromString(
          recordings['pl']['text'] as String,
          200,
          headers: <String, List<String>>{
            Headers.contentTypeHeader: <String>['text/plain'],
          },
        ),
      );

      expect(
        () => engine.transcribe(samples),
        throwsA(isA<SttUnavailableException>()),
      );
    });
  });
}
