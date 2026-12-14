import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/command_session.dart';
import 'package:rubato/voice/elevenlabs_stt_engine.dart';
import 'package:rubato/voice/speech_recognition_config.dart';
import 'package:rubato/voice/speech_vocabulary.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/utterance_language.dart';

import '../helpers/fake_dio_adapter.dart';
import '../helpers/speech_recognition_test_support.dart';

class _Terms implements SpeechVocabulary {
  const _Terms(this.terms);

  final List<String> terms;

  @override
  List<String> currentTerms() => terms;
}

class _Switching implements SpeechVocabulary {
  _Switching(this._read);

  final List<String> Function() _read;

  @override
  List<String> currentTerms() => _read();
}

/// Answers 200 and keeps the encoded multipart body of the request.
class _CapturingAdapter implements HttpClientAdapter {
  Uint8List body = Uint8List(0);

  @override
  Future<ResponseBody> fetch(
    RequestOptions options,
    Stream<Uint8List>? requestStream,
    Future<void>? cancelFuture,
  ) async {
    final chunks = await requestStream!.toList();
    body = Uint8List.fromList(<int>[for (final c in chunks) ...c]);
    return FakeDioAdapter.json(200, {'text': 'x'});
  }

  @override
  void close({bool force = false}) {}

  /// The payload of the multipart part named [name]: the bytes between the
  /// blank line that ends its headers and the next CRLF-dash-dash boundary.
  Uint8List filePart(String name) {
    final marker = latin1.encode('name="$name"');
    final start = _indexOf(body, marker, 0);
    final payloadStart = _indexOf(body, latin1.encode('\r\n\r\n'), start) + 4;
    final end = _indexOf(body, latin1.encode('\r\n--'), payloadStart);
    return Uint8List.sublistView(body, payloadStart, end);
  }

  static int _indexOf(List<int> data, List<int> pattern, int from) {
    for (var i = from; i <= data.length - pattern.length; i++) {
      var match = true;
      for (var j = 0; j < pattern.length; j++) {
        if (data[i + j] != pattern[j]) {
          match = false;
          break;
        }
      }
      if (match) return i;
    }
    throw StateError('pattern not found');
  }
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
const _key = 'xi-test-key-0123456789';

/// The ElevenLabs settings of the valid document, with [change] applied to
/// the section first.
ElevenLabsSttSettings elevenLabsSettingsFor([
  void Function(Map<String, Object?> section)? change,
]) {
  final config = parseSpeechRecognition(
    speechRecognitionDocument((json) {
      final section = <String, Object?>{
        'endpoint': 'http://fake/v1/speech-to-text',
        'model': 'test-scribe',
        'language_code': null,
        'secondary_language_codes': <Object?>[],
        'vocabulary_limit': 40,
        'request_timeout_s': 15,
      };
      change?.call(section);
      (json['providers']! as Map<String, Object?>)['elevenlabs'] = section;
    }),
  );
  return config.elevenLabs!;
}

ElevenLabsSttEngine _engineWith(
  Future<ResponseBody> Function(RequestOptions) handler, {
  List<Duration>? delays,
  ElevenLabsSttSettings? settings,
  SpeechVocabulary vocabulary = const EmptySpeechVocabulary(),
  String apiKey = _key,
  void Function(Duration)? onRateLimited,
}) {
  final dio = Dio()..httpClientAdapter = FakeDioAdapter(handler);
  return ElevenLabsSttEngine(
    settings: settings ?? elevenLabsSettingsFor(),
    dio: dio,
    apiKey: apiKey,
    backoffLadder: _ladder,
    retryAfterCap: _retryAfterCap,
    vocabulary: vocabulary,
    delay: (d) async => delays?.add(d),
    onRateLimited: onRateLimited,
  );
}

List<String> _fields(FormData form, String key) => <String>[
  for (final f in form.fields)
    if (f.key == key) f.value,
];

/// Sends one utterance and returns the request the engine posted.
Future<RequestOptions> _sent({
  ElevenLabsSttSettings? settings,
  SpeechVocabulary vocabulary = const EmptySpeechVocabulary(),
  Float32List? samples,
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
  await engine.transcribe(samples ?? Float32List(16000));
  return seen!;
}

Future<FormData> _sentForm({
  ElevenLabsSttSettings? settings,
  SpeechVocabulary vocabulary = const EmptySpeechVocabulary(),
}) async =>
    (await _sent(settings: settings, vocabulary: vocabulary)).data as FormData;

Matcher _unavailableWithoutKey([Matcher? message]) =>
    isA<SttUnavailableException>().having(
      (e) => e.message,
      'message',
      allOf(isNot(contains(_key)), message ?? anything),
    );

void main() {
  final samples = Float32List(16000); // 1 s of silence

  group('ElevenLabsSttEngine request', () {
    test('posts to the configured endpoint with the key in xi-api-key, not '
        'as a bearer token', () async {
      final request = await _sent();
      expect(request.method, 'POST');
      expect(request.uri.toString(), 'http://fake/v1/speech-to-text');
      expect(request.headers['xi-api-key'], _key);
      expect(request.headers.containsKey('Authorization'), isFalse);
    });

    test('fields: model_id, pcm_s16le_16, temperature 0, tag_audio_events '
        'false; no language and no '
        'keyterms when none is configured or known', () async {
      final form = await _sentForm();
      expect(_fields(form, 'model_id'), ['test-scribe']);
      expect(_fields(form, 'file_format'), ['pcm_s16le_16']);
      expect(_fields(form, 'temperature'), ['0']);
      expect(_fields(form, 'tag_audio_events'), ['false']);
      expect(_fields(form, 'language_code'), isEmpty);
      expect(_fields(form, 'secondary_language_codes'), isEmpty);
      expect(_fields(form, 'keyterms'), isEmpty);
    });

    test('the file is raw little-endian PCM16, not a WAV', () async {
      final input = Float32List.fromList(<double>[0, 0.5, -0.5, 1, -1, 2]);
      final adapter = _CapturingAdapter();
      final engine = ElevenLabsSttEngine(
        settings: elevenLabsSettingsFor(),
        dio: Dio()..httpClientAdapter = adapter,
        apiKey: _key,
        backoffLadder: _ladder,
        retryAfterCap: _retryAfterCap,
      );
      await engine.transcribe(input);

      final bytes = adapter.filePart('file');
      final data = ByteData.sublistView(bytes);
      // 6 samples, 2 bytes each, no 44-byte header; values clamp to +-1.
      expect(bytes.length, 12);
      expect(
        <int>[for (var i = 0; i < 6; i++) data.getInt16(i * 2, Endian.little)],
        <int>[0, 16384, -16384, 32767, -32767, 32767],
      );
    });

    test('language_code is sent when configured', () async {
      final form = await _sentForm(
        settings: elevenLabsSettingsFor((s) => s['language_code'] = 'pl'),
      );
      expect(_fields(form, 'language_code'), ['pl']);
      expect(_fields(form, 'secondary_language_codes'), isEmpty);
    });

    test('secondary codes go as one field each, next to the primary', () async {
      final form = await _sentForm(
        settings: elevenLabsSettingsFor((s) {
          s['language_code'] = 'pl';
          s['secondary_language_codes'] = <Object?>['en', 'de'];
        }),
      );
      expect(_fields(form, 'language_code'), ['pl']);
      expect(_fields(form, 'secondary_language_codes'), ['en', 'de']);
    });

    test('keyterms go as one field per term, in order', () async {
      final form = await _sentForm(
        vocabulary: const _Terms(<String>['Daft Punk', 'Dawid Podsiadło']),
      );
      expect(_fields(form, 'keyterms'), ['Daft Punk', 'Dawid Podsiadło']);
    });

    test('the vocabulary limit caps the keyterm count', () async {
      final form = await _sentForm(
        settings: elevenLabsSettingsFor((s) => s['vocabulary_limit'] = 2),
        vocabulary: const _Terms(<String>['A', 'B', 'C']),
      );
      expect(_fields(form, 'keyterms'), ['A', 'B']);
    });

    test('the vocabulary is read at each request', () async {
      final terms = <List<String>>[
        <String>[],
        <String>['Adele'],
      ];
      var i = 0;
      final sent = <List<String>>[];
      final engine = _engineWith((options) async {
        sent.add(_fields(options.data as FormData, 'keyterms'));
        return FakeDioAdapter.json(200, {'text': 'x'});
      }, vocabulary: _Switching(() => terms[i]));
      await engine.transcribe(samples);
      i = 1;
      await engine.transcribe(samples);
      expect(sent, <List<String>>[
        <String>[],
        <String>['Adele'],
      ]);
    });
  });

  group('keyterm filtering: rejected terms are skipped, never rewritten', () {
    // Each row is a term and whether ElevenLabs accepts it, written from the
    // provider's limits (50 characters, 5 words, no `<>{}[]\`, not empty) and
    // the rejections the provider returned.
    final rows = <({String name, String term, bool valid})>[
      (name: 'valid single word', term: 'Metallica', valid: true),
      (name: 'valid two words', term: 'Daft Punk', valid: true),
      (name: 'polish letters', term: 'Dawid Podsiadło', valid: true),
      (name: 'five words', term: 'one two three four five', valid: true),
      (name: 'six words', term: 'one two three four five six', valid: false),
      (name: 'exactly 50 characters', term: 'a' * 50, valid: true),
      (name: '51 characters', term: 'a' * 51, valid: false),
      (name: '50 letters with diacritics', term: 'ł' * 50, valid: true),
      (name: 'empty', term: '', valid: false),
      (name: 'blank', term: '   ', valid: false),
      (name: 'less-than', term: 'a<b', valid: false),
      (name: 'greater-than', term: 'a>b', valid: false),
      (name: 'curly brace', term: 'a{b', valid: false),
      (name: 'closing curly brace', term: 'a}b', valid: false),
      (name: 'square bracket', term: 'a[b', valid: false),
      (name: 'closing square bracket', term: 'a]b', valid: false),
      (name: 'backslash', term: r'a\b', valid: false),
      (name: 'json array string', term: '["Daft Punk"]', valid: false),
      (name: 'five spaces', term: 'a  b c d e', valid: false),
      (name: 'apostrophe and ampersand', term: "Guns N' Roses", valid: true),
    ];
    for (final row in rows) {
      test('${row.name}: ${row.valid ? 'sent' : 'skipped'}', () async {
        final form = await _sentForm(vocabulary: _Terms(<String>[row.term]));
        expect(_fields(form, 'keyterms'), row.valid ? [row.term] : isEmpty);
      });
    }

    test('a rejected term does not stop the others, and a later term takes '
        'its place under the limit', () async {
      final form = await _sentForm(
        settings: elevenLabsSettingsFor((s) => s['vocabulary_limit'] = 2),
        vocabulary: _Terms(<String>[
          'Good One',
          'a<b',
          'x' * 51,
          'Good Two',
          'Good Three',
        ]),
      );
      expect(_fields(form, 'keyterms'), ['Good One', 'Good Two']);
    });

    test('a valid term is sent exactly as given', () {
      expect(
        buildElevenLabsKeyterms(<String>['Daft Punk', 'Zażółć'], limit: 10),
        <String>['Daft Punk', 'Zażółć'],
      );
    });
  });

  group('ElevenLabsSttEngine recorded responses', () {
    final fixture = jsonDecode(
      File('test/voice/fixtures/elevenlabs_transcription_responses.json')
          .readAsStringSync(),
    ) as Map<String, dynamic>;

    for (final row
        in (fixture['responses'] as List<dynamic>)
            .cast<Map<String, dynamic>>()) {
      test('${row['id']}: text and the mapped language', () async {
        final engine = _engineWith(
          (options) async => FakeDioAdapter.json(
            row['status'] as int,
            row['body'] as Map<String, dynamic>,
          ),
        );
        final result = await engine.transcribe(samples);
        expect(result.text, row['expected_text']);
        expect(result.engine, 'elevenlabs');
        expect(result.language?.name, row['expected_language']);
      });
    }

    for (final row
        in (fixture['failures'] as List<dynamic>)
            .cast<Map<String, dynamic>>()) {
      test('${row['id']}: SttUnavailableException without the key', () async {
        final engine = _engineWith(
          (options) async => FakeDioAdapter.json(
            row['status'] as int,
            row['body'] as Map<String, dynamic>,
          ),
        );
        await expectLater(
          engine.transcribe(samples),
          throwsA(_unavailableWithoutKey()),
        );
      });
    }

    test('an unknown language report gives no language', () async {
      final engine = _engineWith(
        (options) async =>
            FakeDioAdapter.json(200, {'text': 'x', 'language_code': 'xyz'}),
      );
      expect((await engine.transcribe(samples)).language, isNull);
    });

    test('a missing language report gives no language', () async {
      final engine = _engineWith(
        (options) async => FakeDioAdapter.json(200, {'text': 'x'}),
      );
      expect((await engine.transcribe(samples)).language, isNull);
    });
  });

  group('ISO-639-3 reports map through UtteranceLanguage.fromReport', () {
    // ElevenLabs returns eng and pol; the mapping must know them.
    for (final entry in const <String, String>{
      'eng': 'English',
      'pol': 'Polish',
      'en': 'English',
      'pl': 'Polish',
      'POL': 'Polish',
      'English': 'English',
      'deu': 'German',
    }.entries) {
      test('${entry.key} is ${entry.value}', () {
        expect(UtteranceLanguage.fromReport(entry.key)?.name, entry.value);
      });
    }

    test('a code outside the table gives null', () {
      expect(UtteranceLanguage.fromReport('xyz'), isNull);
    });
  });

  group('ElevenLabsSttEngine failures', () {
    test('429 then success: the Retry-After wait, then the text', () async {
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
      expect(delays, [const Duration(seconds: 2)]);
    });

    test('429 without Retry-After walks the shared ladder', () async {
      final delays = <Duration>[];
      var calls = 0;
      final engine = _engineWith((options) async {
        calls++;
        if (calls <= 2) return FakeDioAdapter.empty(429);
        return FakeDioAdapter.json(200, {'text': 'dalej'});
      }, delays: delays);
      expect((await engine.transcribe(samples)).text, 'dalej');
      expect(delays, [const Duration(seconds: 1), const Duration(seconds: 2)]);
    });

    test('429 ladder exhausted: SttRateLimitedException after 1 + 5 '
        'requests', () async {
      final delays = <Duration>[];
      var calls = 0;
      final engine = _engineWith((options) async {
        calls++;
        return FakeDioAdapter.empty(429);
      }, delays: delays);
      await expectLater(
        engine.transcribe(samples),
        throwsA(isA<SttRateLimitedException>()),
      );
      expect(calls, 6);
      expect(delays, _ladder);
    });

    test('a huge Retry-After is replaced by the ladder step', () async {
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
      expect(delays, [const Duration(seconds: 1)]);
    });

    test('the rate-limited observer hears each wait', () async {
      final waits = <Duration>[];
      var calls = 0;
      final engine = _engineWith((options) async {
        calls++;
        return calls == 1
            ? FakeDioAdapter.empty(429)
            : FakeDioAdapter.json(200, {'text': 'ok'});
      }, onRateLimited: waits.add);
      await engine.transcribe(samples);
      expect(waits, [const Duration(seconds: 1)]);
    });

    for (final status in <int>[400, 401, 403, 500, 502]) {
      test(
        'HTTP $status: SttUnavailableException naming the status only',
        () async {
          var calls = 0;
          final engine = _engineWith((options) async {
            calls++;
            return FakeDioAdapter.json(status, {'detail': 'x'});
          });
          await expectLater(
            engine.transcribe(samples),
            throwsA(_unavailableWithoutKey(contains('HTTP $status'))),
          );
          expect(calls, 1); // no retry outside 429
        },
      );
    }

    test('a timeout: SttUnavailableException', () async {
      final engine = _engineWith(
        (options) async => throw DioException.receiveTimeout(
          timeout: const Duration(seconds: 15),
          requestOptions: options,
        ),
      );
      await expectLater(
        engine.transcribe(samples),
        throwsA(_unavailableWithoutKey()),
      );
    });

    test('a connection failure: SttUnavailableException', () async {
      final engine = _engineWith(
        (options) async => throw DioException.connectionError(
          requestOptions: options,
          reason: 'offline',
        ),
      );
      await expectLater(
        engine.transcribe(samples),
        throwsA(_unavailableWithoutKey()),
      );
    });

    test('a body without text: SttUnavailableException', () async {
      final engine = _engineWith(
        (options) async => FakeDioAdapter.json(200, {'language_code': 'eng'}),
      );
      await expectLater(
        engine.transcribe(samples),
        throwsA(isA<SttUnavailableException>()),
      );
    });

    test('an empty body: SttUnavailableException', () async {
      final engine = _engineWith((options) async => FakeDioAdapter.empty(200));
      await expectLater(
        engine.transcribe(samples),
        throwsA(isA<SttUnavailableException>()),
      );
    });

    test('missing key: SttConfigException before any request', () async {
      var calls = 0;
      final engine = _engineWith((options) async {
        calls++;
        return FakeDioAdapter.json(200, {'text': 'x'});
      }, apiKey: '');
      await expectLater(
        engine.transcribe(samples),
        throwsA(
          isA<SttConfigException>().having(
            (e) => e.issue,
            'issue',
            SttConfigurationIssue.elevenLabsApiKey,
          ),
        ),
      );
      expect(calls, 0);
    });

    test('an answer that never arrives ends at the configured request time '
        'as SttUnavailableException', () async {
      final engine = _engineWith(
        (options) => Completer<ResponseBody>().future,
        settings: elevenLabsSettingsFor((section) {
          section['request_timeout_s'] = 0.05;
        }),
      );
      await expectLater(
        engine.transcribe(samples),
        throwsA(_unavailableWithoutKey()),
      );
    });
  });

  group('cancellation of the command (CommandValidity)', () {
    test('a cancellation during the retry wait ends the run without another '
        'request', () async {
      final retryStarted = Completer<void>();
      final release = Completer<void>();
      var calls = 0;
      final dio = Dio()
        ..httpClientAdapter = FakeDioAdapter((options) async {
          calls++;
          return FakeDioAdapter.empty(429);
        });
      final engine = ElevenLabsSttEngine(
        settings: elevenLabsSettingsFor(),
        dio: dio,
        apiKey: _key,
        backoffLadder: _ladder,
        retryAfterCap: _retryAfterCap,
        delay: (_) {
          retryStarted.complete();
          return release.future;
        },
      );
      final validity = CommandValidity();
      final operation = engine.transcribeCancellable(samples, validity);
      await retryStarted.future;
      validity.cancel();
      await expectLater(operation, throwsA(isA<CommandCancelled>()));
      release.complete();
      expect(calls, 1);
    });

    test('a cancellation reaches the request of the upload', () async {
      final started = Completer<void>();
      final cancelled = Completer<void>();
      final dio = Dio()
        ..httpClientAdapter = FakeDioAdapter((options) async {
          started.complete();
          await options.cancelToken!.whenCancel;
          cancelled.complete();
          return FakeDioAdapter.json(200, {'text': 'late'});
        });
      final engine = ElevenLabsSttEngine(
        settings: elevenLabsSettingsFor(),
        dio: dio,
        apiKey: _key,
        backoffLadder: _ladder,
        retryAfterCap: _retryAfterCap,
      );
      final validity = CommandValidity();
      final operation = engine.transcribeCancellable(samples, validity);
      await started.future;
      validity.cancel();
      await expectLater(operation, throwsA(isA<CommandCancelled>()));
      await cancelled.future;
    });
  });
}
