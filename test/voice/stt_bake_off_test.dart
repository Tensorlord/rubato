import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/stt_ab_scoring.dart';
import 'package:rubato/voice/stt_bake_off.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/utterance_language.dart';

import '../helpers/speech_recognition_test_support.dart';

/// A WAV file written byte by byte from the format description (RIFF, fmt,
/// data), independent of the production encoder.
Uint8List wavBytes(
  List<int> pcm16, {
  int channels = 1,
  int rate = 16000,
  int bits = 16,
  int format = 1,
}) {
  final data = ByteData(44 + pcm16.length * 2);
  void tag(int offset, String text) {
    for (var i = 0; i < 4; i++) {
      data.setUint8(offset + i, text.codeUnitAt(i));
    }
  }

  tag(0, 'RIFF');
  data.setUint32(4, 36 + pcm16.length * 2, Endian.little);
  tag(8, 'WAVE');
  tag(12, 'fmt ');
  data.setUint32(16, 16, Endian.little);
  data.setUint16(20, format, Endian.little);
  data.setUint16(22, channels, Endian.little);
  data.setUint32(24, rate, Endian.little);
  data.setUint32(28, rate * channels * bits ~/ 8, Endian.little);
  data.setUint16(32, channels * bits ~/ 8, Endian.little);
  data.setUint16(34, bits, Endian.little);
  tag(36, 'data');
  data.setUint32(40, pcm16.length * 2, Endian.little);
  for (var i = 0; i < pcm16.length; i++) {
    data.setInt16(44 + i * 2, pcm16[i], Endian.little);
  }
  return data.buffer.asUint8List();
}

/// A bake-off configuration with the given candidates; each is the valid
/// speech recognition document with its own id.
String bakeOffConfigText({
  List<String> ids = const ['plain', 'prompted'],
  void Function(Map<String, Object?> json)? change,
}) {
  final json = <String, Object?>{
    'version': 1,
    'candidates': <Object?>[
      for (final id in ids)
        <String, Object?>{
          'id': id,
          'use_vocabulary': id != 'plain',
          'speech_recognition': speechRecognitionDocument(),
        },
    ],
  };
  change?.call(json);
  return jsonEncode(json);
}

/// A candidate that runs on the phone: the valid case; each negative case
/// changes one field.
Map<String, Object?> deviceCandidateJson([
  void Function(Map<String, Object?> section)? change,
]) {
  final section = <String, Object?>{
    'mode': 'default',
    'language_tag': 'pl-PL',
    'detect_languages': <Object?>['pl-PL', 'en-US'],
    'vocabulary_limit': 40,
    'trailing_silence_ms': 1000,
    'result_timeout_s': 30,
    'segmented_session': true,
    'partial_results': false,
  };
  change?.call(section);
  return <String, Object?>{
    'id': 'phone',
    'use_vocabulary': true,
    'price_usd_per_audio_hour': 0,
    'device_recognizer': section,
  };
}

/// [bakeOffConfigText] with a phone-side candidate added after the others.
String bakeOffConfigWithDevice({
  List<String> ids = const ['plain'],
  Map<String, Object?>? device,
}) {
  final json = jsonDecode(bakeOffConfigText(ids: ids)) as Map<String, Object?>;
  (json['candidates']! as List<Object?>).add(device ?? deviceCandidateJson());
  return jsonEncode(json);
}

Map<String, Object?> firstCandidate(Map<String, Object?> json) =>
    (json['candidates']! as List<Object?>).first! as Map<String, Object?>;

class _ScriptedEngine implements SttEngine {
  _ScriptedEngine(this._answer);

  final Future<SttResult> Function(Float32List samples, int call) _answer;
  final List<Float32List> received = <Float32List>[];

  @override
  Future<SttResult> transcribe(Float32List samples) {
    received.add(samples);
    return _answer(samples, received.length);
  }
}

SttResult _result(String text, {String? language, int ms = 100}) => SttResult(
  text: text,
  engine: 'fake',
  latency: Duration(milliseconds: ms),
  language: UtteranceLanguage.fromReport(language),
);

void main() {
  group('decodeWavPcm16', () {
    test('reads PCM16 samples as value over 32767', () {
      final samples = decodeWavPcm16(wavBytes([0, 100, -100, 32767, -32767]));
      expect(samples.length, 5);
      expect(samples[0], 0);
      expect(samples[1], closeTo(100 / 32767, 1e-7));
      expect(samples[2], closeTo(-100 / 32767, 1e-7));
      expect(samples[3], closeTo(1, 1e-7));
      expect(samples[4], closeTo(-1, 1e-7));
    });

    final violations = <String, Uint8List>{
      'stereo': wavBytes([1, 2], channels: 2),
      'another sample rate': wavBytes([1, 2], rate: 44100),
      '8-bit samples': wavBytes([1, 2], bits: 8),
      'float format': wavBytes([1, 2], format: 3),
      'text that is not a WAV': Uint8List.fromList(utf8.encode('hello wave')),
      'an empty file': Uint8List(0),
    };
    for (final entry in violations.entries) {
      test('rejects ${entry.key}', () {
        expect(() => decodeWavPcm16(entry.value), throwsFormatException);
      });
    }
  });

  group('parseBakeOffCorpus', () {
    String row([void Function(Map<String, Object?>)? change]) {
      final json = <String, Object?>{
        'id': 'u1',
        'text': 'puść Metallica',
        'lang_hint': 'mixed',
        'names': <String>['Metallica'],
        'audio_path': 'rec/u1.wav',
      };
      change?.call(json);
      return jsonEncode(json);
    }

    test('reads rows and resolves a relative audio path', () {
      final corpus = parseBakeOffCorpus(
        '${row()}\n\n${row((j) => j['id'] = 'u2')}\n',
        baseDirectory: 'base',
      );
      expect(corpus.map((r) => r.reference.id), ['u1', 'u2']);
      expect(corpus.first.audioPath, 'base/rec/u1.wav');
      expect(corpus.first.reference.names, ['Metallica']);
    });

    test('keeps an absolute audio path', () {
      final absolute = File('rec/x.wav').absolute.path;
      final corpus = parseBakeOffCorpus(
        row((j) => j['audio_path'] = absolute),
        baseDirectory: 'base',
      );
      expect(corpus.single.audioPath, absolute);
    });

    final violations = <String, String>{
      'a repeated id': '${row()}\n${row()}',
      'a missing audio_path': row((j) => j.remove('audio_path')),
      'a bad lang_hint': row((j) => j['lang_hint'] = 'de'),
      'a missing names list': row((j) => j.remove('names')),
      'text that is not JSON': 'not json',
      'an empty corpus': '\n',
    };
    for (final entry in violations.entries) {
      test('rejects ${entry.key}', () {
        expect(
          () => parseBakeOffCorpus(entry.value, baseDirectory: 'base'),
          throwsA(isA<BakeOffInputException>()),
        );
      });
    }
  });

  group('parseBakeOffConfig', () {
    test('reads candidates validated by the production loader', () {
      final candidates = parseBakeOffConfig(bakeOffConfigText());
      expect(candidates.map((c) => c.id), ['plain', 'prompted']);
      expect(candidates.map((c) => c.useVocabulary), [false, true]);
      expect(candidates.first.providerId, 'groq');
      expect(candidates.first.config.groq.model, 'test-whisper');
      expect(candidates.first.pricePerAudioHour, isNull);
    });

    test('reads the optional price', () {
      final candidates = parseBakeOffConfig(
        bakeOffConfigText(
          change: (j) => firstCandidate(j)['price_usd_per_audio_hour'] = 0.22,
        ),
      );
      expect(candidates.first.pricePerAudioHour, 0.22);
    });

    final violations = <String, String>{
      'an invalid speech recognition document': bakeOffConfigText(
        change: (j) {
          final doc =
              firstCandidate(j)['speech_recognition']! as Map<String, Object?>;
          groqSection(doc)['vocabulary_limit'] = 0;
        },
      ),
      'a repeated candidate id': bakeOffConfigText(ids: ['a', 'a']),
      'an id that cannot name a file': bakeOffConfigText(ids: ['a/b']),
      'no candidates': bakeOffConfigText(ids: const []),
      'a missing use_vocabulary': bakeOffConfigText(
        change: (j) => firstCandidate(j).remove('use_vocabulary'),
      ),
      'an unknown candidate key': bakeOffConfigText(
        change: (j) => firstCandidate(j)['model'] = 'x',
      ),
      'a negative price': bakeOffConfigText(
        change: (j) => firstCandidate(j)['price_usd_per_audio_hour'] = -1,
      ),
      'an unsupported version': bakeOffConfigText(
        change: (j) => j['version'] = 2,
      ),
      'text that is not JSON': 'nope',
    };
    for (final entry in violations.entries) {
      test('rejects ${entry.key}', () {
        expect(
          () => parseBakeOffConfig(entry.value),
          throwsA(isA<BakeOffInputException>()),
        );
      });
    }

    test('names the candidate and key of a configuration fault', () {
      try {
        parseBakeOffConfig(
          bakeOffConfigText(
            change: (j) {
              final doc =
                  firstCandidate(j)['speech_recognition']!
                      as Map<String, Object?>;
              groqSection(doc)['vocabulary_limit'] = 0;
            },
          ),
        );
        fail('expected a fault');
      } on BakeOffInputException catch (e) {
        expect(e.message, contains('candidates[0].speech_recognition'));
        expect(e.message, contains('providers.groq.vocabulary_limit'));
      }
    });
  });

  group('parseBakeOffConfig: a candidate that runs on the phone', () {
    test('reads the device recognizer section next to cloud candidates', () {
      final candidates = parseBakeOffConfig(bakeOffConfigWithDevice());

      expect(candidates.map((c) => c.id), ['plain', 'phone']);
      expect(candidates.first.isDeviceRecognizer, isFalse);
      final phone = candidates.last;
      expect(phone.isDeviceRecognizer, isTrue);
      expect(phone.useVocabulary, isTrue);
      expect(phone.pricePerAudioHour, 0);
      final settings = phone.deviceRecognizer!;
      expect(settings.mode, 'default');
      expect(settings.languageTag, 'pl-PL');
      expect(settings.detectLanguages, ['pl-PL', 'en-US']);
      expect(settings.vocabularyLimit, 40);
      expect(settings.trailingSilenceMs, 1000);
      expect(settings.segmentedSession, isTrue);
      expect(settings.partialResults, isFalse);
      expect(settings.resultTimeoutS, 30);
      expect(() => phone.config, throwsStateError);
    });

    test('an empty detect_languages list is allowed (detection off)', () {
      final candidates = parseBakeOffConfig(
        bakeOffConfigWithDevice(
          device: deviceCandidateJson(
            (s) => s['detect_languages'] = <Object?>[],
          ),
        ),
      );
      expect(candidates.last.deviceRecognizer!.detectLanguages, isEmpty);
    });

    final violations = <String, Map<String, Object?>>{
      'an unknown mode': deviceCandidateJson((s) => s['mode'] = 'cloud'),
      'a language that is not a tag': deviceCandidateJson(
        (s) => s['language_tag'] = 'Polish (Poland)',
      ),
      'a detect language that is not a tag': deviceCandidateJson(
        (s) => s['detect_languages'] = <Object?>['pl-PL', 'x'],
      ),
      'detect_languages that is not a list': deviceCandidateJson(
        (s) => s['detect_languages'] = 'pl-PL',
      ),
      'a zero vocabulary_limit': deviceCandidateJson(
        (s) => s['vocabulary_limit'] = 0,
      ),
      'a negative trailing silence': deviceCandidateJson(
        (s) => s['trailing_silence_ms'] = -1,
      ),
      'a zero result timeout': deviceCandidateJson(
        (s) => s['result_timeout_s'] = 0,
      ),
      'a missing field': deviceCandidateJson(
        (s) => s.remove('result_timeout_s'),
      ),
      'a missing segmented_session': deviceCandidateJson(
        (s) => s.remove('segmented_session'),
      ),
      'segmented_session as text': deviceCandidateJson(
        (s) => s['segmented_session'] = 'true',
      ),
      'partial_results as a number': deviceCandidateJson(
        (s) => s['partial_results'] = 1,
      ),
      'an unknown field': deviceCandidateJson((s) => s['callback_log'] = true),
    };
    for (final entry in violations.entries) {
      test('rejects ${entry.key}', () {
        expect(
          () =>
              parseBakeOffConfig(bakeOffConfigWithDevice(device: entry.value)),
          throwsA(isA<BakeOffInputException>()),
        );
      });
    }

    test('rejects a candidate with both an engine and a device section', () {
      final both = deviceCandidateJson()
        ..['speech_recognition'] = speechRecognitionDocument();
      expect(
        () => parseBakeOffConfig(bakeOffConfigWithDevice(device: both)),
        throwsA(isA<BakeOffInputException>()),
      );
    });
  });

  test('parseVocabularyFile keeps the order and skips blank lines', () {
    expect(parseVocabularyFile('Doda\n\n  Quebonafide  \r\nSanah\n'), [
      'Doda',
      'Quebonafide',
      'Sanah',
    ]);
  });

  test('isPathInside tells the repository from a sibling folder', () {
    final root = Directory.current.path;
    expect(isPathInside('$root/transcripts', root), isTrue);
    expect(isPathInside(root, root), isTrue);
    expect(isPathInside('${root}2/transcripts', root), isFalse);
    expect(isPathInside(Directory.systemTemp.path, root), isFalse);
  });

  group('BakeOffRunner', () {
    late Directory work;

    setUp(() {
      work = Directory.systemTemp.createTempSync('bake_off_test_');
    });

    tearDown(() => work.deleteSync(recursive: true));

    // Two recordings; the second has two samples. The PCM16 values are the
    // expected samples times 32767.
    List<BakeOffUtterance> twoRowCorpus() {
      File('${work.path}/u1.wav').writeAsBytesSync(wavBytes([0, 3277, -3277]));
      File('${work.path}/u2.wav').writeAsBytesSync(wavBytes([32767, -32767]));
      return parseBakeOffCorpus(
        [
          jsonEncode({
            'id': 'u1',
            'text': 'puść Doda',
            'lang_hint': 'pl',
            'names': ['Doda'],
            'audio_path': 'u1.wav',
          }),
          jsonEncode({
            'id': 'u2',
            'text': 'play Metallica',
            'lang_hint': 'en',
            'names': ['Metallica'],
            'audio_path': 'u2.wav',
          }),
        ].join('\n'),
        baseDirectory: work.path,
      );
    }

    List<AbTranscription> readTranscripts(String name) => [
      for (final line in File('${work.path}/out/$name.jsonl').readAsLinesSync())
        AbTranscription.fromJson(jsonDecode(line) as Map<String, dynamic>),
    ];

    test('writes one transcript file per candidate and a report', () async {
      final engines = <String, _ScriptedEngine>{};
      final vocabularies = <String, List<String>>{};
      final runner = BakeOffRunner(
        vocabularyTerms: const ['Doda', 'Metallica'],
        engineFactory: (candidate, vocabulary) {
          vocabularies[candidate.id] = vocabulary.currentTerms();
          return engines[candidate.id] = _ScriptedEngine(
            (samples, call) async => switch ((candidate.id, call)) {
              ('plain', 1) => _result('puść doda', language: 'Polish'),
              ('plain', _) => _result('play metalika', language: 'English'),
              (_, 1) => _result('puść Doda', language: 'Polish', ms: 200),
              _ => _result('play Metallica', language: 'English', ms: 300),
            },
          );
        },
      );

      final result = await runner.run(
        corpus: twoRowCorpus(),
        candidates: parseBakeOffConfig(bakeOffConfigText()),
        outputDirectory: Directory('${work.path}/out'),
      );

      // Same audio for both candidates, decoded as 16-bit value / 32767.
      for (final engine in engines.values) {
        expect(engine.received.length, 2);
        expect(engine.received[0].length, 3);
        expect(engine.received[0][1], closeTo(3277 / 32767, 1e-7));
        expect(engine.received[1].toList(), [1.0, -1.0]);
      }
      // Only the candidate with use_vocabulary receives the terms.
      expect(vocabularies['plain'], isEmpty);
      expect(vocabularies['prompted'], ['Doda', 'Metallica']);

      final plain = readTranscripts('plain');
      expect(plain.map((t) => t.id), ['u1', 'u2']);
      expect(plain[0].text, 'puść doda');
      expect(plain[0].language, 'Polish');
      expect(plain[0].latencyMs, 100);
      expect(plain[0].error, isNull);
      expect(readTranscripts('prompted')[1].latencyMs, 300);

      // By hand: plain found Doda but not Metallica (1/2 names), language
      // right twice; prompted found both (2/2). Both p95 <= 1.5 s, gap is
      // 50 points, so prompted wins on names.
      expect(
        result.report,
        contains('| plain | 2 | 1/2 (50.0%) | 2/2 (100.0%) |'),
      );
      expect(
        result.report,
        contains('| prompted | 2 | 2/2 (100.0%) | 2/2 (100.0%) |'),
      );
      expect(result.report, contains('**Result: prompted.**'));
      expect(
        File('${work.path}/out/report.md').readAsStringSync(),
        result.report,
      );
    });

    test('pauses between consecutive requests, over all candidates', () async {
      const interval = Duration(seconds: 3);
      final waits = <Duration>[];
      final runner = BakeOffRunner(
        vocabularyTerms: const [],
        minRequestInterval: interval,
        delay: (wait) async => waits.add(wait),
        engineFactory: (candidate, vocabulary) =>
            _ScriptedEngine((samples, call) async => _result('x')),
      );

      await runner.run(
        corpus: twoRowCorpus(),
        candidates: parseBakeOffConfig(bakeOffConfigText()),
        outputDirectory: Directory('${work.path}/out'),
      );

      // Two candidates times two recordings: four requests, three pauses; the
      // engine answers at once, so each pause is the whole interval.
      expect(waits, hasLength(3));
      for (final wait in waits) {
        expect(wait, lessThanOrEqualTo(interval));
        expect(wait, greaterThan(interval - const Duration(seconds: 1)));
      }
    });

    test('does not pause when no interval is set', () async {
      final waits = <Duration>[];
      final runner = BakeOffRunner(
        vocabularyTerms: const [],
        delay: (wait) async => waits.add(wait),
        engineFactory: (candidate, vocabulary) =>
            _ScriptedEngine((samples, call) async => _result('x')),
      );

      await runner.run(
        corpus: twoRowCorpus(),
        candidates: parseBakeOffConfig(bakeOffConfigText()),
        outputDirectory: Directory('${work.path}/out'),
      );

      expect(waits, isEmpty);
    });

    test(
      'an engine failure becomes an error row and the run goes on',
      () async {
        const key = 'sk-test-secret';
        final runner = BakeOffRunner(
          vocabularyTerms: const [],
          secrets: const [key],
          engineFactory: (candidate, vocabulary) => _ScriptedEngine(
            (samples, call) async => switch (call) {
              1 => throw const SttUnavailableException('groq error: bad $key'),
              _ => throw StateError('body with $key'),
            },
          ),
        );

        await runner.run(
          corpus: twoRowCorpus(),
          candidates: parseBakeOffConfig(bakeOffConfigText(ids: ['only'])),
          outputDirectory: Directory('${work.path}/out'),
        );

        final rows = readTranscripts('only');
        expect(rows.map((t) => t.id), ['u1', 'u2']);
        expect(rows[0].error, 'groq error: bad ***');
        expect(rows[1].error, 'unexpected StateError');
        expect(rows.every((t) => t.text.isEmpty), isTrue);
        final files = Directory('${work.path}/out')
            .listSync()
            .whereType<File>()
            .map((f) => f.readAsStringSync())
            .join();
        expect(files, isNot(contains(key)));
      },
    );

    test('a bad recording stops the run before any request', () async {
      final corpus = twoRowCorpus();
      File('${work.path}/u2.wav').writeAsBytesSync(wavBytes([1], rate: 8000));
      var requests = 0;
      final runner = BakeOffRunner(
        vocabularyTerms: const [],
        engineFactory: (candidate, vocabulary) =>
            _ScriptedEngine((samples, call) async {
              requests++;
              return _result('x');
            }),
      );

      await expectLater(
        runner.run(
          corpus: corpus,
          candidates: parseBakeOffConfig(bakeOffConfigText()),
          outputDirectory: Directory('${work.path}/out'),
        ),
        throwsA(
          isA<BakeOffInputException>().having(
            (e) => e.message,
            'message',
            contains('u2'),
          ),
        ),
      );
      expect(requests, 0);
      expect(Directory('${work.path}/out').existsSync(), isFalse);
    });

    group('a candidate that ran on the phone', () {
      String phoneRow(
        String id,
        String text, {
        String? language,
        int ms = 700,
      }) => jsonEncode({
        'id': id,
        'text': text,
        'language': language,
        'latency_ms': ms,
        'error': null,
      });

      String transcriptsFile(List<String> rows) {
        final file = File('${work.path}/phone.jsonl')
          ..writeAsStringSync('${rows.join('\n')}\n');
        return file.path;
      }

      BakeOffRunner runnerWith(List<int> requests) => BakeOffRunner(
        vocabularyTerms: const [],
        engineFactory: (candidate, vocabulary) =>
            _ScriptedEngine((samples, call) async {
              requests.add(call);
              return _result('puść doda', language: 'Polish');
            }),
      );

      test('is scored beside the cloud candidates from its file', () async {
        final requests = <int>[];
        final path = transcriptsFile([
          phoneRow('u1', 'puść Doda', language: 'pl-PL'),
          phoneRow('u2', 'play Metallica', language: 'en-US', ms: 900),
        ]);

        final result = await runnerWith(requests).run(
          corpus: twoRowCorpus(),
          candidates: parseBakeOffConfig(bakeOffConfigWithDevice()),
          outputDirectory: Directory('${work.path}/out'),
          deviceTranscriptFiles: {'phone': path},
        );

        // The cloud candidate made its two requests; the phone one none.
        expect(requests.length, 2);
        final phone = readTranscripts('phone');
        expect(phone.map((t) => t.id), ['u1', 'u2']);
        expect(phone[1].latencyMs, 900);
        expect(phone[0].language, 'pl-PL');
        // By hand: both names found (2/2), a language that matches each hint
        // (pl-PL for pl, en-US for en), exact on both lines, no errors.
        expect(
          result.report,
          contains('| phone | 2 | 2/2 (100.0%) | 2/2 (100.0%) | 2 (100.0%) |'),
        );
      });

      test('reporting no language shows n/a, not 0%', () async {
        final path = transcriptsFile([
          phoneRow('u1', 'puść Doda'),
          phoneRow('u2', 'play Metallica'),
        ]);

        final result = await runnerWith(<int>[]).run(
          corpus: twoRowCorpus(),
          candidates: parseBakeOffConfig(bakeOffConfigWithDevice()),
          outputDirectory: Directory('${work.path}/out'),
          deviceTranscriptFiles: {'phone': path},
        );

        expect(result.report, contains('| phone | 2 | 2/2 (100.0%) | n/a |'));
        // The cloud candidate in the same report keeps a real figure.
        expect(
          result.report,
          contains('| plain | 2 | 1/2 (50.0%) | 1/2 (50.0%) |'),
        );
      });

      test('a corpus utterance without a row is an error; extra rows are '
          'ignored', () async {
        final path = transcriptsFile([
          phoneRow('u1', 'puść Doda'),
          phoneRow('other', 'not in the corpus'),
        ]);

        await runnerWith(<int>[]).run(
          corpus: twoRowCorpus(),
          candidates: parseBakeOffConfig(bakeOffConfigWithDevice()),
          outputDirectory: Directory('${work.path}/out'),
          deviceTranscriptFiles: {'phone': path},
        );

        final rows = readTranscripts('phone');
        expect(rows.map((t) => t.id), ['u1', 'u2']);
        expect(rows[0].error, isNull);
        expect(rows[1].error, 'no transcript recorded on the phone');
      });

      test('a phone-side candidate without a file stops the run before any '
          'request', () async {
        final requests = <int>[];
        await expectLater(
          runnerWith(requests).run(
            corpus: twoRowCorpus(),
            candidates: parseBakeOffConfig(bakeOffConfigWithDevice()),
            outputDirectory: Directory('${work.path}/out'),
          ),
          throwsA(
            isA<BakeOffInputException>().having(
              (e) => e.message,
              'message',
              contains('--device-transcripts phone='),
            ),
          ),
        );
        expect(requests, isEmpty);
        expect(Directory('${work.path}/out').existsSync(), isFalse);
      });

      test('a file named for a cloud candidate is refused', () async {
        final path = transcriptsFile([phoneRow('u1', 'x')]);
        await expectLater(
          runnerWith(<int>[]).run(
            corpus: twoRowCorpus(),
            candidates: parseBakeOffConfig(bakeOffConfigWithDevice()),
            outputDirectory: Directory('${work.path}/out'),
            deviceTranscriptFiles: {'phone': path, 'plain': path},
          ),
          throwsA(isA<BakeOffInputException>()),
        );
      });

      for (final entry in <String, String>{
        'a line that is not JSON': 'not json',
        'a row that is not an object': '[1]',
        'a row without an id': '{"text": "x"}',
      }.entries) {
        test('${entry.key} stops the run before any request', () async {
          final requests = <int>[];
          final path = transcriptsFile([entry.value]);
          await expectLater(
            runnerWith(requests).run(
              corpus: twoRowCorpus(),
              candidates: parseBakeOffConfig(bakeOffConfigWithDevice()),
              outputDirectory: Directory('${work.path}/out'),
              deviceTranscriptFiles: {'phone': path},
            ),
            throwsA(isA<BakeOffInputException>()),
          );
          expect(requests, isEmpty);
        });
      }

      test('a transcripts file that cannot be read is named', () async {
        await expectLater(
          runnerWith(<int>[]).run(
            corpus: twoRowCorpus(),
            candidates: parseBakeOffConfig(bakeOffConfigWithDevice()),
            outputDirectory: Directory('${work.path}/out'),
            deviceTranscriptFiles: {'phone': '${work.path}/missing.jsonl'},
          ),
          throwsA(
            isA<BakeOffInputException>().having(
              (e) => e.message,
              'message',
              contains('candidate phone: cannot read'),
            ),
          ),
        );
      });
    });
  });
}
