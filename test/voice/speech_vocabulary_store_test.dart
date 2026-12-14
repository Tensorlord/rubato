// The stored vocabulary survives a restart; unusable stored data reads as none.
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/speech_vocabulary_store.dart';

void main() {
  late Directory directory;
  late File file;
  late FileSpeechVocabularyStore store;

  setUp(() {
    directory = Directory.systemTemp.createTempSync('vocabulary_store_');
    file = File('${directory.path}/nested/$speechVocabularyFileName');
    store = FileSpeechVocabularyStore(() async => file);
  });
  tearDown(() => directory.deleteSync(recursive: true));

  final saved = StoredSpeechVocabulary(
    terms: const <String>['Dawid Podsiadło', 'Mata'],
    builtAt: DateTime.fromMillisecondsSinceEpoch(1700000000000),
    authTime: DateTime.fromMillisecondsSinceEpoch(1690000000000),
  );

  test(
    'a saved vocabulary is loaded by another store over the same file',
    () async {
      await store.save(saved);

      final loaded = await FileSpeechVocabularyStore(() async => file).load();

      expect(loaded?.terms, saved.terms);
      expect(loaded?.builtAt, saved.builtAt);
      expect(loaded?.authTime, saved.authTime);
    },
  );

  test(
    'saving leaves no temporary file and replaces the previous content',
    () async {
      await store.save(saved);
      await store.save(
        StoredSpeechVocabulary(
          terms: const <String>['Pezet'],
          builtAt: saved.builtAt,
          authTime: saved.authTime,
        ),
      );

      expect((await store.load())?.terms, <String>['Pezet']);
      expect(
        file.parent.listSync().map((e) => e.uri.pathSegments.last),
        <String>[speechVocabularyFileName],
      );
    },
  );

  test('the file carries its format version as a field', () async {
    await store.save(saved);

    final json = jsonDecode(file.readAsStringSync()) as Map<String, Object?>;

    expect(json['version'], 1);
  });

  test('nothing stored loads as none', () async {
    expect(await store.load(), isNull);
  });

  group('unusable stored data loads as none', () {
    final valid = <String, Object?>{
      'version': 1,
      'built_at_ms': 1700000000000,
      'auth_time_ms': 1690000000000,
      'terms': <String>['Mata'],
    };
    final cases = <String, String>{
      'not JSON': '{"version": 1,',
      'not an object': '[]',
      'unsupported version': jsonEncode({...valid, 'version': 2}),
      'missing built time': jsonEncode({...valid}..remove('built_at_ms')),
      'terms not a list': jsonEncode({...valid, 'terms': 'Mata'}),
      'a blank term': jsonEncode({
        ...valid,
        'terms': <String>['Mata', ' '],
      }),
      'a non-string term': jsonEncode({
        ...valid,
        'terms': <Object>['Mata', 3],
      }),
    };

    test('the valid counterpart loads', () async {
      file.parent.createSync(recursive: true);
      file.writeAsStringSync(jsonEncode(valid));

      expect((await store.load())?.terms, <String>['Mata']);
    });

    for (final entry in cases.entries) {
      test(entry.key, () async {
        file.parent.createSync(recursive: true);
        file.writeAsStringSync(entry.value);

        expect(await store.load(), isNull);
      });
    }
  });

  test('clear removes the file and does not fail when there is none', () async {
    await store.save(saved);

    await store.clear();
    await store.clear();

    expect(file.existsSync(), isFalse);
    expect(await store.load(), isNull);
  });
}
