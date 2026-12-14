// The library-backed speech vocabulary: when it refreshes, what it keeps when
// a refresh fails, and that reading it never reaches Spotify. Expected outcomes are written by hand.
import 'dart:async';
import 'dart:io';

import 'package:dio/dio.dart';
import 'package:fake_async/fake_async.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/spotify/auth_interceptor.dart';
import 'package:rubato/spotify/rate_limit_interceptor.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/voice/library_names.dart';
import 'package:rubato/voice/library_speech_vocabulary.dart';
import 'package:rubato/voice/speech_vocabulary_store.dart';

import '../../tool/mock_spotify_server.dart';
import '../fixtures/guarded_mutation_fixtures.dart';
import '../helpers/test_auth_session.dart';

const Duration _interval = Duration(hours: 24);

LibraryNames _names({
  List<String> top = const <String>[],
  List<String> followed = const <String>[],
  List<LikedTrackNames> liked = const <LikedTrackNames>[],
  Map<LibrarySource, SourceOutcome>? outcomes,
}) => LibraryNames(
  likedTracks: liked,
  topArtists: top,
  followedArtists: followed,
  outcomes:
      outcomes ??
      const <LibrarySource, SourceOutcome>{
        LibrarySource.likedTracks: SourceOutcome.read,
        LibrarySource.topArtists: SourceOutcome.read,
        LibrarySource.followedArtists: SourceOutcome.read,
      },
);

class _ScriptedReader implements LibraryNameReader {
  _ScriptedReader(this.answer);

  LibraryNames Function() answer;
  Future<void>? gate;
  int calls = 0;

  @override
  Future<LibraryNames> read() async {
    calls++;
    await gate;
    return answer();
  }
}

class _MemoryStore implements SpeechVocabularyStore {
  StoredSpeechVocabulary? stored;
  bool failSave = false;
  int saves = 0;

  @override
  Future<StoredSpeechVocabulary?> load() async => stored;

  @override
  Future<void> save(StoredSpeechVocabulary vocabulary) async {
    if (failSave) throw const FileSystemException('disk full');
    saves++;
    stored = vocabulary;
  }

  @override
  Future<void> clear() async => stored = null;
}

void main() {
  final login = DateTime.utc(2026, 11, 1);
  late DateTime now;
  late DateTime? authTime;
  late _ScriptedReader reader;
  late _MemoryStore store;
  late List<String> logs;
  late List<String> session;

  setUp(() {
    now = DateTime.utc(2026, 11, 19, 8);
    authTime = login;
    reader = _ScriptedReader(
      () => _names(top: <String>['Mata'], followed: <String>['Pezet']),
    );
    store = _MemoryStore();
    logs = <String>[];
    session = <String>[];
  });

  LibrarySpeechVocabulary build({SpeechVocabularyStore? withStore}) =>
      LibrarySpeechVocabulary(
        reader: reader,
        store: withStore ?? store,
        refreshInterval: _interval,
        authTime: () => authTime,
        sessionNames: () => session,
        log: logs.add,
        now: () => now,
      );

  StoredSpeechVocabulary storedBuiltAt(DateTime builtAt, List<String> terms) =>
      StoredSpeechVocabulary(terms: terms, builtAt: builtAt, authTime: login);

  group('refresh', () {
    test('with nothing stored the first check reads the library, builds and '
        'stores the vocabulary', () async {
      final vocabulary = build();
      await vocabulary.start();
      vocabulary.dispose();

      expect(vocabulary.currentTerms(), <String>['Mata', 'Pezet']);
      expect(store.stored?.terms, <String>['Mata', 'Pezet']);
      expect(store.stored?.builtAt, now);
      expect(store.stored?.authTime, login);
    });

    test('a fresh list built under this login is not refreshed', () async {
      store.stored = storedBuiltAt(now, <String>['Old']);
      final vocabulary = build();

      await vocabulary.start();
      vocabulary.dispose();

      expect(reader.calls, 0);
      expect(vocabulary.currentTerms(), <String>['Old']);
    });

    test('it refreshes once the interval has passed, not before', () async {
      final builtAt = now;
      store.stored = storedBuiltAt(builtAt, <String>['Old']);
      final vocabulary = build();
      await vocabulary.start();
      vocabulary.dispose();

      now = builtAt.add(_interval - const Duration(seconds: 1));
      expect(await vocabulary.refreshIfDue(), isNull);
      expect(reader.calls, 0);

      now = builtAt.add(_interval);
      expect(
        await vocabulary.refreshIfDue(),
        VocabularyRefreshResult.refreshed,
      );
      expect(vocabulary.currentTerms(), <String>['Mata', 'Pezet']);
      expect(store.stored?.builtAt, now);
    });

    test(
      'it refreshes after a new login even though the list is fresh',
      () async {
        store.stored = storedBuiltAt(now, <String>['Old']);
        final vocabulary = build();
        await vocabulary.start();
        vocabulary.dispose();
        expect(reader.calls, 0);

        authTime = login.add(const Duration(hours: 2));
        now = now.add(const Duration(minutes: 5));
        expect(
          await vocabulary.refreshIfDue(),
          VocabularyRefreshResult.refreshed,
        );
        expect(store.stored?.authTime, authTime);
      },
    );

    test('nothing is read while nobody is signed in', () async {
      authTime = null;
      final vocabulary = build();

      await vocabulary.start();
      vocabulary.dispose();

      expect(reader.calls, 0);
      expect(await vocabulary.refresh(), VocabularyRefreshResult.notSignedIn);
      expect(reader.calls, 0);
    });

    test('a refresh already running is shared, not repeated', () async {
      final gate = Completer<void>();
      reader.gate = gate.future;
      final vocabulary = build();

      final first = vocabulary.refresh();
      final second = vocabulary.refresh();
      gate.complete();

      expect(await first, VocabularyRefreshResult.refreshed);
      expect(await second, VocabularyRefreshResult.refreshed);
      expect(reader.calls, 1);
    });

    test('a login that changed while reading drops the result', () async {
      final gate = Completer<void>();
      reader.gate = gate.future;
      final vocabulary = build();

      final result = vocabulary.refresh();
      authTime = null; // logged out while the library was being read
      gate.complete();

      expect(await result, VocabularyRefreshResult.notSignedIn);
      expect(store.stored, isNull);
      expect(vocabulary.currentTerms(), isEmpty);
    });
  });

  group('when a refresh fails', () {
    final lost = <LibrarySource, SourceOutcome>{
      LibrarySource.likedTracks: SourceOutcome.failed,
      LibrarySource.topArtists: SourceOutcome.forbidden,
      LibrarySource.followedArtists: SourceOutcome.scopeMissing,
    };

    test('with every source unreadable the stored list stays in use', () async {
      store.stored = storedBuiltAt(now, <String>['Old', 'Names']);
      reader.answer = () => _names(outcomes: lost);
      final vocabulary = build();
      await vocabulary.start();
      vocabulary.dispose();
      now = now.add(_interval);

      expect(await vocabulary.refresh(), VocabularyRefreshResult.keptStored);

      expect(vocabulary.currentTerms(), <String>['Old', 'Names']);
      expect(store.stored?.terms, <String>['Old', 'Names']);
    });

    test('a thrown read error keeps the stored list too', () async {
      store.stored = storedBuiltAt(now, <String>['Old']);
      reader.answer = () => throw StateError('boom');
      final vocabulary = build();
      await vocabulary.start();
      vocabulary.dispose();
      now = now.add(_interval);

      expect(await vocabulary.refresh(), VocabularyRefreshResult.keptStored);
      expect(vocabulary.currentTerms(), <String>['Old']);
    });

    test('a transiently failed source does not replace a stored list with a '
        'poorer one', () async {
      store.stored = storedBuiltAt(now, <String>['Old', 'Names']);
      reader.answer = () => _names(
        top: <String>['Mata'],
        outcomes: <LibrarySource, SourceOutcome>{
          LibrarySource.likedTracks: SourceOutcome.failed,
          LibrarySource.topArtists: SourceOutcome.read,
          LibrarySource.followedArtists: SourceOutcome.read,
        },
      );
      final vocabulary = build();
      await vocabulary.start();
      vocabulary.dispose();
      now = now.add(_interval);

      expect(await vocabulary.refresh(), VocabularyRefreshResult.keptStored);
      expect(vocabulary.currentTerms(), <String>['Old', 'Names']);
    });

    test(
      'with nothing stored a partly failed read still builds a list',
      () async {
        reader.answer = () => _names(
          top: <String>['Mata'],
          outcomes: <LibrarySource, SourceOutcome>{
            LibrarySource.likedTracks: SourceOutcome.failed,
            LibrarySource.topArtists: SourceOutcome.read,
            LibrarySource.followedArtists: SourceOutcome.read,
          },
        );
        final vocabulary = build();

        expect(await vocabulary.refresh(), VocabularyRefreshResult.refreshed);
        expect(vocabulary.currentTerms(), <String>['Mata']);
      },
    );

    test('a source Spotify refuses (403) does not keep the old list: the '
        'others build the new one', () async {
      store.stored = storedBuiltAt(now, <String>['Old']);
      reader.answer = () => _names(
        followed: <String>['Pezet'],
        outcomes: <LibrarySource, SourceOutcome>{
          LibrarySource.likedTracks: SourceOutcome.read,
          LibrarySource.topArtists: SourceOutcome.forbidden,
          LibrarySource.followedArtists: SourceOutcome.read,
        },
      );
      final vocabulary = build();
      await vocabulary.start();
      vocabulary.dispose();
      now = now.add(_interval);

      expect(await vocabulary.refresh(), VocabularyRefreshResult.refreshed);
      expect(vocabulary.currentTerms(), <String>['Pezet']);
    });

    test('a failed attempt is not repeated before the retry gap', () async {
      reader.answer = () => _names(outcomes: lost);
      final vocabulary = build();

      await vocabulary.refreshIfDue();
      expect(reader.calls, 1);

      now = now.add(vocabularyMinRetryGap - const Duration(seconds: 1));
      expect(await vocabulary.refreshIfDue(), isNull);
      expect(reader.calls, 1);

      now = now.add(const Duration(seconds: 1));
      await vocabulary.refreshIfDue();
      expect(reader.calls, 2);
    });

    test('a new login is refreshed right away after a failed attempt, while '
        'the same login stays limited by the retry gap', () async {
      reader.answer = () => _names(outcomes: lost);
      final vocabulary = build();
      final t0 = now;

      expect(
        await vocabulary.refreshIfDue(),
        VocabularyRefreshResult.keptStored,
      );
      expect(reader.calls, 1);
      expect(vocabulary.currentTerms(), isEmpty);

      // The user signs in two minutes later: a new authTime.
      now = t0.add(const Duration(minutes: 2));
      authTime = now;
      reader.answer = () => _names(top: <String>['Mata']);
      expect(
        await vocabulary.refreshIfDue(),
        VocabularyRefreshResult.refreshed,
      );
      expect(reader.calls, 2);
      expect(vocabulary.currentTerms(), <String>['Mata']);
      expect(store.stored?.authTime, authTime);
    });

    test('a failing refresh under the new login is not repeated within the '
        'gap', () async {
      reader.answer = () => _names(outcomes: lost);
      final vocabulary = build();
      await vocabulary.refreshIfDue();

      authTime = now.add(const Duration(minutes: 2));
      now = now.add(const Duration(minutes: 2));
      await vocabulary.refreshIfDue();
      expect(reader.calls, 2);

      now = now.add(const Duration(minutes: 3));
      expect(await vocabulary.refreshIfDue(), isNull);
      expect(reader.calls, 2);

      now = now.add(vocabularyMinRetryGap);
      await vocabulary.refreshIfDue();
      expect(reader.calls, 3);
    });

    test('a login while a refresh of the previous login runs is read after '
        'it, not lost', () async {
      final gate = Completer<void>();
      reader.gate = gate.future;
      final vocabulary = build();

      final first = vocabulary.refresh();
      authTime = login.add(const Duration(minutes: 5));
      final second = vocabulary.refreshIfDue();
      gate.complete();

      expect(await first, VocabularyRefreshResult.notSignedIn);
      expect(await second, VocabularyRefreshResult.refreshed);
      expect(reader.calls, 2);
      expect(store.stored?.authTime, authTime);
    });

    test('signing out clears the list and a later login reads again', () async {
      final vocabulary = build();
      await vocabulary.refresh();
      expect(vocabulary.currentTerms(), isNotEmpty);

      authTime = null;
      await vocabulary.clear();
      expect(vocabulary.currentTerms(), isEmpty);
      expect(await vocabulary.refreshIfDue(), isNull);

      now = now.add(const Duration(minutes: 1));
      authTime = now;
      expect(
        await vocabulary.refreshIfDue(),
        VocabularyRefreshResult.refreshed,
      );
      expect(vocabulary.currentTerms(), <String>['Mata', 'Pezet']);
    });

    test('a list that cannot be saved still serves the session', () async {
      store.failSave = true;
      final vocabulary = build();

      expect(await vocabulary.refresh(), VocabularyRefreshResult.refreshed);

      expect(vocabulary.currentTerms(), <String>['Mata', 'Pezet']);
      expect(store.stored, isNull);
    });
  });

  group('reading the terms', () {
    test('never reads the library, even when a refresh is overdue', () async {
      store.stored = storedBuiltAt(now, <String>['Old']);
      final vocabulary = build();
      await vocabulary.start();
      vocabulary.dispose();
      now = now.add(_interval * 3);

      for (var i = 0; i < 20; i++) {
        expect(vocabulary.currentTerms(), <String>['Old']);
      }

      expect(reader.calls, 0);
    });

    test('before the stored list is loaded the terms are empty', () {
      expect(build().currentTerms(), isEmpty);
    });

    test('names seen in the session follow the library names', () async {
      final vocabulary = build();
      await vocabulary.refresh();

      session = <String>['pezet', 'Sokół'];

      expect(vocabulary.currentTerms(), <String>['Mata', 'Pezet', 'Sokół']);
    });

    test('a failing session source leaves the library names', () async {
      final vocabulary = LibrarySpeechVocabulary(
        reader: reader,
        store: store,
        refreshInterval: _interval,
        authTime: () => authTime,
        sessionNames: () => throw StateError('cache gone'),
        log: logs.add,
        now: () => now,
      );
      await vocabulary.refresh();

      expect(vocabulary.currentTerms(), <String>['Mata', 'Pezet']);
    });

    test('the list survives a restart', () async {
      await build().refresh();

      reader.calls = 0;
      final restarted = build();
      await restarted.start();
      restarted.dispose();

      expect(restarted.currentTerms(), <String>['Mata', 'Pezet']);
      expect(reader.calls, 0);
    });

    test('logging out drops the stored names', () async {
      final vocabulary = build();
      await vocabulary.refresh();

      await vocabulary.clear();

      expect(vocabulary.currentTerms(), isEmpty);
      expect(store.stored, isNull);
    });
  });

  group('logs', () {
    // Grammar of the fixed lines the vocabulary writes: counts, source outcomes and timings; no name.
    const outcomes =
        r'(?:(?:likedTracks|topArtists|followedArtists)=[A-Za-z]+ )+';
    final refreshedLine = RegExp(
      r'^\[vocabulary\] refreshed: liked=\d+ top=\d+ followed=\d+ terms=\d+ '
      '$outcomes'
      r'(?:saved|not-saved) ms=\d+$',
    );
    final keptLine = RegExp(
      r'^\[vocabulary\] refresh kept the stored list: '
      '$outcomes'
      r'kept=\d+ ms=\d+$',
    );

    test('carry counts, outcomes and timings in the fixed formats', () async {
      reader.answer = () => _names(
        top: <String>['Mata', 'Quebonafide'],
        followed: <String>['Pezet'],
        liked: <LikedTrackNames>[
          const LikedTrackNames(
            title: 'Szklanki',
            artists: <String>['Dawid Podsiadło'],
          ),
        ],
      );
      final vocabulary = build();
      await vocabulary.refresh();
      reader.answer = () => _names(
        outcomes: <LibrarySource, SourceOutcome>{
          LibrarySource.likedTracks: SourceOutcome.failed,
        },
      );
      now = now.add(_interval);
      await vocabulary.refresh();

      expect(logs, hasLength(2));
      expect(logs.first, matches(refreshedLine));
      expect(logs.first, contains('liked=1 top=2 followed=1 terms=5 '));
      expect(logs.last, matches(keptLine));
    });
  });

  test('the periodic check refreshes when the interval has passed', () {
    fakeAsync((async) {
      store.stored = storedBuiltAt(now, <String>['Old']);
      final vocabulary = build();
      unawaited(vocabulary.start());
      async.flushMicrotasks();
      expect(reader.calls, 0);

      // Just before the list is a day old, no check finds it due.
      while (now.isBefore(
        store.stored!.builtAt.add(_interval - vocabularyDueCheckInterval),
      )) {
        now = now.add(vocabularyDueCheckInterval);
        async.elapse(vocabularyDueCheckInterval);
      }
      expect(reader.calls, 0);

      now = now.add(vocabularyDueCheckInterval);
      async.elapse(vocabularyDueCheckInterval);
      async.flushMicrotasks();

      expect(reader.calls, 1);
      expect(vocabulary.currentTerms(), <String>['Mata', 'Pezet']);
      vocabulary.dispose();
    });
  });

  group('against the mock Spotify server', () {
    late HttpServer server;
    late MockSpotifyServer mock;
    late Directory directory;
    late File file;

    Map<String, dynamic> artist(String id, String name) => <String, dynamic>{
      'id': id,
      'uri': 'spotify:artist:$id',
      'name': name,
    };

    setUp(() async {
      directory = Directory.systemTemp.createTempSync('vocabulary_refresh_');
      file = File('${directory.path}/$speechVocabularyFileName');
      mock = MockSpotifyServer(
        likedTracks: <Map<String, dynamic>>[
          <String, dynamic>{
            'id': 't1',
            'uri': 'spotify:track:t1',
            'name': 'Szklanki',
            'type': 'track',
            'artists': <Map<String, dynamic>>[artist('a1', 'Dawid Podsiadło')],
          },
        ],
        topArtists: <Map<String, dynamic>>[artist('x1', 'Mata')],
        followedArtists: <Map<String, dynamic>>[artist('f1', 'Pezet')],
      );
      server = await MockSpotifyServer.serve(mock, port: 0);
    });
    tearDown(() async {
      await server.close(force: true);
      directory.deleteSync(recursive: true);
    });

    LibrarySpeechVocabulary onMock() {
      final dio = Dio(
        BaseOptions(baseUrl: 'http://127.0.0.1:${server.port}/v1'),
      );
      dio.interceptors.addAll(<Interceptor>[
        AuthInterceptor(
          session: TestAuthSession(
            initialTokens: GuardedMutationFixtures.initialTokenData(),
          ),
          dio: dio,
        ),
        RateLimitInterceptor(dio: dio, sleep: (_) async {}),
      ]);
      return LibrarySpeechVocabulary(
        reader: SpotifyLibraryNameReader(
          api: SpotifyApi(dio),
          grantedScopes: () => const <String>[],
        ),
        store: FileSpeechVocabularyStore(() async => file),
        refreshInterval: _interval,
        authTime: () => authTime,
        sessionNames: () => const <String>[],
        log: logs.add,
        now: () => now,
      );
    }

    test('after login the three sources build the vocabulary, which a '
        'restart keeps without another request', () async {
      final vocabulary = onMock();
      await vocabulary.start();
      vocabulary.dispose();

      expect(vocabulary.currentTerms(), <String>[
        'Mata',
        'Pezet',
        'Dawid Podsiadło',
        'Szklanki',
      ]);

      final requests = mock.requestCount;
      final restarted = onMock();
      await restarted.start();
      restarted.dispose();

      expect(restarted.currentTerms(), vocabulary.currentTerms());
      expect(mock.requestCount, requests);
    });

    test('after the interval it reads again; when every source fails the '
        'stored list is reused', () async {
      final vocabulary = onMock();
      await vocabulary.start();
      vocabulary.dispose();
      final before = vocabulary.currentTerms();
      mock.forbiddenReads.addAll(<String>[
        'me/tracks',
        'me/top/artists',
        'me/following',
      ]);
      final requests = mock.requestCount;

      now = now.add(_interval);
      final result = await vocabulary.refreshIfDue();

      expect(result, VocabularyRefreshResult.keptStored);
      expect(mock.requestCount, greaterThan(requests));
      expect(vocabulary.currentTerms(), before);
      final restarted = onMock();
      await restarted.start();
      restarted.dispose();
      expect(restarted.currentTerms(), before);
    });
  });
}
