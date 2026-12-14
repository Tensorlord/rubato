// Cancellation cancels retries: a voice command
// that is retired while the guarded transport waits out a 429 ends at once,
// and a wait that can never end in a send inside the foreground deadline is
// not waited for at all. Both go through PlaybackActionRunner and
// PlaybackStarter with a clock that holds every wait until the test releases
// it, so a wait that is merely waited out cannot pass.
import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/playback/mutation_fence.dart';
import 'package:rubato/playback/playback_actions.dart';
import 'package:rubato/playback/playback_start.dart';
import 'package:rubato/spotify/guarded_mutation.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/voice/voice_run_guard.dart';

import '../fixtures/guarded_mutation_fixtures.dart';
import '../helpers/authenticated_spotify_api.dart';
import '../helpers/fake_dio_adapter.dart';
import '../helpers/fake_player.dart';
import '../helpers/test_auth_session.dart';

const String _phoneName = 'Pixel';
const String _next = 'POST /v1/me/player/next';
const String _play = 'PUT /v1/me/player/play';

/// Generous bound for a run that must settle on its own.
const Duration _mustSettle = Duration(seconds: 10);

/// A clock whose waits never end until [release] is called.
class _HeldClock implements GuardedMutationClock {
  final List<Duration> waits = <Duration>[];
  final List<Completer<void>> _held = <Completer<void>>[];
  Duration _elapsed = Duration.zero;

  @override
  Duration get elapsed => _elapsed;

  @override
  Future<void> wait(Duration delay) {
    waits.add(delay);
    final held = Completer<void>();
    _held.add(held);
    return held.future.then((_) => _elapsed += delay);
  }

  /// Time that passes without a wait, as when an await takes long.
  void advance(Duration time) => _elapsed += time;

  void release() {
    for (final held in _held) {
      if (!held.isCompleted) held.complete();
    }
  }
}

class _Rig {
  _Rig({
    this.retryAfter = 0,
    this.rateLimited = '',
    this.unauthorized = '',
    TestAuthSession? session,
  }) {
    player.devices = <Map<String, Object?>>[
      FakePlayer.device(name: _phoneName, active: true),
    ];
    final inner = player.adapter.handler;
    player.adapter.handler = (options) async {
      final entry = '${options.method} ${options.uri.path}';
      if (entry == unauthorized && unauthorizedHits < 1) {
        unauthorizedHits++;
        player.log.add(entry);
        return FakeDioAdapter.json(401, <String, dynamic>{
          'error': <String, dynamic>{'status': 401, 'message': 'x'},
        });
      }
      if (entry == rateLimited && hits < 1) {
        hits++;
        player.log.add(entry);
        return FakeDioAdapter.json(
          429,
          <String, dynamic>{
            'error': <String, dynamic>{'status': 429, 'message': 'x'},
          },
          headers: <String, String>{'retry-after': '$retryAfter'},
        );
      }
      return inner(options);
    };
    api = authenticatedSpotifyApi(
      player.adapter,
      session: session,
      guardedMutationClock: clock,
    );
    ticket = guard.begin();
  }

  final int retryAfter;
  final String rateLimited;
  final String unauthorized;
  final FakePlayer player = FakePlayer();
  final _HeldClock clock = _HeldClock();
  final VoiceRunGuard guard = VoiceRunGuard();
  late final SpotifyApi api;
  late final VoiceRunTicket ticket;
  int hits = 0;
  int unauthorizedHits = 0;

  MutationFence get fence =>
      () => ticket.isCurrent;

  PlaybackActionRunner runner() => PlaybackActionRunner(
    api: api,
    forcedDeviceId: () => null,
    phoneNames: () async => <String>[_phoneName],
    sleep: (_) async {},
  );

  PlaybackStarter starter() => PlaybackStarter(
    api: api,
    forcedDeviceId: () => null,
    phoneNames: () async => <String>[_phoneName],
    sleep: (_) async {},
  );

  Future<Object?> skip() =>
      runner().perform(PlaybackAction.skipToNext, fence: fence);

  Future<Object?> startTrack() =>
      starter().start(const StartTrack('spotify:track:t'), fence: fence);

  int count(String entry) => player.commands.where((c) => c == entry).length;
}

/// Whether [run] settled within [within] of real time. Used with a generous
/// [within] where the run must settle: a loaded machine only makes the test
/// slower, never red. Used with a short one where it must not settle: a slow
/// machine can only hide a defect there, never invent one.
Future<bool> _settles(Future<Object?> run, Duration within) async {
  var settled = false;
  unawaited(
    run.then<void>((_) => settled = true, onError: (_) => settled = true),
  );
  final deadline = Stopwatch()..start();
  while (!settled && deadline.elapsed < within) {
    await Future<void>.delayed(const Duration(milliseconds: 5));
  }
  return settled;
}

/// Waits until the run holds its first wait on the clock.
Future<void> _untilHeld(_HeldClock clock) async {
  final deadline = Stopwatch()..start();
  while (clock.waits.isEmpty && deadline.elapsed < _mustSettle) {
    await Future<void>.delayed(const Duration(milliseconds: 5));
  }
}

void main() {
  // A run that must stay held is observed for this long; a slow machine can
  // only make that check pass vacuously, never fail it.
  const heldTime = Duration(milliseconds: 200);

  group('retirement inside a 429 wait', () {
    for (final entry
        in <String, ({String limited, Future<Object?> Function(_Rig) run})>{
          'runner: skip to next': (limited: _next, run: (r) => r.skip()),
          'starter: start a track': (
            limited: _play,
            run: (r) => r.startTrack(),
          ),
        }.entries) {
      test(
        '${entry.key}: Stop ends the held wait at once, nothing more sent',
        () async {
          final r = _Rig(retryAfter: 2, rateLimited: entry.value.limited);
          final run = entry.value.run(r);
          final outcome = run.then<Object?>((v) => v, onError: (Object e) => e);
          await _untilHeld(r.clock);
          expect(r.clock.waits, <Duration>[
            const Duration(seconds: 2),
          ], reason: 'the run is inside the 429 wait');

          r.guard.retire(VoiceRunRetirement.stop);

          expect(
            await _settles(outcome, _mustSettle),
            isTrue,
            reason: 'the wait is still held: only the retirement can end it',
          );
          expect(await outcome, isA<MutationFenced>());
          expect(
            r.count(entry.value.limited),
            1,
            reason: 'the request answered 429 is the last one sent',
          );
        },
      );
    }

    test(
      'a ticket that stays open keeps waiting until the wait is released',
      () async {
        final r = _Rig(retryAfter: 2, rateLimited: _next);
        final run = r.skip();

        expect(await _settles(run, heldTime), isFalse);
        r.clock.release();
        await run;

        expect(r.count(_next), 2);
      },
    );
  });

  group('a wait beyond the foreground deadline', () {
    test(
      'runner: ends at once as rate limited, with nothing more sent',
      () async {
        final r = _Rig(retryAfter: 3600, rateLimited: _next);

        final outcome = r.skip().then<Object?>(
          (v) => v,
          onError: (Object e) => e,
        );

        expect(
          await _settles(outcome, _mustSettle),
          isTrue,
          reason: 'the held clock was never released',
        );
        expect(await outcome, isA<PlaybackRateLimited>());
        expect(r.clock.waits, isEmpty);
        expect(r.count(_next), 1);
      },
    );

    test('starter: ends at once as rate limited', () async {
      final r = _Rig(retryAfter: 3600, rateLimited: _play);

      final outcome = r.startTrack().then<Object?>(
        (v) => v,
        onError: (Object e) => e,
      );

      expect(await _settles(outcome, _mustSettle), isTrue);
      expect(await outcome, isA<StartRateLimited>());
      expect(r.clock.waits, isEmpty);
      expect(r.count(_play), 1);
    });

    test('the not-before another request set also ends a later request at '
        'once as rate limited, without sending it', () async {
      final r = _Rig(retryAfter: 3600, rateLimited: _next);
      await r.skip().then<Object?>((v) => v, onError: (Object e) => e);
      expect(r.count(_next), 1);

      final second = r.skip().then<Object?>((v) => v, onError: (Object e) => e);

      expect(await _settles(second, _mustSettle), isTrue);
      expect(
        await second,
        isA<PlaybackRateLimited>(),
        reason:
            'Spotify is known to be limiting requests; nothing was '
            'rejected',
      );
      expect(r.clock.waits, isEmpty);
      expect(r.count(_next), 1, reason: 'the second skip never left');
    });

    test(
      'the same for a start: a later start ends at once as rate limited',
      () async {
        final r = _Rig(retryAfter: 3600, rateLimited: _play);
        await r.startTrack().then<Object?>((v) => v, onError: (Object e) => e);
        expect(r.count(_play), 1);

        final second = r.startTrack().then<Object?>(
          (v) => v,
          onError: (Object e) => e,
        );

        expect(await _settles(second, _mustSettle), isTrue);
        expect(await second, isA<StartRateLimited>());
        expect(r.clock.waits, isEmpty);
        expect(r.count(_play), 1, reason: 'the second start never left');
      },
    );
  });

  group('a foreground deadline end with no rate limit known', () {
    test('runner: a token refresh that outlasts the deadline stays rejected, '
        'not rate limited', () async {
      final session = TestAuthSession(
        initialTokens: GuardedMutationFixtures.initialTokenData(),
      );
      final r = _Rig(unauthorized: _next, session: session);
      // The refresh after the 401 takes longer than the foreground deadline;
      // no 429 was seen, so no not-before exists.
      var refreshed = false;
      session.beforeUnauthorizedRefresh = () {
        refreshed = true;
        r.clock.advance(const Duration(minutes: 5));
      };

      final outcome = r.skip().then<Object?>(
        (v) => v,
        onError: (Object e) => e,
      );

      expect(await _settles(outcome, _mustSettle), isTrue);
      expect(
        await outcome,
        isA<PlaybackRejected>(),
        reason: 'nothing says Spotify is limiting requests',
      );
      expect(r.clock.waits, isEmpty);
      expect(refreshed, isTrue, reason: 'the 401 forced the slow refresh');
      expect(
        r.count(_next),
        1,
        reason: 'the retry after the refresh never left',
      );
    });

    test('starter: the same ends as rejected', () async {
      final session = TestAuthSession(
        initialTokens: GuardedMutationFixtures.initialTokenData(),
      );
      final r = _Rig(unauthorized: _play, session: session);
      session.beforeUnauthorizedRefresh = () =>
          r.clock.advance(const Duration(minutes: 5));

      final outcome = r.startTrack().then<Object?>(
        (v) => v,
        onError: (Object e) => e,
      );

      expect(await _settles(outcome, _mustSettle), isTrue);
      expect(await outcome, isA<StartRejected>());
      expect(r.count(_play), 1);
    });
  });

  group('request timeouts of the client', () {
    const timeout = Duration(seconds: 7);

    test('a voice mutation reaches the adapter with the configured connect '
        'and receive timeouts', () async {
      final player = FakePlayer()
        ..devices = <Map<String, Object?>>[
          FakePlayer.device(name: _phoneName, active: true),
        ];
      final api = authenticatedSpotifyApi(
        player.adapter,
        requestTimeout: timeout,
      );
      final runner = PlaybackActionRunner(
        api: api,
        forcedDeviceId: () => null,
        phoneNames: () async => <String>[_phoneName],
        sleep: (_) async {},
      );

      await runner.perform(PlaybackAction.skipToNext, fence: () => true);

      final sent = player.adapter.requests.where(
        (o) => '${o.method} ${o.uri.path}' == _next,
      );
      expect(sent, hasLength(1));
      expect(sent.single.connectTimeout, timeout);
      expect(sent.single.receiveTimeout, timeout);
    });

    test('the requested-playback sends (queue, next) get them too', () async {
      final adapter = FakeDioAdapter((_) async => FakeDioAdapter.empty(204));
      final api = authenticatedSpotifyApi(adapter, requestTimeout: timeout);

      await api.dispatchGuardedMutation(
        GuardedMutationFixtures.queuedCommand(isStillValid: () => null),
      );
      await api.dispatchGuardedMutation(
        GuardedMutationFixtures.nextCommand(isStillValid: () => null),
      );

      expect(adapter.requests, hasLength(2));
      for (final options in adapter.requests) {
        expect(options.connectTimeout, timeout, reason: options.path);
        expect(options.receiveTimeout, timeout, reason: options.path);
      }
    });
  });
}
