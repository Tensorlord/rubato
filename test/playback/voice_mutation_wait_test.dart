// The actual external dispatch stays guarded after waits,
// for the voice senders of the playback ports (PlaybackActionRunner and
// PlaybackStarter, transfer included). The run ticket is the only fence. It
// is closed while the guarded transport waits out a 429 (Retry-After): the
// request that was answered 429 is the last one to reach the server, and the
// port ends with MutationFenced, which is neither a result nor an undo.
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/playback/mutation_fence.dart';
import 'package:rubato/playback/playback_actions.dart';
import 'package:rubato/playback/playback_start.dart';
import 'package:rubato/spotify/guarded_mutation.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/fenced_mutation.dart';
import 'package:rubato/voice/playback_tool_capabilities.dart';
import 'package:rubato/voice/voice_run_guard.dart';

import '../helpers/authenticated_spotify_api.dart';
import '../helpers/fake_dio_adapter.dart';
import '../helpers/fake_player.dart';

const String _phoneName = 'Pixel';

/// A guarded-transport clock that does not sleep: it records the wait and
/// tells the test, which closes the ticket inside it.
class _WaitClock implements GuardedMutationClock {
  Duration _elapsed = Duration.zero;
  final List<Duration> waits = <Duration>[];
  void Function()? onWait;

  @override
  Duration get elapsed => _elapsed;

  @override
  Future<void> wait(Duration delay) async {
    waits.add(delay);
    _elapsed += delay;
    onWait?.call();
  }
}

/// One player whose request [rateLimited] is answered with 429 and
/// `Retry-After: 2` the first time it arrives.
class _Rig {
  _Rig({
    required String rateLimited,
    bool phoneActive = true,
  }) {
    player = FakePlayer();
    player.devices = <Map<String, Object?>>[
      FakePlayer.device(name: _phoneName, active: phoneActive),
    ];
    if (!phoneActive) player.notYetActiveReads = 2;
    final inner = player.adapter.handler;
    player.adapter.handler = (options) async {
      final entry = '${options.method} ${options.uri.path}';
      if (entry == rateLimited && hits < 1) {
        hits++;
        player.log.add(entry);
        return FakeDioAdapter.json(
          429,
          <String, dynamic>{
            'error': <String, dynamic>{'status': 429, 'message': 'x'},
          },
          headers: <String, String>{'retry-after': '2'},
        );
      }
      return inner(options);
    };
    api = authenticatedSpotifyApi(player.adapter, guardedMutationClock: clock);
    ticket = guard.begin();
    clock.onWait = () => guard.retire(VoiceRunRetirement.stop);
  }

  late final FakePlayer player;
  late final SpotifyApi api;
  final _WaitClock clock = _WaitClock();
  final VoiceRunGuard guard = VoiceRunGuard();
  late final VoiceRunTicket ticket;
  int hits = 0;

  /// Keeps the ticket open: the wait ends and the request is retried.
  void keepOpen() => clock.onWait = null;

  MutationFence get fence => () => ticket.isCurrent;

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

  /// The requests that changed something, in the order they reached the
  /// server, including the one answered 429.
  List<String> get changes => player.commands;
}

typedef _Run = Future<Object?> Function(_Rig rig);

class _Scenario {
  const _Scenario(
    this.name,
    this.rateLimited,
    this.run, {
    this.phoneActive = true,
    this.earlierSent = false,
    this.arrange,
  });

  final String name;
  final String rateLimited;
  final _Run run;
  final bool phoneActive;

  /// True when a request of the same command (the transfer, a refused
  /// previous) left before the one that was rate limited.
  final bool earlierSent;
  final void Function(_Rig rig)? arrange;
}

Future<Object?> _perform(_Rig rig, PlaybackAction action) =>
    rig.runner().perform(action, fence: rig.fence);

Future<Object?> _start(_Rig rig, StartTarget target) =>
    rig.starter().start(target, fence: rig.fence);

final List<_Scenario> _scenarios = <_Scenario>[
  _Scenario('runner: pause', 'PUT /v1/me/player/pause',
      (rig) => _perform(rig, PlaybackAction.pause)),
  _Scenario('runner: resume', 'PUT /v1/me/player/play',
      (rig) => _perform(rig, PlaybackAction.resume)),
  _Scenario('runner: skip to next', 'POST /v1/me/player/next',
      (rig) => _perform(rig, PlaybackAction.skipToNext)),
  _Scenario('runner: skip to previous', 'POST /v1/me/player/previous',
      (rig) => _perform(rig, PlaybackAction.skipToPrevious)),
  _Scenario('runner: volume step', 'PUT /v1/me/player/volume',
      (rig) => _perform(rig, PlaybackAction.volumeUp)),
  _Scenario(
    'runner: restart after a refused previous',
    'PUT /v1/me/player/seek',
    (rig) => _perform(rig, PlaybackAction.skipToPrevious),
    earlierSent: true,
    arrange: (rig) =>
        rig.player.commandStatusByPath['/v1/me/player/previous'] = 403,
  ),
  _Scenario('runner: transfer of an inactive phone', 'PUT /v1/me/player',
      (rig) => _perform(rig, PlaybackAction.pause),
      phoneActive: false),
  _Scenario('runner: command after the transfer', 'PUT /v1/me/player/pause',
      (rig) => _perform(rig, PlaybackAction.pause),
      phoneActive: false, earlierSent: true),
  _Scenario('starter: start a track', 'PUT /v1/me/player/play',
      (rig) => _start(rig, const StartTrack('spotify:track:t'))),
  _Scenario('starter: start a context', 'PUT /v1/me/player/play',
      (rig) => _start(rig, const StartContext('spotify:artist:q'))),
  _Scenario('starter: transfer of an inactive phone', 'PUT /v1/me/player',
      (rig) => _start(rig, const StartTrack('spotify:track:t')),
      phoneActive: false),
  _Scenario('starter: start after the transfer', 'PUT /v1/me/player/play',
      (rig) => _start(rig, const StartTrack('spotify:track:t')),
      phoneActive: false, earlierSent: true),
];

void main() {
  for (final scenario in _scenarios) {
    group(scenario.name, () {
      _Rig rig() {
        final built = _Rig(
          rateLimited: scenario.rateLimited,
          phoneActive: scenario.phoneActive,
        );
        scenario.arrange?.call(built);
        return built;
      }

      test('a ticket closed during the 429 wait sends nothing more and ends '
          'fenced', () async {
        final r = rig();

        await expectLater(
          scenario.run(r),
          throwsA(isA<MutationFenced>()
              .having((e) => e.earlierSent, 'earlierSent',
                  scenario.earlierSent)),
        );

        expect(r.hits, 1, reason: 'the 429 was served once');
        expect(r.clock.waits, <Duration>[const Duration(seconds: 2)]);
        // The request answered 429 is the last change that reached the
        // server: nothing was retried after the ticket closed.
        expect(r.changes.last, scenario.rateLimited);
        expect(
          r.changes.where((c) => c == scenario.rateLimited),
          hasLength(1),
        );
      });

      test('the same wait with the ticket still open retries once and ends '
          'with an outcome', () async {
        final r = rig()..keepOpen();

        final outcome = await scenario.run(r);

        expect(outcome, anyOf(isA<PlaybackOutcome>(), isA<PlaybackStartOutcome>()));
        expect(r.clock.waits, <Duration>[const Duration(seconds: 2)]);
        expect(
          r.changes.where((c) => c == scenario.rateLimited),
          hasLength(2),
          reason: 'the request is sent again after the wait',
        );
      });
    });
  }

  group('what the tool layer reports', () {
    test('nothing sent before the wait ended is a rejected mutation, not a '
        'result', () async {
      final r = _Rig(rateLimited: 'PUT /v1/me/player/pause');

      final dispatch = await r.guard.dispatchMutation<ToolOutcome>(
        r.ticket,
        () => sendFenced(
          r.ticket,
          (fence) async => toolOutcomeOf(
            await r.runner().perform(PlaybackAction.pause, fence: fence),
          ),
        ),
      );

      expect(dispatch, isA<MutationRejected<ToolOutcome>>());
    });

    test('a command that already transferred is unknown, never done or '
        'undone', () async {
      final r = _Rig(
        rateLimited: 'PUT /v1/me/player/pause',
        phoneActive: false,
      );

      final outcome = await sendFenced(
        r.ticket,
        (fence) async => toolOutcomeOf(
          await r.runner().perform(PlaybackAction.pause, fence: fence),
        ),
      );

      expect(outcome.status, ToolStatus.unknown);
      expect(outcome.detail, <String, Object?>{'accepted': false});
    });
  });
}
