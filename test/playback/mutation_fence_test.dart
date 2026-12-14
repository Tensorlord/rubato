// The run fence of the playback ports (checked after every await and
// immediately before every mutating dispatch). The fence is
// closed at every possible consultation in turn; whatever the point, no
// request that changes something leaves after it closed, and the port says so
// with MutationFenced instead of an outcome.
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/playback/mutation_fence.dart';
import 'package:rubato/playback/playback_actions.dart';
import 'package:rubato/playback/playback_start.dart';
import 'package:rubato/spotify/spotify_api.dart';

import '../helpers/authenticated_spotify_api.dart';
import '../helpers/fake_player.dart';

const String _phoneName = 'Pixel';

/// A Stop that arrives right after the [stopAfter]-th await of the command
/// (a request answered, a wait ended, the phone's names looked up). The fence
/// closes from then on; any request that changes something and reaches the
/// player after that is a violation.
class _Stop {
  _Stop(this.stopAfter);

  final int stopAfter;
  int events = 0;
  bool stopped = false;
  final List<String> late = <String>[];

  bool fence() => !stopped;

  void tick() {
    events++;
    if (events >= stopAfter) stopped = true;
  }
}

void main() {
  late FakePlayer player;
  late SpotifyApi api;
  late _Stop stop;

  /// Phone listed and inactive: the command needs the one transfer first.
  void phoneInactive() {
    player.devices = <Map<String, Object?>>[
      FakePlayer.device(name: _phoneName, active: false),
    ];
    player.notYetActiveReads = 2;
    player.state = FakePlayer.playerState(
      playing: true,
      track: FakePlayer.track('a'),
    );
  }

  /// A fresh player whose every answered request counts as an await of [stop]
  /// and whose changing requests after the stop are recorded.
  void resetPlayer({required bool inactive, int stopAfter = 1 << 30}) {
    player = FakePlayer();
    stop = _Stop(stopAfter);
    final handle = player.adapter.handler;
    player.adapter.handler = (options) async {
      if (stop.stopped && options.method != 'GET') {
        stop.late.add('${options.method} ${options.uri.path}');
      }
      final response = await handle(options);
      stop.tick();
      return response;
    };
    api = authenticatedSpotifyApi(player.adapter);
    if (inactive) phoneInactive();
  }

  Future<List<String>> names() async {
    stop.tick();
    return <String>[_phoneName];
  }

  Future<void> sleep(Duration _) async => stop.tick();

  PlaybackActionRunner actions() => PlaybackActionRunner(
        api: api,
        forcedDeviceId: () => null,
        phoneNames: names,
        sleep: sleep,
      );

  PlaybackStarter starter() => PlaybackStarter(
        api: api,
        forcedDeviceId: () => null,
        phoneNames: names,
        sleep: sleep,
      );

  /// Runs [run] once per possible point of the Stop: right after the first
  /// await, the second, and so on until a run ends before the Stop comes.
  /// A run the Stop reached must throw [MutationFenced] and must not have
  /// sent any request that changes something after it.
  Future<void> stopAtEveryAwait(
    Future<Object?> Function(MutationFence fence) run, {
    required bool inactive,
    void Function()? arrange,
  }) async {
    var reached = 0;
    for (var after = 1; after < 60; after++) {
      resetPlayer(inactive: inactive, stopAfter: after);
      arrange?.call();
      MutationFenced? fenced;
      try {
        await run(stop.fence);
      } on MutationFenced catch (error) {
        fenced = error;
      }
      expect(stop.late, isEmpty,
          reason: 'stop after await $after: a request left after the Stop');
      if (!stop.stopped) {
        expect(fenced, isNull, reason: 'stop after await $after');
        break;
      }
      reached++;
      if (fenced == null) {
        // The Stop came after the last request that changes something: the
        // command went out before it and ran to its outcome.
        continue;
      }
      expect(fenced.earlierSent, player.commands.isNotEmpty,
          reason: 'stop after await $after: earlierSent');
    }
    expect(reached, greaterThan(1));
  }

  setUp(() => resetPlayer(inactive: false));

  group('transport actions', () {
    for (final action in <PlaybackAction>[
      PlaybackAction.pause,
      PlaybackAction.resume,
      PlaybackAction.skipToNext,
      PlaybackAction.skipToPrevious,
      PlaybackAction.volumeUp,
    ]) {
      test('${action.name} on an active device sends nothing after the fence '
          'closed', () async {
        await stopAtEveryAwait(
          (fence) => actions().perform(action, fence: fence),
          inactive: false,
        );
      });

      test('${action.name} after a transfer sends nothing after the fence '
          'closed', () async {
        await stopAtEveryAwait(
          (fence) => actions().perform(action, fence: fence),
          inactive: true,
        );
      });
    }

    test('a refused previous never seeks after the fence closed', () async {
      await stopAtEveryAwait(
        (fence) => actions().perform(PlaybackAction.skipToPrevious, fence: fence),
        inactive: false,
        arrange: () => player.commandStatusByPath['/v1/me/player/previous'] = 403,
      );
    });

    test('a fence that never closes changes nothing', () async {
      resetPlayer(inactive: true);

      final outcome =
          await actions().perform(PlaybackAction.pause, fence: openFence);

      expect(outcome, isA<PlaybackOutcome>());
      expect(player.commands.first, 'PUT /v1/me/player');
      expect(player.commands, hasLength(2));
    });

    test('a fence closed before the call sends and reads nothing', () async {
      resetPlayer(inactive: true);

      await expectLater(
        actions().perform(PlaybackAction.pause, fence: () => false),
        throwsA(isA<MutationFenced>()
            .having((e) => e.earlierSent, 'earlierSent', isFalse)),
      );
      expect(player.log, isEmpty);
    });
  });

  group('starting content', () {
    test('a start on an active device sends nothing after the fence closed',
        () async {
      await stopAtEveryAwait(
        (fence) => starter().start(const StartContext('spotify:artist:q'),
            fence: fence),
        inactive: false,
      );
    });

    test('a start after a transfer sends nothing after the fence closed',
        () async {
      await stopAtEveryAwait(
        (fence) => starter().start(const StartTrack('spotify:track:t'),
            fence: fence),
        inactive: true,
      );
    });

    test('a fence that closes during the wait for the transfer stops the wait '
        'with the transfer reported as sent', () async {
      resetPlayer(inactive: true);
      var sleeps = 0;
      final waiting = PlaybackStarter(
        api: api,
        forcedDeviceId: () => null,
        phoneNames: () async => <String>[_phoneName],
        sleep: (_) async => sleeps++,
      );

      await expectLater(
        waiting.start(const StartContext('spotify:artist:q'),
            fence: () => sleeps == 0),
        throwsA(isA<MutationFenced>()
            .having((e) => e.earlierSent, 'earlierSent', isTrue)),
      );
      expect(player.transfers, 1);
      expect(player.commands, <String>['PUT /v1/me/player']);
      expect(sleeps, 1);
    });
  });
}
