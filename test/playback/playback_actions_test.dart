import 'package:dio/dio.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/playback/playback_actions.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/spotify/spotify_exceptions.dart';

import '../helpers/fake_dio_adapter.dart';
import '../helpers/fake_player.dart';

/// The name Spotify lists for the test phone (the device model).
const String _phoneName = 'TEST-MODEL-1';
const String _deviceName = 'Test Phone 5G';

void main() {
  late FakePlayer player;
  late List<Duration> sleeps;
  late String? forced;
  late PlaybackActionRunner runner;

  setUp(() {
    player = FakePlayer();
    sleeps = <Duration>[];
    forced = null;
    final api = SpotifyApi(Dio(BaseOptions(baseUrl: 'http://test/v1'))
      ..httpClientAdapter = player.adapter);
    runner = PlaybackActionRunner(
      api: api,
      forcedDeviceId: () => forced,
      sleep: (d) async => sleeps.add(d),
    );
  });

  /// pause and resume set the playing flag; next switches the track.
  void applyEffects() {
    player.onAccepted = (method, path) {
      final current = player.state!;
      switch (path) {
        case '/v1/me/player/pause':
          player.state = <String, Object?>{...current, 'is_playing': false};
        case '/v1/me/player/play':
          player.state = <String, Object?>{...current, 'is_playing': true};
        case '/v1/me/player/next':
          player.state = <String, Object?>{
            ...current,
            'item': FakePlayer.track('b', name: 'Next song'),
          };
      }
    };
  }

  group('verified outcomes', () {
    test('pause is verified once the observed state is not playing', () async {
      applyEffects();

      final outcome = await runner.perform(PlaybackAction.pause);

      expect(outcome, isA<PlaybackVerified>());
      expect(player.commands, <String>['PUT /v1/me/player/pause']);
    });

    test('resume is verified once the observed state is playing', () async {
      player.state = FakePlayer.playerState(
        playing: false,
        track: FakePlayer.track('a'),
      );
      applyEffects();

      final outcome = await runner.perform(PlaybackAction.resume);

      expect(outcome, isA<PlaybackVerified>());
      expect(player.commands, <String>['PUT /v1/me/player/play']);
    });

    test('skip is verified with the observed new track and carries its name',
        () async {
      applyEffects();

      final outcome = await runner.perform(PlaybackAction.skipToNext);

      expect(outcome, isA<PlaybackVerified>());
      final now = (outcome as PlaybackVerified).nowPlaying;
      expect(now?.name, 'Next song');
      expect(now?.artists.single.name, 'Band');
      expect(player.commands, <String>['POST /v1/me/player/next']);
    });

    test('the observation waits for a state that lags behind the command',
        () async {
      applyEffects();
      player.lagReads = 2;

      final outcome = await runner.perform(PlaybackAction.pause);

      expect(outcome, isA<PlaybackVerified>());
      expect(player.stateReads, 3);
      expect(sleeps, everyElement(PlaybackActionRunner.verificationInterval));
    });
  });

  group('accepted but not confirmed', () {
    test('a state that never changes leaves the request accepted only',
        () async {
      // No effect applied: Spotify accepts and keeps reporting "playing".
      final outcome = await runner.perform(PlaybackAction.pause);

      expect(outcome, isA<PlaybackAccepted>());
      expect((outcome as PlaybackAccepted).missing,
          MissingObservation.contradicted);
      expect(player.stateReads, PlaybackActionRunner.verificationAttempts);
    });

    test('a skip that shows the same track is not verified', () async {
      final outcome = await runner.perform(PlaybackAction.skipToNext);

      expect(outcome, isA<PlaybackAccepted>());
    });

    test('a skip with no track before it cannot be verified by a name',
        () async {
      player.state = null;
      player.onAccepted = (method, path) => player.state =
          FakePlayer.playerState(playing: true, track: FakePlayer.track('b'));

      final outcome = await runner.perform(PlaybackAction.skipToNext);

      expect(outcome, isA<PlaybackAccepted>());
    });

    test('an unreadable state after an accepted request is not success',
        () async {
      player.onAccepted = (method, path) => player.stateReadStatus = 500;

      final outcome = await runner.perform(PlaybackAction.pause);

      expect(outcome, isA<PlaybackAccepted>());
      expect((outcome as PlaybackAccepted).missing,
          MissingObservation.unreadable);
    });

    test('no reported state after an accepted request is not success',
        () async {
      player.onAccepted = (method, path) => player.state = null;

      final outcome = await runner.perform(PlaybackAction.pause);

      expect(outcome, isA<PlaybackAccepted>());
      expect((outcome as PlaybackAccepted).missing, MissingObservation.noState);
    });
  });

  group('devices', () {
    test('an empty device list rejects the action and sends nothing', () async {
      player.devices = <Map<String, Object?>>[];

      final outcome = await runner.perform(PlaybackAction.pause);

      expect(outcome, isA<PlaybackUnavailable>());
      expect((outcome as PlaybackUnavailable).reason,
          UnavailableReason.noDevice);
      expect(player.commands, isEmpty);
    });

    test('only restricted devices reject the action and send nothing',
        () async {
      player.devices = <Map<String, Object?>>[
        FakePlayer.device(restricted: true),
      ];

      final outcome = await runner.perform(PlaybackAction.resume);

      expect((outcome as PlaybackUnavailable).reason,
          UnavailableReason.deviceRestricted);
      expect(player.commands, isEmpty);
    });

    test('devices without an active one reject the action', () async {
      player.devices = <Map<String, Object?>>[FakePlayer.device(active: false)];

      final outcome = await runner.perform(PlaybackAction.skipToNext);

      expect((outcome as PlaybackUnavailable).reason,
          UnavailableReason.noActiveDevice);
      expect(player.commands, isEmpty);
    });

    test('a restricted active device does not count as a target', () async {
      player.devices = <Map<String, Object?>>[
        FakePlayer.device(restricted: true),
        FakePlayer.device(id: 'idle', active: false),
      ];

      final outcome = await runner.perform(PlaybackAction.pause);

      expect((outcome as PlaybackUnavailable).reason,
          UnavailableReason.noActiveDevice);
    });

    test('the forced device must be listed and unrestricted', () async {
      forced = 'phone-1';
      player.devices = <Map<String, Object?>>[FakePlayer.device(id: 'other')];
      final missing = await runner.perform(PlaybackAction.pause);
      player.devices = <Map<String, Object?>>[
        FakePlayer.device(restricted: true),
      ];
      final restricted = await runner.perform(PlaybackAction.pause);

      expect((missing as PlaybackUnavailable).reason,
          UnavailableReason.noDevice);
      expect((restricted as PlaybackUnavailable).reason,
          UnavailableReason.deviceRestricted);
      expect(player.commands, isEmpty);
    });

    test('the forced device id is sent with the command', () async {
      forced = 'phone-1';
      applyEffects();
      String? sent;
      final inner = player.adapter.handler;
      player.adapter.handler = (options) {
        if (options.method == 'PUT') {
          sent = options.uri.queryParameters['device_id'];
        }
        return inner(options);
      };

      await runner.perform(PlaybackAction.pause);

      expect(sent, 'phone-1');
    });

    test('without a forced device no device id is sent', () async {
      applyEffects();
      String? sent = 'unset';
      final inner = player.adapter.handler;
      player.adapter.handler = (options) {
        if (options.method == 'PUT') {
          sent = options.uri.queryParameters['device_id'];
        }
        return inner(options);
      };

      await runner.perform(PlaybackAction.pause);

      expect(sent, isNull);
    });
  });

  group('failures keep their class', () {
    Future<PlaybackOutcome> failWith(int status) {
      player.commandStatus = status;
      return runner.perform(PlaybackAction.pause);
    }

    test('403 is an access failure and is never verified', () async {
      expect(await failWith(403), isA<PlaybackAccessDenied>());
      // The state is not read after a rejected command.
      expect(player.stateReads, 0);
    });

    test('401 that survives the refresh is an authorisation failure',
        () async {
      expect(await failWith(401), isA<PlaybackAuthorizationRequired>());
    });

    test('404 from the command is a missing active device', () async {
      final outcome = await failWith(404);

      expect((outcome as PlaybackUnavailable).reason,
          UnavailableReason.noActiveDevice);
    });

    test('another 4xx is a plain rejection with its status', () async {
      final outcome = await failWith(400);

      expect((outcome as PlaybackRejected).statusCode, 400);
    });

    test('a server error leaves the result unknown, not failed', () async {
      expect(await failWith(502), isA<PlaybackUnknown>());
    });

    test('a network failure leaves the result unknown', () async {
      player.commandFailure = DioException(
        requestOptions: RequestOptions(path: '/me/player/pause'),
        type: DioExceptionType.receiveTimeout,
      );

      expect(await runner.perform(PlaybackAction.pause), isA<PlaybackUnknown>());
    });

    test('an exhausted rate limit is its own outcome', () async {
      player.commandFailure = DioException(
        requestOptions: RequestOptions(path: '/me/player/pause'),
        type: DioExceptionType.badResponse,
        error: const RateLimitedException(),
      );

      expect(
          await runner.perform(PlaybackAction.pause), isA<PlaybackRateLimited>());
    });

    test('a dead session is an authorisation failure', () async {
      player.commandFailure = DioException(
        requestOptions: RequestOptions(path: '/me/player/pause'),
        error: const AuthRequiredException(),
      );

      expect(await runner.perform(PlaybackAction.pause),
          isA<PlaybackAuthorizationRequired>());
    });

    test('a failed device read sends no command', () async {
      final inner = player.adapter.handler;
      player.adapter.handler = (options) {
        if (options.uri.path.endsWith('/devices')) {
          return Future.value(FakeDioAdapter.json(429, <String, dynamic>{}));
        }
        return inner(options);
      };
      // Interceptors are not installed on this client: 429 arrives as a
      // plain status and must still map to the rate-limit outcome.
      final outcome = await runner.perform(PlaybackAction.pause);

      expect(outcome, isA<PlaybackRateLimited>());
      expect(player.commands, isEmpty);
    });

    test('a server error on the device read is a rejection and sends nothing',
        () async {
      final inner = player.adapter.handler;
      player.adapter.handler = (options) {
        if (options.uri.path.endsWith('/devices')) {
          return Future.value(FakeDioAdapter.json(503, <String, dynamic>{}));
        }
        return inner(options);
      };

      final outcome = await runner.perform(PlaybackAction.pause);

      expect((outcome as PlaybackRejected).statusCode, 503);
      expect(player.commands, isEmpty);
    });
  });

  group('a command refused because the player is already in that state', () {
    const restriction = 'Player command failed: Restriction violated';

    void refuseWith({
      String message = restriction,
      String? reason = 'UNKNOWN',
    }) {
      player.commandStatus = 403;
      player.commandMessage = message;
      player.commandReason = reason;
    }

    void setPlaying(bool playing) => player.state =
        FakePlayer.playerState(playing: playing, track: FakePlayer.track('a'));

    test('pause on a paused player is verified without a change', () async {
      setPlaying(false);
      refuseWith();

      final outcome = await runner.perform(PlaybackAction.pause);

      expect(outcome, isA<PlaybackVerified>());
      expect((outcome as PlaybackVerified).alreadyInState, isTrue);
      expect((outcome).nowPlaying, isNull);
      expect(player.commands, <String>['PUT /v1/me/player/pause']);
    });

    test('resume on a playing player is verified without a change', () async {
      setPlaying(true);
      refuseWith();

      final outcome = await runner.perform(PlaybackAction.resume);

      expect(outcome, isA<PlaybackVerified>());
      expect((outcome as PlaybackVerified).alreadyInState, isTrue);
      expect(player.commands, <String>['PUT /v1/me/player/play']);
    });

    test('a command that changed the state is not marked as no change',
        () async {
      applyEffects();

      final outcome = await runner.perform(PlaybackAction.pause);

      expect((outcome as PlaybackVerified).alreadyInState, isFalse);
    });

    test('the state is read after the refusal, not assumed', () async {
      setPlaying(false);
      refuseWith();

      await runner.perform(PlaybackAction.pause);

      expect(player.stateReads, 1);
    });

    test('pause on a playing player stays access denied', () async {
      setPlaying(true);
      refuseWith();

      expect(await runner.perform(PlaybackAction.pause),
          isA<PlaybackAccessDenied>());
    });

    test('resume on a paused player stays access denied', () async {
      setPlaying(false);
      refuseWith();

      expect(await runner.perform(PlaybackAction.resume),
          isA<PlaybackAccessDenied>());
    });

    test('an unreadable state after the refusal stays access denied',
        () async {
      setPlaying(false);
      refuseWith();
      player.stateReadStatus = 500;

      expect(await runner.perform(PlaybackAction.pause),
          isA<PlaybackAccessDenied>());
    });

    test('no reported state after the refusal stays access denied', () async {
      player.state = null;
      refuseWith();

      expect(await runner.perform(PlaybackAction.pause),
          isA<PlaybackAccessDenied>());
    });

    test('a refusal for another reason is never turned into success',
        () async {
      setPlaying(false);
      for (final (message, reason) in <(String, String?)>[
        ('Player command failed: Premium required', 'PREMIUM_REQUIRED'),
        ('Player command failed: Restriction violated', 'DEVICE_NOT_CONTROLLABLE'),
        ('Player command failed: Restriction violated', 'PREMIUM_REQUIRED'),
        ('Player command failed: Premium required', 'UNKNOWN'),
        ('Forbidden', 'UNKNOWN'),
        ('Forbidden', null),
        ('', null),
      ]) {
        refuseWith(message: message, reason: reason);

        expect(await runner.perform(PlaybackAction.pause),
            isA<PlaybackAccessDenied>(),
            reason: '$message / $reason');
      }
      // The state is not even read for a refusal that is not the restriction.
      expect(player.stateReads, 0);
    });

    test('a refusal without a body is never turned into success', () async {
      setPlaying(false);
      final inner = player.adapter.handler;
      player.adapter.handler = (options) => options.method == 'PUT'
          ? Future.value(FakeDioAdapter.empty(403))
          : inner(options);

      expect(await runner.perform(PlaybackAction.pause),
          isA<PlaybackAccessDenied>());
    });

    test('a restricted device sends nothing and is not verified', () async {
      setPlaying(false);
      player.devices = <Map<String, Object?>>[
        FakePlayer.device(restricted: true),
      ];
      refuseWith();

      final outcome = await runner.perform(PlaybackAction.pause);

      expect(outcome, isA<PlaybackUnavailable>());
      expect(player.commands, isEmpty);
    });

    test('a skip refused with the restriction message is never verified',
        () async {
      refuseWith();

      expect(await runner.perform(PlaybackAction.skipToNext),
          isA<PlaybackAccessDenied>());
    });
  });

  group('repeated calls in one run', () {
    test('every call enumerates the devices again', () async {
      applyEffects();
      await runner.perform(PlaybackAction.pause);
      player.devices = <Map<String, Object?>>[];

      final second = await runner.perform(PlaybackAction.resume);

      expect(player.deviceReads, 2);
      expect(second, isA<PlaybackUnavailable>());
      expect(player.commands, <String>['PUT /v1/me/player/pause']);
    });

    test('a verification is never reused for the next action', () async {
      applyEffects();
      final first = await runner.perform(PlaybackAction.pause);
      // The next resume is accepted but the player stays paused.
      player.onAccepted = null;

      final second = await runner.perform(PlaybackAction.resume);

      expect(first, isA<PlaybackVerified>());
      expect(second, isA<PlaybackAccepted>());
    });

    test('two skips are each verified against the track before them', () async {
      var counter = 0;
      player.onAccepted = (method, path) {
        counter++;
        player.state = <String, Object?>{
          ...player.state!,
          'item': FakePlayer.track('t$counter', name: 'Song $counter'),
        };
      };

      final first = await runner.perform(PlaybackAction.skipToNext);
      final second = await runner.perform(PlaybackAction.skipToNext);

      expect((first as PlaybackVerified).nowPlaying?.name, 'Song 1');
      expect((second as PlaybackVerified).nowPlaying?.name, 'Song 2');
    });

    test('the forced device is read again for every call', () async {
      applyEffects();
      forced = 'phone-1';
      await runner.perform(PlaybackAction.pause);
      forced = 'gone';

      final second = await runner.perform(PlaybackAction.pause);

      expect((second as PlaybackUnavailable).reason,
          UnavailableReason.noDevice);
    });
  });

  group('transfer to this phone when no device is active', () {
    late List<String> phoneNames;
    late PlaybackActionRunner transferring;

    setUp(() {
      phoneNames = <String>[_phoneName, _deviceName];
      final api = SpotifyApi(Dio(BaseOptions(baseUrl: 'http://test/v1'))
        ..httpClientAdapter = player.adapter);
      transferring = PlaybackActionRunner(
        api: api,
        forcedDeviceId: () => forced,
        phoneNames: () async => phoneNames,
        sleep: (d) async => sleeps.add(d),
      );
      // As Spotify lists the devices right after the App Remote connection:
      // the phone is there and inactive.
      player.devices = <Map<String, Object?>>[
        FakePlayer.device(name: _phoneName, active: false),
      ];
      player.state = FakePlayer.playerState(
        playing: false,
        track: FakePlayer.track('a'),
      );
      applyEffects();
    });

    test('one transfer without autoplay, then the command to the phone',
        () async {
      final outcome = await transferring.perform(PlaybackAction.resume);

      expect(outcome, isA<PlaybackVerified>());
      expect(player.commands,
          <String>['PUT /v1/me/player', 'PUT /v1/me/player/play']);
      final transfer = player.adapter.requests
          .singleWhere((r) => r.method == 'PUT' && r.uri.path == '/v1/me/player');
      expect(transfer.data, <String, dynamic>{
        'device_ids': <String>['phone-1'],
        'play': false,
      });
      expect(
        player.adapter.requests
            .singleWhere((r) => r.uri.path == '/v1/me/player/play')
            .queryParameters['device_id'],
        'phone-1',
      );
    });

    test('another device that is active is never replaced', () async {
      player.devices = <Map<String, Object?>>[
        FakePlayer.device(name: _phoneName, active: false),
        FakePlayer.device(id: 'tv', name: 'Living room', type: 'TV'),
      ];

      final outcome = await transferring.perform(PlaybackAction.resume);

      expect(outcome, isA<PlaybackVerified>());
      expect(player.transfers, 0);
      expect(player.commands, <String>['PUT /v1/me/player/play']);
    });

    test('the phone is not listed: typed outcome, nothing sent', () async {
      player.devices = <Map<String, Object?>>[
        FakePlayer.device(name: 'Other phone', active: false),
      ];

      final outcome = await transferring.perform(PlaybackAction.resume);

      expect((outcome as PlaybackUnavailable).reason,
          UnavailableReason.phoneNotListed);
      expect(player.commands, isEmpty);
    });

    test('an empty device list has nothing to transfer to', () async {
      player.devices = <Map<String, Object?>>[];

      final outcome = await transferring.perform(PlaybackAction.resume);

      expect((outcome as PlaybackUnavailable).reason,
          UnavailableReason.noDevice);
      expect(player.commands, isEmpty);
    });

    test('a failed transfer is no active device and sends nothing else',
        () async {
      player.transferStatus = 404;

      final outcome = await transferring.perform(PlaybackAction.resume);

      expect((outcome as PlaybackUnavailable).reason,
          UnavailableReason.noActiveDevice);
      expect(player.commands, <String>['PUT /v1/me/player']);
    });

    test('a second command finds the phone active and does not transfer again',
        () async {
      await transferring.perform(PlaybackAction.resume);
      final second = await transferring.perform(PlaybackAction.pause);

      expect(second, isA<PlaybackVerified>());
      expect(player.transfers, 1);
    });

    test('the command waits until a read shows the phone active', () async {
      // Spotify reports the phone inactive for the first two reads.
      player.notYetActiveReads = 2;

      final outcome = await transferring.perform(PlaybackAction.resume);

      expect(outcome, isA<PlaybackVerified>());
      expect(player.log, <String>[
        'GET /v1/me/player/devices',
        'PUT /v1/me/player', // the one transfer
        'GET /v1/me/player', // inactive
        'GET /v1/me/player', // inactive
        'GET /v1/me/player', // the phone is active: the command may go
        'PUT /v1/me/player/play',
        'GET /v1/me/player', // observation
      ]);
      // One interval before each of the three reads and one before the
      // observation.
      expect(sleeps, everyElement(const Duration(milliseconds: 500)));
      expect(sleeps, hasLength(4));
    });

    test('a read that reports no state yet counts as not yet', () async {
      player.notYetActiveReads = 2;
      player.notYetActiveIs204 = true;

      final outcome = await transferring.perform(PlaybackAction.resume);

      expect(outcome, isA<PlaybackVerified>());
      expect(player.commands,
          <String>['PUT /v1/me/player', 'PUT /v1/me/player/play']);
    });

    test('a phone that is never active within the bound gets no command and '
        'no second transfer', () async {
      player.notYetActiveReads = 1000;

      final outcome = await transferring.perform(PlaybackAction.resume);

      expect((outcome as PlaybackUnavailable).reason,
          UnavailableReason.noActiveDevice);
      expect(player.commands, <String>['PUT /v1/me/player']);
      expect(player.transfers, 1);
      // The wait is bounded at about 4 to 5 seconds (on a phone it became
      // active 3.2 s after the transfer).
      final waited = sleeps.fold<Duration>(Duration.zero, (a, b) => a + b);
      expect(waited, greaterThanOrEqualTo(const Duration(seconds: 4)));
      expect(waited, lessThanOrEqualTo(const Duration(seconds: 5)));
    });

    test('the wait is logged for the device check', () async {
      final lines = <String>[];
      final original = debugPrint;
      debugPrint = (message, {wrapWidth}) => lines.add(message ?? '');
      addTearDown(() => debugPrint = original);

      player.notYetActiveReads = 1;
      await transferring.perform(PlaybackAction.resume);
      expect(lines.where((l) => l.startsWith('[transfer] effective after ')),
          hasLength(1));

      player.devices = <Map<String, Object?>>[
        FakePlayer.device(name: _phoneName, active: false),
      ];
      player.notYetActiveReads = 1000;
      await transferring.perform(PlaybackAction.resume);
      expect(lines.where((l) => l.startsWith('[transfer] not effective within ')),
          hasLength(1));
    });

    for (final action in <PlaybackAction>[
      PlaybackAction.resume,
      PlaybackAction.skipToNext,
      PlaybackAction.skipToPrevious,
    ]) {
      test('${action.name}: an active phone with nothing loaded is typed and '
          'nothing is started', () async {
        player.state = FakePlayer.playerState(playing: false, track: null);

        final outcome = await transferring.perform(action);

        expect((outcome as PlaybackUnavailable).reason,
            UnavailableReason.nothingToPlay);
        expect(player.commands, <String>['PUT /v1/me/player']);
      });
    }

    test('pause on an active phone with nothing loaded is still sent',
        () async {
      player.state = FakePlayer.playerState(playing: false, track: null);

      final outcome = await transferring.perform(PlaybackAction.pause);

      expect(outcome, isA<PlaybackVerified>());
    });
  });

  group('previous track', () {
    Future<PlaybackOutcome> previousFrom({
      required Map<String, Object?> before,
      required Map<String, Object?> after,
    }) {
      player.state = before;
      player.onAccepted = (method, path) => player.state = after;
      return runner.perform(PlaybackAction.skipToPrevious);
    }

    test('is verified by a changed track URI', () async {
      final outcome = await previousFrom(
        before: FakePlayer.playerState(
            playing: true, track: FakePlayer.track('b'), progressMs: 1000),
        after: FakePlayer.playerState(
            playing: true, track: FakePlayer.track('a', name: 'Earlier')),
      );

      expect((outcome as PlaybackVerified).nowPlaying?.name, 'Earlier');
      expect(player.commands, <String>['POST /v1/me/player/previous']);
    });

    test('is verified by the position resetting to the start of the track',
        () async {
      final outcome = await previousFrom(
        before: FakePlayer.playerState(
            playing: true, track: FakePlayer.track('b'), progressMs: 90000),
        after: FakePlayer.playerState(
            playing: true, track: FakePlayer.track('b'), progressMs: 700),
      );

      expect(outcome, isA<PlaybackVerified>());
    });

    test('the same track and a position that did not go back is not verified',
        () async {
      final outcome = await previousFrom(
        before: FakePlayer.playerState(
            playing: true, track: FakePlayer.track('b'), progressMs: 90000),
        after: FakePlayer.playerState(
            playing: true, track: FakePlayer.track('b'), progressMs: 91000),
      );

      expect(outcome, isA<PlaybackAccepted>());
    });

    test('a position that went back but not to the start is not verified',
        () async {
      final outcome = await previousFrom(
        before: FakePlayer.playerState(
            playing: true, track: FakePlayer.track('b'), progressMs: 90000),
        after: FakePlayer.playerState(
            playing: true, track: FakePlayer.track('b'), progressMs: 60000),
      );

      expect(outcome, isA<PlaybackAccepted>());
    });

    test('a refusal with the restriction message is never turned into success',
        () async {
      player.commandStatus = 403;
      player.commandMessage = 'Player command failed: Restriction violated';
      player.commandReason = 'UNKNOWN';

      final outcome = await runner.perform(PlaybackAction.skipToPrevious);

      expect(outcome, isA<PlaybackAccessDenied>());
    });

    group('refused on the first track of a context', () {
      // Spotify refuses previous on the first track of a context; the app
      // takes that refusal to mean "restart the track".
      setUp(() {
        player.commandStatusByPath['/v1/me/player/previous'] = 403;
        player.commandMessage = 'Player command failed: Restriction violated';
        player.commandReason = 'UNKNOWN';
        player.state = FakePlayer.playerState(
            playing: true, track: FakePlayer.track('a'), progressMs: 90000);
        player.onAccepted = (method, path) {
          if (path == '/v1/me/player/seek') {
            player.state = FakePlayer.playerState(
                playing: true, track: FakePlayer.track('a'), progressMs: 400);
          }
        };
      });

      test('seeks to 0 on the same device and is verified by the position reset',
          () async {
        final logged = <String>[];
        final original = debugPrint;
        debugPrint = (message, {wrapWidth}) => logged.add(message ?? '');
        addTearDown(() => debugPrint = original);

        final outcome = await runner.perform(PlaybackAction.skipToPrevious);

        expect(outcome, isA<PlaybackVerified>());
        expect((outcome as PlaybackVerified).nowPlaying?.uri,
            FakePlayer.track('a')['uri']);
        expect(player.commands, <String>[
          'POST /v1/me/player/previous',
          'PUT /v1/me/player/seek',
        ]);
        expect(player.seekQueries.single,
            containsPair('position_ms', '0'));
        expect(logged, contains(
            '[playback] previous refused, status 403: restarting the track'));
      });

      test('the refusal is decided from the status, not from the message',
          () async {
        player.commandMessage = 'any other wording';
        player.commandReason = null;

        final outcome = await runner.perform(PlaybackAction.skipToPrevious);

        expect(outcome, isA<PlaybackVerified>());
      });

      test('a seek that Spotify refuses ends as the typed refusal', () async {
        player.commandStatusByPath['/v1/me/player/seek'] = 403;

        final outcome = await runner.perform(PlaybackAction.skipToPrevious);

        expect(outcome, isA<PlaybackAccessDenied>());
        expect(player.commands, hasLength(2));
      });

      test('a seek that fails server-side is unknown, not success', () async {
        player.commandStatusByPath['/v1/me/player/seek'] = 502;

        final outcome = await runner.perform(PlaybackAction.skipToPrevious);

        expect(outcome, isA<PlaybackUnknown>());
      });

      test('a position that did not reset is accepted, not verified', () async {
        player.onAccepted = null;

        final outcome = await runner.perform(PlaybackAction.skipToPrevious);

        expect(outcome, isA<PlaybackAccepted>());
      });

      test('another definite refusal is also restarted when the seek works',
          () async {
        player.commandStatusByPath['/v1/me/player/previous'] = 400;

        final outcome = await runner.perform(PlaybackAction.skipToPrevious);

        expect(outcome, isA<PlaybackVerified>());
      });

      test('statuses with their own outcome never seek (404, 500)',
          () async {
        for (final entry in <int, Type>{
          404: PlaybackUnavailable,
          500: PlaybackUnknown,
        }.entries) {
          player.commandStatusByPath['/v1/me/player/previous'] = entry.key;
          player.log.clear();

          final outcome = await runner.perform(PlaybackAction.skipToPrevious);

          expect(outcome.runtimeType, entry.value, reason: '${entry.key}');
          expect(player.commands, <String>['POST /v1/me/player/previous']);
        }
      });
    });

    test('a refused next is not restarted and never seeks', () async {
      player.commandStatusByPath['/v1/me/player/next'] = 403;

      final outcome = await runner.perform(PlaybackAction.skipToNext);

      expect(outcome, isA<PlaybackAccessDenied>());
      expect(player.commands, <String>['POST /v1/me/player/next']);
    });
  });

  group('volume step', () {
    // The volume the phone reports after the wait differs from the one in the
    // device list read before the transfer, to show which one is used.
    late List<int> systemCalls;
    late int? systemResult;
    late PlaybackActionRunner stepping;

    setUp(() {
      systemCalls = <int>[];
      systemResult = 40;
      final api = SpotifyApi(Dio(BaseOptions(baseUrl: 'http://test/v1'))
        ..httpClientAdapter = player.adapter);
      stepping = PlaybackActionRunner(
        api: api,
        forcedDeviceId: () => forced,
        phoneNames: () async => <String>[_phoneName, _deviceName],
        systemVolume: _FakeSystemVolume((delta) async {
          systemCalls.add(delta);
          return systemResult;
        }),
        sleep: (d) async => sleeps.add(d),
      );
      player.devices = <Map<String, Object?>>[
        FakePlayer.device(name: _phoneName, active: false, volume: 90),
      ];
      player.state = FakePlayer.playerState(
        playing: true,
        track: FakePlayer.track('a'),
        device: FakePlayer.device(name: _phoneName, volume: 30),
      );
      // A volume command sets the level the next read reports.
      player.onAccepted = (method, path) {
        if (path != '/v1/me/player/volume') return;
        final level = int.parse(player.adapter.requests.last
            .queryParameters['volume_percent']
            .toString());
        player.state = FakePlayer.playerState(
          playing: true,
          track: FakePlayer.track('a'),
          device: FakePlayer.device(name: _phoneName, volume: level),
        );
      };
    });

    int sentVolume() => int.parse(player.adapter.requests
        .singleWhere((r) => r.uri.path == '/v1/me/player/volume')
        .queryParameters['volume_percent']
        .toString());

    test('after a transfer the level comes from the phone read once it is '
        'active, never from the earlier device list', () async {
      player.notYetActiveReads = 2;

      final outcome = await stepping.perform(PlaybackAction.volumeUp);

      // 30 (the phone's entry after the wait) + the step, not 90 + the step.
      expect(sentVolume(), 40);
      expect((outcome as PlaybackVerified).volume?.percent, 40);
      expect(outcome.volume?.system, isFalse);
      expect(systemCalls, isEmpty);
      expect(player.log.indexOf('PUT /v1/me/player'),
          lessThan(player.log.indexOf('PUT /v1/me/player/volume')));
      // The only read before the transfer is the device list.
      expect(
          player.log
              .takeWhile((l) => l != 'PUT /v1/me/player')
              .where((l) => l.startsWith('GET'))
              .toList(),
          <String>['GET /v1/me/player/devices']);
    });

    test('a volume step down clamps at zero and is read back', () async {
      player.state = FakePlayer.playerState(
        playing: true,
        track: FakePlayer.track('a'),
        device: FakePlayer.device(name: _phoneName, volume: 4),
      );

      final outcome = await stepping.perform(PlaybackAction.volumeDown);

      expect(sentVolume(), 0);
      expect((outcome as PlaybackVerified).volume?.percent, 0);
    });

    test('a level Spotify does not report afterwards is accepted only',
        () async {
      player.onAccepted = null;

      final outcome = await stepping.perform(PlaybackAction.volumeUp);

      expect(outcome, isA<PlaybackAccepted>());
    });

    test('supports_volume false: no Spotify volume command, the music stream '
        'is stepped and its level read back', () async {
      player.state = FakePlayer.playerState(
        playing: true,
        track: FakePlayer.track('a'),
        device: FakePlayer.device(
            name: _phoneName, volume: 30, supportsVolume: false),
      );
      systemResult = 60;

      final outcome = await stepping.perform(PlaybackAction.volumeUp);

      expect(player.adapter.requests.where((r) => r.uri.path.endsWith('/volume')),
          isEmpty);
      expect(systemCalls, <int>[10]);
      final verified = outcome as PlaybackVerified;
      expect(verified.volume?.percent, 60);
      expect(verified.volume?.system, isTrue);
    });

    test('403 Cannot control device volume falls back to the music stream',
        () async {
      player.commandStatus = 403;
      player.commandMessage = 'Player command failed: Cannot control device volume';
      player.commandReason = 'VOLUME_CONTROL_DISALLOW';
      systemResult = 20;

      final outcome = await stepping.perform(PlaybackAction.volumeDown);

      expect(systemCalls, <int>[-10]);
      expect((outcome as PlaybackVerified).volume?.percent, 20);
      expect(outcome.volume?.system, isTrue);
    });

    test('another 403 is not mistaken for the volume refusal', () async {
      player.commandStatus = 403;
      player.commandMessage = 'Player command failed: Premium required';
      player.commandReason = 'PREMIUM_REQUIRED';

      final outcome = await stepping.perform(PlaybackAction.volumeUp);

      expect(outcome, isA<PlaybackAccessDenied>());
      expect(systemCalls, isEmpty);
    });

    test('a music stream that cannot be changed is typed', () async {
      player.state = FakePlayer.playerState(
        playing: true,
        track: FakePlayer.track('a'),
        device: FakePlayer.device(
            name: _phoneName, volume: 30, supportsVolume: false),
      );
      systemResult = null;

      final outcome = await stepping.perform(PlaybackAction.volumeUp);

      expect((outcome as PlaybackUnavailable).reason,
          UnavailableReason.volumeNotControllable);
    });

    test('a device that is not this phone never gets the phone music stream',
        () async {
      player.devices = <Map<String, Object?>>[
        FakePlayer.device(
            id: 'tv', name: 'Living room', type: 'TV', volume: 30),
      ];
      player.state = FakePlayer.playerState(
        playing: true,
        track: FakePlayer.track('a'),
        device: FakePlayer.device(
            id: 'tv',
            name: 'Living room',
            type: 'TV',
            volume: 30,
            supportsVolume: false),
      );

      final outcome = await stepping.perform(PlaybackAction.volumeUp);

      expect((outcome as PlaybackUnavailable).reason,
          UnavailableReason.volumeNotControllable);
      expect(systemCalls, isEmpty);
    });

    test('no playback state means no active device and sends nothing',
        () async {
      player.devices = <Map<String, Object?>>[
        FakePlayer.device(name: _phoneName),
      ];
      player.state = null;

      final outcome = await stepping.perform(PlaybackAction.volumeUp);

      expect((outcome as PlaybackUnavailable).reason,
          UnavailableReason.noActiveDevice);
      expect(player.commands, isEmpty);
    });
  });
}

class _FakeSystemVolume implements SystemVolumePort {
  _FakeSystemVolume(this._step);

  final Future<int?> Function(int delta) _step;

  @override
  Future<int?> step(int deltaPercent) => _step(deltaPercent);
}
