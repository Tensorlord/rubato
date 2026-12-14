// Starting content with a typed, verified outcome. Expected outcomes: a track starts by URI and a whole artist,
// album or playlist by context URI; "started" needs the observed state to show
// that very target playing; nothing is sent without a controllable device; a
// start whose result is unknown is never sent again.
import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/playback/playback_actions.dart';
import 'package:rubato/playback/playback_start.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/spotify/spotify_exceptions.dart';

import '../helpers/fake_dio_adapter.dart';
import '../helpers/fake_player.dart';

const String _trackUri = 'spotify:track:wanted';
const String _artistUri = 'spotify:artist:wanted';

/// The name Spotify lists for the test phone (the device model).
const String _phoneName = 'TEST-MODEL-1';
const String _deviceName = 'Test Phone 5G';

void main() {
  late FakePlayer player;
  late List<Duration> sleeps;
  late String? forced;
  late PlaybackStarter starter;

  setUp(() {
    player = FakePlayer();
    sleeps = <Duration>[];
    forced = null;
    final api = SpotifyApi(Dio(BaseOptions(baseUrl: 'http://test/v1'))
      ..httpClientAdapter = player.adapter);
    starter = PlaybackStarter(
      api: api,
      forcedDeviceId: () => forced,
      sleep: (d) async => sleeps.add(d),
    );
  });

  /// What the player reports once a play command was accepted.
  void applyPlay({String? context}) {
    player.onAccepted = (method, path) {
      if (path != '/v1/me/player/play') return;
      player.state = <String, Object?>{
        ...FakePlayer.playerState(
          playing: true,
          track: FakePlayer.track('wanted', name: 'Wanted song'),
        ),
        if (context != null)
          'context': <String, Object?>{'type': 'artist', 'uri': context},
      };
    };
  }

  Map<String, dynamic> playBody() {
    final request = player.adapter.requests
        .singleWhere((r) => r.uri.path == '/v1/me/player/play');
    return Map<String, dynamic>.from(request.data as Map);
  }

  group('what is sent', () {
    test('a track is started with its URI and nothing else', () async {
      applyPlay();

      await starter.start(const StartTrack(_trackUri));

      expect(playBody(), <String, dynamic>{
        'uris': <String>[_trackUri],
      });
    });

    test('an artist, album or playlist is started as a context', () async {
      applyPlay(context: _artistUri);

      await starter.start(const StartContext(_artistUri));

      expect(playBody(), <String, dynamic>{'context_uri': _artistUri});
    });

    test('the device id is sent only when the phone is forced', () async {
      applyPlay();
      await starter.start(const StartTrack(_trackUri));
      expect(
        player.adapter.requests
            .singleWhere((r) => r.uri.path == '/v1/me/player/play')
            .queryParameters,
        isNot(contains('device_id')),
      );

      forced = 'phone-1';
      player.adapter.requests.clear();
      await starter.start(const StartTrack(_trackUri));
      expect(
        player.adapter.requests
            .singleWhere((r) => r.uri.path == '/v1/me/player/play')
            .queryParameters['device_id'],
        'phone-1',
      );
    });
  });

  group('verified starts', () {
    test('a track is verified when the observed state plays that track',
        () async {
      applyPlay();

      final outcome = await starter.start(const StartTrack(_trackUri));

      expect(outcome, isA<StartVerified>());
      expect((outcome as StartVerified).nowPlaying?.uri, _trackUri);
    });

    test('a context is verified when the observed context is that context',
        () async {
      applyPlay(context: _artistUri);

      final outcome = await starter.start(const StartContext(_artistUri));

      expect(outcome, isA<StartVerified>());
    });

    test('the observation waits for a state that lags behind the command',
        () async {
      applyPlay();
      player.lagReads = 2;

      final outcome = await starter.start(const StartTrack(_trackUri));

      expect(outcome, isA<StartVerified>());
      expect(player.stateReads, 3);
      expect(sleeps, everyElement(PlaybackActionRunner.verificationInterval));
    });

    test('new content that takes longer to load than a transport change is '
        'still observed', () async {
      applyPlay(context: _artistUri);
      // More stale reads than the transport actions wait for.
      player.lagReads = PlaybackActionRunner.verificationAttempts + 2;

      final outcome = await starter.start(const StartContext(_artistUri));

      expect(outcome, isA<StartVerified>());
      expect(player.stateReads, PlaybackActionRunner.verificationAttempts + 3);
    });

    test('a target observed only after the wait window is unknown, not '
        'verified', () async {
      applyPlay(context: _artistUri);
      player.lagReads = PlaybackStarter.verificationAttempts;

      final outcome = await starter.start(const StartContext(_artistUri));

      expect(outcome, isA<StartAccepted>());
      expect((outcome as StartAccepted).missing,
          MissingObservation.contradicted);
      expect(player.stateReads, PlaybackStarter.verificationAttempts);
      expect(player.commands, hasLength(1), reason: 'the start is not resent');
    });
  });

  group('accepted but not confirmed', () {
    test('another track playing afterwards is not a verified start', () async {
      // No effect applied: Spotify accepts and keeps playing track "a".
      final outcome = await starter.start(const StartTrack(_trackUri));

      expect(outcome, isA<StartAccepted>());
      expect((outcome as StartAccepted).missing,
          MissingObservation.contradicted);
      expect(player.stateReads, PlaybackStarter.verificationAttempts);
    });

    test('the right track paused is not a verified start', () async {
      player.onAccepted = (method, path) => player.state =
          FakePlayer.playerState(
            playing: false,
            track: FakePlayer.track('wanted'),
          );

      expect(await starter.start(const StartTrack(_trackUri)),
          isA<StartAccepted>());
    });

    test('a track in another context is not a verified context start',
        () async {
      applyPlay(context: 'spotify:artist:other');

      expect(await starter.start(const StartContext(_artistUri)),
          isA<StartAccepted>());
    });

    test('a track state without a context cannot verify a context start',
        () async {
      applyPlay();

      expect(await starter.start(const StartContext(_artistUri)),
          isA<StartAccepted>());
    });

    test('an unreadable state is not success', () async {
      player.onAccepted = (method, path) => player.stateReadStatus = 500;

      final outcome = await starter.start(const StartTrack(_trackUri));

      expect((outcome as StartAccepted).missing, MissingObservation.unreadable);
    });

    test('no reported state is not success', () async {
      player.onAccepted = (method, path) => player.state = null;

      final outcome = await starter.start(const StartTrack(_trackUri));

      expect((outcome as StartAccepted).missing, MissingObservation.noState);
    });
  });

  group('devices', () {
    test('an empty device list sends nothing', () async {
      player.devices = <Map<String, Object?>>[];

      final outcome = await starter.start(const StartTrack(_trackUri));

      expect((outcome as StartUnavailable).reason, UnavailableReason.noDevice);
      expect(player.commands, isEmpty);
    });

    test('only restricted devices send nothing', () async {
      player.devices = <Map<String, Object?>>[
        FakePlayer.device(restricted: true),
      ];

      final outcome = await starter.start(const StartContext(_artistUri));

      expect((outcome as StartUnavailable).reason,
          UnavailableReason.deviceRestricted);
      expect(player.commands, isEmpty);
    });

    test('devices without an active one send nothing', () async {
      player.devices = <Map<String, Object?>>[FakePlayer.device(active: false)];

      final outcome = await starter.start(const StartTrack(_trackUri));

      expect((outcome as StartUnavailable).reason,
          UnavailableReason.noActiveDevice);
      expect(player.commands, isEmpty);
    });

    test('a forced device that is not listed sends nothing', () async {
      forced = 'gone';

      final outcome = await starter.start(const StartTrack(_trackUri));

      expect((outcome as StartUnavailable).reason, UnavailableReason.noDevice);
      expect(player.commands, isEmpty);
    });
  });

  group('failures keep their class', () {
    Future<PlaybackStartOutcome> failWith(int status) {
      player.commandStatus = status;
      return starter.start(const StartTrack(_trackUri));
    }

    test('403 is an access failure and the state is not read', () async {
      expect(await failWith(403), isA<StartAccessDenied>());
      expect(player.stateReads, 0);
    });

    test('401 that survives the refresh is an authorisation failure',
        () async {
      expect(await failWith(401), isA<StartAuthorizationRequired>());
    });

    test('404 from the command is a missing active device', () async {
      final outcome = await failWith(404);

      expect((outcome as StartUnavailable).reason,
          UnavailableReason.noActiveDevice);
    });

    test('another 4xx is a plain rejection with its status', () async {
      expect(((await failWith(400)) as StartRejected).statusCode, 400);
    });

    test('a server error leaves the result unknown and is sent once',
        () async {
      expect(await failWith(502), isA<StartUnknown>());
      expect(player.commands, <String>['PUT /v1/me/player/play']);
    });

    test('a network failure leaves the result unknown and is sent once',
        () async {
      player.commandFailure = DioException(
        requestOptions: RequestOptions(path: '/me/player/play'),
        type: DioExceptionType.receiveTimeout,
      );

      expect(await starter.start(const StartTrack(_trackUri)),
          isA<StartUnknown>());
      expect(player.commands, <String>['PUT /v1/me/player/play']);
    });

    test('an exhausted rate limit is its own outcome', () async {
      player.commandFailure = DioException(
        requestOptions: RequestOptions(path: '/me/player/play'),
        type: DioExceptionType.badResponse,
        error: const RateLimitedException(),
      );

      expect(await starter.start(const StartTrack(_trackUri)),
          isA<StartRateLimited>());
    });

    test('a dead session is an authorisation failure', () async {
      player.commandFailure = DioException(
        requestOptions: RequestOptions(path: '/me/player/play'),
        error: const AuthRequiredException(),
      );

      expect(await starter.start(const StartTrack(_trackUri)),
          isA<StartAuthorizationRequired>());
    });

    test('a failed device read sends no command', () async {
      final inner = player.adapter.handler;
      player.adapter.handler = (options) {
        if (options.uri.path.endsWith('/devices')) {
          return Future.value(FakeDioAdapter.json(503, <String, dynamic>{}));
        }
        return inner(options);
      };

      final outcome = await starter.start(const StartTrack(_trackUri));

      expect((outcome as StartRejected).statusCode, 503);
      expect(player.commands, isEmpty);
    });
  });

  group('repeated calls', () {
    test('every call enumerates the devices again', () async {
      applyPlay();
      await starter.start(const StartTrack(_trackUri));
      player.devices = <Map<String, Object?>>[];

      final second = await starter.start(const StartTrack(_trackUri));

      expect(player.deviceReads, 2);
      expect(second, isA<StartUnavailable>());
      expect(player.commands, <String>['PUT /v1/me/player/play']);
    });

    test('a verification is never reused for the next start', () async {
      applyPlay();
      final first = await starter.start(const StartTrack(_trackUri));
      // The next start is accepted but the player keeps playing "wanted".
      player.onAccepted = null;

      final second = await starter.start(const StartTrack('spotify:track:b'));

      expect(first, isA<StartVerified>());
      expect(second, isA<StartAccepted>());
    });
  });

  group('transfer to this phone when no device is active', () {
    late List<String> phoneNames;
    late PlaybackStarter transferring;

    setUp(() {
      phoneNames = <String>[_phoneName, _deviceName];
      final api = SpotifyApi(Dio(BaseOptions(baseUrl: 'http://test/v1'))
        ..httpClientAdapter = player.adapter);
      transferring = PlaybackStarter(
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
      applyPlay();
    });

    test('one transfer without autoplay, then the start addressed to the phone',
        () async {
      final outcome = await transferring.start(const StartTrack(_trackUri));

      expect(outcome, isA<StartVerified>());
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

    test('the phone listed under its device name is transferred to', () async {
      player.devices = <Map<String, Object?>>[
        FakePlayer.device(name: _deviceName, active: false),
      ];

      final outcome = await transferring.start(const StartTrack(_trackUri));

      expect(outcome, isA<StartVerified>());
      expect(player.transfers, 1);
      expect(player.commands,
          <String>['PUT /v1/me/player', 'PUT /v1/me/player/play']);
    });

    test('another device that is active is never replaced', () async {
      player.devices = <Map<String, Object?>>[
        FakePlayer.device(name: _phoneName, active: false),
        FakePlayer.device(id: 'tv', name: 'Living room', type: 'TV'),
      ];

      final outcome = await transferring.start(const StartTrack(_trackUri));

      expect(outcome, isA<StartVerified>());
      expect(player.transfers, 0);
      expect(player.commands, <String>['PUT /v1/me/player/play']);
      expect(
        player.adapter.requests
            .singleWhere((r) => r.uri.path == '/v1/me/player/play')
            .queryParameters,
        isNot(contains('device_id')),
      );
    });

    test('an active phone is not transferred to', () async {
      player.devices = <Map<String, Object?>>[
        FakePlayer.device(name: _phoneName),
      ];

      await transferring.start(const StartTrack(_trackUri));

      expect(player.transfers, 0);
    });

    test('a forced device is addressed without a transfer', () async {
      forced = 'phone-1';

      await transferring.start(const StartTrack(_trackUri));

      expect(player.transfers, 0);
    });

    test('an empty device list has nothing to transfer to', () async {
      player.devices = <Map<String, Object?>>[];

      final outcome = await transferring.start(const StartTrack(_trackUri));

      expect((outcome as StartUnavailable).reason, UnavailableReason.noDevice);
      expect(player.commands, isEmpty);
    });

    group('the phone is not recognised', () {
      void expectNothingSent(PlaybackStartOutcome outcome) {
        expect((outcome as StartUnavailable).reason,
            UnavailableReason.phoneNotListed);
        expect(player.commands, isEmpty);
      }

      test('another name', () async {
        player.devices = <Map<String, Object?>>[
          FakePlayer.device(name: 'Other phone', active: false),
        ];
        expectNothingSent(
            await transferring.start(const StartTrack(_trackUri)));
      });

      test('the right name on another device type', () async {
        player.devices = <Map<String, Object?>>[
          FakePlayer.device(name: _phoneName, type: 'Computer', active: false),
        ];
        expectNothingSent(
            await transferring.start(const StartTrack(_trackUri)));
      });

      test('two devices that fit', () async {
        player.devices = <Map<String, Object?>>[
          FakePlayer.device(name: _phoneName, active: false),
          FakePlayer.device(id: 'phone-2', name: _phoneName, active: false),
        ];
        expectNothingSent(
            await transferring.start(const StartTrack(_trackUri)));
      });

      test('two devices that fit under the two names', () async {
        player.devices = <Map<String, Object?>>[
          FakePlayer.device(name: _phoneName, active: false),
          FakePlayer.device(id: 'phone-2', name: _deviceName, active: false),
        ];
        expectNothingSent(
            await transferring.start(const StartTrack(_trackUri)));
      });

      test('the phone does not know its name', () async {
        phoneNames = <String>[];
        expectNothingSent(
            await transferring.start(const StartTrack(_trackUri)));
      });

      test('the phone restricts Web API commands', () async {
        player.devices = <Map<String, Object?>>[
          FakePlayer.device(name: _phoneName, active: false, restricted: true),
        ];

        final outcome = await transferring.start(const StartTrack(_trackUri));

        expect((outcome as StartUnavailable).reason,
            UnavailableReason.deviceRestricted);
        expect(player.commands, isEmpty);
      });
    });

    group('a transfer that fails', () {
      test('404 is no active device, the start is not sent, one transfer',
          () async {
        player.transferStatus = 404;

        final outcome = await transferring.start(const StartTrack(_trackUri));

        expect((outcome as StartUnavailable).reason,
            UnavailableReason.noActiveDevice);
        expect(player.commands, <String>['PUT /v1/me/player']);
      });

      test('a server error is no active device and is not repeated', () async {
        player.transferStatus = 502;

        final outcome = await transferring.start(const StartTrack(_trackUri));

        expect((outcome as StartUnavailable).reason,
            UnavailableReason.noActiveDevice);
        expect(player.transfers, 1);
      });

      test('403 keeps its class', () async {
        player.transferStatus = 403;

        expect(await transferring.start(const StartTrack(_trackUri)),
            isA<StartAccessDenied>());
        expect(player.commands, <String>['PUT /v1/me/player']);
      });
    });

    test('a second command finds the phone active and does not transfer again',
        () async {
      await transferring.start(const StartTrack(_trackUri));
      final second = await transferring.start(const StartTrack(_trackUri));

      expect(second, isA<StartVerified>());
      expect(player.transfers, 1);
      expect(player.commands.where((c) => c == 'PUT /v1/me/player/play'),
          hasLength(2));
    });

    test('the start waits until a read shows the phone active', () async {
      player.notYetActiveReads = 2;

      final outcome = await transferring.start(const StartTrack(_trackUri));

      expect(outcome, isA<StartVerified>());
      expect(player.log.take(6), <String>[
        'GET /v1/me/player/devices',
        'PUT /v1/me/player',
        'GET /v1/me/player',
        'GET /v1/me/player',
        'GET /v1/me/player',
        'PUT /v1/me/player/play',
      ]);
    });

    test('a phone that is never active within the bound gets no start and no '
        'second transfer', () async {
      player.notYetActiveReads = 1000;

      final outcome = await transferring.start(const StartTrack(_trackUri));

      expect((outcome as StartUnavailable).reason,
          UnavailableReason.noActiveDevice);
      expect(player.commands, <String>['PUT /v1/me/player']);
    });
  });
}
