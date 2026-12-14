import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/spotify/spotify_exceptions.dart';

import '../helpers/fake_dio_adapter.dart';

void main() {
  late FakeDioAdapter adapter;
  late SpotifyApi api;

  setUp(() {
    adapter = FakeDioAdapter(
        (_) async => throw StateError('unhandled request'));
    api = SpotifyApi(Dio(BaseOptions(baseUrl: 'http://test/v1'))
      ..httpClientAdapter = adapter);
  });

  group('transport commands', () {
    test('play: PUT /me/player/play, empty body, device_id omitted by default',
        () async {
      adapter.handler = (options) async {
        expect(options.method, 'PUT');
        expect(options.uri.path, '/v1/me/player/play');
        expect(options.uri.queryParameters, isEmpty);
        expect(options.data, <String, dynamic>{});
        return FakeDioAdapter.empty(204);
      };
      await api.play();
      expect(adapter.calls, 1);
    });

    test('play: uris body, context_uri body, and forced device_id', () async {
      adapter.handler = (options) async {
        expect(options.uri.path, '/v1/me/player/play');
        if (options.uri.queryParameters['device_id'] == 'phone-1') {
          expect(options.data,
              <String, dynamic>{'uris': <String>['spotify:track:t1']});
        } else {
          expect(options.data,
              <String, dynamic>{'context_uri': 'spotify:artist:a1'});
        }
        return FakeDioAdapter.empty(204);
      };
      await api.play(uris: <String>['spotify:track:t1'], deviceId: 'phone-1');
      await api.play(contextUri: 'spotify:artist:a1');
      expect(adapter.calls, 2);
    });

    test('transferPlayback: PUT /me/player with the device and play false',
        () async {
      adapter.handler = (options) async {
        expect(options.method, 'PUT');
        expect(options.uri.path, '/v1/me/player');
        expect(options.uri.queryParameters, isEmpty);
        expect(options.data, <String, dynamic>{
          'device_ids': <String>['phone-1'],
          'play': false,
        });
        return FakeDioAdapter.empty(204);
      };
      await api.transferPlayback('phone-1');
      expect(adapter.calls, 1);
    });

    test('pause/next/previous: PUT/POST paths', () async {
      final seen = <String>[];
      adapter.handler = (options) async {
        seen.add('${options.method} ${options.uri.path}');
        return FakeDioAdapter.empty(204);
      };
      await api.pause();
      await api.next();
      await api.previous();
      expect(seen, <String>[
        'PUT /v1/me/player/pause',
        'POST /v1/me/player/next',
        'POST /v1/me/player/previous',
      ]);
    });

    test('seek/volume/shuffle/repeat/queue carry the right query parameters',
        () async {
      final seen = <Map<String, String>>[];
      adapter.handler = (options) async {
        seen.add(options.uri.queryParameters);
        return FakeDioAdapter.empty(204);
      };
      await api.seek(12000, deviceId: 'phone-1');
      await api.setVolume(42);
      await api.setShuffle(true);
      await api.setRepeat(RepeatMode.context);
      await api.addToQueue('spotify:track:t3');
      expect(seen[0]['position_ms'], '12000');
      expect(seen[0]['device_id'], 'phone-1');
      expect(seen[1]['volume_percent'], '42');
      expect(seen[2]['state'], 'true');
      expect(seen[3]['state'], 'context');
      expect(seen[4]['uri'], 'spotify:track:t3');
    });

    test('repeat sends the wire state value', () async {
      adapter.handler = (options) async {
        expect(options.uri.queryParameters['state'], 'track');
        return FakeDioAdapter.empty(204);
      };
      await api.setRepeat(RepeatMode.track);
    });
  });

  group('reads', () {
    test('getPlayerState parses 200 and returns null on 204', () async {
      var call = 0;
      adapter.handler = (options) async {
        call++;
        if (call == 1) {
          return FakeDioAdapter.json(200, <String, dynamic>{
            'device': <String, dynamic>{
              'id': 'd1',
              'name': 'Phone',
              'is_active': true,
            },
            'is_playing': true,
            'progress_ms': 5,
            'shuffle_state': false,
            'repeat_state': 'off',
          });
        }
        return FakeDioAdapter.empty(204);
      };
      final state = await api.getPlayerState();
      expect(state?.isPlaying, isTrue);
      expect(await api.getPlayerState(), isNull);
    });

    test('getDevices parses the list', () async {
      adapter.handler = (options) async => FakeDioAdapter.json(200,
          <String, dynamic>{'devices': <Map<String, dynamic>>[]});
      expect(await api.getDevices(), isEmpty);
    });

    test('getCurrentlyPlaying parses 200 and returns null on 204', () async {
      var call = 0;
      adapter.handler = (options) async {
        call++;
        if (call == 1) {
          return FakeDioAdapter.json(200, <String, dynamic>{
            'item': <String, dynamic>{
              'id': 't1',
              'uri': 'spotify:track:t1',
              'name': 'Song',
              'type': 'track',
            },
            'is_playing': true,
            'progress_ms': 100,
          });
        }
        return FakeDioAdapter.empty(204);
      };
      final current = await api.getCurrentlyPlaying();
      expect(current?.track?.name, 'Song');
      expect(current?.isPlaying, isTrue);
      expect(await api.getCurrentlyPlaying(), isNull);
    });
  });

  group('search', () {
    test('requests q/type/limit and parses the response', () async {
      adapter.handler = (options) async {
        expect(options.uri.path, '/v1/search');
        expect(options.uri.queryParameters['q'], 'hello');
        expect(options.uri.queryParameters['type'], 'track,artist,album');
        expect(options.uri.queryParameters['limit'], '5');
        return FakeDioAdapter.json(200, <String, dynamic>{
          'tracks': <String, dynamic>{
            'items': <Map<String, dynamic>>[
              <String, dynamic>{
                'id': 't1',
                'uri': 'spotify:track:t1',
                'name': 'Song',
                'type': 'track',
              },
            ],
          },
        });
      };
      final result = await api.search('hello');
      expect(result.tracks.single.name, 'Song');
      expect(result.artists, isEmpty);
    });

    test('requests only the given result types', () async {
      adapter.handler = (options) async {
        expect(options.uri.queryParameters['type'], 'playlist');
        return FakeDioAdapter.json(200, <String, dynamic>{});
      };
      final result =
          await api.search('chill', types: <SearchType>[SearchType.playlist]);
      expect(result.playlists, isEmpty);
    });
  });

  group('library', () {
    test('saveTracks: PUT /v1/me/tracks?ids=', () async {
      adapter.handler = (options) async {
        expect(options.method, 'PUT');
        expect(options.uri.path, '/v1/me/tracks');
        expect(options.uri.queryParameters['ids'], 't1,t2');
        return FakeDioAdapter.empty(204);
      };
      await api.saveTracks(<String>['t1', 't2']);
    });

    test('removeTracks: new endpoint first, no fallback on success', () async {
      adapter.handler = (options) async {
        expect(options.uri.path, '/v1/me/library');
        expect(options.uri.queryParameters['uris'], 'spotify:track:t1');
        return FakeDioAdapter.empty(204);
      };
      await api.removeTracks(<String>['spotify:track:t1']);
      expect(adapter.calls, 1);
    });

    test('removeTracks: 404 from /me/library falls back to /me/tracks?ids=',
        () async {
      var call = 0;
      adapter.handler = (options) async {
        call++;
        if (call == 1) {
          expect(options.uri.path, '/v1/me/library');
          return FakeDioAdapter.json(
              404, <String, dynamic>{'error': <String, dynamic>{'message': 'gone'}});
        }
        expect(options.uri.path, '/v1/me/tracks');
        expect(options.uri.queryParameters['ids'], 't1,t2');
        return FakeDioAdapter.empty(204);
      };
      await api.removeTracks(<String>['spotify:track:t1', 'spotify:track:t2']);
      expect(adapter.calls, 2);
    });

    test('removeTracks: other errors do not fall back', () async {
      adapter.handler = (options) async => FakeDioAdapter.json(
          500, <String, dynamic>{'error': <String, dynamic>{'message': 'boom'}});
      await expectLater(
        api.removeTracks(<String>['spotify:track:t1']),
        throwsA(isA<SpotifyApiException>()),
      );
      expect(adapter.calls, 1);
    });
  });

  group('error mapping', () {
    test('HTTP failure surfaces as SpotifyApiException with the status',
        () async {
      adapter.handler = (options) async => FakeDioAdapter.json(
          503, <String, dynamic>{'error': <String, dynamic>{'message': 'unavailable'}});
      await expectLater(
          api.pause(),
          throwsA(isA<SpotifyApiException>()
              .having((e) => e.statusCode, 'statusCode', 503)));
    });

    test('the error reason is logged next to the message for the device check',
        () async {
      adapter.handler = (options) async => FakeDioAdapter.json(
          403, <String, dynamic>{
        'error': <String, dynamic>{
          'status': 403,
          'message': 'Player command failed: Restriction violated',
          'reason': 'UNKNOWN',
        },
      });
      await expectLater(
          api.pause(),
          throwsA(isA<SpotifyApiException>().having(
              (e) => e.message,
              'message',
              'HTTP 403: Player command failed: Restriction violated '
                  '(reason UNKNOWN)')));
    });

    test('a reason that is not a plain token is left out of the message',
        () async {
      adapter.handler = (options) async => FakeDioAdapter.json(
          403, <String, dynamic>{
        'error': <String, dynamic>{
          'status': 403,
          'message': 'Player command failed: x',
          'reason': 'some free text here',
        },
      });
      await expectLater(
          api.pause(),
          throwsA(isA<SpotifyApiException>().having(
              (e) => e.message, 'message', 'HTTP 403: Player command failed: x')));
    });

    group('error reason grammar', () {
      Future<String> messageWithReason(Object? reason) async {
        adapter.handler = (options) async => FakeDioAdapter.json(
                403, <String, dynamic>{
              'error': <String, dynamic>{
                'status': 403,
                'message': 'Player command failed: x',
                'reason': reason,
              },
            });
        try {
          await api.pause();
        } on SpotifyApiException catch (e) {
          return e.message;
        }
        fail('expected a SpotifyApiException');
      }

      const bare = 'HTTP 403: Player command failed: x';

      test('an upper-case token with underscores is appended', () async {
        expect(await messageWithReason('VOLUME_CONTROL_DISALLOW'),
            '$bare (reason VOLUME_CONTROL_DISALLOW)');
      });

      test('a single letter is a token', () async {
        expect(await messageWithReason('X'), '$bare (reason X)');
      });

      test('the longest token (64 characters) is appended', () async {
        final token = 'A' * 64;
        expect(await messageWithReason(token), '$bare (reason $token)');
      });

      test('a token of 65 characters is left out', () async {
        expect(await messageWithReason('A' * 65), bare);
      });

      test('near matches are left out', () async {
        for (final near in <String>[
          'Unknown', // mixed case
          'unknown',
          'UNKNOWN1', // digit
          'UNKNOWN-1', // hyphen
          '_UNKNOWN', // leading underscore
          'UNKNOWN ', // trailing space
          ' UNKNOWN',
          'UNKNOWN\n', // trailing line break must not satisfy the end anchor
          'UNKNOWN\nINJECTED', // second line must not ride along
          '',
        ]) {
          expect(await messageWithReason(near), bare, reason: '"$near"');
        }
      });

      test('non-ASCII letters are left out, upper case included', () async {
        for (final unicode in <String>[
          '\u00c9COSSE', // E acute, upper case
          'UNKNOW\u00d1', // N tilde, upper case
          '\u041f\u041e\u041a\u041e\u0419', // Cyrillic upper case
          '\uff21BC', // full-width A
        ]) {
          expect(await messageWithReason(unicode), bare, reason: unicode);
        }
      });

      test('a reason that is not a string is left out', () async {
        for (final value in <Object?>[
          null,
          42,
          true,
          <String>['UNKNOWN'],
          <String, dynamic>{'reason': 'UNKNOWN'},
        ]) {
          expect(await messageWithReason(value), bare, reason: '$value');
        }
      });

      test('a very long input is rejected without effect on the message',
          () async {
        expect(await messageWithReason('A' * 100000 + '!'), bare);
      });
    });

    test('network failure surfaces as SpotifyApiException', () async {
      adapter.handler = (_) async => throw DioException(
          requestOptions: RequestOptions(path: '/me/player/pause'),
          type: DioExceptionType.connectionError);
      await expectLater(
          api.pause(),
          throwsA(isA<SpotifyApiException>()
              .having((e) => e.statusCode, 'statusCode', isNull)));
    });
  });
}
