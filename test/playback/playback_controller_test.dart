import 'dart:async';

import 'package:dio/dio.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/playback/playback_actions.dart';
import 'package:rubato/playback/playback_controller.dart';
import 'package:rubato/playback/playback_start.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/spotify/spotify_exceptions.dart';

import '../helpers/captured_debug_print.dart';

class _MockApi extends Mock implements SpotifyApi {}

class _FakeSystemVolume implements SystemVolumePort {
  _FakeSystemVolume(this._step);

  final Future<int?> Function(int delta) _step;

  @override
  Future<int?> step(int deltaPercent) => _step(deltaPercent);
}

void main() {
  late _MockApi api;
  late PlaybackController controller;

  setUpAll(() {
    registerFallbackValue(<String>['spotify:track:t1']);
    registerFallbackValue(RepeatMode.off);
  });

  setUp(() {
    api = _MockApi();
    controller = PlaybackController(api: api);
  });

  const device = Device(
    id: 'phone-1',
    name: 'Phone',
    type: 'Smartphone',
    isActive: true,
    volumePercent: 70,
  );

  PlayerSnapshot snapshot({bool isPlaying = true, int? progress = 1000}) =>
      PlayerSnapshot(
        device: device,
        isPlaying: isPlaying,
        progressMs: progress,
        shuffleState: false,
        repeatState: RepeatMode.off,
        track: const TrackSummary(
          id: 't1',
          uri: 'spotify:track:t1',
          name: 'Song',
          durationMs: 200000,
        ),
      );

  group('device state', () {
    test('refresh with an active device → active + state', () async {
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[device]);
      when(() => api.getPlayerState())
          .thenAnswer((_) async => snapshot());

      final ok = await controller.refresh();

      expect(ok, isTrue);
      expect(controller.status, PlaybackStatus.active);
      expect(controller.lastState?.device?.volumePercent, 70);
    });

    test('refresh with devices == [] → noDevice', () async {
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[]);

      final ok = await controller.refresh();

      expect(ok, isFalse);
      expect(controller.status, PlaybackStatus.noDevice);
    });
  });

  group('command failures surface typed state', () {
    test('command failure with no devices → noDevice', () async {
      when(() => api.setRepeat(any(), deviceId: any(named: 'deviceId')))
          .thenThrow(const SpotifyApiException('HTTP 404: no active device'));
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[]);

      final ok = await controller.setRepeatMode(RepeatMode.off);

      expect(ok, isFalse);
      expect(controller.status, PlaybackStatus.noDevice);
    });

    test('command failure with a live device → error', () async {
      when(() => api.setRepeat(any(), deviceId: any(named: 'deviceId')))
          .thenThrow(const SpotifyApiException('HTTP 500: boom'));
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[device]);

      final ok = await controller.setRepeatMode(RepeatMode.off);

      expect(ok, isFalse);
      expect(controller.status, PlaybackStatus.error);
      expect(controller.lastError, contains('500'));
    });

    test('a Spotify API failure logs its status text', () async {
      final lines = captureDebugPrint();
      when(() => api.setRepeat(any(), deviceId: any(named: 'deviceId')))
          .thenThrow(const SpotifyApiException('HTTP 500: boom'));
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[device]);

      await controller.setRepeatMode(RepeatMode.off);

      expect(lines, <String>['[playback] error: HTTP 500: boom']);
    });

    test('invalid_grant → authRequired', () async {
      when(() => api.setRepeat(any(), deviceId: any(named: 'deviceId')))
          .thenThrow(const AuthRequiredException());

      final ok = await controller.setRepeatMode(RepeatMode.off);

      expect(ok, isFalse);
      expect(controller.status, PlaybackStatus.authRequired);
    });

    test('429 ladder exhausted → rateLimited', () async {
      when(() => api.setRepeat(any(), deviceId: any(named: 'deviceId')))
          .thenThrow(const RateLimitedException());

      final ok = await controller.setRepeatMode(RepeatMode.off);

      expect(ok, isFalse);
      expect(controller.status, PlaybackStatus.rateLimited);
    });
  });

  group('device_id rule', () {
    test('omitted by default', () async {
      when(() => api.setRepeat(any(), deviceId: any(named: 'deviceId')))
          .thenAnswer((_) async {});

      await controller.setRepeatMode(RepeatMode.off);

      verify(() => api.setRepeat(RepeatMode.off, deviceId: null)).called(1);
    });

    test('forced phone id is passed through', () async {
      controller.forcePhoneDeviceId = 'phone-1';
      when(() => api.setRepeat(any(), deviceId: any(named: 'deviceId')))
          .thenAnswer((_) async {});

      await controller.setRepeatMode(RepeatMode.off);

      verify(() => api.setRepeat(RepeatMode.off, deviceId: 'phone-1')).called(1);
    });
  });

  group('search → play', () {
    test(
      'top hit is fail-closed until the requested-playback owner is composed',
      () async {
        when(() => api.search(any())).thenAnswer(
          (_) async => const SearchResponse(
            tracks: <TrackSummary>[
              TrackSummary(id: 't1', uri: 'spotify:track:t1', name: 'Song'),
            ],
          ),
        );
        when(
          () => api.play(
            uris: any(named: 'uris'),
            deviceId: any(named: 'deviceId'),
          ),
        ).thenAnswer((_) async {});

        final ok = await controller.playQuery('song');

        expect(ok, isFalse);
        verifyNever(
          () => api.play(uris: <String>['spotify:track:t1'], deviceId: null),
        );
      },
    );

    test('no results → error, nothing played', () async {
      when(() => api.search(any()))
          .thenAnswer((_) async => const SearchResponse());

      final ok = await controller.playQuery('nothing');

      expect(ok, isFalse);
      expect(controller.status, PlaybackStatus.unknown);
      verifyNever(
        () => api.play(
          uris: any(named: 'uris'),
          deviceId: any(named: 'deviceId'),
        ),
      );
    });

    test('artist name match → context_uri', () async {
      when(() => api.search(any())).thenAnswer(
        (_) async => const SearchResponse(
          artists: <ArtistSummary>[
            ArtistSummary(
              id: 'a1',
              uri: 'spotify:artist:a1',
              name: 'Test Artist',
            ),
          ],
        ),
      );
      when(
        () => api.play(
          contextUri: any(named: 'contextUri'),
          deviceId: any(named: 'deviceId'),
        ),
      ).thenAnswer((_) async {});

      final ok = await controller.playArtist('test artist');

      expect(ok, isTrue);
      verify(() => api.play(contextUri: 'spotify:artist:a1', deviceId: null))
          .called(1);
    });

    test('album name match → context_uri', () async {
      when(() => api.search(any())).thenAnswer(
        (_) async => const SearchResponse(
          albums: <AlbumSummary>[
            AlbumSummary(
              id: 'al1',
              uri: 'spotify:album:al1',
              name: 'Mock Songs',
            ),
          ],
        ),
      );
      when(
        () => api.play(
          contextUri: any(named: 'contextUri'),
          deviceId: any(named: 'deviceId'),
        ),
      ).thenAnswer((_) async {});

      final ok = await controller.playAlbum('MOCK SONGS');

      expect(ok, isTrue);
      verify(() => api.play(contextUri: 'spotify:album:al1', deviceId: null))
          .called(1);
    });

    test('no name match logs no error detail: the UI detail names what the '
        'user said, the log line does not', () async {
      final lines = captureDebugPrint();
      when(() => api.search(any())).thenAnswer(
        (_) async => const SearchResponse(
          artists: <ArtistSummary>[
            ArtistSummary(id: 'a1', uri: 'spotify:artist:a1', name: 'Other'),
          ],
        ),
      );

      await controller.playArtist('Sanah Szary');

      expect(controller.lastError, 'no matching artist/album for "Sanah Szary"');
      expect(lines, <String>['[playback] error']);
    });

    test('no name match → error, nothing played', () async {
      when(() => api.search(any())).thenAnswer(
        (_) async => const SearchResponse(
          artists: <ArtistSummary>[
            ArtistSummary(id: 'a1', uri: 'spotify:artist:a1', name: 'Other'),
          ],
        ),
      );

      final ok = await controller.playArtist('test artist');

      expect(ok, isFalse);
      expect(controller.status, PlaybackStatus.error);
      verifyNever(
        () => api.play(
          contextUri: any(named: 'contextUri'),
          deviceId: any(named: 'deviceId'),
        ),
      );
    });
  });

  group('volume', () {
    test('an absolute volume is clamped to 0..100', () async {
      when(() => api.setVolume(any(), deviceId: any(named: 'deviceId')))
          .thenAnswer((_) async {});

      await controller.setVolume(130);
      await controller.setVolume(-5);

      verify(() => api.setVolume(100, deviceId: null)).called(1);
      verify(() => api.setVolume(0, deviceId: null)).called(1);
    });
  });

  group('seek (clamped to 0..duration)', () {
    test('seekTo clamps above duration and below zero', () async {
      controller.lastState = snapshot();
      when(() => api.seek(any(), deviceId: any(named: 'deviceId')))
          .thenAnswer((_) async {});

      await controller.seekTo(250000); // beyond duration 200000
      await controller.seekTo(-50);

      verify(() => api.seek(200000, deviceId: null)).called(1);
      verify(() => api.seek(0, deviceId: null)).called(1);
    });

    test('seekBy offsets from the last known progress', () async {
      controller.lastState = snapshot(progress: 1000);
      when(() => api.seek(any(), deviceId: any(named: 'deviceId')))
          .thenAnswer((_) async {});

      await controller.seekBy(const Duration(seconds: 10));

      verify(() => api.seek(11000, deviceId: null)).called(1);
    });
  });

  group('library', () {
    test('like saves the track id (uri or bare id accepted)', () async {
      when(() => api.saveTracks(any())).thenAnswer((_) async {});

      await controller.like('spotify:track:t1');
      await controller.like('t2');

      verify(() => api.saveTracks(<String>['t1'])).called(1);
      verify(() => api.saveTracks(<String>['t2'])).called(1);
    });

    test('unlike removes via the library endpoint', () async {
      when(() => api.removeTracks(any())).thenAnswer((_) async {});

      await controller.unlike('spotify:track:t1');

      verify(() => api.removeTracks(<String>['spotify:track:t1'])).called(1);
    });
  });

  group('Home buttons transfer playback to this phone when none is active', () {
    // A name Spotify lists for the test phone (the device model); the phone's
    // other name is 'Test Phone 5G'.
    const phoneName = 'TEST-MODEL-1';
    const idlePhone = Device(
      id: 'phone-1',
      name: phoneName,
      type: 'Smartphone',
      isActive: false,
      volumePercent: 40,
    );
    const activePhone = Device(
      id: 'phone-1',
      name: phoneName,
      type: 'Smartphone',
      isActive: true,
      volumePercent: 40,
    );
    const speaker = Device(
      id: 'speaker-1',
      name: 'Living room',
      type: 'Speaker',
      isActive: true,
    );
    late PlaybackController home;
    late List<int> systemSteps;

    /// Spotify reports the phone inactive for the first [notYetActive] reads
    /// of the player state after the transfer, then [after].
    void stateAfterTransfer({
      int notYetActive = 0,
      required PlayerSnapshot Function() after,
      required PlayerSnapshot Function() before,
    }) {
      var transferred = false;
      var reads = 0;
      when(() => api.transferPlayback(any())).thenAnswer((_) async {
        transferred = true;
      });
      when(() => api.getPlayerState()).thenAnswer((_) async {
        if (!transferred) return before();
        reads++;
        return reads <= notYetActive
            ? snapshot().copyWith(device: idlePhone)
            : after();
      });
    }

    PlayerSnapshot playing(bool isPlaying) =>
        snapshot(isPlaying: isPlaying).copyWith(device: activePhone);

    setUp(() {
      systemSteps = <int>[];
      home = PlaybackController(
        api: api,
        phoneNames: () async => <String>[phoneName, 'Test Phone 5G'],
        systemVolume: _FakeSystemVolume((delta) async {
          systemSteps.add(delta);
          return 55;
        }),
        sleep: (_) async {},
      );
      when(() => api.transferPlayback(any())).thenAnswer((_) async {});
      when(() => api.play(deviceId: any(named: 'deviceId')))
          .thenAnswer((_) async {});
      when(() => api.pause(deviceId: any(named: 'deviceId')))
          .thenAnswer((_) async {});
      when(() => api.next(deviceId: any(named: 'deviceId')))
          .thenAnswer((_) async {});
      when(() => api.previous(deviceId: any(named: 'deviceId')))
          .thenAnswer((_) async {});
    });

    test('devices listed and none active: one transfer, the wait, then the '
        'action to the phone, then its effect is observed', () async {
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[idlePhone]);
      stateAfterTransfer(
        notYetActive: 2,
        before: () => playing(false),
        after: () => playing(false),
      );
      // The state after the command shows playing.
      when(() => api.play(deviceId: any(named: 'deviceId'))).thenAnswer((_) async {
        when(() => api.getPlayerState()).thenAnswer((_) async => playing(true));
      });

      final outcome = await home.perform(PlaybackAction.resume);

      expect(outcome, isA<PlaybackVerified>());
      expect(home.status, PlaybackStatus.active);
      verifyInOrder(<void Function()>[
        () => api.getDevices(),
        () => api.transferPlayback('phone-1'),
        () => api.getPlayerState(), // not yet active
        () => api.getPlayerState(), // not yet active
        () => api.getPlayerState(), // active
        () => api.play(deviceId: 'phone-1'),
        () => api.getPlayerState(), // observation
      ]);
      verifyNoMoreInteractions(api); // exactly one transfer
    });

    test('a phone Spotify lists under its device name is transferred to, '
        'waited for and then commanded', () async {
      const namedByDevice = Device(
        id: 'phone-1',
        name: 'Test Phone 5G',
        type: 'Smartphone',
        isActive: false,
        volumePercent: 40,
      );
      when(() => api.getDevices())
          .thenAnswer((_) async => <Device>[namedByDevice]);
      stateAfterTransfer(
        notYetActive: 1,
        before: () => playing(false),
        after: () => playing(false),
      );

      await home.perform(PlaybackAction.resume);

      verifyInOrder(<void Function()>[
        () => api.transferPlayback('phone-1'),
        () => api.getPlayerState(),
        () => api.getPlayerState(),
        () => api.play(deviceId: 'phone-1'),
      ]);
    });

    test('each transport button goes through the same transfer and wait',
        () async {
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[idlePhone]);
      stateAfterTransfer(
        notYetActive: 1,
        before: () => playing(true),
        after: () => playing(true),
      );

      await home.perform(PlaybackAction.pause);
      await home.perform(PlaybackAction.skipToNext);
      await home.perform(PlaybackAction.skipToPrevious);

      verify(() => api.pause(deviceId: 'phone-1')).called(1);
      verify(() => api.next(deviceId: 'phone-1')).called(1);
      verify(() => api.previous(deviceId: 'phone-1')).called(1);
      verify(() => api.transferPlayback('phone-1')).called(3);
    });

    test('a phone that never becomes active: nothing is sent, one transfer, '
        'typed result', () async {
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[idlePhone]);
      stateAfterTransfer(
        notYetActive: 1000,
        before: () => playing(false),
        after: () => playing(false),
      );

      final outcome = await home.perform(PlaybackAction.resume);

      expect((outcome as PlaybackUnavailable).reason,
          UnavailableReason.noActiveDevice);
      expect(home.status, PlaybackStatus.noDevice);
      expect(home.lastUnavailableReason, UnavailableReason.noActiveDevice);
      verify(() => api.transferPlayback('phone-1')).called(1);
      verifyNever(() => api.play(deviceId: any(named: 'deviceId')));
    });

    test('a 2xx is never shown as active without the state showing it',
        () async {
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[activePhone]);
      // Spotify accepts the resume and keeps reporting a paused player.
      when(() => api.getPlayerState()).thenAnswer((_) async => playing(false));

      final outcome = await home.perform(PlaybackAction.resume);

      expect(outcome, isA<PlaybackAccepted>());
      expect(home.status, PlaybackStatus.error);
      expect(home.status, isNot(PlaybackStatus.active));
    });

    test('a restriction refusal of a resume while the state shows playing is '
        'verified as already in that state', () async {
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[activePhone]);
      when(() => api.getPlayerState()).thenAnswer((_) async => playing(true));
      when(() => api.play(deviceId: any(named: 'deviceId'))).thenThrow(
        SpotifyApiException(
          'HTTP 403: Player command failed: Restriction violated',
          DioException(
            requestOptions: RequestOptions(),
            response: Response<Map<String, dynamic>>(
              requestOptions: RequestOptions(),
              statusCode: 403,
              data: <String, dynamic>{
                'error': <String, dynamic>{
                  'status': 403,
                  'message': 'Player command failed: Restriction violated',
                  'reason': 'UNKNOWN',
                },
              },
            ),
          ),
          403,
        ),
      );

      final outcome = await home.perform(PlaybackAction.resume);

      expect((outcome as PlaybackVerified).alreadyInState, isTrue);
      expect(home.status, PlaybackStatus.active);
    });

    test('the phone is active with nothing loaded: typed, nothing is started',
        () async {
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[idlePhone]);
      stateAfterTransfer(
        before: () => playing(false),
        after: () => PlayerSnapshot(
          device: activePhone,
          isPlaying: false,
          shuffleState: false,
          repeatState: RepeatMode.off,
        ),
      );

      final outcome = await home.perform(PlaybackAction.skipToNext);

      expect((outcome as PlaybackUnavailable).reason,
          UnavailableReason.nothingToPlay);
      expect(home.lastUnavailableReason, UnavailableReason.nothingToPlay);
      // The phone is active: the chip does not claim "no device".
      expect(home.status, PlaybackStatus.active);
      verifyNever(() => api.next(deviceId: any(named: 'deviceId')));
      verifyNever(() => api.play(deviceId: any(named: 'deviceId')));
    });

    test('another device that is active is never replaced', () async {
      when(() => api.getDevices())
          .thenAnswer((_) async => <Device>[idlePhone, speaker]);
      when(() => api.getPlayerState()).thenAnswer((_) async => playing(true));

      final outcome = await home.perform(PlaybackAction.resume);

      expect(outcome, isA<PlaybackVerified>());
      verifyNever(() => api.transferPlayback(any()));
      verify(() => api.play(deviceId: null)).called(1);
    });

    test('the phone is already active: no transfer', () async {
      when(() => api.getDevices())
          .thenAnswer((_) async => <Device>[activePhone]);
      when(() => api.getPlayerState()).thenAnswer((_) async => playing(true));

      final outcome = await home.perform(PlaybackAction.resume);

      expect(outcome, isA<PlaybackVerified>());
      verifyNever(() => api.transferPlayback(any()));
      verify(() => api.play(deviceId: null)).called(1);
    });

    test('the phone is not listed: typed result, nothing is sent', () async {
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[
            const Device(
              id: 'other-1',
              name: 'Other phone',
              type: 'Smartphone',
              isActive: false,
            ),
          ]);

      final outcome = await home.perform(PlaybackAction.resume);

      expect(outcome, isA<PlaybackUnavailable>());
      expect(home.status, PlaybackStatus.noDevice);
      expect(home.lastUnavailableReason, UnavailableReason.phoneNotListed);
      verifyNever(() => api.transferPlayback(any()));
      verifyNever(() => api.play(deviceId: any(named: 'deviceId')));
    });

    test('an empty device list has nothing to transfer to', () async {
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[]);

      await home.perform(PlaybackAction.pause);

      expect(home.status, PlaybackStatus.noDevice);
      expect(home.lastUnavailableReason, UnavailableReason.noDevice);
      verifyNever(() => api.transferPlayback(any()));
      verifyNever(() => api.pause(deviceId: any(named: 'deviceId')));
    });

    test('a failed transfer is no active device and sends nothing else',
        () async {
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[idlePhone]);
      when(() => api.transferPlayback(any()))
          .thenThrow(const SpotifyApiException('HTTP 404', null, 404));

      await home.perform(PlaybackAction.resume);

      expect(home.status, PlaybackStatus.noDevice);
      expect(home.lastUnavailableReason, UnavailableReason.noActiveDevice);
      verify(() => api.transferPlayback('phone-1')).called(1);
      verifyNever(() => api.play(deviceId: any(named: 'deviceId')));
    });

    test('a second tap while the phone is active does not transfer again',
        () async {
      // Spotify lists the phone inactive until the transfer, active after it.
      var transferred = false;
      when(() => api.transferPlayback(any())).thenAnswer((_) async {
        transferred = true;
      });
      when(() => api.getDevices()).thenAnswer((_) async =>
          <Device>[transferred ? activePhone : idlePhone]);
      when(() => api.getPlayerState()).thenAnswer((_) async => playing(true));
      when(() => api.pause(deviceId: any(named: 'deviceId')))
          .thenAnswer((_) async {
        when(() => api.getPlayerState())
            .thenAnswer((_) async => playing(false));
      });

      await home.perform(PlaybackAction.resume);
      await home.perform(PlaybackAction.pause);

      verify(() => api.transferPlayback('phone-1')).called(1);
      verify(() => api.play(deviceId: 'phone-1')).called(1);
      verify(() => api.pause(deviceId: null)).called(1);
    });

    test('a volume step after a transfer uses the phone entry read once it is '
        'active and sets it on the phone', () async {
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[idlePhone]);
      var level = 70;
      var transferred = false;
      when(() => api.transferPlayback(any())).thenAnswer((_) async {
        transferred = true;
      });
      PlayerSnapshot atLevel() => snapshot().copyWith(
          device: Device(
        id: 'phone-1',
        name: phoneName,
        type: 'Smartphone',
        isActive: true,
        volumePercent: level,
      ));
      when(() => api.getPlayerState()).thenAnswer((_) async =>
          transferred ? atLevel() : snapshot().copyWith(device: idlePhone));
      when(() => api.setVolume(any(), deviceId: any(named: 'deviceId')))
          .thenAnswer((invocation) async {
        level = invocation.positionalArguments.first as int;
      });

      final outcome = await home.perform(PlaybackAction.volumeUp);

      // 70 (the phone's entry after the wait) + the step; the device list had 40.
      verify(() => api.setVolume(70 + AppConfig.volumeStep,
          deviceId: 'phone-1')).called(1);
      expect((outcome as PlaybackVerified).volume?.percent,
          70 + AppConfig.volumeStep);
      verify(() => api.transferPlayback('phone-1')).called(1);
      expect(systemSteps, isEmpty);
    });

    test('a volume that Spotify refuses on this phone steps the music stream '
        'and shows the level read back', () async {
      when(() => api.getDevices())
          .thenAnswer((_) async => <Device>[activePhone]);
      when(() => api.getPlayerState()).thenAnswer((_) async => snapshot()
          .copyWith(
              device: const Device(
        id: 'phone-1',
        name: phoneName,
        type: 'Smartphone',
        isActive: true,
        volumePercent: 40,
        supportsVolume: false,
      )));

      final outcome = await home.perform(PlaybackAction.volumeDown);

      verifyNever(() => api.setVolume(any(), deviceId: any(named: 'deviceId')));
      expect(systemSteps, <int>[-AppConfig.volumeStep]);
      final verified = outcome as PlaybackVerified;
      expect(verified.volume?.percent, 55);
      expect(verified.volume?.system, isTrue);
      expect(home.status, PlaybackStatus.active);
    });

    test('a library command addresses no device and lists none', () async {
      when(() => api.saveTracks(any())).thenAnswer((_) async {});

      final ok = await home.like('spotify:track:t1');

      expect(ok, isTrue);
      verifyNever(() => api.getDevices());
      verifyNever(() => api.transferPlayback(any()));
    });

    test('a forced phone is addressed and never transferred to', () async {
      home.forcePhoneDeviceId = 'phone-1';
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[idlePhone]);
      when(() => api.getPlayerState()).thenAnswer((_) async => playing(true));

      final outcome = await home.perform(PlaybackAction.resume);

      expect(outcome, isA<PlaybackVerified>());
      verifyNever(() => api.transferPlayback(any()));
      verify(() => api.play(deviceId: 'phone-1')).called(1);
    });

    test('another direct command waits for the transfer like the actions do',
        () async {
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[idlePhone]);
      stateAfterTransfer(
        notYetActive: 2,
        before: () => playing(false),
        after: () => playing(false),
      );
      when(() => api.setRepeat(any(), deviceId: any(named: 'deviceId')))
          .thenAnswer((_) async {});

      final ok = await home.setRepeatMode(RepeatMode.track);

      expect(ok, isTrue);
      verifyInOrder(<void Function()>[
        () => api.transferPlayback('phone-1'),
        () => api.getPlayerState(),
        () => api.getPlayerState(),
        () => api.getPlayerState(),
        () => api.setRepeat(RepeatMode.track, deviceId: 'phone-1'),
      ]);
    });
  });

  group('in-flight signal (auto-skip guard)', () {
    test('commandInFlight is true exactly while a command executes', () async {
      final gate = Completer<void>();
      var calls = 0;
      when(() => api.setRepeat(any(), deviceId: any(named: 'deviceId'))).thenAnswer((_) {
        calls++;
        return gate.future;
      });

      expect(controller.commandInFlight, isFalse);
      final pending = controller.setRepeatMode(RepeatMode.off);
      expect(controller.commandInFlight, isTrue,
          reason: 'the request is still executing');

      gate.complete();
      expect(await pending, isTrue);
      expect(controller.commandInFlight, isFalse);
      expect(calls, 1);
    });

    test('a FAILING command also releases the flag', () async {
      when(() => api.setRepeat(any(), deviceId: any(named: 'deviceId')))
          .thenThrow(const SpotifyApiException('boom'));
      // _run verifies devices on a failed command — keep it alive.
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[device]);

      final pending = controller.setRepeatMode(RepeatMode.off);
      expect(controller.commandInFlight, isTrue,
          reason: 'failure handling still counts as in flight');
      expect(await pending, isFalse);

      expect(controller.commandInFlight, isFalse);
    });
  });

  group('typed actions', () {
    late PlaybackController voiceController;

    setUp(() {
      voiceController = PlaybackController(
        api: api,
        actions: PlaybackActionRunner(
          api: api,
          forcedDeviceId: () => voiceController.forcePhoneDeviceId,
          sleep: (_) async {},
        ),
      );
    });

    test('a verified pause leaves the controller active and not in flight',
        () async {
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[device]);
      when(() => api.pause(deviceId: any(named: 'deviceId')))
          .thenAnswer((_) async {});
      when(() => api.getPlayerState())
          .thenAnswer((_) async => snapshot(isPlaying: false));

      final outcome = await voiceController.perform(PlaybackAction.pause);

      expect(outcome, isA<PlaybackVerified>());
      expect(voiceController.status, PlaybackStatus.active);
      expect(voiceController.commandInFlight, isFalse);
    });

    test('the action counts as a command in flight while it runs', () async {
      final gate = Completer<List<Device>>();
      when(() => api.getDevices()).thenAnswer((_) => gate.future);

      final pending = voiceController.perform(PlaybackAction.pause);
      expect(voiceController.commandInFlight, isTrue);

      gate.complete(<Device>[]);
      await pending;
      expect(voiceController.commandInFlight, isFalse);
    });

    test('no device mirrors noDevice and sends no command', () async {
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[]);

      final outcome = await voiceController.perform(PlaybackAction.skipToNext);

      expect(outcome, isA<PlaybackUnavailable>());
      expect(voiceController.status, PlaybackStatus.noDevice);
      verifyNever(() => api.next(deviceId: any(named: 'deviceId')));
    });

    test('a rate limit and a dead session mirror their status', () async {
      when(() => api.getDevices()).thenThrow(const RateLimitedException());
      await voiceController.perform(PlaybackAction.pause);
      expect(voiceController.status, PlaybackStatus.rateLimited);

      when(() => api.getDevices()).thenThrow(const AuthRequiredException());
      await voiceController.perform(PlaybackAction.pause);
      expect(voiceController.status, PlaybackStatus.authRequired);
    });

    group('previous refused on the first track of a context', () {
      const refusal = SpotifyApiException('HTTP 403', null, 403);

      setUp(() {
        when(() => api.getDevices()).thenAnswer((_) async => <Device>[device]);
        when(() => api.previous(deviceId: any(named: 'deviceId')))
            .thenThrow(refusal);
      });

      test('restarts the track: seek to 0 on the same device, verified by '
          'the position reset, status active', () async {
        voiceController.forcePhoneDeviceId = 'phone-1';
        var seeked = false;
        when(() => api.getPlayerState()).thenAnswer(
            (_) async => snapshot(progress: seeked ? 300 : 90000));
        when(() => api.seek(any(), deviceId: any(named: 'deviceId')))
            .thenAnswer((_) async => seeked = true);

        final outcome =
            await voiceController.perform(PlaybackAction.skipToPrevious);

        expect(outcome, isA<PlaybackVerified>());
        expect(voiceController.status, PlaybackStatus.active);
        verify(() => api.seek(0, deviceId: 'phone-1')).called(1);
      });

      test('a refused seek logs the status and sets the error status',
          () async {
        final logged = <String>[];
        final original = debugPrint;
        debugPrint = (message, {wrapWidth}) => logged.add(message ?? '');
        addTearDown(() => debugPrint = original);
        when(() => api.getPlayerState())
            .thenAnswer((_) async => snapshot(progress: 90000));
        when(() => api.seek(any(), deviceId: any(named: 'deviceId')))
            .thenThrow(refusal);

        final outcome =
            await voiceController.perform(PlaybackAction.skipToPrevious);

        expect(outcome, isA<PlaybackAccessDenied>());
        expect(voiceController.status, PlaybackStatus.error);
        expect(logged, contains(
            '[playback] error: playback action rejected: skipToPrevious '
            '(status 403)'));
      });
    });

    test('the forced phone id set later is used by the next action', () async {
      voiceController.forcePhoneDeviceId = 'phone-1';
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[device]);
      when(() => api.pause(deviceId: 'phone-1')).thenAnswer((_) async {});
      when(() => api.getPlayerState())
          .thenAnswer((_) async => snapshot(isPlaying: false));

      final outcome = await voiceController.perform(PlaybackAction.pause);

      expect(outcome, isA<PlaybackVerified>());
      verify(() => api.pause(deviceId: 'phone-1')).called(1);
    });
  });

  group('typed start', () {
    late PlaybackController voiceController;

    setUp(() {
      voiceController = PlaybackController(
        api: api,
        starter: PlaybackStarter(
          api: api,
          forcedDeviceId: () => voiceController.forcePhoneDeviceId,
          sleep: (_) async {},
        ),
      );
    });

    PlayerSnapshot playingTrack(String uri) => PlayerSnapshot(
          device: device,
          isPlaying: true,
          shuffleState: false,
          repeatState: RepeatMode.off,
          track: TrackSummary(id: 'w', uri: uri, name: 'Wanted'),
        );

    test('a verified start leaves the controller active and not in flight',
        () async {
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[device]);
      when(() => api.play(
            uris: any(named: 'uris'),
            contextUri: any(named: 'contextUri'),
            deviceId: any(named: 'deviceId'),
          )).thenAnswer((_) async {});
      when(() => api.getPlayerState())
          .thenAnswer((_) async => playingTrack('spotify:track:w'));

      final outcome =
          await voiceController.start(const StartTrack('spotify:track:w'));

      expect(outcome, isA<StartVerified>());
      expect(voiceController.status, PlaybackStatus.active);
      expect(voiceController.commandInFlight, isFalse);
    });

    test('no device mirrors noDevice and sends no start', () async {
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[]);

      final outcome = await voiceController
          .start(const StartContext('spotify:artist:a'));

      expect(outcome, isA<StartUnavailable>());
      expect(voiceController.status, PlaybackStatus.noDevice);
      verifyNever(() => api.play(
            uris: any(named: 'uris'),
            contextUri: any(named: 'contextUri'),
            deviceId: any(named: 'deviceId'),
          ));
    });

    test('a rate limit and a dead session mirror their status', () async {
      when(() => api.getDevices()).thenThrow(const RateLimitedException());
      await voiceController.start(const StartTrack('spotify:track:w'));
      expect(voiceController.status, PlaybackStatus.rateLimited);

      when(() => api.getDevices()).thenThrow(const AuthRequiredException());
      await voiceController.start(const StartTrack('spotify:track:w'));
      expect(voiceController.status, PlaybackStatus.authRequired);
    });
  });
}
