import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/spotify/models.dart';

void main() {
  group('TrackSummary.fromJson', () {
    test('parses the wire shape with artists', () {
      final track = TrackSummary.fromJson(<String, dynamic>{
        'id': 't1',
        'uri': 'spotify:track:t1',
        'name': 'Test Track One',
        'duration_ms': 180000,
        'artists': <Map<String, dynamic>>[
          <String, dynamic>{
            'id': 'a1',
            'uri': 'spotify:artist:a1',
            'name': 'Test Artist',
          },
        ],
        'type': 'track',
      });
      expect(track.id, 't1');
      expect(track.uri, 'spotify:track:t1');
      expect(track.name, 'Test Track One');
      expect(track.durationMs, 180000);
      expect(track.artists.single.name, 'Test Artist');
    });

    test('missing optional fields degrade to safe defaults', () {
      final track = TrackSummary.fromJson(const <String, dynamic>{});
      expect(track.id, '');
      expect(track.name, '');
      expect(track.artists, isEmpty);
      expect(track.durationMs, isNull);
      expect(track.albumArtUrl, isNull);
    });

    test('album art: first url wins — API ships album.images '
        'largest-first', () {
      // Small image listed FIRST so any max-by-size reimplementation must
      // consciously update this contract-pinning assertion.
      final track = TrackSummary.fromJson(<String, dynamic>{
        'name': 'With Art',
        'album': <String, dynamic>{
          'images': <Map<String, dynamic>>[
            <String, dynamic>{
              'width': 64,
              'height': 64,
              'url': 'https://img/small.jpg',
            },
            <String, dynamic>{
              'width': 640,
              'height': 640,
              'url': 'https://img/large.jpg',
            },
          ],
        },
      });
      expect(track.albumArtUrl, 'https://img/small.jpg');
    });

    test('album art tolerates missing/empty/odd shapes', () {
      expect(TrackSummary.fromJson(<String, dynamic>{}).albumArtUrl, isNull);
      expect(
        TrackSummary.fromJson(<String, dynamic>{
          'album': <String, dynamic>{'images': <dynamic>[]},
        }).albumArtUrl,
        isNull,
      );
      expect(
        TrackSummary.fromJson(<String, dynamic>{
          'album': <String, dynamic>{
            'images': <Map<String, dynamic>>[
              <String, dynamic>{'width': 300}, // no url
            ],
          },
        }).albumArtUrl,
        isNull,
      );
      expect(
        TrackSummary.fromJson(<String, dynamic>{'album': 'not-a-map'})
            .albumArtUrl,
        isNull,
      );
    });
  });

  group('Device.fromJson', () {
    test('parses the wire shape', () {
      final device = Device.fromJson(<String, dynamic>{
        'id': 'mock-phone',
        'name': 'Mock Phone',
        'type': 'Smartphone',
        'is_active': true,
        'volume_percent': 70,
      });
      expect(device.id, 'mock-phone');
      expect(device.name, 'Mock Phone');
      expect(device.isActive, isTrue);
      expect(device.volumePercent, 70);
    });

    test('id may be null (web player)', () {
      final device = Device.fromJson(<String, dynamic>{
        'name': 'Web Player',
        'is_active': false,
      });
      expect(device.id, isNull);
      expect(device.isActive, isFalse);
    });

    test('is_restricted is read and defaults to a controllable device', () {
      final restricted = Device.fromJson(<String, dynamic>{
        'name': 'Speaker',
        'is_active': true,
        'is_restricted': true,
      });
      final plain = Device.fromJson(<String, dynamic>{'name': 'Phone'});
      expect(restricted.isRestricted, isTrue);
      expect(plain.isRestricted, isFalse);
    });

    test('supports_volume is read; absent is unknown, not false', () {
      final no = Device.fromJson(<String, dynamic>{
        'name': 'Phone',
        'supports_volume': false,
      });
      final yes = Device.fromJson(<String, dynamic>{
        'name': 'Phone',
        'supports_volume': true,
      });
      final absent = Device.fromJson(<String, dynamic>{'name': 'Phone'});
      expect(no.supportsVolume, isFalse);
      expect(yes.supportsVolume, isTrue);
      expect(absent.supportsVolume, isNull);
    });
  });

  group('PlayerSnapshot.fromJson', () {
    test('parses device, toggles and track item', () {
      final snapshot = PlayerSnapshot.fromJson(<String, dynamic>{
        'device': <String, dynamic>{
          'id': 'd1',
          'name': 'Phone',
          'is_active': true,
          'volume_percent': 42,
        },
        'is_playing': true,
        'progress_ms': 9000,
        'shuffle_state': true,
        'repeat_state': 'track',
        'item': <String, dynamic>{
          'id': 't1',
          'uri': 'spotify:track:t1',
          'name': 'Song',
          'type': 'track',
        },
      });
      expect(snapshot.device?.volumePercent, 42);
      expect(snapshot.isPlaying, isTrue);
      expect(snapshot.progressMs, 9000);
      expect(snapshot.shuffleState, isTrue);
      expect(snapshot.repeatState, RepeatMode.track);
      expect(snapshot.track?.name, 'Song');
    });

    test('the playing context is its URI, absent when there is none', () {
      final inContext = PlayerSnapshot.fromJson(<String, dynamic>{
        'is_playing': true,
        'context': <String, dynamic>{
          'type': 'artist',
          'uri': 'spotify:artist:a1',
        },
      });
      final alone = PlayerSnapshot.fromJson(<String, dynamic>{
        'is_playing': true,
        'context': null,
      });
      expect(inContext.contextUri, 'spotify:artist:a1');
      expect(alone.contextUri, isNull);
    });

    test('episode items retain their typed playback snapshot', () {
      final snapshot = PlayerSnapshot.fromJson(<String, dynamic>{
        'is_playing': true,
        'item': <String, dynamic>{
          'id': 'e1',
          'uri': 'spotify:episode:e1',
          'type': 'episode',
        },
      });
      expect(snapshot.track, isNull);
      expect(snapshot.item?.kind, PlaybackItemKind.episode);
      expect(snapshot.item?.uri, 'spotify:episode:e1');
      // An episode is still something loaded to resume or skip.
      expect(snapshot.hasItem, isTrue);
    });

    test('hasItem tells a loaded item from an empty player', () {
      final loaded = PlayerSnapshot.fromJson(<String, dynamic>{
        'item': <String, dynamic>{'id': 't1', 'uri': 'spotify:track:t1', 'type': 'track'},
      });
      final empty = PlayerSnapshot.fromJson(<String, dynamic>{
        'is_playing': false,
        'item': null,
      });
      expect(loaded.hasItem, isTrue);
      expect(empty.hasItem, isFalse);
    });

    test('repeat wire values map off/track/context', () {
      expect(RepeatMode.fromWire('track'), RepeatMode.track);
      expect(RepeatMode.fromWire('context'), RepeatMode.context);
      expect(RepeatMode.fromWire('off'), RepeatMode.off);
      expect(RepeatMode.fromWire('garbage'), RepeatMode.off);
    });
  });

  group('CurrentlyPlaying.fromJson', () {
    test('parses item + flags', () {
      final current = CurrentlyPlaying.fromJson(<String, dynamic>{
        'is_playing': false,
        'progress_ms': 0,
        'item': <String, dynamic>{
          'id': 't2',
          'uri': 'spotify:track:t2',
          'name': 'Two',
          'type': 'track',
        },
      });
      expect(current.track?.id, 't2');
      expect(current.isPlaying, isFalse);
      expect(current.progressMs, 0);
    });

    test('non-track item yields a null track', () {
      final current = CurrentlyPlaying.fromJson(<String, dynamic>{
        'is_playing': true,
        'item': <String, dynamic>{'type': 'ad'},
      });
      expect(current.track, isNull);
    });
  });

  group('SearchResponse.fromJson', () {
    test('parses all three sections', () {
      final result = SearchResponse.fromJson(<String, dynamic>{
        'tracks': <String, dynamic>{
          'items': <Map<String, dynamic>>[
            <String, dynamic>{
              'id': 't1',
              'uri': 'spotify:track:t1',
              'name': 'One',
              'type': 'track',
            },
          ],
        },
        'artists': <String, dynamic>{
          'items': <Map<String, dynamic>>[
            <String, dynamic>{
              'id': 'a1',
              'uri': 'spotify:artist:a1',
              'name': 'Artist',
            },
          ],
        },
        'albums': <String, dynamic>{
          'items': <Map<String, dynamic>>[
            <String, dynamic>{
              'id': 'al1',
              'uri': 'spotify:album:al1',
              'name': 'Album',
            },
          ],
        },
      });
      expect(result.tracks.single.uri, 'spotify:track:t1');
      expect(result.artists.single.name, 'Artist');
      expect(result.albums.single.name, 'Album');
    });

    test('parses playlists with their owner and skips null entries', () {
      final result = SearchResponse.fromJson(<String, dynamic>{
        'playlists': <String, dynamic>{
          'items': <Object?>[
            null,
            <String, dynamic>{
              'id': 'p1',
              'uri': 'spotify:playlist:p1',
              'name': 'Chill',
              'owner': <String, dynamic>{'display_name': 'Ola'},
            },
            <String, dynamic>{
              'id': 'p2',
              'uri': 'spotify:playlist:p2',
              'name': 'No owner',
            },
          ],
        },
      });
      expect(result.playlists.map((p) => p.name), <String>['Chill', 'No owner']);
      expect(result.playlists.first.ownerName, 'Ola');
      expect(result.playlists.last.ownerName, isNull);
    });

    test('album artists are parsed', () {
      final result = SearchResponse.fromJson(<String, dynamic>{
        'albums': <String, dynamic>{
          'items': <Map<String, dynamic>>[
            <String, dynamic>{
              'id': 'al1',
              'uri': 'spotify:album:al1',
              'name': 'Album',
              'artists': <Map<String, dynamic>>[
                <String, dynamic>{'id': 'a1', 'uri': 'spotify:artist:a1', 'name': 'Band'},
              ],
            },
          ],
        },
      });
      expect(result.albums.single.artists.single.name, 'Band');
    });

    test('missing sections degrade to empty lists', () {
      final result = SearchResponse.fromJson(const <String, dynamic>{});
      expect(result.tracks, isEmpty);
      expect(result.artists, isEmpty);
      expect(result.albums, isEmpty);
      expect(result.playlists, isEmpty);
    });
  });
  group('library pages', () {
    test('a liked-tracks page drops entries without a track and reads next',
        () {
      final page = SavedTracksPage.fromJson(<String, dynamic>{
        'items': <dynamic>[
          <String, dynamic>{
            'track': <String, dynamic>{
              'id': 't1',
              'uri': 'spotify:track:t1',
              'name': 'Szklanki',
              'artists': <Map<String, dynamic>>[
                <String, dynamic>{'id': 'a1', 'name': 'Dawid Podsiadło'},
              ],
            },
          },
          <String, dynamic>{'track': null},
          'not an object',
        ],
        'next': 'https://api.spotify.com/v1/me/tracks?offset=50',
      });

      expect(page.tracks.single.name, 'Szklanki');
      expect(page.tracks.single.artists.single.name, 'Dawid Podsiadło');
      expect(page.hasNext, isTrue);
    });

    test('the last liked-tracks page has no next', () {
      final page = SavedTracksPage.fromJson(<String, dynamic>{
        'items': <dynamic>[],
        'next': null,
      });

      expect(page.tracks, isEmpty);
      expect(page.hasNext, isFalse);
    });

    test('a followed-artists page reads the cursor and keeps only artists', () {
      final page = FollowedArtistsPage.fromJson(<String, dynamic>{
        'artists': <String, dynamic>{
          'items': <dynamic>[
            <String, dynamic>{'id': 'f1', 'name': 'Pezet'},
            42,
          ],
          'cursors': <String, dynamic>{'after': 'f1'},
        },
      });

      expect(page.artists.map((a) => a.name), <String>['Pezet']);
      expect(page.after, 'f1');
    });

    test('a followed-artists page without cursors or section is empty', () {
      expect(
        FollowedArtistsPage.fromJson(<String, dynamic>{
          'artists': <String, dynamic>{'items': <dynamic>[]},
        }).after,
        isNull,
      );
      expect(
        FollowedArtistsPage.fromJson(const <String, dynamic>{}).artists,
        isEmpty,
      );
    });

    test('top artists read the items list', () {
      expect(
        topArtistsFromJson(<String, dynamic>{
          'items': <dynamic>[
            <String, dynamic>{'id': 'x1', 'name': 'Mata'},
          ],
        }).single.name,
        'Mata',
      );
      expect(topArtistsFromJson(const <String, dynamic>{}), isEmpty);
    });
  });
}
