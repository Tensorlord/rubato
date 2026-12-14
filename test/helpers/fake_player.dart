import 'package:dio/dio.dart';

import 'fake_dio_adapter.dart';

/// A scripted Spotify player behind the fake HTTP adapter. Every request is
/// recorded; the state a read returns is whatever the test set at that time,
/// so a test can make the state change only after a number of reads.
class FakePlayer {
  FakePlayer() {
    adapter = FakeDioAdapter(_handle);
  }

  late final FakeDioAdapter adapter;

  List<Map<String, Object?>> devices = <Map<String, Object?>>[device()];

  /// Response to the transfer (`PUT /me/player`), by status. 204 = accepted,
  /// and the devices named in the body become the active ones.
  int transferStatus = 204;

  /// Response to the transport command, by status. 204 = accepted.
  int commandStatus = 204;

  /// Per-path override of [commandStatus] (the request path, for example
  /// `/v1/me/player/seek`), for a command that fails after another worked.
  final Map<String, int> commandStatusByPath = <String, int>{};
  Object? commandFailure;

  /// Error body of a rejected command, as Spotify words it.
  String commandMessage = 'x';
  String? commandReason;

  /// Playback state served by `GET /me/player`; null serves 204.
  Map<String, Object?>? state = playerState(playing: true, track: track('a'));

  /// Called when a command is accepted: applies its effect to [state].
  void Function(String method, String path)? onAccepted;

  /// Reads of `GET /me/player` answered with this status instead of the state.
  int? stateReadStatus;

  /// After an accepted transfer, this many reads of `GET /me/player` still
  /// show the phone inactive (or no state at all with [notYetActiveIs204]),
  /// as Spotify does for about 3 s.
  int notYetActiveReads = 0;
  bool notYetActiveIs204 = false;
  int _notYetLeft = 0;

  /// After an accepted command, this many reads still serve the old state.
  int lagReads = 0;
  Map<String, Object?>? _stale;
  int _staleLeft = 0;

  final List<String> log = <String>[];

  /// Query parameters of every seek request.
  final List<Map<String, dynamic>> seekQueries = <Map<String, dynamic>>[];
  int get stateReads => log.where((l) => l == 'GET /v1/me/player').length;
  int get deviceReads =>
      log.where((l) => l == 'GET /v1/me/player/devices').length;
  int get transfers => log.where((l) => l == 'PUT /v1/me/player').length;
  List<String> get commands =>
      log.where((l) => !l.startsWith('GET')).toList(growable: false);

  Future<ResponseBody> _handle(RequestOptions options) async {
    final entry = '${options.method} ${options.uri.path}';
    log.add(entry);
    if (options.uri.path == '/v1/me/player/seek') {
      seekQueries.add(options.uri.queryParameters);
    }
    final path = options.uri.path;
    if (path == '/v1/me/player/devices') {
      return FakeDioAdapter.json(200, <String, dynamic>{'devices': devices});
    }
    if (path == '/v1/me/player' && options.method == 'GET') {
      if (stateReadStatus != null) {
        return FakeDioAdapter.json(stateReadStatus!, <String, dynamic>{});
      }
      if (_notYetLeft > 0) {
        _notYetLeft--;
        if (notYetActiveIs204 || state == null) {
          return FakeDioAdapter.empty(204);
        }
        return FakeDioAdapter.json(200, <String, Object?>{
          ...state!,
          'device': device(active: false),
        });
      }
      final current = _staleLeft > 0 ? _stale : state;
      if (_staleLeft > 0) _staleLeft--;
      return current == null
          ? FakeDioAdapter.empty(204)
          : FakeDioAdapter.json(200, current);
    }
    if (path == '/v1/me/player' && options.method == 'PUT') {
      if (transferStatus != 204) {
        return FakeDioAdapter.json(transferStatus, <String, dynamic>{
          'error': <String, dynamic>{'status': transferStatus, 'message': 'x'},
        });
      }
      final body = options.data as Map<String, dynamic>;
      final ids = (body['device_ids'] as List<dynamic>).cast<String>();
      devices = <Map<String, Object?>>[
        for (final d in devices) <String, Object?>{...d, 'is_active': ids.contains(d['id'])},
      ];
      _notYetLeft = notYetActiveReads;
      return FakeDioAdapter.empty(204);
    }
    if (commandFailure != null) throw commandFailure!;
    final status = commandStatusByPath[path] ?? commandStatus;
    if (status != 204) {
      return FakeDioAdapter.json(status, <String, dynamic>{
        'error': <String, dynamic>{
          'status': status,
          'message': commandMessage,
          if (commandReason != null) 'reason': commandReason,
        },
      });
    }
    _stale = state;
    _staleLeft = lagReads;
    onAccepted?.call(options.method, path);
    return FakeDioAdapter.empty(204);
  }

  static Map<String, Object?> device({
    String id = 'phone-1',
    String name = 'Phone',
    String type = 'Smartphone',
    bool active = true,
    bool restricted = false,
    int volume = 50,
    bool? supportsVolume,
  }) =>
      <String, Object?>{
        'id': id,
        'name': name,
        'type': type,
        'is_active': active,
        'is_restricted': restricted,
        'volume_percent': volume,
        'supports_volume': ?supportsVolume,
      };

  static Map<String, Object?> track(String id, {String name = 'Song'}) =>
      <String, Object?>{
        'type': 'track',
        'id': id,
        'uri': 'spotify:track:$id',
        'name': name,
        'artists': <Map<String, Object?>>[
          <String, Object?>{'id': 'ar', 'uri': 'spotify:artist:ar', 'name': 'Band'},
        ],
        'duration_ms': 200000,
      };

  static Map<String, Object?> playerState({
    required bool playing,
    required Map<String, Object?>? track,
    int progressMs = 1000,
    Map<String, Object?>? device,
  }) =>
      <String, Object?>{
        'device': device ?? FakePlayer.device(),
        'is_playing': playing,
        'progress_ms': progressMs,
        'shuffle_state': false,
        'repeat_state': 'off',
        'item': track,
      };
}
