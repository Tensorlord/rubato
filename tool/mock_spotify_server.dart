// Shelf-based mock of the Spotify Web API surface this app consumes.
//
// Implements every endpoint the app calls, plus 429/
// Retry-After simulation and soak mode (100-command burst). The integration
// tests start it in-process (MockSpotifyServer.start); the CLI serves it
// standalone for emulator runs (`--dart-define=API_BASE_URL`).
//
// Usage:
//   dart run tool/mock_spotify_server.dart
//       [--port 8080] [--no-device] [--rate-limit-after N]
//       [--retry-after S] [--rate-limit-window W] [--soak N]
//
// Flags:
//   --no-device          simulate "Spotify closed": devices == [], player
//                        endpoints return 404, currently-playing 204.
//   --rate-limit-after N requests #N..N+W-1 return 429 with `Retry-After`
//                        (W default: 0 = unlimited once the threshold hits;
//                        soak mode defaults it to 20).
//   --soak N             after serving, run a burst of N commands against
//                        the mock through dart:io (honours Retry-After,
//                        bounded by the same 6-retry ladder) and exit
//                        0/1.
//
// Library removal: by default the deprecated `DELETE /v1/me/tracks` returns
// 404 so the client's fallback path to it is exercised end-to-end; in
// `legacyLibraryOnly` mode it works instead (pre-migration account).

import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:shelf/shelf.dart';
import 'package:shelf/shelf_io.dart' as shelf_io;

/// Static search catalog — fixture data for the mock, not production code.
/// Non-const on purpose: entries reference [_catalogArtists] via sublist.
final List<Map<String, dynamic>> _catalogArtists = <Map<String, dynamic>>[
  <String, dynamic>{
    'id': 'a1',
    'uri': 'spotify:artist:a1',
    'name': 'Test Artist',
  },
  <String, dynamic>{
    'id': 'a2',
    'uri': 'spotify:artist:a2',
    'name': 'The Mockers',
  },
  <String, dynamic>{
    'id': 'a3',
    'uri': 'spotify:artist:a3',
    'name': 'Fake Beats',
  },
];

final List<Map<String, dynamic>> _catalogAlbums = <Map<String, dynamic>>[
  <String, dynamic>{
    'id': 'al1',
    'uri': 'spotify:album:al1',
    'name': 'Test Album One',
  },
  <String, dynamic>{
    'id': 'al2',
    'uri': 'spotify:album:al2',
    'name': 'Mock Songs',
  },
];

final List<Map<String, dynamic>> _catalogTracks = <Map<String, dynamic>>[
  <String, dynamic>{
    'id': 't1',
    'uri': 'spotify:track:t1',
    'name': 'Test Track One',
    'artists': _catalogArtists.sublist(0, 1),
    'album': 'al1',
    'duration_ms': 180000,
    'type': 'track',
  },
  <String, dynamic>{
    'id': 't2',
    'uri': 'spotify:track:t2',
    'name': 'Test Track Two',
    'artists': _catalogArtists.sublist(0, 1),
    'album': 'al1',
    'duration_ms': 200000,
    'type': 'track',
  },
  <String, dynamic>{
    'id': 't3',
    'uri': 'spotify:track:t3',
    'name': 'Mocker Anthem',
    'artists': _catalogArtists.sublist(1, 2),
    'album': 'al2',
    'duration_ms': 150000,
    'type': 'track',
  },
  <String, dynamic>{
    'id': 't4',
    'uri': 'spotify:track:t4',
    'name': 'Fake It Till You Make It',
    'artists': _catalogArtists.sublist(2, 3),
    'album': 'al2',
    'duration_ms': 240000,
    'type': 'track',
  },
];

/// Thrown by routing helpers to short-circuit with a canned response.
class _HttpError implements Exception {
  const _HttpError(this.response);
  final Response response;
}

/// A manually advanced monotonic clock for deterministic playback tests.
///
/// The server only samples this clock while handling requests or when a test
/// calls [MockSpotifyServer.advancePlayback].  It never starts a timer.
class MockPlaybackClock {
  MockPlaybackClock({Duration initialTime = Duration.zero})
    : _now = initialTime;

  Duration _now;
  Duration get now => _now;

  void advance(Duration elapsed) {
    if (elapsed.isNegative) throw ArgumentError.value(elapsed, 'elapsed');
    _now += elapsed;
  }
}

/// Fixture-selected transport outcomes.  The schedule is deliberately a test
/// seam: it models the response independently from whether a mutation landed.
enum MockResponseOutcome {
  success,
  rejected,
  unauthorized,
  rateLimited,
  serverError,
  disconnect,
}

class MockResponseSchedule {
  const MockResponseSchedule({
    required this.endpoint,
    required this.outcome,
    this.delay = Duration.zero,
    this.retryAfterSeconds,
    this.expectedAuthorization,
    this.applyMutationBeforeResponse = false,
    this.responseStatus,
    this.responsePayload,
    this.externalTransition,
  });

  /// A method and v1-stripped path, for example `POST /me/player/queue`.
  final String endpoint;
  final MockResponseOutcome outcome;
  final Duration delay;
  final int? retryAfterSeconds;

  /// Fixture-only bearer-header oracle. It proves refresh/retry ordering on
  /// the real Dio stack without exposing credentials.
  final String? expectedAuthorization;

  /// Lets a fixture represent an acknowledgement lost or delayed after the
  /// provider already applied a command.
  final bool applyMutationBeforeResponse;

  /// Fixture payload/status which replaces the ordinary endpoint response.
  final int? responseStatus;
  final Map<String, dynamic>? responsePayload;

  /// A state change that happens outside the requesting client before it
  /// observes this scheduled response.
  final MockPlayerTransition? externalTransition;
}

class MockPlayerTransition {
  const MockPlayerTransition({required this.uri, required this.isPlaying});

  final String uri;
  final bool isPlaying;
}

/// A named, sanitized configuration for one mock-server run.
///
/// The CLI and real-HTTP tests share this decoder, so fixture semantics do not
/// live in test-only Dart values.
class MockServerFixture {
  const MockServerFixture({
    required this.name,
    this.address,
    this.port,
    this.noDevice = false,
    this.legacyLibraryOnly = false,
    this.rateLimitAfter = 0,
    this.retryAfterSeconds = 1,
    this.rateLimitWindow = 0,
    this.responseSchedule = const <MockResponseSchedule>[],
  });

  final String name;
  final String? address;
  final int? port;
  final bool noDevice;
  final bool legacyLibraryOnly;
  final int rateLimitAfter;
  final int retryAfterSeconds;
  final int rateLimitWindow;
  final List<MockResponseSchedule> responseSchedule;

  static Future<MockServerFixture> load(
    String path, {
    String? scheduleName,
  }) async {
    final document = jsonDecode(await File(path).readAsString());
    if (document is! Map<String, dynamic>) {
      throw FormatException('Mock fixture must be a JSON object: $path');
    }
    final schedules = document['schedules'];
    if (schedules is! Map<String, dynamic>) {
      throw FormatException('Mock fixture requires named schedules: $path');
    }
    final selectedName = scheduleName ?? document['selected_schedule'];
    if (selectedName is! String || selectedName.isEmpty) {
      throw FormatException('Mock fixture requires selected_schedule: $path');
    }
    final selected = schedules[selectedName];
    if (selected is! Map<String, dynamic>) {
      throw FormatException('Unknown mock fixture schedule: $selectedName');
    }
    return _fromJson(selectedName, selected);
  }

  static MockServerFixture _fromJson(String name, Map<String, dynamic> json) {
    T field<T>(String key, T fallback) {
      final value = json[key];
      if (value == null) return fallback;
      if (value is! T) throw FormatException('Fixture $name has invalid $key');
      return value;
    }

    final rawResponses = field<List<dynamic>>('responses', <dynamic>[]);
    return MockServerFixture(
      name: name,
      address: json['address'] as String?,
      port: json['port'] as int?,
      noDevice: field<bool>('no_device', false),
      legacyLibraryOnly: field<bool>('legacy_library_only', false),
      rateLimitAfter: field<int>('rate_limit_after', 0),
      retryAfterSeconds: field<int>('retry_after_seconds', 1),
      rateLimitWindow: field<int>('rate_limit_window', 0),
      responseSchedule: rawResponses
          .map((entry) => _scheduleFromJson(name, entry))
          .toList(growable: false),
    );
  }

  static MockResponseSchedule _scheduleFromJson(String name, dynamic value) {
    if (value is! Map<String, dynamic>) {
      throw FormatException('Fixture $name has a non-object response');
    }
    final endpoint = value['endpoint'];
    final outcomeName = value['outcome'];
    if (endpoint is! String || outcomeName is! String) {
      throw FormatException(
        'Fixture $name response needs endpoint and outcome',
      );
    }
    final outcome = MockResponseOutcome.values.where(
      (candidate) => candidate.name == outcomeName,
    );
    if (outcome.isEmpty) throw FormatException('Fixture $name has bad outcome');
    final response = value['response'];
    if (response != null && response is! Map<String, dynamic>) {
      throw FormatException('Fixture $name has invalid response override');
    }
    final transition = value['external_transition'];
    if (transition != null && transition is! Map<String, dynamic>) {
      throw FormatException('Fixture $name has invalid external transition');
    }
    final expectedAuthorization = value['expected_authorization'];
    if (expectedAuthorization != null && expectedAuthorization is! String) {
      throw FormatException('Fixture $name has invalid expected authorization');
    }
    return MockResponseSchedule(
      endpoint: endpoint,
      outcome: outcome.single,
      delay: Duration(milliseconds: value['delay_ms'] as int? ?? 0),
      retryAfterSeconds: value['retry_after_seconds'] as int?,
      expectedAuthorization: expectedAuthorization as String?,
      applyMutationBeforeResponse:
          value['apply_mutation_before_response'] as bool? ?? false,
      responseStatus: response?['status'] as int?,
      responsePayload: response?['payload'] as Map<String, dynamic>?,
      externalTransition: transition == null
          ? null
          : MockPlayerTransition(
              uri: transition['uri'] as String,
              isPlaying: transition['is_playing'] as bool,
            ),
    );
  }
}

class MockRequestRecord {
  const MockRequestRecord(
    this.endpoint,
    this.sequence,
    this.authorization,
    this.queryParameters,
  );
  final String endpoint;
  final int sequence;
  final String? authorization;
  final Map<String, String> queryParameters;
}

class MockActionRecord {
  const MockActionRecord(this.name, {this.uri});
  final String name;
  final String? uri;
}

class MockSpotifyServer {
  MockSpotifyServer({
    this.noDevice = false,
    String? activeDeviceId,
    this.legacyLibraryOnly = false,
    this.rateLimitAfter = 0,
    this.retryAfterSeconds = 1,
    this.rateLimitWindow = 0,
    this.likedTracks,
    this.topArtists = const <Map<String, dynamic>>[],
    this.followedArtists = const <Map<String, dynamic>>[],
    MockPlaybackClock? clock,
    Iterable<MockResponseSchedule> responseSchedule =
        const <MockResponseSchedule>[],
  }) : clock = clock ?? MockPlaybackClock(),
       _responseSchedule = List<MockResponseSchedule>.of(responseSchedule),
       _device = <String, dynamic>{
         'id': activeDeviceId ?? defaultActiveDeviceId,
         'name': 'Mock Phone',
         'type': 'Smartphone',
         'is_active': true,
         'volume_percent': 70,
       };

  static const String defaultActiveDeviceId = 'mock-phone';

  /// Simulate "Spotify closed": no active device.
  bool noDevice;

  /// Simulate a pre-migration account: `DELETE /v1/me/library` 404s and the
  /// deprecated `DELETE /v1/me/tracks` works — exercises the client's
  /// fallback end-to-end. Default (fully migrated): the new endpoint works
  /// and the old one 404s.
  final bool legacyLibraryOnly;

  /// Requests with index >= this value return 429 (0 = never).
  final int rateLimitAfter;

  /// `Retry-After` value on simulated 429s.
  final int retryAfterSeconds;

  /// How many consecutive requests stay 429 (0 = unlimited).
  final int rateLimitWindow;

  /// Track objects served by `GET /v1/me/tracks`, newest first. Null (the
  /// default) serves the catalog tracks saved through `PUT /v1/me/tracks`.
  List<Map<String, dynamic>>? likedTracks;

  /// Artist objects served by `GET /v1/me/top/artists`, most listened first.
  List<Map<String, dynamic>> topArtists;

  /// Artist objects served by `GET /v1/me/following?type=artist`, in cursor
  /// order (the `after` cursor is the id of the last artist of a page).
  List<Map<String, dynamic>> followedArtists;

  /// Paths (without `v1/`, such as `me/top/artists`) that answer 403 as when
  /// the scope was not granted or the endpoint is restricted.
  final Set<String> forbiddenReads = <String>{};

  /// Fixture-controlled clock used by progress and natural transitions.
  final MockPlaybackClock clock;
  final List<MockResponseSchedule> _responseSchedule;

  // --- Simulated state ---
  final Map<String, dynamic> _device;
  bool _isPlaying = false;
  int _progressMs = 0;
  bool _shuffle = false;
  String _repeat = 'off';
  Map<String, dynamic>? _item;
  final List<String> _queue = <String>[];
  final Set<String> _savedTrackUris = <String>{};
  int _catalogIndex = 0;
  int _requestCount = 0;
  Duration _lastProgressSample = Duration.zero;
  final List<MockRequestRecord> _requestHistory = <MockRequestRecord>[];
  final List<MockActionRecord> _actionHistory = <MockActionRecord>[];
  Completer<void>? _requestWaiter;
  int? _requestWaitTarget;

  /// Total requests handled (including 429s) — integration tests assert the
  /// retry behaviour on this.
  int get requestCount => _requestCount;

  final List<String> _requestLog = <String>[];

  /// Every request as `METHOD path?query` (no `v1/`), in arrival order.
  List<String> get requestLog => List<String>.unmodifiable(_requestLog);

  /// Read-only view of the simulated library (full uris) — lets the
  /// blacklist unlike-path tests assert server-side truth
  Set<String> get savedTrackUris => Set<String>.unmodifiable(_savedTrackUris);

  /// Ordered wire observations, including failed/scheduled requests.
  List<MockRequestRecord> get requestHistory =>
      List<MockRequestRecord>.unmodifiable(_requestHistory);

  /// Ordered applied player mutations/transitions; final track state alone is
  /// insufficient when catalog playback cycles.
  List<MockActionRecord> get actionHistory =>
      List<MockActionRecord>.unmodifiable(_actionHistory);

  /// Deterministic in-process fixture barrier for a recorded wire arrival.
  Future<void> waitForRequestCount(int expectedCount) {
    if (_requestCount >= expectedCount) return Future<void>.value();
    _requestWaitTarget = expectedCount;
    return (_requestWaiter ??= Completer<void>()).future;
  }

  List<String> get queuedUris => List<String>.unmodifiable(_queue);

  /// Advances the fixture clock and makes any natural transitions observable
  /// immediately, without sleeping the test isolate.
  void advancePlayback(Duration elapsed) {
    clock.advance(elapsed);
    _synchronizeProgress();
  }

  /// Starts the server in-process (integration tests) on the loopback
  /// interface; port 0 → ephemeral. Returns the bound port.
  static Future<HttpServer> serve(
    MockSpotifyServer mock, {
    int port = 0,
    InternetAddress? address,
  }) => shelf_io.serve(
    mock._handle,
    address ?? InternetAddress.loopbackIPv4,
    port,
  );

  Future<Response> _handle(Request request) async {
    _requestCount++;
    _requestLog.add('${request.method} ${request.url.path.replaceFirst('v1/', '')}'
        '${request.url.hasQuery ? '?${request.url.query}' : ''}');
    _synchronizeProgress();
    final endpoint = _endpointName(request);
    _requestHistory.add(
      MockRequestRecord(
        endpoint,
        _requestCount,
        request.headers['authorization'],
        Map<String, String>.unmodifiable(request.url.queryParameters),
      ),
    );
    if (_requestWaitTarget != null && _requestCount >= _requestWaitTarget!) {
      _requestWaiter?.complete();
      _requestWaiter = null;
      _requestWaitTarget = null;
    }
    if (_isRateLimited()) {
      return Response(
        429,
        body: jsonEncode(<String, dynamic>{
          'error': <String, dynamic>{
            'status': 429,
            'message': 'rate limited (mock)',
          },
        }),
        headers: _jsonHeaders()..['retry-after'] = '$retryAfterSeconds',
      );
    }
    try {
      final scheduleIndex = _responseSchedule.indexWhere(
        (entry) => entry.endpoint == endpoint,
      );
      final schedule = scheduleIndex == -1
          ? null
          : _responseSchedule.removeAt(scheduleIndex);
      if (schedule == null) return await _route(request);
      if (schedule.expectedAuthorization != null &&
          request.headers['authorization'] != schedule.expectedAuthorization) {
        return _error(400, 'fixture authorization header mismatch');
      }
      if (schedule.applyMutationBeforeResponse) {
        await _route(request);
      }
      final transition = schedule.externalTransition;
      if (transition != null) {
        _selectTrack(transition.uri, action: 'external-transition');
        _isPlaying = transition.isPlaying;
      }
      if (schedule.delay > Duration.zero) {
        await Future<void>.delayed(schedule.delay);
      }
      if (schedule.outcome == MockResponseOutcome.disconnect) {
        request.hijack((channel) => channel.sink.close());
      }
      final scheduledResponse = _scheduledResponse(schedule);
      if (scheduledResponse != null) return scheduledResponse;
      return schedule.applyMutationBeforeResponse
          ? Response(204)
          : await _route(request);
    } on _HttpError catch (error) {
      return error.response;
    }
  }

  String _endpointName(Request request) {
    final segments = request.url.pathSegments
        .where((segment) => segment != 'v1')
        .join('/');
    return '${request.method} /$segments';
  }

  Response? _scheduledResponse(MockResponseSchedule schedule) {
    if (schedule.responseStatus != null) {
      return _json(
        schedule.responsePayload ?? <String, dynamic>{},
        status: schedule.responseStatus!,
      );
    }
    switch (schedule.outcome) {
      case MockResponseOutcome.success:
        return null;
      case MockResponseOutcome.rejected:
        return _error(409, 'fixture rejected request');
      case MockResponseOutcome.unauthorized:
        return _error(401, 'fixture authorization required');
      case MockResponseOutcome.rateLimited:
        return Response(
          429,
          body: jsonEncode(<String, dynamic>{
            'error': <String, dynamic>{
              'status': 429,
              'message': 'fixture rate limited',
            },
          }),
          headers: _jsonHeaders()
            ..['retry-after'] =
                '${schedule.retryAfterSeconds ?? retryAfterSeconds}',
        );
      case MockResponseOutcome.serverError:
        return _error(503, 'fixture transport failure after possible delivery');
      case MockResponseOutcome.disconnect:
        throw StateError('disconnect must hijack before response construction');
    }
  }

  bool _isRateLimited() {
    if (rateLimitAfter <= 0 || _requestCount < rateLimitAfter) return false;
    return rateLimitWindow == 0 ||
        _requestCount < rateLimitAfter + rateLimitWindow;
  }

  Future<Response> _route(Request request) async {
    // Copy: Uri.pathSegments is unmodifiable, and the v1 segment is stripped.
    // NB: lists have identity `==`, so routing compares the joined path
    // string, never list literals.
    final segments = request.url.pathSegments.toList();
    if (segments.isNotEmpty && segments.first == 'v1') {
      segments.removeAt(0);
    }
    final method = request.method;
    final path = segments.join('/');

    if (path == 'search') {
      return _search(request);
    }
    if (method == 'GET' && forbiddenReads.contains(path)) {
      return _error(403, 'Insufficient client scope');
    }
    if (path == 'me/tracks') {
      if (method == 'GET') return _savedTracks(request);
      if (method == 'PUT') return _saveTracks(request);
      if (method == 'DELETE') {
        // Deprecated endpoint (Feb 2026 migration). Default: 404 so the
        // client's `DELETE /v1/me/library` fallback is exercised; with
        // [legacyLibraryOnly] it works, simulating a pre-migration account.
        if (!legacyLibraryOnly) {
          return _error(404, 'deprecated endpoint removed (use /me/library)');
        }
        return _removeFromLibrary(request);
      }
    }
    if (path == 'me/library') {
      if (method == 'DELETE') {
        if (legacyLibraryOnly) {
          return _error(404, 'migrate to /me/tracks');
        }
        return _removeFromLibrary(request);
      }
    }
    if (method == 'GET' && path == 'me/top/artists') {
      return _topArtists(request);
    }
    if (method == 'GET' && path == 'me/following') {
      return _followedArtists(request);
    }
    if (path == 'me/player/devices') {
      return _devices();
    }
    if (path == 'me/player/currently-playing') {
      return _currentlyPlaying();
    }
    if (path == 'me/player') {
      if (method == 'GET') return _playerState();
    }
    if (segments.length == 3 &&
        segments[0] == 'me' &&
        segments[1] == 'player') {
      return await _playerCommand(method, segments[2], request);
    }
    return _error(
      404,
      'no such endpoint: ${request.method} ${request.url.path}',
    );
  }

  // --- Player commands (404 when noDevice — "the API cannot start playback
  // for a closed app") ---

  Future<Response> _playerCommand(
    String method,
    String endpoint,
    Request request,
  ) async {
    if (noDevice) return _error(404, 'no active device');
    switch (endpoint) {
      case 'play':
        if (method != 'PUT') break;
        return await _play(request);
      case 'pause':
        if (method == 'PUT') {
          _isPlaying = false;
          _actionHistory.add(const MockActionRecord('PUT /me/player/pause'));
        }
        break;
      case 'next':
        if (method == 'POST') {
          _actionHistory.add(const MockActionRecord('POST /me/player/next'));
          _advance(1);
        }
        break;
      case 'previous':
        if (method == 'POST') _advance(-1);
        break;
      case 'seek':
        if (method == 'PUT') {
          final position = int.tryParse(
            request.url.queryParameters['position_ms'] ?? '',
          );
          if (position == null || position < 0) {
            return _error(400, 'bad position_ms');
          }
          _progressMs = position;
        }
        break;
      case 'volume':
        if (method == 'PUT') {
          final volume = int.tryParse(
            request.url.queryParameters['volume_percent'] ?? '',
          );
          if (volume == null) return _error(400, 'bad volume_percent');
          _device['volume_percent'] = volume.clamp(0, 100);
        }
        break;
      case 'shuffle':
        if (method == 'PUT') {
          _shuffle = request.url.queryParameters['state'] == 'true';
        }
        break;
      case 'repeat':
        if (method == 'PUT') {
          final state = request.url.queryParameters['state'];
          if (state == null ||
              !<String>['off', 'track', 'context'].contains(state)) {
            return _error(400, 'bad repeat state');
          }
          _repeat = state;
        }
        break;
      case 'queue':
        if (method == 'POST') {
          final uri = request.url.queryParameters['uri'];
          if (uri == null || !uri.startsWith('spotify:')) {
            return _error(400, 'bad uri');
          }
          _queue.add(uri);
          _actionHistory.add(
            MockActionRecord('POST /me/player/queue', uri: uri),
          );
        }
        break;
      default:
        return _error(404, 'no such endpoint: $endpoint');
    }
    return Response(204);
  }

  Future<Response> _play(Request request) async {
    Map<String, dynamic> body = <String, dynamic>{};
    final raw = await request.readAsString();
    if (raw.isNotEmpty) {
      final decoded = jsonDecode(raw);
      if (decoded is Map<String, dynamic>) body = decoded;
    }
    final uris = body['uris'];
    if (uris is List && uris.isNotEmpty) {
      final track = _trackByUri('${uris.first}');
      if (track != null) {
        // Keep the next/previous cursor coherent with explicit play
        // targets — otherwise POST next advances from the OLD position
        // (the skip-loop tests caught this).
        _catalogIndex = _catalogTracks.indexOf(track);
        _item = track;
      } else {
        _item = null;
      }
    } else if (body['context_uri'] is String) {
      _item = _trackInContext(body['context_uri'] as String);
      final index = _item == null ? -1 : _catalogTracks.indexOf(_item!);
      if (index != -1) _catalogIndex = index;
    }
    _progressMs = 0;
    _isPlaying = true;
    _lastProgressSample = clock.now;
    _actionHistory.add(const MockActionRecord('PUT /me/player/play'));
    return Response(204);
  }

  void _advance(int delta) {
    if (delta > 0 && _queue.isNotEmpty) {
      _selectTrack(_queue.removeAt(0), action: 'queue-transition');
      return;
    }
    _catalogIndex =
        (_catalogIndex + delta + _catalogTracks.length) % _catalogTracks.length;
    _item = _catalogTracks[_catalogIndex];
    _progressMs = 0;
    _isPlaying = true;
    _lastProgressSample = clock.now;
    _actionHistory.add(
      MockActionRecord('catalog-transition', uri: _item!['uri'] as String),
    );
  }

  void _selectTrack(String uri, {required String action}) {
    final track = _trackByUri(uri);
    _item = track;
    if (track != null) _catalogIndex = _catalogTracks.indexOf(track);
    _progressMs = 0;
    _isPlaying = track != null;
    _lastProgressSample = clock.now;
    _actionHistory.add(MockActionRecord(action, uri: uri));
  }

  void _synchronizeProgress() {
    if (!_isPlaying || _item == null) {
      _lastProgressSample = clock.now;
      return;
    }
    var elapsed = clock.now - _lastProgressSample;
    if (elapsed <= Duration.zero) return;
    _lastProgressSample = clock.now;
    var remainingMs = elapsed.inMilliseconds;
    while (remainingMs > 0 && _isPlaying && _item != null) {
      final durationMs = _item!['duration_ms'] as int;
      final untilEnd = durationMs - _progressMs;
      if (remainingMs < untilEnd) {
        _progressMs += remainingMs;
        return;
      }
      remainingMs -= untilEnd;
      if (_repeat == 'track') {
        _progressMs = 0;
        _actionHistory.add(
          MockActionRecord('repeat-transition', uri: _item!['uri'] as String),
        );
      } else {
        _advance(1);
      }
    }
  }

  // --- Reads ---

  Response _devices() {
    return _json(<String, dynamic>{
      'devices': noDevice
          ? <Map<String, dynamic>>[]
          : <Map<String, dynamic>>[_device],
    });
  }

  Response _playerState() {
    if (noDevice) return _error(404, 'no active device');
    return _json(_playerSnapshot());
  }

  Response _currentlyPlaying() {
    // 204 = "no active playback session": nothing played since start
    // (real API behaviour; the client maps it to sessionGone).
    if (noDevice || _item == null) return Response(204);
    return _json(<String, dynamic>{
      'item': _item,
      'is_playing': _isPlaying,
      'progress_ms': _progressMs,
    });
  }

  Map<String, dynamic> _playerSnapshot() => <String, dynamic>{
    'device': _device,
    'is_playing': _isPlaying,
    'progress_ms': _progressMs,
    'shuffle_state': _shuffle,
    'repeat_state': _repeat,
    'item': _item,
  };

  // --- Search / library ---

  Response _search(Request request) {
    final query = request.url.queryParameters['q'] ?? '';
    final limit = int.tryParse(request.url.queryParameters['limit'] ?? '') ?? 5;
    final q = query.toLowerCase();
    bool matches(String name) => name.toLowerCase().contains(q);

    final tracks = _catalogTracks
        .where((t) => matches(t['name'] as String))
        .take(limit)
        .toList(growable: false);
    final artists = _catalogArtists
        .where((a) => matches(a['name'] as String))
        .take(limit)
        .toList(growable: false);
    final albums = _catalogAlbums
        .where((a) => matches(a['name'] as String))
        .take(limit)
        .toList(growable: false);

    return _json(<String, dynamic>{
      'tracks': <String, dynamic>{'items': tracks},
      'artists': <String, dynamic>{'items': artists},
      'albums': <String, dynamic>{'items': albums},
    });
  }

  /// `GET /v1/me/tracks`: `limit` (default 20, at most 50) and `offset`.
  Response _savedTracks(Request request) {
    final tracks = likedTracks ??
        <Map<String, dynamic>>[
          for (final uri in _savedTrackUris)
            if (_trackByUri(uri) != null) _trackByUri(uri)!,
        ];
    final limit = _limitOf(request);
    final offset =
        int.tryParse(request.url.queryParameters['offset'] ?? '') ?? 0;
    final end = (offset + limit).clamp(0, tracks.length);
    final page = offset >= tracks.length
        ? const <Map<String, dynamic>>[]
        : tracks.sublist(offset, end);
    return _json(<String, dynamic>{
      'items': <Map<String, dynamic>>[
        for (final track in page)
          <String, dynamic>{'added_at': '2026-01-01T00:00:00Z', 'track': track},
      ],
      'total': tracks.length,
      'limit': limit,
      'offset': offset,
      'next': end < tracks.length ? 'mock-next-page' : null,
    });
  }

  /// `GET /v1/me/top/artists`: `limit` (default 20, at most 50).
  Response _topArtists(Request request) {
    final limit = _limitOf(request);
    return _json(<String, dynamic>{
      'items': topArtists.take(limit).toList(growable: false),
      'total': topArtists.length,
      'limit': limit,
    });
  }

  /// `GET /v1/me/following?type=artist`: `limit` and the `after` cursor.
  Response _followedArtists(Request request) {
    if (request.url.queryParameters['type'] != 'artist') {
      return _error(400, 'type must be artist');
    }
    final limit = _limitOf(request);
    final after = request.url.queryParameters['after'];
    var start = 0;
    if (after != null) {
      final index = followedArtists.indexWhere((a) => a['id'] == after);
      start = index == -1 ? followedArtists.length : index + 1;
    }
    final end = (start + limit).clamp(0, followedArtists.length);
    final page = followedArtists.sublist(start, end);
    return _json(<String, dynamic>{
      'artists': <String, dynamic>{
        'items': page,
        'total': followedArtists.length,
        'limit': limit,
        'cursors': <String, dynamic>{
          'after': end < followedArtists.length ? page.last['id'] : null,
        },
      },
    });
  }

  int _limitOf(Request request) =>
      (int.tryParse(request.url.queryParameters['limit'] ?? '') ?? 20)
          .clamp(1, 50);

  Response _saveTracks(Request request) {
    final ids = request.url.queryParameters['ids'] ?? '';
    if (ids.isEmpty) return _error(400, 'missing ids');
    for (final id in ids.split(',')) {
      final track = _trackByUri('spotify:track:$id');
      if (track != null) _savedTrackUris.add(track['uri'] as String);
    }
    return Response(204);
  }

  Response _removeFromLibrary(Request request) {
    // New endpoint: `uris=` (full uris). Deprecated endpoint: `ids=`
    // (bare ids) — re-uri'd so both paths hit the same saved set.
    final uris = request.url.queryParameters['uris'] ?? '';
    final ids = request.url.queryParameters['ids'] ?? '';
    if (uris.isNotEmpty) {
      _savedTrackUris.removeAll(uris.split(','));
    } else if (ids.isNotEmpty) {
      _savedTrackUris.removeAll(
        ids.split(',').map((id) => 'spotify:track:$id'),
      );
    } else {
      return _error(400, 'missing uris/ids');
    }
    return Response(204);
  }

  // --- Helpers ---

  Map<String, dynamic>? _trackByUri(String uri) {
    for (final track in _catalogTracks) {
      if (track['uri'] == uri) return track;
    }
    return null;
  }

  Map<String, dynamic>? _trackInContext(String contextUri) {
    for (final track in _catalogTracks) {
      final artists = track['artists'] as List<dynamic>;
      final artistIds = artists
          .map((a) => (a as Map<String, dynamic>)['uri'])
          .toList(growable: false);
      if (artistIds.contains(contextUri)) return track;
      if (track['album'] == contextUri.split(':').last) return track;
    }
    return null;
  }

  Map<String, String> _jsonHeaders() => <String, String>{
    'content-type': 'application/json',
  };

  Response _json(Map<String, dynamic> body, {int status = 200}) =>
      Response(status, body: jsonEncode(body), headers: _jsonHeaders());

  Response _error(int status, String message) => _json(<String, dynamic>{
    'error': <String, dynamic>{'status': status, 'message': message},
  }, status: status);
}

// --- CLI ---

Future<void> main(List<String> args) async {
  String? valueOf(String flag) {
    final index = args.indexOf(flag);
    return index == -1 || index + 1 >= args.length ? null : args[index + 1];
  }

  final fixturePath = valueOf('--fixture');
  final fixture = fixturePath == null
      ? null
      : await MockServerFixture.load(
          fixturePath,
          scheduleName: valueOf('--fixture-schedule'),
        );
  final port = int.tryParse(valueOf('--port') ?? '') ?? fixture?.port ?? 8080;
  final noDevice = args.contains('--no-device') || (fixture?.noDevice ?? false);
  final rateLimitAfter =
      int.tryParse(valueOf('--rate-limit-after') ?? '') ??
      fixture?.rateLimitAfter ??
      0;
  final retryAfterSeconds =
      int.tryParse(valueOf('--retry-after') ?? '') ??
      fixture?.retryAfterSeconds ??
      1;
  final soak = int.tryParse(valueOf('--soak') ?? '');
  var rateLimitWindow =
      int.tryParse(valueOf('--rate-limit-window') ?? '') ??
      fixture?.rateLimitWindow ??
      0;
  if (soak != null && rateLimitAfter > 0 && rateLimitWindow == 0) {
    rateLimitWindow = 20; // bounded 429 window so a soak run completes
  }

  final mock = MockSpotifyServer(
    noDevice: noDevice,
    rateLimitAfter: rateLimitAfter,
    retryAfterSeconds: retryAfterSeconds,
    rateLimitWindow: rateLimitWindow,
    legacyLibraryOnly: fixture?.legacyLibraryOnly ?? false,
    responseSchedule:
        fixture?.responseSchedule ?? const <MockResponseSchedule>[],
  );
  final address = fixture?.address == null
      ? InternetAddress.loopbackIPv4
      : InternetAddress(fixture!.address!);
  final server = await MockSpotifyServer.serve(
    mock,
    port: port,
    address: address,
  );
  stdout.writeln(
    'mock spotify server: http://127.0.0.1:${server.port}/v1'
    '${fixture == null ? '' : ' [fixture ${fixture.name}]'}'
    '${noDevice ? ' [no-device]' : ''}'
    '${rateLimitAfter > 0 ? ' [429 from request #$rateLimitAfter for $rateLimitWindow requests]' : ''}',
  );

  if (soak != null) {
    await _runSoak(server.port, soak);
    exit(0);
  }
  // Serve until killed.
  await Completer<void>().future;
}

/// Soak mode: a burst of commands through dart:io, honouring `Retry-After`
/// with the same 6-retry ladder the app's interceptor uses. Exits non-zero on any failure.
Future<void> _runSoak(int port, int count) async {
  final client = HttpClient();
  try {
    for (var i = 0; i < count; i++) {
      await _soakCommand(client, port, i);
    }
    stdout.writeln('SOAK PASS: $count/$count commands completed');
  } on Exception catch (error) {
    stderr.writeln('SOAK FAIL: $error');
    exit(1);
  } finally {
    client.close(force: true);
  }
}

const List<String> _soakEndpoints = <String>[
  'PUT /me/player/play',
  'PUT /me/player/pause',
  'POST /me/player/next',
  'POST /me/player/previous',
  'PUT /me/player/seek?position_ms=12000',
  'PUT /me/player/volume?volume_percent=45',
  'PUT /me/player/shuffle?state=true',
  'PUT /me/player/repeat?state=track',
  'POST /me/player/queue?uri=spotify:track:t3',
  'GET /search?q=test&type=track,artist,album&limit=5',
  'GET /me/player/currently-playing',
  'GET /me/player/devices',
  'GET /me/player',
];

Future<void> _soakCommand(HttpClient client, int port, int index) async {
  final spec = _soakEndpoints[index % _soakEndpoints.length];
  final parts = spec.split(' ');
  final method = parts[0];
  final path = '/v1${parts[1]}';
  final uri = Uri.parse('http://127.0.0.1:$port$path');
  for (var attempt = 0; attempt <= 6; attempt++) {
    final request = await client.openUrl(method, uri);
    if (method == 'PUT' && path.endsWith('/play')) {
      request.headers.contentType = ContentType.json;
      request.write('{}');
    }
    final response = await request.close();
    await response.drain<void>();
    if (response.statusCode == 429) {
      final retryAfter =
          int.tryParse(response.headers.value('retry-after') ?? '') ?? 1;
      final wait = retryAfter > 30 ? 30 : retryAfter; // capped, never blocks
      stdout.writeln('  rate limited — retrying in ${wait}s ($path)');
      await Future<void>.delayed(Duration(seconds: wait));
      continue;
    }
    if (response.statusCode >= 400) {
      throw StateError('$method $path → HTTP ${response.statusCode}');
    }
    return;
  }
  throw StateError('$method $path rate limited beyond the 6-retry ladder');
}
