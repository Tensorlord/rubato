import 'package:flutter/foundation.dart';
import 'package:dio/dio.dart';

import '../spotify/models.dart';
import '../spotify/guarded_mutation.dart';
import '../spotify/spotify_api.dart';
import '../spotify/spotify_exceptions.dart';
import 'mutation_fence.dart';
import 'phone_activation.dart';
import 'playback_actions.dart';
import 'playback_start.dart';
import 'requested_playback_command_coordinator.dart';
import 'voice_mutation_dispatcher.dart';

/// Connection state of the playback path.
enum PlaybackStatus {
  /// No command/refresh has run yet.
  unknown,

  /// An active device answers; commands target it.
  active,

  /// No active device (`devices == []` or a command failed and no device is
  /// registered) — surface "Open Spotify" (banner / spotify: intent).
  noDevice,

  /// The session is dead (`invalid_grant`) — the app-wide re-auth gate
  /// fires; this only mirrors it on the playback state.
  authRequired,

  /// 429 ladder exhausted — "rate limited", retry later.
  rateLimited,

  /// Any other command failure.
  error,
}

/// Executes voice commands against the Spotify Web API and owns the device
/// state.
///
/// `device_id` is omitted by default — commands target the currently active
/// device. When the "force this phone" setting is on, [forcePhoneDeviceId]
/// carries the phone's device id and every command passes it (implicitly
/// transfers playback).
///
/// When [phoneNames] is given, every direct command first lists the devices
/// and, if none is active, makes this phone active with one transfer and waits
/// until Spotify reports it active, exactly as the voice commands do
/// ([resolveCommandDevice]); never over another active device. The Home
/// transport and volume buttons run through [perform], which observes the
/// resulting state and returns a typed outcome.
class PlaybackController extends ChangeNotifier
    implements PlaybackActionPort, PlaybackStartPort {
  PlaybackController({
    required this.api,
    this.forcePhoneDeviceId,
    Future<List<String>> Function()? phoneNames,
    SystemVolumePort? systemVolume,
    PlaybackActionRunner? actions,
    PlaybackStarter? starter,
    Future<void> Function(Duration delay)? sleep,
    this.requestedPlayback,
  })  : _phoneNames = phoneNames,
        _sleep = sleep ?? Future.delayed {
    _actions = actions ??
        PlaybackActionRunner(
          api: api,
          forcedDeviceId: () => forcePhoneDeviceId,
          phoneNames: phoneNames,
          systemVolume: systemVolume,
          sleep: sleep,
          mutations: _voiceMutations,
        );
    _starter = starter ??
        PlaybackStarter(
          api: api,
          forcedDeviceId: () => forcePhoneDeviceId,
          phoneNames: phoneNames,
          sleep: sleep,
          mutations: _voiceMutations,
        );
  }

  final SpotifyApi api;

  /// The phone's device id when "force this phone" is enabled; null
  /// (default) targets the active device. Wired by the settings layer.
  String? forcePhoneDeviceId;

  /// The name Spotify lists for this phone; null never transfers.
  final Future<List<String>> Function()? _phoneNames;

  /// Waits between the reads of the wait for a transfer to take effect.
  final Future<void> Function(Duration delay) _sleep;

  late final PlaybackActionRunner _actions;
  late final PlaybackStarter _starter;


  /// Optional feature owner.  When unavailable, legacy playback remains
  /// usable but cannot claim a requested-blacklist allowance.
  final RequestedPlaybackCommandCoordinator? requestedPlayback;

  RequestedPlaybackCommandResult? lastRequestedPlaybackOutcome;

  PlaybackStatus _status = PlaybackStatus.unknown;
  PlaybackStatus get status => _status;

  int _commandsInFlight = 0;

  /// True while any manual command is executing (the
  /// auto-skip loop suppresses itself during that window so a user-driven
  /// transport change is never immediately fought by an auto-skip).
  bool get commandInFlight => _commandsInFlight > 0;

  /// Human-readable detail for the latest [PlaybackStatus.error].
  String? lastError;

  /// Why the latest command was not sent or had nothing to act on (for example
  /// [UnavailableReason.phoneNotListed]); null after a command that was sent.
  /// The status is [PlaybackStatus.noDevice] unless the phone is active and
  /// the reason is about the player ([UnavailableReason.nothingToPlay],
  /// [UnavailableReason.volumeNotControllable]).
  UnavailableReason? lastUnavailableReason;

  /// Last successful `GET /me/player` snapshot (volume, shuffle, repeat,
  /// progress, current track — the ±N command base).
  PlayerSnapshot? lastState;

  /// Last `GET /me/player/devices` result; empty = no active device.
  List<Device> devices = const <Device>[];

  /// [error] is the UI detail. It reaches logcat only when [logError] is
  /// true, which a caller sets for a fixed phrase or a Spotify API error and
  /// never for text built from what the user said.
  void _set(PlaybackStatus status, [String? error, bool logError = false]) {
    _status = status;
    if (error != null) lastError = error;
    // Diagnostic (on-device debugging): error detail otherwise only lives in
    // UI state and is invisible in logcat.
    if (status == PlaybackStatus.error) {
      debugPrint(
        logError ? '[playback] error: $error' : '[playback] error',
      );
    }
    notifyListeners();
  }

  /// Refreshes devices + player state; false (with [status] set) when there
  /// is no active device or the fetch failed.
  Future<bool> refresh({
    CancelToken? cancelToken,
    bool Function()? isValid,
  }) async {
    try {
      if (isValid?.call() == false) return false;
      final devs = await api.getDevices(cancelToken: cancelToken);
      if (isValid?.call() == false) return false;
      devices = devs;
      if (devs.isEmpty) {
        _set(PlaybackStatus.noDevice);
        return false;
      }
      final state = await api.getPlayerState(
        cancelToken: cancelToken,
      );
      if (isValid?.call() == false) return false;
      lastState = state;
      _set(PlaybackStatus.active);
      return true;
    } on AuthRequiredException {
      if (isValid?.call() == false) return false;
      _set(PlaybackStatus.authRequired);
      return false;
    } on RateLimitedException {
      if (isValid?.call() == false) return false;
      _set(PlaybackStatus.rateLimited);
      return false;
    } on SpotifyApiException catch (e) {
      if (isValid?.call() == false) return false;
      _set(PlaybackStatus.error, e.message, true);
      return false;
    }
  }

  // --- Transport commands ---

  /// One action (a voice tool or a Home button) with a typed outcome: devices
  /// enumerated, the command sent and the resulting state observed (see
  /// [PlaybackActionRunner]). Counts as a manual command while it runs and
  /// mirrors the outcome on [status]; a request Spotify accepted but whose
  /// effect was not observed never makes the status [PlaybackStatus.active].
  @override
  Future<PlaybackOutcome> perform(
    PlaybackAction action, {
    MutationFence fence = openFence,
  }) async {
    _commandsInFlight++;
    lastUnavailableReason = null;
    try {
      final outcome = await _actions.perform(action, fence: fence);
      switch (outcome) {
        case PlaybackVerified():
          _set(PlaybackStatus.active);
        case PlaybackAccepted():
          _set(PlaybackStatus.error,
              'playback not confirmed: ${action.name}', true);
        case PlaybackUnknown():
          _set(PlaybackStatus.error,
              'playback result unknown: ${action.name}', true);
        case PlaybackUnavailable(:final reason):
          lastUnavailableReason = reason;
          _set(switch (reason) {
            UnavailableReason.nothingToPlay ||
            UnavailableReason.volumeNotControllable =>
              PlaybackStatus.active,
            _ => PlaybackStatus.noDevice,
          });
        case PlaybackAuthorizationRequired():
          _set(PlaybackStatus.authRequired);
        case PlaybackRateLimited():
          _set(PlaybackStatus.rateLimited);
        case PlaybackAccessDenied(:final statusCode) ||
              PlaybackRejected(:final statusCode):
          _set(PlaybackStatus.error,
              'playback action rejected: ${action.name} (status $statusCode)', true);
      }
      return outcome;
    } finally {
      _commandsInFlight--;
    }
  }

  /// Starts a track or a whole artist, album or playlist with a typed
  /// outcome (see [PlaybackStarter]). Counts as a manual command while it
  /// runs and mirrors the outcome on [status]; with no device the status is
  /// [PlaybackStatus.noDevice], which shows the user-tapped "Open Spotify"
  /// banner (nothing is launched from here).
  @override
  Future<PlaybackStartOutcome> start(
    StartTarget target, {
    MutationFence fence = openFence,
  }) async {
    _commandsInFlight++;
    try {
      final outcome = await _starter.start(target, fence: fence);
      switch (outcome) {
        case StartVerified() || StartAccepted():
          _set(PlaybackStatus.active);
        case StartUnknown():
          _set(PlaybackStatus.error, 'playback result unknown: start', true);
        case StartUnavailable():
          _set(PlaybackStatus.noDevice);
        case StartAuthorizationRequired():
          _set(PlaybackStatus.authRequired);
        case StartRateLimited():
          _set(PlaybackStatus.rateLimited);
        case StartAccessDenied():
          _set(PlaybackStatus.error,
              'playback action rejected: start (status 403)', true);
        case StartRejected(:final statusCode):
          _set(PlaybackStatus.error,
              'playback action rejected: start (status $statusCode)', true);
      }
      return outcome;
    } finally {
      _commandsInFlight--;
    }
  }

  /// Starts specific tracks (`{"uris": [...]}`).
  Future<bool> playTracks(List<String> uris) async =>
      (await playTracksWithOutcome(uris)).accepted;

  Future<RequestedPlaybackCommandResult> playTracksWithOutcome(
    List<String> uris,
  ) => _specificTrack(
    kind: _SpecificTrackCommand.play,
    resolve: () async => uris.length == 1 ? uris.single : null,
  );

  /// Public resolver seam for voice/library matching. The resolver is invoked
  /// only after requested-playback admission succeeds.
  Future<RequestedPlaybackCommandResult> playResolvedTrackWithOutcome(
    RequestedTrackResolver resolve, {
    bool Function()? isValid,
    Future<void>? cancelled,
  }) => _specificTrack(
    kind: _SpecificTrackCommand.play,
    resolve: resolve,
    isValid: isValid,
    cancelled: cancelled,
  );

  /// Starts a whole artist/album/playlist (`{"context_uri": ...}`).
  Future<bool> playContext(String contextUri) =>
      _run((id) => api.play(contextUri: contextUri, deviceId: id));

  /// "Play X": top search hit by type track.
  Future<bool> playQuery(String query) async {
    return (await playQueryWithOutcome(query)).accepted;
  }

  Future<RequestedPlaybackCommandResult> playQueryWithOutcome(
    String query, {
    bool Function()? isValid,
    CancelToken? cancelToken,
    Future<void>? cancelled,
  }) => _specificTrack(
    kind: _SpecificTrackCommand.play,
    isValid: isValid,
    cancelled: cancelled,
    resolve: () async {
      final result = await api.search(query, cancelToken: cancelToken);
      return result.tracks.isEmpty ? null : result.tracks.first.uri;
    },
  );

  /// "Play artist X": `context_uri` when an artist name matches (near-exact,
  /// case-insensitive).
  Future<bool> playArtist(String name) async {
    final uri = await _searchContext(
      name,
      (result) => result.artists
          .map((artist) => (artist.name, artist.uri))
          .toList(growable: false),
    );
    if (uri == null) return false;
    return playContext(uri);
  }

  /// "Play album X": `context_uri` when an album name matches (near-exact,
  /// case-insensitive).
  Future<bool> playAlbum(String name) async {
    final uri = await _searchContext(
      name,
      (result) => result.albums
          .map((album) => (album.name, album.uri))
          .toList(growable: false),
    );
    if (uri == null) return false;
    return playContext(uri);
  }

  Future<String?> _searchContext(
    String name,
    List<(String, String)> Function(SearchResponse) pick,
  ) async {
    final SearchResponse result;
    try {
      result = await api.search(name);
    } on AuthRequiredException {
      _set(PlaybackStatus.authRequired);
      return null;
    } on RateLimitedException {
      _set(PlaybackStatus.rateLimited);
      return null;
    } on SpotifyApiException catch (e) {
      _set(PlaybackStatus.error, e.message, true);
      return null;
    }
    for (final (candidateName, uri) in pick(result)) {
      if (candidateName.toLowerCase() == name.toLowerCase()) return uri;
    }
    _set(PlaybackStatus.error, 'no matching artist/album for "$name"');
    return null;
  }

  /// Absolute seek, clamped to 0..duration (duration from the last known
  /// state).
  Future<bool> seekTo(int positionMs) {
    final duration = lastState?.track?.durationMs;
    final clamped = duration == null
        ? (positionMs < 0 ? 0 : positionMs)
        : positionMs.clamp(0, duration).toInt();
    return _run((id) => api.seek(clamped, deviceId: id));
  }

  /// Relative skip ("skip N seconds"): base is the last known progress
  /// (MediaSession push / last state refresh).
  Future<bool> seekBy(Duration delta) {
    final base = lastState?.progressMs ?? 0;
    return seekTo(base + delta.inMilliseconds);
  }

  /// Absolute volume, clamped to 0..100.
  Future<bool> setVolume(int percent) {
    final clamped = percent.clamp(0, 100).toInt();
    return _run((id) => api.setVolume(clamped, deviceId: id));
  }

  Future<bool> toggleShuffle() => _runStateful((id) async {
        final target = !(lastState?.shuffleState ?? false);
        await api.setShuffle(target, deviceId: id);
        return true;
      });

  Future<bool> setRepeatMode(RepeatMode mode) =>
      _run((id) => api.setRepeat(mode, deviceId: id));

  /// Add to queue (add-only — no remove/reorder endpoint exists).
  Future<bool> addToQueue(String uri) async =>
      (await addToQueueWithOutcome(uri)).accepted;

  Future<RequestedPlaybackCommandResult> addToQueueWithOutcome(String uri) =>
      _specificTrack(
        kind: _SpecificTrackCommand.queue,
        resolve: () async => uri,
      );

  /// Search stays inside the admission callback so a queued voice fallback
  /// reserves its receipt before the asynchronous provider lookup.
  Future<RequestedPlaybackCommandResult> queueQueryWithOutcome(
    String query, {
    bool Function()? isValid,
    CancelToken? cancelToken,
    Future<void>? cancelled,
  }) => _specificTrack(
    kind: _SpecificTrackCommand.queue,
    isValid: isValid,
    cancelled: cancelled,
    resolve: () async {
      final result = await api.search(query, cancelToken: cancelToken);
      return result.tracks.isEmpty ? null : result.tracks.first.uri;
    },
  );

  Future<RequestedPlaybackCommandResult> queueResolvedTrackWithOutcome(
    RequestedTrackResolver resolve, {
    bool Function()? isValid,
    Future<void>? cancelled,
  }) => _specificTrack(
    kind: _SpecificTrackCommand.queue,
    resolve: resolve,
    isValid: isValid,
    cancelled: cancelled,
  );

  /// The guarded transport of the voice mutations: the runners of this
  /// controller send through it when their command has a fence that can
  /// close, and [dispatchVoiceMutation] exposes it for single requests.
  late final VoiceMutationDispatcher _voiceMutations = VoiceMutationDispatcher(
    api: api,
    requestedPlayback: requestedPlayback,
    forcedDeviceId: () => forcePhoneDeviceId,
  );

  /// Bounded delivery evidence remains available when voice feedback is
  /// discarded after the command session is cancelled.
  Map<String, GuardedMutationOutcome> get voiceMutationOutcomes =>
      _voiceMutations.outcomes;

  /// Voice mutations use the same final adapter gate and retry owner as
  /// requested playback. They never borrow another command's validity.
  Future<GuardedMutationOutcome?> dispatchVoiceMutation(
    GuardedVoiceRequest request, {
    required bool Function() isValid,
    Future<void>? cancelled,
  }) async {
    _commandsInFlight++;
    try {
      return await _voiceMutations.dispatch(
        request,
        isValid: isValid,
        cancelled: cancelled,
      );
    } finally {
      _commandsInFlight--;
    }
  }

  /// Save a track to the library (accepts a full uri or a bare id).
  Future<bool> like(String trackUriOrId) =>
      _run((_) => api.saveTracks(<String>[_idOf(trackUriOrId)]),
          addressesDevice: false);

  /// Remove a track from the library (new `DELETE /me/library` endpoint
  /// with the deprecated-endpoint fallback handled inside the API layer).
  Future<bool> unlike(String trackUri) =>
      _run((_) => api.removeTracks(<String>[trackUri]),
          addressesDevice: false);

  // --- Plumbing ---

  String _idOf(String uriOrId) =>
      uriOrId.contains(':') ? uriOrId.split(':').last : uriOrId;

  /// The device a direct command is addressed to. With a phone name the
  /// devices are listed first and, when none is active, this phone is made
  /// active with one transfer that is waited for ([resolveCommandDevice]);
  /// without one the
  /// command targets the forced or the active device and no list is read.
  Future<CommandDevice> _resolveTarget() async {
    final forced = forcePhoneDeviceId;
    if (_phoneNames == null) return CommandDeviceReady(forced);
    final listed = await api.getDevices();
    devices = listed;
    return resolveCommandDevice(
      api: api,
      devices: listed,
      forced: forced,
      phoneNames: _phoneNames,
      sleep: _sleep,
    );
  }

  /// Runs one command on the resolved device. [addressesDevice] false skips
  /// the device resolution (library commands do not address a device).
  Future<bool> _run(
    Future<void> Function(String? deviceId) command, {
    bool addressesDevice = true,
  }) =>
      _execute((id) async {
        await command(id);
        return true;
      }, addressesDevice: addressesDevice);

  /// A command that first reads the playback state into [lastState] (shuffle
  /// is relative to it), after the resolved device has taken effect; [body]
  /// returns false when it has already set the status itself.
  Future<bool> _runStateful(Future<bool> Function(String? deviceId) body) =>
      _execute((id) async {
        if (!await refresh()) return false;
        return body(id);
      });

  /// Runs one command; when no device can carry it nothing is sent
  /// ([PlaybackStatus.noDevice], [lastUnavailableReason]). On failure verifies
  /// whether the cause is a missing active device (`devices == []` →
  /// [PlaybackStatus.noDevice], the API cannot start playback for a closed
  /// app) and otherwise surfaces the error typed.
  Future<bool> _execute(
    Future<bool> Function(String? deviceId) body, {
    bool addressesDevice = true,
  }) async {
    _commandsInFlight++;
    try {
      String? deviceId;
      if (addressesDevice) {
        final target = await _resolveTarget();
        switch (target) {
          case CommandDeviceReady(deviceId: final id):
            deviceId = id;
          case CommandDeviceUnavailable(:final reason):
            lastUnavailableReason = reason;
            _set(PlaybackStatus.noDevice);
            return false;
        }
      }
      lastUnavailableReason = null;
      if (!await body(deviceId)) return false;
      _set(PlaybackStatus.active);
      return true;
    } on AuthRequiredException {
      _set(PlaybackStatus.authRequired);
      return false;
    } on RateLimitedException {
      _set(PlaybackStatus.rateLimited);
      return false;
    } on SpotifyApiException catch (e) {
      final devicesOk = await _checkDevices();
      if (!devicesOk) return false; // status already set (noDevice/…)
      _set(PlaybackStatus.error, e.message, true);
      return false;
    } finally {
      _commandsInFlight--;
    }
  }

  Future<bool> _checkDevices() async {
    try {
      final devs = await api.getDevices();
      devices = devs;
      if (devs.isEmpty) {
        _set(PlaybackStatus.noDevice);
        return false;
      }
      return true;
    } on AuthRequiredException {
      _set(PlaybackStatus.authRequired);
      return false;
    } on RateLimitedException {
      _set(PlaybackStatus.rateLimited);
      return false;
    } on SpotifyApiException {
      // Cannot tell whether a device exists — surface the original error.
      return true;
    }
  }

  Future<RequestedPlaybackCommandResult> _specificTrack({
    required _SpecificTrackCommand kind,
    required RequestedTrackResolver resolve,
    bool Function()? isValid,
    Future<void>? cancelled,
  }) async {
    final coordinator = requestedPlayback;
    if (coordinator != null) {
      final result = kind == _SpecificTrackCommand.play
          ? await coordinator.play(
              resolve,
              isValid: isValid,
              cancelled: cancelled,
            )
          : await coordinator.queue(
              resolve,
              isValid: isValid,
              cancelled: cancelled,
            );
      lastRequestedPlaybackOutcome = result;
      if (isValid?.call() != false) {
        _set(result.accepted ? PlaybackStatus.active : PlaybackStatus.error);
      }
      return result;
    }
    // Specific-track mutations never bypass the requested-playback ledger.
    // Composition installs the coordinator when durable policy is available;
    // until then a typed local failure is safer than an unjournaled mutation.
    return const RequestedPlaybackCommandResult(
      kind: RequestedPlaybackCommandResultKind.localFailure,
      requestId: null,
      dispatchStarted: false,
    );
  }
}

enum _SpecificTrackCommand { play, queue }
