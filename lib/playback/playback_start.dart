import 'package:flutter/foundation.dart';

import '../spotify/models.dart';
import '../spotify/playback_requests.dart';
import '../spotify/spotify_api.dart';
import '../spotify/spotify_exceptions.dart';
import 'mutation_fence.dart';
import 'phone_activation.dart';
import 'playback_actions.dart';
import 'voice_mutation_dispatcher.dart';

/// Starting specific content with a typed, verified outcome. Like the transport
/// actions it enumerates the controllable devices, sends one command and then
/// looks at the playback state Spotify reports. It never retries: a start
/// whose result is not known is reported as such and is not sent again.

/// What to start: a track by URI, or a whole artist, album or playlist by
/// context URI (`PUT /me/player/play` with `uris` or `context_uri`).
sealed class StartTarget {
  const StartTarget(this.uri);

  final String uri;
}

final class StartTrack extends StartTarget {
  const StartTrack(super.uri);
}

final class StartContext extends StartTarget {
  const StartContext(super.uri);
}

sealed class PlaybackStartOutcome {
  const PlaybackStartOutcome();
}

/// Spotify accepted the request and the playback state observed afterwards
/// shows the target playing. [nowPlaying] is the track the state reported.
final class StartVerified extends PlaybackStartOutcome {
  const StartVerified({this.nowPlaying});

  final TrackSummary? nowPlaying;
}

/// Spotify accepted the request; the state observed afterwards does not
/// confirm that the target plays (yet).
final class StartAccepted extends PlaybackStartOutcome {
  const StartAccepted(this.missing);

  final MissingObservation missing;
}

/// The request was sent and no definite answer came back (timeout, network
/// failure, server error): it may or may not have been applied.
final class StartUnknown extends PlaybackStartOutcome {
  const StartUnknown();
}

/// No command was sent, or Spotify had no device to run it on.
final class StartUnavailable extends PlaybackStartOutcome {
  const StartUnavailable(this.reason);

  final UnavailableReason reason;
}

/// 403: the account or the player state does not allow the command.
final class StartAccessDenied extends PlaybackStartOutcome {
  const StartAccessDenied();
}

/// 401 that a token refresh did not cure, or a dead session.
final class StartAuthorizationRequired extends PlaybackStartOutcome {
  const StartAuthorizationRequired();
}

/// 429 and the backoff ladder is exhausted.
final class StartRateLimited extends PlaybackStartOutcome {
  const StartRateLimited();
}

/// Spotify answered with another definite failure (other 4xx), or a read
/// before the command failed so the command was not sent.
final class StartRejected extends PlaybackStartOutcome {
  const StartRejected({this.statusCode});

  final int? statusCode;
}

/// Port used by the song request capability and implemented by the playback
/// controller.
abstract interface class PlaybackStartPort {
  /// Starts [target]. [fence] is consulted after each await and immediately
  /// before each request that changes something (the transfer and the play
  /// request); once it answers false nothing further is sent and
  /// [MutationFenced] is thrown. The default never closes.
  Future<PlaybackStartOutcome> start(
    StartTarget target, {
    MutationFence fence = openFence,
  });
}

/// Runs the start against [SpotifyApi]. It keeps no state between calls:
/// every call enumerates the devices and reads the playback state again.
class PlaybackStarter implements PlaybackStartPort {
  PlaybackStarter({
    required this.api,
    required this.forcedDeviceId,
    this.phoneNames,
    Future<void> Function(Duration delay)? sleep,
    VoiceMutationDispatcher? mutations,
  })  : _sleep = sleep ?? Future.delayed,
        _mutations = mutations ??
            VoiceMutationDispatcher(api: api, forcedDeviceId: forcedDeviceId);

  final SpotifyApi api;

  /// The guarded transport a start with a fence that can close sends its
  /// requests through (see [CommandMutations]).
  final VoiceMutationDispatcher _mutations;

  /// The name Spotify lists for this phone. When set, a start that finds
  /// devices but no active one makes this phone active first (one transfer
  /// that is then waited for, see [PhoneActivation]); null never transfers.
  final Future<List<String>> Function()? phoneNames;

  /// The device id the "force this phone" setting selects, read at every
  /// call; null targets the active device.
  final String? Function() forcedDeviceId;

  final Future<void> Function(Duration delay) _sleep;

  /// Reads of the playback state after a start, [PlaybackActionRunner
  /// .verificationInterval] apart (5 s in all). Longer than the transport
  /// actions' window: new content has to be resolved and loaded by Spotify
  /// before the state names it, where a pause or a skip changes a state that
  /// is already loaded. A verified start ends the wait at once, so the length
  /// only costs time when the target is never observed.
  static const int verificationAttempts = 10;

  @override
  Future<PlaybackStartOutcome> start(
    StartTarget target, {
    MutationFence fence = openFence,
  }) async {
    ensureFenceOpen(fence);
    var forced = forcedDeviceId();
    var transferSent = false;
    try {
      final resolved = await resolveCommandDevice(
        api: api,
        devices: await api.getDevices(),
        forced: forced,
        phoneNames: phoneNames,
        sleep: _sleep,
        fence: fence,
        mutations: _mutations,
      );
      switch (resolved) {
        case CommandDeviceReady(:final deviceId, :final activatedState):
          forced = deviceId;
          transferSent = activatedState != null;
        case CommandDeviceUnavailable(:final reason):
          return StartUnavailable(reason);
      }
    } on Object catch (error) {
      return _beforeCommand(error);
    }

    ensureFenceOpen(fence, earlierSent: transferSent);
    final mutations = CommandMutations(_mutations, fence);
    try {
      await switch (target) {
        StartTrack(:final uri) => mutations.send(
            () => PlaybackRequests.play(uris: <String>[uri], deviceId: forced),
            () => api.play(uris: <String>[uri], deviceId: forced),
            earlierSent: transferSent),
        StartContext(:final uri) => mutations.send(
            () => PlaybackRequests.play(contextUri: uri, deviceId: forced),
            () => api.play(contextUri: uri, deviceId: forced),
            earlierSent: transferSent),
      };
    } on Object catch (error) {
      return _afterSend(error);
    }
    return _observe(target);
  }

  /// A failure before the command was sent: nothing was changed.
  PlaybackStartOutcome _beforeCommand(Object error) => switch (error) {
        AuthRequiredException() => const StartAuthorizationRequired(),
        RateLimitedException() => const StartRateLimited(),
        SpotifyApiException(:final statusCode) when statusCode == 401 =>
          const StartAuthorizationRequired(),
        SpotifyApiException(:final statusCode) when statusCode == 429 =>
          const StartRateLimited(),
        SpotifyApiException(:final statusCode) when statusCode == 403 =>
          const StartAccessDenied(),
        SpotifyApiException(:final statusCode) =>
          StartRejected(statusCode: statusCode),
        GuardedMutationNotSent() => const StartRejected(),
        _ => throw error,
      };

  /// A failure of the command itself.
  PlaybackStartOutcome _afterSend(Object error) {
    if (error is SpotifyApiException) {
      final status = error.statusCode;
      if (status == 404) {
        return const StartUnavailable(UnavailableReason.noActiveDevice);
      }
      // No answer or a server error: the command may have been applied.
      if (status == null || status >= 500) return const StartUnknown();
    }
    return _beforeCommand(error);
  }

  Future<PlaybackStartOutcome> _observe(StartTarget target) async {
    var missing = MissingObservation.noState;
    PlayerSnapshot? last;
    for (var attempt = 0; attempt < verificationAttempts; attempt++) {
      await _sleep(PlaybackActionRunner.verificationInterval);
      final PlayerSnapshot? snapshot;
      try {
        snapshot = await api.getPlayerState();
      } on Object {
        return const StartAccepted(MissingObservation.unreadable);
      }
      if (snapshot == null) {
        missing = MissingObservation.noState;
        continue;
      }
      last = snapshot;
      if (_isPlaying(target, snapshot)) {
        debugPrint('[start] observed after read ${attempt + 1} of '
            '$verificationAttempts: ${_describe(target, snapshot)}');
        return StartVerified(nowPlaying: snapshot.track);
      }
      missing = MissingObservation.contradicted;
    }
    debugPrint('[start] not observed in $verificationAttempts reads: '
        '${last == null ? 'no state' : _describe(target, last)}');
    return StartAccepted(missing);
  }

  /// What the last read showed against the target, for the device log:
  /// Spotify URIs and flags only, no tokens or account data.
  static String _describe(StartTarget target, PlayerSnapshot observed) =>
      'target=${target.uri} playing=${observed.isPlaying} '
      'context=${observed.contextUri} track=${observed.track?.uri}';

  /// The observed state shows the target itself playing: the track URI for a
  /// track, the context URI for an artist, album or playlist.
  static bool _isPlaying(StartTarget target, PlayerSnapshot observed) {
    if (!observed.isPlaying) return false;
    return switch (target) {
      StartTrack(:final uri) => observed.track?.uri == uri,
      StartContext(:final uri) => observed.contextUri == uri,
    };
  }
}
