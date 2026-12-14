import 'package:dio/dio.dart';
import 'package:flutter/foundation.dart';

import '../core/config.dart';
import '../spotify/models.dart';
import '../spotify/playback_requests.dart';
import '../spotify/spotify_api.dart';
import '../spotify/spotify_exceptions.dart';
import 'mutation_fence.dart';
import 'phone_activation.dart';
import 'voice_mutation_dispatcher.dart';

/// Playback actions with typed, verified outcomes. An action enumerates the
/// controllable devices, sends one command and then looks at the playback
/// state Spotify reports. A request Spotify accepted is a different outcome
/// from a state observed afterwards; a track name is only ever carried by an
/// outcome that observed it.

enum PlaybackAction {
  pause,
  resume,
  skipToNext,
  skipToPrevious,
  volumeUp,
  volumeDown;

  bool get isSkip => this == skipToNext || this == skipToPrevious;
  bool get isVolume => this == volumeUp || this == volumeDown;
}

/// Why no command was sent or why Spotify had nothing to carry it out.
enum UnavailableReason {
  /// The device list is empty (Spotify closed or no session).
  noDevice,

  /// Devices exist but none of them is the active one, and the one transfer
  /// to this phone was not possible or did not take effect.
  noActiveDevice,

  /// Devices exist but none of them is active, and none (or more than one)
  /// is this phone, so there is nothing to transfer playback to.
  phoneNotListed,

  /// Every listed device, or the forced one, refuses Web API commands.
  deviceRestricted,

  /// The phone is the active device and Spotify has nothing loaded to resume
  /// or skip: nothing was sent and nothing was started.
  nothingToPlay,

  /// Spotify refuses a volume change on this device and the Android music
  /// stream cannot stand in for it (the target is not this phone, or the
  /// system volume could not be changed).
  volumeNotControllable,
}

/// What the observation after an accepted request did not show.
enum MissingObservation {
  /// The state was read and still differs from what the action should cause.
  contradicted,

  /// No playback state was reported (204 or no track).
  noState,

  /// The state could not be read.
  unreadable,
}

sealed class PlaybackOutcome {
  const PlaybackOutcome(this.action);

  final PlaybackAction action;
}

/// The volume a volume step ended at, as read back: [percent] of the range,
/// and whether it is the Android music stream ([system]) rather than the
/// Spotify device volume.
final class ObservedVolume {
  const ObservedVolume(this.percent, {required this.system});

  final int percent;
  final bool system;
}

/// The playback state observed afterwards shows the requested effect.
/// [nowPlaying] is set for a skip only. [alreadyInState] is true when Spotify
/// refused a pause or resume with its restriction response and the observed
/// state already was the requested one: nothing changed and nothing needed to.
/// [volume] is set for a volume step only.
final class PlaybackVerified extends PlaybackOutcome {
  const PlaybackVerified(
    super.action, {
    this.nowPlaying,
    this.alreadyInState = false,
    this.volume,
  });

  final TrackSummary? nowPlaying;
  final bool alreadyInState;
  final ObservedVolume? volume;
}

/// Spotify accepted the request; the state observed afterwards does not
/// confirm the effect (yet). Nothing about the new state may be stated.
final class PlaybackAccepted extends PlaybackOutcome {
  const PlaybackAccepted(super.action, this.missing);

  final MissingObservation missing;
}

/// The request was sent and no definite answer came back (timeout, network
/// failure, server error): it may or may not have been applied.
final class PlaybackUnknown extends PlaybackOutcome {
  const PlaybackUnknown(super.action);
}

/// No command was sent, or Spotify had no device to run it on.
final class PlaybackUnavailable extends PlaybackOutcome {
  const PlaybackUnavailable(super.action, this.reason);

  final UnavailableReason reason;
}

/// 403: the account or the player state does not allow the command. A
/// pause or resume refused because the player is already in that state is
/// [PlaybackVerified] instead, when the observed state shows it. [statusCode]
/// is the HTTP status of the refusal, for the device log.
final class PlaybackAccessDenied extends PlaybackOutcome {
  const PlaybackAccessDenied(super.action, {this.statusCode});

  final int? statusCode;
}

/// 401 that a token refresh did not cure, or a dead session.
final class PlaybackAuthorizationRequired extends PlaybackOutcome {
  const PlaybackAuthorizationRequired(super.action);
}

/// 429 and the backoff ladder is exhausted.
final class PlaybackRateLimited extends PlaybackOutcome {
  const PlaybackRateLimited(super.action);
}

/// Spotify answered with another definite failure (other 4xx), or a read
/// before the command failed so the command was not sent.
final class PlaybackRejected extends PlaybackOutcome {
  const PlaybackRejected(super.action, {this.statusCode});

  final int? statusCode;
}

/// Why [devices] cannot carry a command, or null when a controllable target
/// exists. [forced] is the device id of the "force this phone" setting, or
/// null to target the active device. Shared by every command that is sent to
/// a device (transport actions and starting playback).
UnavailableReason? unavailableReasonOf(List<Device> devices, String? forced) {
  if (devices.isEmpty) return UnavailableReason.noDevice;
  final controllable =
      devices.where((d) => !d.isRestricted).toList(growable: false);
  if (forced != null) {
    final target = devices.where((d) => d.id == forced).toList();
    if (target.isEmpty) return UnavailableReason.noDevice;
    return target.first.isRestricted ? UnavailableReason.deviceRestricted : null;
  }
  if (controllable.isEmpty) return UnavailableReason.deviceRestricted;
  if (!controllable.any((d) => d.isActive)) {
    return UnavailableReason.noActiveDevice;
  }
  return null;
}

/// Port of the playback capability used by the voice tools and the
/// controller.
abstract interface class PlaybackActionPort {
  /// Runs [action]. [fence] is consulted after each await and immediately
  /// before each request that changes something (the transfer, the command, a
  /// seek, a volume change), and a request that waits out a 429 or a 401
  /// refresh is checked again before it is sent; once it answers false nothing
  /// further is sent and [MutationFenced] is thrown. The default never closes.
  Future<PlaybackOutcome> perform(
    PlaybackAction action, {
    MutationFence fence = openFence,
  });
}

/// The Android music stream (`AudioManager.STREAM_MUSIC`) of this phone, the
/// volume the Home buttons step when Spotify refuses its own volume control.
abstract interface class SystemVolumePort {
  /// Moves the music stream by [deltaPercent] of its range and returns the
  /// level read back afterwards as a percent; null when it cannot be changed.
  Future<int?> step(int deltaPercent);
}

/// Runs the actions against [SpotifyApi]. It keeps no state between calls:
/// every call enumerates the devices and reads the playback state again, so a
/// device or a verification from an earlier call is never reused.
class PlaybackActionRunner implements PlaybackActionPort {
  PlaybackActionRunner({
    required this.api,
    required this.forcedDeviceId,
    this.phoneNames,
    this.systemVolume,
    Future<void> Function(Duration delay)? sleep,
    VoiceMutationDispatcher? mutations,
  })  : _sleep = sleep ?? Future.delayed,
        _mutations = mutations ??
            VoiceMutationDispatcher(api: api, forcedDeviceId: forcedDeviceId);

  final SpotifyApi api;

  /// The guarded transport a command with a fence that can close sends its
  /// requests through (see [CommandMutations]).
  final VoiceMutationDispatcher _mutations;

  /// The name Spotify lists for this phone. When set, a command that finds
  /// devices but no active one makes this phone active first (one transfer
  /// that is then waited for, see [PhoneActivation]); null never transfers.
  final Future<List<String>> Function()? phoneNames;

  /// The music stream of this phone for a volume step Spotify refuses; null
  /// has no such fallback (the step then ends as `volumeNotControllable`).
  final SystemVolumePort? systemVolume;

  /// The device id the "force this phone" setting selects, read at every
  /// call; null targets the active device.
  final String? Function() forcedDeviceId;

  final Future<void> Function(Duration delay) _sleep;

  /// Spotify reports the new state a moment after it accepted a command:
  /// the observation is retried this many times, [verificationInterval]
  /// apart. Internal limits, not settings.
  static const int verificationAttempts = 4;
  static const Duration verificationInterval = Duration(milliseconds: 500);

  /// Previous track: Spotify restarts the current track when it has played
  /// for more than a few seconds, and goes to the one before it otherwise. A
  /// position that moved back to within this window of the start, on the same
  /// track, shows the restart.
  static const int restartWindowMs = 3000;

  /// Spotify's refusal of a volume change on a device that has none
  /// (`403 Player command failed: Cannot control device volume`, reason
  /// `VOLUME_CONTROL_DISALLOW`; both are fixed Spotify tokens).
  static const String _volumeRefusalMessage =
      'Player command failed: Cannot control device volume';
  static const String _volumeRefusalReason = 'VOLUME_CONTROL_DISALLOW';

  @override
  Future<PlaybackOutcome> perform(
    PlaybackAction action, {
    MutationFence fence = openFence,
  }) async {
    ensureFenceOpen(fence);
    var forced = forcedDeviceId();
    final PlayerSnapshot? before;
    var transferSent = false;
    try {
      final target = await resolveCommandDevice(
        api: api,
        devices: await api.getDevices(),
        forced: forced,
        phoneNames: phoneNames,
        sleep: _sleep,
        fence: fence,
        mutations: _mutations,
      );
      final PlayerSnapshot? activated;
      switch (target) {
        case CommandDeviceReady(:final deviceId, :final activatedState):
          forced = deviceId;
          activated = activatedState;
          transferSent = activatedState != null;
        case CommandDeviceUnavailable(:final reason):
          return PlaybackUnavailable(action, reason);
      }
      // A skip is verified against the track playing before it, a volume step
      // starts from the volume Spotify reports now. After a transfer the state
      // read that showed the phone active is that baseline (a read from before
      // the transfer says nothing about the phone).
      before = action.isSkip || action.isVolume
          ? activated ?? await api.getPlayerState()
          : null;
      // Resume and skips need something loaded. The state is known after a
      // transfer, and for a skip from its baseline; an unreadable (204) state
      // is not treated as "nothing".
      final known = before ?? activated;
      if (known != null &&
          !known.hasItem &&
          (action == PlaybackAction.resume || action.isSkip)) {
        return PlaybackUnavailable(action, UnavailableReason.nothingToPlay);
      }
    } on Object catch (error) {
      return _beforeCommand(action, error);
    }

    if (action.isVolume) {
      return _stepVolume(action, forced, before, fence, transferSent);
    }

    ensureFenceOpen(fence, earlierSent: transferSent);
    try {
      await _send(action, forced, CommandMutations(_mutations, fence),
          earlierSent: transferSent);
    } on Object catch (error) {
      if (_isAlreadyInStateRefusal(action, error)) {
        final verified = await _alreadyInState(action);
        if (verified != null) return verified;
      }
      final failure = _afterSend(action, error);
      if (action == PlaybackAction.skipToPrevious &&
          (failure is PlaybackAccessDenied || failure is PlaybackRejected)) {
        return _restartTrack(action, forced, before, failure, fence);
      }
      return failure;
    }
    return _observe(action, before);
  }

  /// Previous that Spotify refused with a definite 4xx (other than 401, 404
  /// and 429, which keep their own outcomes): on the first track of a context
  /// Spotify refuses `previous` instead of restarting the track (observed on a
  /// phone at every attempt). That refusal is treated as "restart the track", so
  /// the track is sought to its start on the same device and the restart is
  /// verified by the position reset.
  /// The refusal is decided from the typed status, never from message text;
  /// the refusal that follows from another cause fails the seek as well and
  /// ends as the seek's own typed outcome. No retry, no second transfer.
  Future<PlaybackOutcome> _restartTrack(
    PlaybackAction action,
    String? forced,
    PlayerSnapshot? before,
    PlaybackOutcome refused,
    MutationFence fence,
  ) async {
    final status = switch (refused) {
      PlaybackAccessDenied(:final statusCode) => statusCode,
      PlaybackRejected(:final statusCode) => statusCode,
      _ => null,
    };
    debugPrint('[playback] previous refused, status $status: '
        'restarting the track');
    // The refused previous request already left.
    ensureFenceOpen(fence, earlierSent: true);
    try {
      await CommandMutations(_mutations, fence).send(
        () => PlaybackRequests.seek(0, deviceId: forced),
        () => api.seek(0, deviceId: forced),
        earlierSent: true,
      );
    } on Object catch (error) {
      return _afterSend(action, error);
    }
    return _observe(action, before, restart: true);
  }

  Future<void> _send(
    PlaybackAction action,
    String? forced,
    CommandMutations mutations, {
    required bool earlierSent,
  }) =>
      switch (action) {
        PlaybackAction.pause => mutations.send(
            () => PlaybackRequests.pause(deviceId: forced),
            () => api.pause(deviceId: forced),
            earlierSent: earlierSent),
        PlaybackAction.resume => mutations.send(
            () => PlaybackRequests.play(deviceId: forced),
            () => api.play(deviceId: forced),
            earlierSent: earlierSent),
        PlaybackAction.skipToNext => mutations.send(
            () => PlaybackRequests.next(deviceId: forced),
            () => api.next(deviceId: forced),
            earlierSent: earlierSent),
        PlaybackAction.skipToPrevious => mutations.send(
            () => PlaybackRequests.previous(deviceId: forced),
            () => api.previous(deviceId: forced),
            earlierSent: earlierSent),
        PlaybackAction.volumeUp ||
        PlaybackAction.volumeDown =>
          throw StateError('a volume step is not a transport command'),
      };

  /// One volume step. The level to start from is the active device's entry in
  /// [state] (read after the transfer took effect, never before it). Spotify's
  /// own volume is used when the device reports it can be set (`supports_volume`
  /// is not false and a level is reported) and Spotify does not refuse; the
  /// Android music stream is used when Spotify refuses and the device is this
  /// phone. The step ends verified only on a level that was read back.
  Future<PlaybackOutcome> _stepVolume(
    PlaybackAction action,
    String? forced,
    PlayerSnapshot? state,
    MutationFence fence,
    bool transferSent,
  ) async {
    final delta = action == PlaybackAction.volumeUp
        ? AppConfig.volumeStep
        : -AppConfig.volumeStep;
    final device = state?.device;
    if (device == null) {
      return PlaybackUnavailable(action, UnavailableReason.noActiveDevice);
    }
    final level = device.volumePercent;
    if (device.supportsVolume == false || level == null) {
      return _stepSystemVolume(action, device, delta, fence, transferSent);
    }
    final target = (level + delta).clamp(0, 100).toInt();
    ensureFenceOpen(fence, earlierSent: transferSent);
    try {
      await CommandMutations(_mutations, fence).send(
        () => PlaybackRequests.volume(target, deviceId: forced),
        () => api.setVolume(target, deviceId: forced),
        earlierSent: transferSent,
      );
    } on Object catch (error) {
      if (_isVolumeRefusal(error)) {
        return _stepSystemVolume(action, device, delta, fence, transferSent);
      }
      return _afterSend(action, error);
    }
    return _observe(action, null, expectedVolume: target);
  }

  Future<PlaybackOutcome> _stepSystemVolume(
    PlaybackAction action,
    Device device,
    int delta,
    MutationFence fence,
    bool transferSent,
  ) async {
    final port = systemVolume;
    final names = await phoneNames?.call() ?? const <String>[];
    final isThisPhone = PhoneActivation.phoneIn(<Device>[device], names) != null;
    if (port == null || !isThisPhone) {
      return PlaybackUnavailable(
          action, UnavailableReason.volumeNotControllable);
    }
    ensureFenceOpen(fence, earlierSent: transferSent);
    final percent = await port.step(delta);
    if (percent == null) {
      return PlaybackUnavailable(
          action, UnavailableReason.volumeNotControllable);
    }
    return PlaybackVerified(action,
        volume: ObservedVolume(percent, system: true));
  }

  /// Spotify answers a pause on a paused player (and a resume on a playing
  /// one) with 403 `Player command failed: Restriction violated` and the
  /// reason `UNKNOWN`. Other 403 causes carry another message or a reason that
  /// names the cause (`PREMIUM_REQUIRED`, `DEVICE_NOT_CONTROLLABLE`). Both
  /// fields are fixed Spotify tokens, not free text. The refusal alone proves
  /// nothing: [_alreadyInState] still has to observe the requested state.
  static const String _restrictionMessage =
      'Player command failed: Restriction violated';
  static const Set<String> _restrictionReasons = <String>{
    'UNKNOWN',
    'ALREADY_PAUSED',
    'ALREADY_PLAYING',
    'NOT_PAUSED',
  };

  bool _isAlreadyInStateRefusal(PlaybackAction action, Object error) {
    if (action != PlaybackAction.pause && action != PlaybackAction.resume) {
      return false;
    }
    final detail = _refusalDetail(error);
    if (detail == null) return false;
    return detail['message'] == _restrictionMessage &&
        _restrictionReasons.contains(detail['reason']);
  }

  /// A 403 whose body is Spotify's volume refusal: its fixed message or its
  /// fixed reason.
  bool _isVolumeRefusal(Object error) {
    final detail = _refusalDetail(error);
    if (detail == null) return false;
    return detail['message'] == _volumeRefusalMessage ||
        detail['reason'] == _volumeRefusalReason;
  }

  /// The `error` object of a 403 answer, or null for any other failure.
  Map<String, dynamic>? _refusalDetail(Object error) {
    if (error is! SpotifyApiException || error.statusCode != 403) return null;
    final cause = error.cause;
    final body = cause is DioException ? cause.response?.data : null;
    final detail = body is Map<String, dynamic> ? body['error'] : null;
    return detail is Map<String, dynamic> ? detail : null;
  }

  /// One fresh read of the playback state after the refusal: verified only
  /// when it already is the requested one. Any other result, including a
  /// failed or empty read, leaves the refusal to be reported as it is.
  Future<PlaybackVerified?> _alreadyInState(PlaybackAction action) async {
    final PlayerSnapshot? snapshot;
    try {
      snapshot = await api.getPlayerState();
    } on Object {
      return null;
    }
    if (snapshot == null) return null;
    final verified = _verified(action, null, snapshot);
    if (verified == null) return null;
    return PlaybackVerified(action, alreadyInState: true);
  }

  /// A failure before the command was sent: nothing was changed.
  PlaybackOutcome _beforeCommand(PlaybackAction action, Object error) =>
      switch (error) {
        AuthRequiredException() => PlaybackAuthorizationRequired(action),
        RateLimitedException() => PlaybackRateLimited(action),
        SpotifyApiException(:final statusCode) when statusCode == 401 =>
          PlaybackAuthorizationRequired(action),
        SpotifyApiException(:final statusCode) when statusCode == 429 =>
          PlaybackRateLimited(action),
        SpotifyApiException(:final statusCode) when statusCode == 403 =>
          PlaybackAccessDenied(action, statusCode: statusCode),
        SpotifyApiException(:final statusCode) =>
          PlaybackRejected(action, statusCode: statusCode),
        GuardedMutationNotSent() => PlaybackRejected(action),
        _ => throw error,
      };

  /// A failure of the command itself.
  PlaybackOutcome _afterSend(PlaybackAction action, Object error) {
    if (error is SpotifyApiException) {
      final status = error.statusCode;
      if (status == 404) {
        return PlaybackUnavailable(action, UnavailableReason.noActiveDevice);
      }
      // No answer or a server error: the command may have been applied.
      if (status == null || status >= 500) return PlaybackUnknown(action);
    }
    return _beforeCommand(action, error);
  }

  Future<PlaybackOutcome> _observe(
    PlaybackAction action,
    PlayerSnapshot? before, {
    int? expectedVolume,
    bool restart = false,
  }) async {
    var missing = MissingObservation.noState;
    for (var attempt = 0; attempt < verificationAttempts; attempt++) {
      await _sleep(verificationInterval);
      final PlayerSnapshot? snapshot;
      try {
        snapshot = await api.getPlayerState();
      } on Object {
        return PlaybackAccepted(action, MissingObservation.unreadable);
      }
      if (snapshot == null) {
        missing = MissingObservation.noState;
        continue;
      }
      final verified = restart
          ? _verifiedRestart(action, before, snapshot)
          : _verified(action, before, snapshot, expectedVolume);
      if (verified != null) return verified;
      missing = MissingObservation.contradicted;
    }
    return PlaybackAccepted(action, missing);
  }

  /// A restart (seek to 0 after a refused previous) is shown by the same
  /// track playing within [restartWindowMs] of its start. A position that is
  /// not below the baseline shows the restart only when the baseline already
  /// was that close to the start (the state read right after the seek can
  /// still be the old one, which is then indistinguishable).
  PlaybackVerified? _verifiedRestart(
    PlaybackAction action,
    PlayerSnapshot? before,
    PlayerSnapshot observed,
  ) {
    final previous = before?.track;
    final now = observed.track;
    if (previous == null || now == null || now.uri != previous.uri) return null;
    final was = before?.progressMs;
    final at = observed.progressMs;
    if (was == null || at == null || at > restartWindowMs) return null;
    return at < was || was <= restartWindowMs
        ? PlaybackVerified(action, nowPlaying: now)
        : null;
  }

  PlaybackVerified? _verified(
    PlaybackAction action,
    PlayerSnapshot? before,
    PlayerSnapshot observed, [
    int? expectedVolume,
  ]) {
    switch (action) {
      case PlaybackAction.pause:
        return observed.isPlaying ? null : PlaybackVerified(action);
      case PlaybackAction.resume:
        return observed.isPlaying ? PlaybackVerified(action) : null;
      case PlaybackAction.skipToNext:
        final previous = before?.track;
        final now = observed.track;
        if (previous == null || now == null) return null;
        if (now.uri.isEmpty || now.uri == previous.uri) return null;
        return PlaybackVerified(action, nowPlaying: now);
      case PlaybackAction.skipToPrevious:
        final previous = before?.track;
        final now = observed.track;
        if (previous == null || now == null || now.uri.isEmpty) return null;
        if (now.uri != previous.uri) {
          return PlaybackVerified(action, nowPlaying: now);
        }
        // The same track: Spotify restarted it when the position moved back
        // to the start.
        final was = before?.progressMs;
        final at = observed.progressMs;
        if (was == null || at == null) return null;
        return at < was && at <= restartWindowMs
            ? PlaybackVerified(action, nowPlaying: now)
            : null;
      case PlaybackAction.volumeUp || PlaybackAction.volumeDown:
        final level = observed.device?.volumePercent;
        if (level == null || level != expectedVolume) return null;
        return PlaybackVerified(action,
            volume: ObservedVolume(level, system: false));
    }
  }
}
