/// Clock seams for blacklist playback policy.
///
/// Deadlines in a running process use [PlaybackPolicyMonotonicClock]. UTC is
/// retained only for durable journal records and restart recovery.
abstract interface class PlaybackPolicyMonotonicClock {
  Duration now();
}

abstract interface class PlaybackPolicyUtcClock {
  DateTime nowUtc();
}

class SystemPlaybackPolicyMonotonicClock
    implements PlaybackPolicyMonotonicClock {
  SystemPlaybackPolicyMonotonicClock() : _watch = Stopwatch()..start();

  final Stopwatch _watch;

  @override
  Duration now() => _watch.elapsed;
}

class SystemPlaybackPolicyUtcClock implements PlaybackPolicyUtcClock {
  const SystemPlaybackPolicyUtcClock();

  @override
  DateTime nowUtc() => DateTime.now().toUtc();
}

/// A deadline anchored once. Calling code must retain this instance through
/// reads and retries; there is deliberately no renewal operation.
class PlaybackPolicyDeadline {
  const PlaybackPolicyDeadline._({
    required this.anchor,
    required this.expiresAt,
  });

  factory PlaybackPolicyDeadline.fromAnchor({
    required Duration anchor,
    required Duration lifetime,
  }) {
    return PlaybackPolicyDeadline._(
      anchor: anchor,
      expiresAt: anchor + lifetime,
    );
  }

  factory PlaybackPolicyDeadline.fromMonotonicClock({
    required PlaybackPolicyMonotonicClock clock,
    required Duration lifetime,
  }) => PlaybackPolicyDeadline.fromAnchor(
    anchor: clock.now(),
    lifetime: lifetime,
  );

  final Duration anchor;
  final Duration expiresAt;

  /// Equality is expired: eligibility is strictly before the deadline.
  bool isEligibleAt(Duration now) => now < expiresAt;
}

/// Durable UTC evidence used when reopening the request journal.
class PlaybackPolicyUtcCheckpoint {
  const PlaybackPolicyUtcCheckpoint({
    required this.createdAt,
    required this.expiresAt,
    required this.journalCheckpoint,
  });

  final DateTime createdAt;
  final DateTime expiresAt;
  final DateTime journalCheckpoint;

  /// Restores durable evidence through the injected UTC clock.
  ///
  /// Callers reopening a journal must use this seam so rollback and forward
  /// jump handling never reads wall time implicitly.
  PlaybackPolicyRestoreDisposition restore({
    required PlaybackPolicyUtcClock clock,
  }) => _restoreAt(clock.nowUtc());

  PlaybackPolicyRestoreDisposition _restoreAt(DateTime nowUtc) {
    if (nowUtc.isBefore(journalCheckpoint)) {
      return PlaybackPolicyRestoreDisposition.clockUncertain;
    }
    if (!nowUtc.isBefore(expiresAt)) {
      return PlaybackPolicyRestoreDisposition.expired;
    }
    return PlaybackPolicyRestoreDisposition.eligible;
  }
}

enum PlaybackPolicyRestoreDisposition { eligible, expired, clockUncertain }
