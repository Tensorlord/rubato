/// The run-generation fence of a caller that may be retired while a playback
/// command is on its way. It answers whether a Spotify request that changes
/// something (transfer, play, pause, next, previous, seek, volume) may still be
/// sent.
///
/// A port consults it after each await and immediately before each such
/// request. Once it answers false nothing further is sent: the port throws
/// [MutationFenced]. A caller without a fence (the Home buttons) uses
/// [openFence].
typedef MutationFence = bool Function();

/// The fence of a caller that is never retired.
bool openFence() => true;

/// Thrown by a playback port when its [MutationFence] closed before a request
/// that changes something was sent. It is never thrown after a request was
/// sent for the command: from then on the outcome is completed or unknown.
class MutationFenced implements Exception {
  const MutationFenced({this.earlierSent = false});

  /// True when an earlier request of the same command already left (the
  /// transfer that makes the phone active), so the command as a whole is not
  /// "nothing sent".
  final bool earlierSent;

  @override
  String toString() => 'MutationFenced(earlierSent: $earlierSent)';
}

/// Throws [MutationFenced] unless [fence] still admits a send.
void ensureFenceOpen(MutationFence fence, {bool earlierSent = false}) {
  if (!fence()) throw MutationFenced(earlierSent: earlierSent);
}
