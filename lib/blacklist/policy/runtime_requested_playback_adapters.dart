import 'playback_policy_clock.dart';
import 'requested_playback_ledger.dart';

/// Process-local request identity allocator. The durable ledger pairs this
/// opaque ordinal with authorization/admission order; it is never provider or
/// account identity and never leaves local storage.
class RuntimeRequestedPlaybackRequestIdAllocator
    implements RequestedPlaybackRequestIdAllocator {
  RuntimeRequestedPlaybackRequestIdAllocator({DateTime Function()? now})
      : _now = now ?? DateTime.now;

  final DateTime Function() _now;
  int _next = 0;

  @override
  String allocateRequestId() =>
      'requested-${_now().toUtc().microsecondsSinceEpoch}-${_next++}';
}

class RuntimePlaybackPolicyMonotonicClock
    implements PlaybackPolicyMonotonicClock {
  RuntimePlaybackPolicyMonotonicClock() : _watch = Stopwatch()..start();
  final Stopwatch _watch;
  @override
  Duration now() => _watch.elapsed;
}

class RuntimePlaybackPolicyUtcClock implements PlaybackPolicyUtcClock {
  const RuntimePlaybackPolicyUtcClock();
  @override
  DateTime nowUtc() => DateTime.now().toUtc();
}
