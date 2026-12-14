import 'dart:async';

/// One cancellable recovery owner for automatic-skip arbitration.
///
/// It never retains an event payload: each scheduled callback must acquire a
/// fresh live observation itself. Repeated suppression coalesces to one
/// callback, and disposal prevents a late timer from restarting enforcement.
class AutoSkipRecoveryScheduler {
  AutoSkipRecoveryScheduler({
    required this.fastReconsiderationCadence,
    required this.degradedRecoveryCadence,
    required this.fastReconsiderationBurstDecisions,
    required this.reconsider,
    Timer Function(Duration, void Function())? scheduleTimer,
  }) : _scheduleTimer = scheduleTimer ?? _defaultTimer;

  /// A bounded fast burst gives a confirmed successor a prompt re-read;
  /// later decisions use the slower degraded cadence.
  final Duration fastReconsiderationCadence;
  final Duration degradedRecoveryCadence;
  final int fastReconsiderationBurstDecisions;
  final Future<void> Function() reconsider;
  final Timer Function(Duration, void Function()) _scheduleTimer;
  Timer? _timer;
  Future<void> _tail = Future<void>.value();
  bool _disposed = false;
  int _completedAutomaticDecisions = 0;

  static Timer _defaultTimer(Duration delay, void Function() callback) =>
      Timer(delay, callback);

  /// Asks for one fresh reconsideration. [slowCadenceOnly] skips the fast
  /// burst: the caller has no sign that a guard opens soon (a refused send
  /// whose wait ends after the foreground deadline), so a quick retry would
  /// only add reads to a rate-limited client.
  void requestRecovery({
    bool completedAutomaticDecision = false,
    bool slowCadenceOnly = false,
  }) {
    if (_disposed) return;
    if (completedAutomaticDecision) _completedAutomaticDecisions++;
    if (_timer != null) return;
    final useFastCadence =
        !slowCadenceOnly &&
        _completedAutomaticDecisions > 0 &&
        _completedAutomaticDecisions <= fastReconsiderationBurstDecisions;
    final cadence = useFastCadence
        ? fastReconsiderationCadence
        : degradedRecoveryCadence;
    _timer = _scheduleTimer(cadence, () {
      _timer = null;
      if (_disposed) return;
      _tail = _tail.then((_) => reconsider()).catchError((_) {});
    });
  }

  /// Retires a pending callback when its source or authorization context is
  /// no longer authoritative. An already-running reconsideration remains
  /// serialized, and must re-read current playback before it can act.
  void cancelPendingRecovery() {
    _timer?.cancel();
    _timer = null;
  }

  /// A genuinely different, freshly confirmed URI ends this recovery episode
  /// and permits the next bounded fast burst.
  void resetAfterConfirmedTransition() => _completedAutomaticDecisions = 0;

  Future<void> dispose() async {
    _disposed = true;
    cancelPendingRecovery();
    await _tail;
  }
}
