import 'package:rubato/blacklist/auto_skip_service.dart';

/// Independently authored fail-closed/recovery outcomes for one event at a
/// time. The succeeding event is a new live decision, not a retry of a send.
abstract final class AutoSkipFailureFixtures {
  static const AutoSkipServiceHealth expectedDegradedHealth =
      AutoSkipServiceHealth.degraded;
  static const AutoSkipServiceHealth expectedRecoveredHealth =
      AutoSkipServiceHealth.active;
  static const AutoSkipDegradation expectedStoreDegradation =
      AutoSkipDegradation.durableBlacklistRead;
  static const AutoSkipDegradation expectedLiveReadDegradation =
      AutoSkipDegradation.livePlaybackRead;
  static const int noAutomaticMutation = 0;
  static const int oneRecoveredAutomaticMutation = 1;
}
