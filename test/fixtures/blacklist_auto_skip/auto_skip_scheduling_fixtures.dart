import 'package:rubato/blacklist/policy/playback_policy_configuration.dart';

import '../blacklist_policy_configuration/playback_policy_configuration_fixtures.dart';

/// Independently named cadence oracle for automatic recovery. The short
/// cadence equals the global gap between skips; the longer cadence is the
/// validated degraded-recovery interval after the bounded burst is spent.
abstract final class AutoSkipSchedulingFixtures {
  static const int fastBurstDecisionLimit = 2;
  static const Duration fastReconsiderationCadence = Duration(seconds: 3);
  static const Duration degradedRecoveryCadence = Duration(seconds: 30);
  static const Duration uriCooldown = Duration(seconds: 15);

  static final PlaybackPolicyConfiguration servicePolicy =
      PlaybackPolicyConfigurationFixtures.baseline().copyWith(
        fastReconsiderationBurstDecisions: fastBurstDecisionLimit,
        degradedRecoveryInterval: degradedRecoveryCadence,
        globalAutoSkipGap: fastReconsiderationCadence,
        sameUriAutoSkipCooldown: uriCooldown,
      );

  static const List<Duration> expectedBurstThenDegradedCadences = <Duration>[
    fastReconsiderationCadence,
    fastReconsiderationCadence,
    degradedRecoveryCadence,
  ];
}
