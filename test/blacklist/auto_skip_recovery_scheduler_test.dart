import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/blacklist/auto_skip_recovery_scheduler.dart';

import '../fixtures/blacklist_auto_skip/auto_skip_scheduling_fixtures.dart';

void main() {
  test(
    'coalesces adjacent recovery requests into one fresh reconsideration',
    () async {
      var calls = 0;
      final scheduledCallbacks = <void Function()>[];
      final scheduler = AutoSkipRecoveryScheduler(
        fastReconsiderationCadence:
            AutoSkipSchedulingFixtures.fastReconsiderationCadence,
        degradedRecoveryCadence:
            AutoSkipSchedulingFixtures.degradedRecoveryCadence,
        fastReconsiderationBurstDecisions:
            AutoSkipSchedulingFixtures.fastBurstDecisionLimit,
        reconsider: () async => calls++,
        scheduleTimer: (_, callback) {
          scheduledCallbacks.add(callback);
          return _FixtureTimer();
        },
      );
      scheduler.requestRecovery();
      scheduler.requestRecovery();
      expect(scheduledCallbacks, hasLength(1));
      // Fire every recorded callback, so a second timer cannot hide.
      for (final callback in scheduledCallbacks) {
        callback();
      }
      await Future<void>.delayed(Duration.zero);
      expect(calls, 1);
      await scheduler.dispose();
    },
  );

  test(
    'uses the named fast burst then degraded cadence without stopping',
    () async {
      final scheduledCadences = <Duration>[];
      final timers = <_FixtureTimer>[];
      final scheduler = AutoSkipRecoveryScheduler(
        fastReconsiderationCadence:
            AutoSkipSchedulingFixtures.fastReconsiderationCadence,
        degradedRecoveryCadence:
            AutoSkipSchedulingFixtures.degradedRecoveryCadence,
        fastReconsiderationBurstDecisions:
            AutoSkipSchedulingFixtures.fastBurstDecisionLimit,
        reconsider: () async {},
        scheduleTimer: (cadence, callback) {
          scheduledCadences.add(cadence);
          final timer = _FixtureTimer(callback);
          timers.add(timer);
          return timer;
        },
      );

      for (final _
          in AutoSkipSchedulingFixtures.expectedBurstThenDegradedCadences) {
        scheduler.requestRecovery(completedAutomaticDecision: true);
        timers.last.fire();
        await Future<void>.delayed(Duration.zero);
      }

      expect(
        scheduledCadences,
        AutoSkipSchedulingFixtures.expectedBurstThenDegradedCadences,
      );
      await scheduler.dispose();
    },
  );

  test(
    'a slow-cadence request skips the fast burst after a completed decision',
    () async {
      final scheduledCadences = <Duration>[];
      final scheduler = AutoSkipRecoveryScheduler(
        fastReconsiderationCadence:
            AutoSkipSchedulingFixtures.fastReconsiderationCadence,
        degradedRecoveryCadence:
            AutoSkipSchedulingFixtures.degradedRecoveryCadence,
        fastReconsiderationBurstDecisions:
            AutoSkipSchedulingFixtures.fastBurstDecisionLimit,
        reconsider: () async {},
        scheduleTimer: (cadence, callback) {
          scheduledCadences.add(cadence);
          return _FixtureTimer(callback);
        },
      );

      scheduler.requestRecovery(completedAutomaticDecision: true);
      scheduler.cancelPendingRecovery();
      scheduler.requestRecovery(slowCadenceOnly: true);

      expect(scheduledCadences, <Duration>[
        AutoSkipSchedulingFixtures.fastReconsiderationCadence,
        AutoSkipSchedulingFixtures.degradedRecoveryCadence,
      ]);
      await scheduler.dispose();
    },
  );
}

class _FixtureTimer implements Timer {
  final void Function()? _callback;
  var _active = true;

  _FixtureTimer([this._callback]);

  void fire() {
    if (!_active) return;
    _active = false;
    _callback?.call();
  }

  @override
  bool get isActive => _active;
  @override
  int get tick => 0;
  @override
  void cancel() => _active = false;
}
