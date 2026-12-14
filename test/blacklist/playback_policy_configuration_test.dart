import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/blacklist/policy/playback_policy_clock.dart';
import 'package:rubato/blacklist/policy/playback_policy_configuration.dart';
import 'package:rubato/core/config.dart';

import '../fixtures/blacklist_policy_configuration/playback_policy_configuration_fixtures.dart';

void main() {
  group('blacklist playback policy configuration', () {
    test('the policy manifest and application baseline validate', () {
      final manifest = PlaybackPolicyConfigurationFixtures.approvedManifest;
      expect(
        manifest.version,
        PlaybackPolicyConfigurationFixtures.approvedManifestVersion,
        reason: manifest.name,
      );
      expect(manifest.configuration.validate().isValid, isTrue);
      expect(AppConfig.blacklistPlaybackPolicy.validate().isValid, isTrue);
      final policy = AppConfig.blacklistPlaybackPolicy;
      expect(
        policy.pendingCapacityPerAuthorizationSession,
        PlaybackPolicyConfigurationFixtures.approvedPendingCapacity,
      );
      expect(
        policy.pendingQueueLifetime,
        PlaybackPolicyConfigurationFixtures.approvedQueueLifetime,
      );
      expect(
        policy.pendingDirectWindow,
        PlaybackPolicyConfigurationFixtures.approvedDirectWindow,
      );
      expect(
        policy.foregroundMutationAdmissionDeadline,
        PlaybackPolicyConfigurationFixtures.approvedForegroundDeadline,
      );
      expect(
        policy.provisionalMatchingHold,
        PlaybackPolicyConfigurationFixtures.approvedProvisionalHold,
      );
      expect(
        policy.foregroundUncertainReconciliation,
        PlaybackPolicyConfigurationFixtures.approvedUncertainReconciliation,
      );
      expect(
        policy.targetSnapshotMaximumAge,
        PlaybackPolicyConfigurationFixtures.approvedTargetAge,
      );
      expect(
        policy.dispatchSnapshotMaximumAge,
        PlaybackPolicyConfigurationFixtures.approvedDispatchAge,
      );
      expect(
        policy.activeBoundaryObservationInterval,
        PlaybackPolicyConfigurationFixtures.approvedObservationInterval,
      );
      expect(
        policy.maximumSameUriInferenceGap,
        PlaybackPolicyConfigurationFixtures.approvedInferenceGap,
      );
      expect(
        policy.nearStartEndTolerance,
        PlaybackPolicyConfigurationFixtures.approvedNearBoundaryTolerance,
      );
      expect(
        policy.ambiguityGrace,
        PlaybackPolicyConfigurationFixtures.approvedAmbiguityGrace,
      );
      expect(
        policy.noPlayerConfirmationReadCount,
        PlaybackPolicyConfigurationFixtures.approvedNullReadCount,
      );
      expect(
        policy.noPlayerConfirmationMinimumSpan,
        PlaybackPolicyConfigurationFixtures.approvedNullReadSpan,
      );
      expect(
        policy.fastReconsiderationBurstDecisions,
        PlaybackPolicyConfigurationFixtures.approvedFastDecisions,
      );
      expect(
        policy.degradedRecoveryInterval,
        PlaybackPolicyConfigurationFixtures.approvedRecoveryInterval,
      );
      expect(
        policy.globalAutoSkipGap,
        PlaybackPolicyConfigurationFixtures.approvedGlobalGap,
      );
      expect(
        policy.sameUriAutoSkipCooldown,
        PlaybackPolicyConfigurationFixtures.approvedUriCooldown,
      );
      expect(
        policy.missingHeaderBackoffLadder,
        PlaybackPolicyConfigurationFixtures.approvedBackoff,
      );
      expect(
        policy.requestTimeout,
        PlaybackPolicyConfigurationFixtures.approvedRequestTimeout,
      );
      expect(
        policy.blacklistCurrentCompletionDeadline,
        PlaybackPolicyConfigurationFixtures
            .approvedBlacklistCurrentCompletionDeadline,
      );
      expect(
        policy.activeBindingExpiryPolicy,
        manifest.expectedActiveBindingExpiryPolicy,
      );
      expect(
        policy.providerRetryAfterPolicy,
        manifest.expectedProviderRetryAfterPolicy,
      );
    });

    test('all documented validation boundaries accept their exact limits', () {
      for (final fixture
          in PlaybackPolicyConfigurationFixtures.acceptedBoundaries) {
        expect(
          fixture.configuration.validate().isValid,
          fixture.isValid,
          reason: fixture.name,
        );
      }
    });

    test('all documented validation boundaries reject named violations', () {
      expect(
        PlaybackPolicyConfiguration.validateCandidate(
          PlaybackPolicyConfigurationFixtures.invalidConfigurationType,
        ).errors,
        <String>[PlaybackPolicyConfigurationFixtures.invalidTypeError],
      );
      for (final fixture
          in PlaybackPolicyConfigurationFixtures.rejectedBoundaries) {
        final result = fixture.configuration.validate();
        expect(result.isValid, fixture.isValid, reason: fixture.name);
        expect(
          result.errors,
          contains(contains(fixture.expectedError)),
          reason: fixture.name,
        );
      }
    });

    test(
      'request timeout fixture produces its independently authored result',
      () {
        expect(
          PlaybackPolicyConfigurationFixtures.invalidRequestTimeoutConfiguration
              .validate()
              .errors,
          PlaybackPolicyConfigurationFixtures
              .expectedRequestTimeoutFailure
              .errors,
        );
      },
    );

    test('zero request timeout reports that zero is rejected', () {
      final fixture = PlaybackPolicyConfigurationFixtures.zeroRequestTimeout;
      expect(
        fixture.configuration.validate().errors,
        contains(fixture.expectedError),
        reason: fixture.name,
      );
    });

    test(
      'backoff ladder is copied and cannot be mutated through configuration',
      () {
        final source = PlaybackPolicyConfigurationFixtures.mutableBackoffSeed();
        final policy = PlaybackPolicyConfigurationFixtures.baseline().copyWith(
          missingHeaderBackoffLadder: source,
        );
        PlaybackPolicyConfigurationFixtures.mutateBackoffSeedAfterConstruction(
          source,
        );
        expect(
          policy.missingHeaderBackoffLadder,
          PlaybackPolicyConfigurationFixtures.approvedBackoff,
        );
        expect(
          () => policy.missingHeaderBackoffLadder.add(
            PlaybackPolicyConfigurationFixtures.postValidationMutationDelay,
          ),
          throwsUnsupportedError,
        );
        expect(policy.validate().isValid, isTrue);
      },
    );

    test('copyWith snapshots a supplied backoff ladder independently', () {
      final source = PlaybackPolicyConfigurationFixtures.mutableBackoffSeed();
      final copied = PlaybackPolicyConfigurationFixtures.baseline().copyWith(
        missingHeaderBackoffLadder: source,
      );
      PlaybackPolicyConfigurationFixtures.mutateBackoffSeedAfterConstruction(
        source,
      );
      expect(
        copied.missingHeaderBackoffLadder,
        PlaybackPolicyConfigurationFixtures.approvedBackoff,
      );
    });

    test(
      'policy preserves fixed repeat-one expiry and Retry-After separation',
      () {
        final scenario = PlaybackPolicyConfigurationFixtures
            .fixedExpiryAndRetryAfterScenario;
        final policy = PlaybackPolicyConfigurationFixtures.baseline();
        expect(
          policy.activeBindingExpiryPolicy,
          scenario.expectedActiveBindingExpiryPolicy,
          reason: scenario.name,
        );
        expect(
          policy.providerRetryAfterPolicy,
          scenario.expectedProviderRetryAfterPolicy,
          reason: scenario.name,
        );
      },
    );

    test('candidate validation rejects a non-policy value', () {
      expect(
        PlaybackPolicyConfiguration.validateCandidate(
          PlaybackPolicyConfigurationFixtures.invalidConfigurationType,
        ).isValid,
        isFalse,
      );
    });

    test('configuration load fixtures expose only validated policies', () {
      for (final fixture in <PlaybackPolicyLoadFixture>[
        PlaybackPolicyConfigurationFixtures.validLoad,
        PlaybackPolicyConfigurationFixtures.invalidTypeLoad,
        PlaybackPolicyConfigurationFixtures.invalidPolicyLoad,
      ]) {
        final result = PlaybackPolicyConfiguration.loadCandidate(
          fixture.candidate,
        );
        expect(result.isAvailable, fixture.isAvailable, reason: fixture.name);
        if (result is PlaybackPolicyConfigurationAvailable) {
          expect(result.policy, same(fixture.candidate));
        } else {
          expect(result, isA<PlaybackPolicyConfigurationUnavailable>());
          expect(
            (result as PlaybackPolicyConfigurationUnavailable)
                .validation
                .errors,
            contains(fixture.expectedError),
            reason: fixture.name,
          );
        }
      }
    });

    test('unavailable configuration retains immutable validation evidence', () {
      final fixture = PlaybackPolicyConfigurationFixtures.invalidPolicyLoad;
      final result = PlaybackPolicyConfiguration.loadCandidate(
        fixture.candidate,
      ) as PlaybackPolicyConfigurationUnavailable;
      final errors = result.validation.errors;

      expect(errors, contains(fixture.expectedError), reason: fixture.name);
      expect(
        () => errors.add(
          PlaybackPolicyConfigurationFixtures.validationMutationAttemptError,
        ),
        throwsUnsupportedError,
      );
      expect(errors, contains(fixture.expectedError), reason: fixture.name);
    });

    test(
      'deadline equality expires and retry or read cannot renew its anchor',
      () {
        final fixture =
            PlaybackPolicyConfigurationFixtures.deadlineEqualityScenario;
        final deadline = PlaybackPolicyDeadline.fromAnchor(
          anchor: fixture.anchor,
          lifetime: fixture.lifetime,
        );
        expect(deadline.anchor, fixture.anchor);
        for (final check in fixture.eligibilityChecks) {
          expect(deadline.isEligibleAt(check.at), check.isEligible);
        }
      },
    );

    test(
      'monotonic injected clock retains the original prepared-dispatch anchor',
      () {
        final fixture =
            PlaybackPolicyConfigurationFixtures.monotonicAnchorScenario;
        final clock = _FixtureMonotonicClock(fixture.firstRead);
        final deadline = PlaybackPolicyDeadline.fromMonotonicClock(
          clock: clock,
          lifetime: fixture.lifetime,
        );
        clock.nowValue = fixture.laterRead;
        expect(deadline.anchor, fixture.firstRead);
        expect(deadline.isEligibleAt(clock.now()), fixture.expectedEligibility);
      },
    );

    test(
      'UTC restart checkpoint suspends rollback and expires forward jumps',
      () {
        for (final fixture
            in PlaybackPolicyConfigurationFixtures.utcRestoreScenarios) {
          final checkpoint = PlaybackPolicyUtcCheckpoint(
            createdAt: fixture.createdAt,
            expiresAt: fixture.expiresAt,
            journalCheckpoint: fixture.journalCheckpoint,
          );
          expect(
            checkpoint.restore(clock: _FixtureUtcClock(fixture.nowUtc)),
            fixture.expectedDisposition,
            reason: fixture.name,
          );
        }
      },
    );
  });
}

class _FixtureMonotonicClock implements PlaybackPolicyMonotonicClock {
  _FixtureMonotonicClock(this.nowValue);

  Duration nowValue;

  @override
  Duration now() => nowValue;
}

class _FixtureUtcClock implements PlaybackPolicyUtcClock {
  _FixtureUtcClock(this.nowValue);

  DateTime nowValue;

  @override
  DateTime nowUtc() => nowValue;
}
