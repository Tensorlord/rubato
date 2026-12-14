import 'dart:collection';

/// Policy of the blacklist command and allowance feature.
///
/// This is intentionally separate from the existing auto-skip service: later
/// state-machine work receives one validated object rather than individual
/// time/count literals. Invalid input is reported to composition so only this
/// feature can be disabled while the rest of the application remains usable.
class PlaybackPolicyConfiguration {
  PlaybackPolicyConfiguration({
    required this.pendingCapacityPerAuthorizationSession,
    required this.pendingQueueLifetime,
    required this.pendingDirectWindow,
    required this.foregroundMutationAdmissionDeadline,
    required this.provisionalMatchingHold,
    required this.foregroundUncertainReconciliation,
    required this.targetSnapshotMaximumAge,
    required this.dispatchSnapshotMaximumAge,
    required this.activeBoundaryObservationInterval,
    required this.maximumSameUriInferenceGap,
    required this.nearStartEndTolerance,
    required this.ambiguityGrace,
    required this.noPlayerConfirmationReadCount,
    required this.noPlayerConfirmationMinimumSpan,
    required this.fastReconsiderationBurstDecisions,
    required this.degradedRecoveryInterval,
    required this.globalAutoSkipGap,
    required this.sameUriAutoSkipCooldown,
    required List<Duration> missingHeaderBackoffLadder,
    required this.requestTimeout,
    required this.blacklistCurrentCompletionDeadline,
    required this.activeBindingExpiryPolicy,
    required this.providerRetryAfterPolicy,
  }) : missingHeaderBackoffLadder = UnmodifiableListView<Duration>(
         List<Duration>.of(missingHeaderBackoffLadder),
       );

  final int pendingCapacityPerAuthorizationSession;
  final Duration pendingQueueLifetime;
  final Duration pendingDirectWindow;
  final Duration foregroundMutationAdmissionDeadline;
  final Duration provisionalMatchingHold;
  final Duration foregroundUncertainReconciliation;
  final Duration targetSnapshotMaximumAge;
  final Duration dispatchSnapshotMaximumAge;
  final Duration activeBoundaryObservationInterval;
  final Duration maximumSameUriInferenceGap;
  final Duration nearStartEndTolerance;
  final Duration ambiguityGrace;
  final int noPlayerConfirmationReadCount;
  final Duration noPlayerConfirmationMinimumSpan;
  final int fastReconsiderationBurstDecisions;
  final Duration degradedRecoveryInterval;
  final Duration globalAutoSkipGap;
  final Duration sameUriAutoSkipCooldown;

  /// A defensive, immutable snapshot of the injected Retry-After fallback.
  ///
  /// Neither later mutation of the caller's list nor mutation through this
  /// property can alter a configuration after it has been validated.
  final List<Duration> missingHeaderBackoffLadder;
  final Duration requestTimeout;

  /// Upper bound for waiting on non-durable post-commit work before Home and
  /// voice report the committed row with an unresolved automatic decision.
  final Duration blacklistCurrentCompletionDeadline;

  /// Repeat-one has no arbitrary rendition-count or active-time expiry.
  final ActiveBindingExpiryPolicy activeBindingExpiryPolicy;

  /// Valid Retry-After stays distinct from the foreground admission budget.
  final ProviderRetryAfterPolicy providerRetryAfterPolicy;

  PlaybackPolicyConfiguration copyWith({
    int? pendingCapacityPerAuthorizationSession,
    Duration? pendingQueueLifetime,
    Duration? pendingDirectWindow,
    Duration? foregroundMutationAdmissionDeadline,
    Duration? provisionalMatchingHold,
    Duration? foregroundUncertainReconciliation,
    Duration? targetSnapshotMaximumAge,
    Duration? dispatchSnapshotMaximumAge,
    Duration? activeBoundaryObservationInterval,
    Duration? maximumSameUriInferenceGap,
    Duration? nearStartEndTolerance,
    Duration? ambiguityGrace,
    int? noPlayerConfirmationReadCount,
    Duration? noPlayerConfirmationMinimumSpan,
    int? fastReconsiderationBurstDecisions,
    Duration? degradedRecoveryInterval,
    Duration? globalAutoSkipGap,
    Duration? sameUriAutoSkipCooldown,
    List<Duration>? missingHeaderBackoffLadder,
    Duration? requestTimeout,
    Duration? blacklistCurrentCompletionDeadline,
    ActiveBindingExpiryPolicy? activeBindingExpiryPolicy,
    ProviderRetryAfterPolicy? providerRetryAfterPolicy,
  }) => PlaybackPolicyConfiguration(
    pendingCapacityPerAuthorizationSession:
        pendingCapacityPerAuthorizationSession ??
        this.pendingCapacityPerAuthorizationSession,
    pendingQueueLifetime: pendingQueueLifetime ?? this.pendingQueueLifetime,
    pendingDirectWindow: pendingDirectWindow ?? this.pendingDirectWindow,
    foregroundMutationAdmissionDeadline:
        foregroundMutationAdmissionDeadline ??
        this.foregroundMutationAdmissionDeadline,
    provisionalMatchingHold:
        provisionalMatchingHold ?? this.provisionalMatchingHold,
    foregroundUncertainReconciliation:
        foregroundUncertainReconciliation ??
        this.foregroundUncertainReconciliation,
    targetSnapshotMaximumAge:
        targetSnapshotMaximumAge ?? this.targetSnapshotMaximumAge,
    dispatchSnapshotMaximumAge:
        dispatchSnapshotMaximumAge ?? this.dispatchSnapshotMaximumAge,
    activeBoundaryObservationInterval:
        activeBoundaryObservationInterval ??
        this.activeBoundaryObservationInterval,
    maximumSameUriInferenceGap:
        maximumSameUriInferenceGap ?? this.maximumSameUriInferenceGap,
    nearStartEndTolerance: nearStartEndTolerance ?? this.nearStartEndTolerance,
    ambiguityGrace: ambiguityGrace ?? this.ambiguityGrace,
    noPlayerConfirmationReadCount:
        noPlayerConfirmationReadCount ?? this.noPlayerConfirmationReadCount,
    noPlayerConfirmationMinimumSpan:
        noPlayerConfirmationMinimumSpan ?? this.noPlayerConfirmationMinimumSpan,
    fastReconsiderationBurstDecisions:
        fastReconsiderationBurstDecisions ??
        this.fastReconsiderationBurstDecisions,
    degradedRecoveryInterval:
        degradedRecoveryInterval ?? this.degradedRecoveryInterval,
    globalAutoSkipGap: globalAutoSkipGap ?? this.globalAutoSkipGap,
    sameUriAutoSkipCooldown:
        sameUriAutoSkipCooldown ?? this.sameUriAutoSkipCooldown,
    missingHeaderBackoffLadder:
        missingHeaderBackoffLadder ?? this.missingHeaderBackoffLadder,
    requestTimeout: requestTimeout ?? this.requestTimeout,
    blacklistCurrentCompletionDeadline:
        blacklistCurrentCompletionDeadline ??
        this.blacklistCurrentCompletionDeadline,
    activeBindingExpiryPolicy:
        activeBindingExpiryPolicy ?? this.activeBindingExpiryPolicy,
    providerRetryAfterPolicy:
        providerRetryAfterPolicy ?? this.providerRetryAfterPolicy,
  );

  PlaybackPolicyConfigurationValidation validate() {
    final errors = <String>[];
    _checkIntRange(
      errors,
      'pendingCapacityPerAuthorizationSession',
      pendingCapacityPerAuthorizationSession,
      PlaybackPolicyConfigurationBounds.minimumPendingCapacity,
      PlaybackPolicyConfigurationBounds.maximumPendingCapacity,
    );
    _checkDurationRange(
      errors,
      'pendingQueueLifetime',
      pendingQueueLifetime,
      PlaybackPolicyConfigurationBounds.minimumPendingQueueLifetime,
      PlaybackPolicyConfigurationBounds.maximumPendingQueueLifetime,
    );
    _checkDurationRange(
      errors,
      'pendingDirectWindow',
      pendingDirectWindow,
      foregroundMutationAdmissionDeadline,
      PlaybackPolicyConfigurationBounds.maximumPendingDirectWindow,
    );
    _checkDurationRange(
      errors,
      'foregroundMutationAdmissionDeadline',
      foregroundMutationAdmissionDeadline,
      PlaybackPolicyConfigurationBounds.minimumForegroundDeadline,
      PlaybackPolicyConfigurationBounds.maximumForegroundDeadline,
    );
    _checkDurationRange(
      errors,
      'provisionalMatchingHold',
      provisionalMatchingHold,
      PlaybackPolicyConfigurationBounds.minimumProvisionalHold,
      pendingDirectWindow,
    );
    _checkDurationRange(
      errors,
      'foregroundUncertainReconciliation',
      foregroundUncertainReconciliation,
      provisionalMatchingHold,
      PlaybackPolicyConfigurationBounds
          .maximumForegroundUncertainReconciliation,
    );
    _checkDurationRange(
      errors,
      'targetSnapshotMaximumAge',
      targetSnapshotMaximumAge,
      Duration.zero,
      PlaybackPolicyConfigurationBounds.maximumTargetSnapshotAge,
      strictlyPositive: true,
    );
    _checkDurationRange(
      errors,
      'dispatchSnapshotMaximumAge',
      dispatchSnapshotMaximumAge,
      Duration.zero,
      targetSnapshotMaximumAge,
      strictlyPositive: true,
    );
    _checkDurationRange(
      errors,
      'activeBoundaryObservationInterval',
      activeBoundaryObservationInterval,
      Duration.zero,
      maximumSameUriInferenceGap,
      strictlyPositive: true,
    );
    _checkDurationRange(
      errors,
      'maximumSameUriInferenceGap',
      maximumSameUriInferenceGap,
      activeBoundaryObservationInterval,
      PlaybackPolicyConfigurationBounds.maximumSameUriInferenceGap,
    );
    _checkDurationRange(
      errors,
      'nearStartEndTolerance',
      nearStartEndTolerance,
      Duration.zero,
      maximumSameUriInferenceGap ~/
          PlaybackPolicyConfigurationBounds.toleranceGapDivisor,
      strictlyPositive: true,
    );
    _checkDurationRange(
      errors,
      'ambiguityGrace',
      ambiguityGrace,
      maximumSameUriInferenceGap,
      PlaybackPolicyConfigurationBounds.maximumAmbiguityGrace,
    );
    _checkIntRange(
      errors,
      'noPlayerConfirmationReadCount',
      noPlayerConfirmationReadCount,
      PlaybackPolicyConfigurationBounds.minimumNoPlayerReadCount,
      PlaybackPolicyConfigurationBounds.maximumNoPlayerReadCount,
    );
    _checkDurationRange(
      errors,
      'noPlayerConfirmationMinimumSpan',
      noPlayerConfirmationMinimumSpan,
      activeBoundaryObservationInterval,
      PlaybackPolicyConfigurationBounds.maximumNoPlayerConfirmationSpan,
    );
    _checkIntRange(
      errors,
      'fastReconsiderationBurstDecisions',
      fastReconsiderationBurstDecisions,
      PlaybackPolicyConfigurationBounds.minimumFastReconsiderationDecisions,
      PlaybackPolicyConfigurationBounds.maximumFastReconsiderationDecisions,
    );
    _checkDurationRange(
      errors,
      'degradedRecoveryInterval',
      degradedRecoveryInterval,
      activeBoundaryObservationInterval,
      PlaybackPolicyConfigurationBounds.maximumDegradedRecoveryInterval,
    );
    _checkDurationRange(
      errors,
      'globalAutoSkipGap',
      globalAutoSkipGap,
      Duration.zero,
      sameUriAutoSkipCooldown,
      strictlyPositive: true,
    );
    _checkDurationRange(
      errors,
      'sameUriAutoSkipCooldown',
      sameUriAutoSkipCooldown,
      globalAutoSkipGap,
      PlaybackPolicyConfigurationBounds.maximumSameUriCooldown,
    );
    _checkDurationRange(
      errors,
      'requestTimeout',
      requestTimeout,
      Duration.zero,
      foregroundMutationAdmissionDeadline,
      strictlyPositive: true,
    );
    _checkDurationRange(
      errors,
      'blacklistCurrentCompletionDeadline',
      blacklistCurrentCompletionDeadline,
      PlaybackPolicyConfigurationBounds.minimumForegroundDeadline,
      foregroundMutationAdmissionDeadline,
      strictlyPositive: true,
    );
    _validateBackoffLadder(errors);
    return PlaybackPolicyConfigurationValidation(errors);
  }

  /// Validates an injected configuration boundary before feature composition.
  /// This preserves a visible type error instead of coercing arbitrary input.
  static PlaybackPolicyConfigurationValidation validateCandidate(
    Object? candidate,
  ) {
    if (candidate is! PlaybackPolicyConfiguration) {
      return PlaybackPolicyConfigurationValidation(<String>[
        'blacklist playback policy configuration has an invalid type',
      ]);
    }
    return candidate.validate();
  }

  /// Loads an injected policy as the public composition seam.
  ///
  /// A composition root can disable only blacklist playback policy when its
  /// configuration is absent, malformed, or outside this contract's bounds.
  /// It never receives an unvalidated policy object.
  static PlaybackPolicyConfigurationLoadResult loadCandidate(
    Object? candidate,
  ) {
    final validation = validateCandidate(candidate);
    if (candidate is PlaybackPolicyConfiguration && validation.isValid) {
      return PlaybackPolicyConfigurationAvailable(candidate);
    }
    return PlaybackPolicyConfigurationUnavailable(validation);
  }

  void _validateBackoffLadder(List<String> errors) {
    if (missingHeaderBackoffLadder.isEmpty) {
      errors.add('missingHeaderBackoffLadder must not be empty');
      return;
    }
    Duration? previous;
    for (final delay in missingHeaderBackoffLadder) {
      if (delay <= Duration.zero) {
        errors.add('missingHeaderBackoffLadder delays must be positive');
      }
      if (previous != null && delay < previous) {
        errors.add('missingHeaderBackoffLadder must be nondecreasing');
      }
      previous = delay;
    }
    if (missingHeaderBackoffLadder.last >
        PlaybackPolicyConfigurationBounds.maximumBackoffDelay) {
      errors.add(
        'missingHeaderBackoffLadder final delay must not exceed two minutes',
      );
    }
  }

  static void _checkIntRange(
    List<String> errors,
    String name,
    int value,
    int minimum,
    int maximum,
  ) {
    if (value < minimum || value > maximum) {
      errors.add('$name must be in $minimum..$maximum');
    }
  }

  static void _checkDurationRange(
    List<String> errors,
    String name,
    Duration value,
    Duration minimum,
    Duration maximum, {
    bool strictlyPositive = false,
  }) {
    if ((strictlyPositive && value <= Duration.zero) ||
        value < minimum ||
        value > maximum) {
      if (strictlyPositive) {
        errors.add(
          '$name must be greater than zero and no greater than $maximum',
        );
        return;
      }
      errors.add('$name must be in $minimum..$maximum');
    }
  }
}

/// Validation boundaries of the blacklist policy. Names retain the policy
/// rationale at the validation seam instead of hiding correctness limits in
/// control flow.
abstract final class PlaybackPolicyConfigurationBounds {
  static const int minimumPendingCapacity = 1;
  static const int maximumPendingCapacity = 1000;
  static const Duration minimumPendingQueueLifetime = Duration(minutes: 1);
  static const Duration maximumPendingQueueLifetime = Duration(days: 7);
  static const Duration maximumPendingDirectWindow = Duration(minutes: 2);
  static const Duration minimumForegroundDeadline = Duration(seconds: 1);
  static const Duration maximumForegroundDeadline = Duration(minutes: 1);
  static const Duration minimumProvisionalHold = Duration(seconds: 1);
  static const Duration maximumForegroundUncertainReconciliation = Duration(
    minutes: 2,
  );
  static const Duration maximumTargetSnapshotAge = Duration(seconds: 5);
  static const Duration maximumSameUriInferenceGap = Duration(seconds: 10);
  static const int toleranceGapDivisor = 2;
  static const Duration maximumAmbiguityGrace = Duration(seconds: 30);
  static const int minimumNoPlayerReadCount = 2;
  static const int maximumNoPlayerReadCount = 5;
  static const Duration maximumNoPlayerConfirmationSpan = Duration(minutes: 5);
  static const int minimumFastReconsiderationDecisions = 1;
  static const int maximumFastReconsiderationDecisions = 10;
  static const Duration maximumDegradedRecoveryInterval = Duration(minutes: 2);
  static const Duration maximumSameUriCooldown = Duration(minutes: 2);
  static const Duration maximumBackoffDelay = Duration(minutes: 2);
}

class PlaybackPolicyConfigurationValidation {
  PlaybackPolicyConfigurationValidation(List<String> errors)
    : errors = UnmodifiableListView<String>(List<String>.of(errors));

  final List<String> errors;
  bool get isValid => errors.isEmpty;
}

/// The validated result used by application composition to decide whether the
/// blacklist playback-policy feature is available.
sealed class PlaybackPolicyConfigurationLoadResult {
  const PlaybackPolicyConfigurationLoadResult();

  bool get isAvailable;
}

/// A usable, validated policy for the later feature composition layer.
final class PlaybackPolicyConfigurationAvailable
    extends PlaybackPolicyConfigurationLoadResult {
  const PlaybackPolicyConfigurationAvailable(this.policy);

  final PlaybackPolicyConfiguration policy;

  @override
  bool get isAvailable => true;
}

/// A typed feature-unavailable outcome which retains validation evidence.
final class PlaybackPolicyConfigurationUnavailable
    extends PlaybackPolicyConfigurationLoadResult {
  const PlaybackPolicyConfigurationUnavailable(this.validation);

  final PlaybackPolicyConfigurationValidation validation;

  @override
  bool get isAvailable => false;
}

enum ActiveBindingExpiryPolicy { repeatUntilSongChange }

enum ProviderRetryAfterPolicy { honorBeyondForegroundBudget }
