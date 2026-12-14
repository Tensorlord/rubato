import 'package:rubato/blacklist/policy/playback_policy_clock.dart';
import 'package:rubato/blacklist/policy/playback_policy_configuration.dart';

/// Synthetic playback policy fixtures. Expected errors are authored
/// independently from production validation and every candidate is selected by
/// name in tests.
abstract final class PlaybackPolicyConfigurationFixtures {
  static const String approvedManifestVersion = 'synthetic-policy-manifest';
  static const String invalidConfigurationType = 'not a policy configuration';
  static const String invalidTypeError =
      'blacklist playback policy configuration has an invalid type';
  static const int approvedPendingCapacity = 100;
  static const Duration approvedQueueLifetime = Duration(hours: 24);
  static const Duration approvedDirectWindow = Duration(seconds: 30);
  static const Duration approvedForegroundDeadline = Duration(seconds: 20);
  static const Duration approvedProvisionalHold = Duration(seconds: 10);
  static const Duration approvedUncertainReconciliation = Duration(seconds: 20);
  static const Duration approvedTargetAge = Duration(seconds: 2);
  static const Duration approvedDispatchAge = Duration(seconds: 1);
  static const Duration approvedObservationInterval = Duration(seconds: 2);
  static const Duration approvedInferenceGap = Duration(seconds: 5);
  static const Duration approvedNearBoundaryTolerance = Duration(seconds: 2);
  static const Duration approvedAmbiguityGrace = Duration(seconds: 10);
  static const int approvedNullReadCount = 2;
  static const Duration approvedNullReadSpan = Duration(seconds: 30);
  static const int approvedFastDecisions = 3;
  static const Duration approvedRecoveryInterval = Duration(seconds: 30);
  static const Duration approvedGlobalGap = Duration(seconds: 3);
  static const Duration approvedUriCooldown = Duration(seconds: 15);
  static const List<Duration> approvedBackoff = <Duration>[
    Duration(seconds: 1),
    Duration(seconds: 2),
    Duration(seconds: 4),
    Duration(seconds: 8),
    Duration(seconds: 30),
  ];
  static const Duration approvedRequestTimeout = Duration(seconds: 10);
  static const Duration approvedBlacklistCurrentCompletionDeadline = Duration(
    seconds: 10,
  );

  static const int belowMinimumCapacity = 0;
  static const int minimumCapacity = 1;
  static const int maximumCapacity = 1000;
  static const int aboveMaximumCapacity = 1001;
  static const Duration belowMinimumQueueLifetime = Duration(seconds: 59);
  static const Duration minimumQueueLifetime = Duration(minutes: 1);
  static const Duration maximumQueueLifetime = Duration(days: 7);
  static const Duration aboveMaximumQueueLifetime = Duration(days: 8);
  static const Duration zero = Duration.zero;
  static const Duration minimumForegroundDeadline = Duration(seconds: 1);
  static const Duration maximumForegroundDeadline = Duration(minutes: 1);
  static const Duration aboveMaximumForegroundDeadline = Duration(seconds: 61);
  static const Duration minimumProvisionalHold = Duration(seconds: 1);
  static const Duration maximumDirectWindow = Duration(minutes: 2);
  static const Duration aboveMaximumDirectWindow = Duration(minutes: 3);
  static const Duration directWindowBelowDeadline = Duration(seconds: 19);
  static const Duration maximumUncertainReconciliation = Duration(minutes: 2);
  static const Duration aboveMaximumUncertainReconciliation = Duration(
    minutes: 3,
  );
  static const Duration uncertainBelowHold = Duration(seconds: 9);
  static const Duration maximumTargetAge = Duration(seconds: 5);
  static const Duration aboveMaximumTargetAge = Duration(seconds: 6);
  static const Duration dispatchAgePastTarget = Duration(seconds: 3);
  static const Duration observationPastGap = Duration(seconds: 6);
  static const Duration maximumInferenceGap = Duration(seconds: 10);
  static const Duration halfMaximumInferenceGap = Duration(seconds: 5);
  static const Duration inferenceGapBelowObservation = Duration(seconds: 1);
  static const Duration tolerancePastGapRatio = Duration(seconds: 3);
  static const Duration maximumAmbiguityGrace = Duration(seconds: 30);
  static const Duration ambiguityGraceBelowGap = Duration(seconds: 4);
  static const int belowMinimumNullReadCount = 1;
  static const int maximumNullReadCount = 5;
  static const int aboveMaximumNullReadCount = 6;
  static const Duration nullReadSpanBelowObservation = Duration(seconds: 1);
  static const Duration maximumNullReadSpan = Duration(minutes: 5);
  static const Duration aboveMaximumNullReadSpan = Duration(minutes: 6);
  static const int minimumFastDecisions = 1;
  static const int zeroFastDecisions = 0;
  static const int maximumFastDecisions = 10;
  static const int aboveMaximumFastDecisions = 11;
  static const Duration recoveryBelowObservation = Duration(seconds: 1);
  static const Duration maximumRecovery = Duration(minutes: 2);
  static const Duration aboveMaximumRecovery = Duration(minutes: 3);
  static const Duration cooldownBelowGlobalGap = Duration(seconds: 2);
  static const Duration maximumCooldown = Duration(minutes: 2);
  static const Duration aboveMaximumCooldown = Duration(minutes: 3);
  static const Duration requestTimeoutPastForeground = Duration(seconds: 21);
  static const Duration completionDeadlinePastForeground = Duration(
    seconds: 21,
  );
  static const List<Duration> emptyBackoff = <Duration>[];
  static const List<Duration> nonPositiveBackoff = <Duration>[Duration.zero];
  static const List<Duration> decreasingBackoff = <Duration>[
    Duration(seconds: 2),
    Duration(seconds: 1),
  ];
  static const List<Duration> maximumFinalBackoff = <Duration>[
    Duration(minutes: 2),
  ];
  static const List<Duration> aboveMaximumFinalBackoff = <Duration>[
    Duration(minutes: 3),
  ];
  static const Duration postValidationMutationDelay = Duration(minutes: 1);
  static const String expectedZeroRequestTimeoutDiagnostic =
      'requestTimeout must be greater than zero and no greater than '
      '0:00:20.000000';
  static const String validationMutationAttemptError =
      'validation evidence must be immutable';

  static final PlaybackPolicyManifestFixture approvedManifest =
      PlaybackPolicyManifestFixture(
        'baseline policy manifest',
        approvedManifestVersion,
        baseline(),
        ActiveBindingExpiryPolicy.repeatUntilSongChange,
        ProviderRetryAfterPolicy.honorBeyondForegroundBudget,
      );

  static const PlaybackPolicyEnumScenario fixedExpiryAndRetryAfterScenario =
      PlaybackPolicyEnumScenario(
        'fixed repeat-one expiry and Retry-After separation',
        ActiveBindingExpiryPolicy.repeatUntilSongChange,
        ProviderRetryAfterPolicy.honorBeyondForegroundBudget,
      );

  static PlaybackPolicyConfiguration baseline() => PlaybackPolicyConfiguration(
    pendingCapacityPerAuthorizationSession: approvedPendingCapacity,
    pendingQueueLifetime: approvedQueueLifetime,
    pendingDirectWindow: approvedDirectWindow,
    foregroundMutationAdmissionDeadline: approvedForegroundDeadline,
    provisionalMatchingHold: approvedProvisionalHold,
    foregroundUncertainReconciliation: approvedUncertainReconciliation,
    targetSnapshotMaximumAge: approvedTargetAge,
    dispatchSnapshotMaximumAge: approvedDispatchAge,
    activeBoundaryObservationInterval: approvedObservationInterval,
    maximumSameUriInferenceGap: approvedInferenceGap,
    nearStartEndTolerance: approvedNearBoundaryTolerance,
    ambiguityGrace: approvedAmbiguityGrace,
    noPlayerConfirmationReadCount: approvedNullReadCount,
    noPlayerConfirmationMinimumSpan: approvedNullReadSpan,
    fastReconsiderationBurstDecisions: approvedFastDecisions,
    degradedRecoveryInterval: approvedRecoveryInterval,
    globalAutoSkipGap: approvedGlobalGap,
    sameUriAutoSkipCooldown: approvedUriCooldown,
    missingHeaderBackoffLadder: approvedBackoff,
    requestTimeout: approvedRequestTimeout,
    blacklistCurrentCompletionDeadline:
        approvedBlacklistCurrentCompletionDeadline,
    activeBindingExpiryPolicy: ActiveBindingExpiryPolicy.repeatUntilSongChange,
    providerRetryAfterPolicy:
        ProviderRetryAfterPolicy.honorBeyondForegroundBudget,
  );

  static List<Duration> mutableBackoffSeed() =>
      List<Duration>.of(approvedBackoff);

  static void mutateBackoffSeedAfterConstruction(List<Duration> ladder) {
    ladder.add(postValidationMutationDelay);
  }

  static final List<PolicyValidationFixture>
  acceptedBoundaries = <PolicyValidationFixture>[
    _valid(
      'capacity minimum',
      pendingCapacityPerAuthorizationSession: minimumCapacity,
    ),
    _valid(
      'capacity maximum',
      pendingCapacityPerAuthorizationSession: maximumCapacity,
    ),
    _valid(
      'queue lifetime minimum',
      pendingQueueLifetime: minimumQueueLifetime,
    ),
    _valid(
      'queue lifetime maximum',
      pendingQueueLifetime: maximumQueueLifetime,
    ),
    _valid('direct window maximum', pendingDirectWindow: maximumDirectWindow),
    _valid(
      'direct window equals foreground deadline',
      pendingDirectWindow: approvedForegroundDeadline,
    ),
    _valid(
      'foreground deadline minimum',
      foregroundMutationAdmissionDeadline: minimumForegroundDeadline,
      requestTimeout: minimumForegroundDeadline,
      blacklistCurrentCompletionDeadline: minimumForegroundDeadline,
    ),
    _valid(
      'foreground deadline maximum',
      foregroundMutationAdmissionDeadline: maximumForegroundDeadline,
      pendingDirectWindow: maximumDirectWindow,
    ),
    _valid(
      'provisional hold minimum',
      provisionalMatchingHold: minimumProvisionalHold,
    ),
    _valid(
      'provisional hold equals direct window',
      provisionalMatchingHold: approvedDirectWindow,
      foregroundUncertainReconciliation: approvedDirectWindow,
    ),
    _valid(
      'uncertain reconciliation equals provisional hold',
      foregroundUncertainReconciliation: approvedProvisionalHold,
    ),
    _valid(
      'uncertain reconciliation maximum',
      foregroundUncertainReconciliation: maximumUncertainReconciliation,
    ),
    _valid(
      'target freshness maximum',
      targetSnapshotMaximumAge: maximumTargetAge,
    ),
    _valid(
      'dispatch freshness equals target',
      dispatchSnapshotMaximumAge: approvedTargetAge,
    ),
    _valid(
      'observation equals inference gap',
      activeBoundaryObservationInterval: approvedInferenceGap,
    ),
    _valid(
      'inference gap equals observation interval',
      maximumSameUriInferenceGap: approvedObservationInterval,
      nearStartEndTolerance: minimumProvisionalHold,
      ambiguityGrace: approvedObservationInterval,
    ),
    _valid(
      'inference gap maximum',
      maximumSameUriInferenceGap: maximumInferenceGap,
    ),
    _valid(
      'tolerance equals half configured maximum same-URI gap',
      maximumSameUriInferenceGap: maximumInferenceGap,
      nearStartEndTolerance: halfMaximumInferenceGap,
    ),
    _valid('ambiguity grace maximum', ambiguityGrace: maximumAmbiguityGrace),
    _valid(
      'ambiguity grace equals inference gap',
      ambiguityGrace: approvedInferenceGap,
    ),
    _valid(
      'null-read count minimum',
      noPlayerConfirmationReadCount: approvedNullReadCount,
    ),
    _valid(
      'null-read count maximum',
      noPlayerConfirmationReadCount: maximumNullReadCount,
    ),
    _valid(
      'null-read span equals observation',
      noPlayerConfirmationMinimumSpan: approvedObservationInterval,
    ),
    _valid(
      'null-read span maximum',
      noPlayerConfirmationMinimumSpan: maximumNullReadSpan,
    ),
    _valid(
      'fast decisions minimum',
      fastReconsiderationBurstDecisions: minimumFastDecisions,
    ),
    _valid(
      'fast decisions maximum',
      fastReconsiderationBurstDecisions: maximumFastDecisions,
    ),
    _valid(
      'recovery equals observation',
      degradedRecoveryInterval: approvedObservationInterval,
    ),
    _valid('recovery maximum', degradedRecoveryInterval: maximumRecovery),
    _valid('gap equals cooldown', globalAutoSkipGap: approvedUriCooldown),
    _valid('cooldown maximum', sameUriAutoSkipCooldown: maximumCooldown),
    _valid(
      'timeout equals foreground deadline',
      requestTimeout: approvedForegroundDeadline,
    ),
    _valid(
      'blacklist-current completion deadline equals foreground deadline',
      blacklistCurrentCompletionDeadline: approvedForegroundDeadline,
    ),
    _valid(
      'backoff final delay maximum',
      missingHeaderBackoffLadder: maximumFinalBackoff,
    ),
  ];

  static final List<PolicyValidationFixture> rejectedBoundaries =
      <PolicyValidationFixture>[
        _invalid(
          'capacity below minimum',
          'pendingCapacityPerAuthorizationSession',
          pendingCapacityPerAuthorizationSession: belowMinimumCapacity,
        ),
        _invalid(
          'capacity above maximum',
          'pendingCapacityPerAuthorizationSession',
          pendingCapacityPerAuthorizationSession: aboveMaximumCapacity,
        ),
        _invalid(
          'queue below minimum',
          'pendingQueueLifetime',
          pendingQueueLifetime: belowMinimumQueueLifetime,
        ),
        _invalid(
          'queue above maximum',
          'pendingQueueLifetime',
          pendingQueueLifetime: aboveMaximumQueueLifetime,
        ),
        _invalid(
          'direct below foreground',
          'pendingDirectWindow',
          pendingDirectWindow: directWindowBelowDeadline,
        ),
        _invalid(
          'direct above maximum',
          'pendingDirectWindow',
          pendingDirectWindow: aboveMaximumDirectWindow,
        ),
        _invalid(
          'foreground below minimum',
          'foregroundMutationAdmissionDeadline',
          foregroundMutationAdmissionDeadline: zero,
        ),
        _invalid(
          'foreground above maximum',
          'foregroundMutationAdmissionDeadline',
          foregroundMutationAdmissionDeadline: aboveMaximumForegroundDeadline,
        ),
        _invalid(
          'provisional below minimum',
          'provisionalMatchingHold',
          provisionalMatchingHold: zero,
        ),
        _invalid(
          'uncertain below hold',
          'foregroundUncertainReconciliation',
          foregroundUncertainReconciliation: uncertainBelowHold,
        ),
        _invalid(
          'uncertain above maximum',
          'foregroundUncertainReconciliation',
          foregroundUncertainReconciliation:
              aboveMaximumUncertainReconciliation,
        ),
        _invalid(
          'target is zero',
          'targetSnapshotMaximumAge',
          targetSnapshotMaximumAge: zero,
        ),
        _invalid(
          'target above maximum',
          'targetSnapshotMaximumAge',
          targetSnapshotMaximumAge: aboveMaximumTargetAge,
        ),
        _invalid(
          'dispatch is zero',
          'dispatchSnapshotMaximumAge',
          dispatchSnapshotMaximumAge: zero,
        ),
        _invalid(
          'dispatch past target',
          'dispatchSnapshotMaximumAge',
          dispatchSnapshotMaximumAge: dispatchAgePastTarget,
        ),
        _invalid(
          'observation is zero',
          'activeBoundaryObservationInterval',
          activeBoundaryObservationInterval: zero,
        ),
        _invalid(
          'observation past gap',
          'activeBoundaryObservationInterval',
          activeBoundaryObservationInterval: observationPastGap,
        ),
        _invalid(
          'inference below observation',
          'maximumSameUriInferenceGap',
          maximumSameUriInferenceGap: inferenceGapBelowObservation,
        ),
        _invalid(
          'tolerance is zero',
          'nearStartEndTolerance',
          nearStartEndTolerance: zero,
        ),
        _invalid(
          'tolerance past gap ratio',
          'nearStartEndTolerance',
          nearStartEndTolerance: tolerancePastGapRatio,
        ),
        _invalid(
          'grace below inference gap',
          'ambiguityGrace',
          ambiguityGrace: ambiguityGraceBelowGap,
        ),
        _invalid(
          'null reads below minimum',
          'noPlayerConfirmationReadCount',
          noPlayerConfirmationReadCount: belowMinimumNullReadCount,
        ),
        _invalid(
          'null reads above maximum',
          'noPlayerConfirmationReadCount',
          noPlayerConfirmationReadCount: aboveMaximumNullReadCount,
        ),
        _invalid(
          'null span below observation',
          'noPlayerConfirmationMinimumSpan',
          noPlayerConfirmationMinimumSpan: nullReadSpanBelowObservation,
        ),
        _invalid(
          'null span above maximum',
          'noPlayerConfirmationMinimumSpan',
          noPlayerConfirmationMinimumSpan: aboveMaximumNullReadSpan,
        ),
        _invalid(
          'fast decisions is zero',
          'fastReconsiderationBurstDecisions',
          fastReconsiderationBurstDecisions: zeroFastDecisions,
        ),
        _invalid(
          'fast decisions above maximum',
          'fastReconsiderationBurstDecisions',
          fastReconsiderationBurstDecisions: aboveMaximumFastDecisions,
        ),
        _invalid(
          'recovery below observation',
          'degradedRecoveryInterval',
          degradedRecoveryInterval: recoveryBelowObservation,
        ),
        _invalid(
          'recovery above maximum',
          'degradedRecoveryInterval',
          degradedRecoveryInterval: aboveMaximumRecovery,
        ),
        _invalid(
          'global gap is zero',
          'globalAutoSkipGap',
          globalAutoSkipGap: zero,
        ),
        _invalid(
          'cooldown below gap',
          'sameUriAutoSkipCooldown',
          sameUriAutoSkipCooldown: cooldownBelowGlobalGap,
        ),
        _invalid(
          'cooldown above maximum',
          'sameUriAutoSkipCooldown',
          sameUriAutoSkipCooldown: aboveMaximumCooldown,
        ),
        _invalid(
          'blacklist-current completion deadline is zero',
          'blacklistCurrentCompletionDeadline',
          blacklistCurrentCompletionDeadline: zero,
        ),
        _invalid(
          'blacklist-current completion deadline exceeds foreground deadline',
          'blacklistCurrentCompletionDeadline',
          blacklistCurrentCompletionDeadline: completionDeadlinePastForeground,
        ),
        zeroRequestTimeout,
        _invalid(
          'backoff empty',
          'missingHeaderBackoffLadder',
          missingHeaderBackoffLadder: emptyBackoff,
        ),
        _invalid(
          'backoff non-positive',
          'missingHeaderBackoffLadder',
          missingHeaderBackoffLadder: nonPositiveBackoff,
        ),
        _invalid(
          'backoff decreases',
          'missingHeaderBackoffLadder',
          missingHeaderBackoffLadder: decreasingBackoff,
        ),
        _invalid(
          'backoff above maximum',
          'missingHeaderBackoffLadder',
          missingHeaderBackoffLadder: aboveMaximumFinalBackoff,
        ),
      ];

  static final PlaybackPolicyConfiguration invalidRequestTimeoutConfiguration =
      baseline().copyWith(requestTimeout: requestTimeoutPastForeground);
  static final PlaybackPolicyConfigurationValidation
  expectedRequestTimeoutFailure = PlaybackPolicyConfigurationValidation(
    <String>[
      'requestTimeout must be greater than zero and no greater than '
          '0:00:20.000000',
    ],
  );

  static final PolicyValidationFixture zeroRequestTimeout = _invalid(
    'request timeout is zero',
    expectedZeroRequestTimeoutDiagnostic,
    requestTimeout: zero,
  );

  static final PlaybackPolicyLoadFixture validLoad = PlaybackPolicyLoadFixture(
    'validated policy is available',
    baseline(),
    true,
  );
  static const PlaybackPolicyLoadFixture invalidTypeLoad =
      PlaybackPolicyLoadFixture(
        'non-policy configuration is unavailable',
        invalidConfigurationType,
        false,
        invalidTypeError,
      );
  static final PlaybackPolicyLoadFixture invalidPolicyLoad =
      PlaybackPolicyLoadFixture(
        'invalid policy configuration is unavailable',
        invalidRequestTimeoutConfiguration,
        false,
        expectedRequestTimeoutFailure.errors.first,
      );

  static const PlaybackPolicyDeadlineFixture
  deadlineEqualityScenario = PlaybackPolicyDeadlineFixture(
    'deadline equality is expired',
    anchor: Duration(seconds: 100),
    lifetime: Duration(seconds: 20),
    eligibilityChecks: <PlaybackPolicyDeadlineEligibilityFixture>[
      PlaybackPolicyDeadlineEligibilityFixture(Duration(seconds: 120), false),
      PlaybackPolicyDeadlineEligibilityFixture(Duration(seconds: 100), true),
    ],
  );
  static const PlaybackPolicyMonotonicDeadlineFixture monotonicAnchorScenario =
      PlaybackPolicyMonotonicDeadlineFixture(
        'prepared-dispatch anchor remains fixed through retry',
        firstRead: Duration(seconds: 40),
        laterRead: Duration(seconds: 50),
        lifetime: Duration(seconds: 20),
        expectedEligibility: true,
      );
  static final List<PlaybackPolicyUtcRestoreFixture> utcRestoreScenarios =
      <PlaybackPolicyUtcRestoreFixture>[
        PlaybackPolicyUtcRestoreFixture(
          'rollback suspends restore as clock uncertain',
          createdAt: DateTime.utc(2030, 1, 1, 12),
          expiresAt: DateTime.utc(2030, 1, 1, 13),
          journalCheckpoint: DateTime.utc(2030, 1, 1, 12),
          nowUtc: DateTime.utc(2030, 1, 1, 11, 59),
          expectedDisposition: PlaybackPolicyRestoreDisposition.clockUncertain,
        ),
        PlaybackPolicyUtcRestoreFixture(
          'forward jump expires restore',
          createdAt: DateTime.utc(2030, 1, 1, 12),
          expiresAt: DateTime.utc(2030, 1, 1, 13),
          journalCheckpoint: DateTime.utc(2030, 1, 1, 12),
          nowUtc: DateTime.utc(2030, 1, 1, 13),
          expectedDisposition: PlaybackPolicyRestoreDisposition.expired,
        ),
      ];

  static PolicyValidationFixture _valid(
    String name, {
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
  }) => PolicyValidationFixture(
    name,
    baseline().copyWith(
      pendingCapacityPerAuthorizationSession:
          pendingCapacityPerAuthorizationSession,
      pendingQueueLifetime: pendingQueueLifetime,
      pendingDirectWindow: pendingDirectWindow,
      foregroundMutationAdmissionDeadline: foregroundMutationAdmissionDeadline,
      provisionalMatchingHold: provisionalMatchingHold,
      foregroundUncertainReconciliation: foregroundUncertainReconciliation,
      targetSnapshotMaximumAge: targetSnapshotMaximumAge,
      dispatchSnapshotMaximumAge: dispatchSnapshotMaximumAge,
      activeBoundaryObservationInterval: activeBoundaryObservationInterval,
      maximumSameUriInferenceGap: maximumSameUriInferenceGap,
      nearStartEndTolerance: nearStartEndTolerance,
      ambiguityGrace: ambiguityGrace,
      noPlayerConfirmationReadCount: noPlayerConfirmationReadCount,
      noPlayerConfirmationMinimumSpan: noPlayerConfirmationMinimumSpan,
      fastReconsiderationBurstDecisions: fastReconsiderationBurstDecisions,
      degradedRecoveryInterval: degradedRecoveryInterval,
      globalAutoSkipGap: globalAutoSkipGap,
      sameUriAutoSkipCooldown: sameUriAutoSkipCooldown,
      missingHeaderBackoffLadder: missingHeaderBackoffLadder,
      requestTimeout: requestTimeout,
      blacklistCurrentCompletionDeadline: blacklistCurrentCompletionDeadline,
    ),
    true,
  );

  static PolicyValidationFixture _invalid(
    String name,
    String expectedError, {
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
  }) => PolicyValidationFixture(
    name,
    baseline().copyWith(
      pendingCapacityPerAuthorizationSession:
          pendingCapacityPerAuthorizationSession,
      pendingQueueLifetime: pendingQueueLifetime,
      pendingDirectWindow: pendingDirectWindow,
      foregroundMutationAdmissionDeadline: foregroundMutationAdmissionDeadline,
      provisionalMatchingHold: provisionalMatchingHold,
      foregroundUncertainReconciliation: foregroundUncertainReconciliation,
      targetSnapshotMaximumAge: targetSnapshotMaximumAge,
      dispatchSnapshotMaximumAge: dispatchSnapshotMaximumAge,
      activeBoundaryObservationInterval: activeBoundaryObservationInterval,
      maximumSameUriInferenceGap: maximumSameUriInferenceGap,
      nearStartEndTolerance: nearStartEndTolerance,
      ambiguityGrace: ambiguityGrace,
      noPlayerConfirmationReadCount: noPlayerConfirmationReadCount,
      noPlayerConfirmationMinimumSpan: noPlayerConfirmationMinimumSpan,
      fastReconsiderationBurstDecisions: fastReconsiderationBurstDecisions,
      degradedRecoveryInterval: degradedRecoveryInterval,
      globalAutoSkipGap: globalAutoSkipGap,
      sameUriAutoSkipCooldown: sameUriAutoSkipCooldown,
      missingHeaderBackoffLadder: missingHeaderBackoffLadder,
      requestTimeout: requestTimeout,
      blacklistCurrentCompletionDeadline: blacklistCurrentCompletionDeadline,
    ),
    false,
    expectedError,
  );
}

class PolicyValidationFixture {
  const PolicyValidationFixture(
    this.name,
    this.configuration,
    this.isValid, [
    this.expectedError,
  ]);
  final String name;
  final PlaybackPolicyConfiguration configuration;
  final bool isValid;
  final String? expectedError;
}

class PlaybackPolicyManifestFixture {
  const PlaybackPolicyManifestFixture(
    this.name,
    this.version,
    this.configuration,
    this.expectedActiveBindingExpiryPolicy,
    this.expectedProviderRetryAfterPolicy,
  );

  final String name;
  final String version;
  final PlaybackPolicyConfiguration configuration;
  final ActiveBindingExpiryPolicy expectedActiveBindingExpiryPolicy;
  final ProviderRetryAfterPolicy expectedProviderRetryAfterPolicy;
}

class PlaybackPolicyEnumScenario {
  const PlaybackPolicyEnumScenario(
    this.name,
    this.expectedActiveBindingExpiryPolicy,
    this.expectedProviderRetryAfterPolicy,
  );

  final String name;
  final ActiveBindingExpiryPolicy expectedActiveBindingExpiryPolicy;
  final ProviderRetryAfterPolicy expectedProviderRetryAfterPolicy;
}

class PlaybackPolicyLoadFixture {
  const PlaybackPolicyLoadFixture(
    this.name,
    this.candidate,
    this.isAvailable, [
    this.expectedError,
  ]);

  final String name;
  final Object candidate;
  final bool isAvailable;
  final String? expectedError;
}

class PlaybackPolicyDeadlineFixture {
  const PlaybackPolicyDeadlineFixture(
    this.name, {
    required this.anchor,
    required this.lifetime,
    required this.eligibilityChecks,
  });

  final String name;
  final Duration anchor;
  final Duration lifetime;
  final List<PlaybackPolicyDeadlineEligibilityFixture> eligibilityChecks;
}

class PlaybackPolicyDeadlineEligibilityFixture {
  const PlaybackPolicyDeadlineEligibilityFixture(this.at, this.isEligible);

  final Duration at;
  final bool isEligible;
}

class PlaybackPolicyMonotonicDeadlineFixture {
  const PlaybackPolicyMonotonicDeadlineFixture(
    this.name, {
    required this.firstRead,
    required this.laterRead,
    required this.lifetime,
    required this.expectedEligibility,
  });

  final String name;
  final Duration firstRead;
  final Duration laterRead;
  final Duration lifetime;
  final bool expectedEligibility;
}

class PlaybackPolicyUtcRestoreFixture {
  const PlaybackPolicyUtcRestoreFixture(
    this.name, {
    required this.createdAt,
    required this.expiresAt,
    required this.journalCheckpoint,
    required this.nowUtc,
    required this.expectedDisposition,
  });

  final String name;
  final DateTime createdAt;
  final DateTime expiresAt;
  final DateTime journalCheckpoint;
  final DateTime nowUtc;
  final PlaybackPolicyRestoreDisposition expectedDisposition;
}
