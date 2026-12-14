/// Sanitized server inputs and independently authored wire/action oracles.
abstract final class PlaybackServerFixtures {
  static const String endpointSchedulePath =
      'test/fixtures/spotify_playback_server/endpoint_schedules.json';
  static const String acknowledgementRaceSchedule = 'acknowledgement-race';
  static const String requestedQueueLateAcknowledgementSchedule =
      'requested-queue-late-acknowledgement';
  static const String requestedQueueObservationBeforeAcknowledgementSchedule =
      'requested-queue-observation-before-acknowledgement';
  static const String requestedDirectRejectionSchedule =
      'requested-direct-rejection';
  static const String requestedQueueAuthContextChangeSchedule =
      'requested-queue-auth-context-change';
  static const String requestedQueueLostAcknowledgementSchedule =
      'requested-queue-lost-acknowledgement';
  static const String requestedQueueDeadlineCancellationSchedule =
      'requested-queue-deadline-cancellation';
  static const String requestedDirectDeadlineCancellationSchedule =
      'requested-direct-deadline-cancellation';
  static const String transportSchedule = 'transport-and-observation';
  static const String guardedCancellationSchedule =
      'guarded-rate-limit-cancellation';
  static const String guardedDeadlineSchedule = 'guarded-deadline-cancellation';
  static const String guardedUnauthorizedDeadlineSchedule =
      'guarded-unauthorized-deadline-cancellation';
  static const String guardedNextRevocationSchedule =
      'guarded-next-auth-revocation';
  static const String guardedUncertainSchedule =
      'guarded-auth-rate-limit-uncertain';
  static const String guardedRetryAfterBeyondFallbackSchedule =
      'guarded-retry-after-beyond-fallback';
  static const String automaticNextRejectedSchedule = 'automatic-next-rejected';
  static const String automaticNextLostAcknowledgementSchedule =
      'automatic-next-lost-acknowledgement';
  static const String automaticNextRateLimitContextTakeoverSchedule =
      'automatic-next-rate-limit-context-takeover';
  static const String automaticNextAcceptedWithoutTransitionSchedule =
      'automatic-next-accepted-without-transition';
  static const String automaticNextUncertainWithoutTransitionSchedule =
      'automatic-next-uncertain-without-transition';
  static const String outOfOrderSchedule = 'out-of-order-player-observation';
  static const String firstTrackUri = 'spotify:track:t1';
  static const String secondTrackUri = 'spotify:track:t2';
  static const String queuedTrackUri = 'spotify:track:t3';
  static const String catalogFallbackUri = 'spotify:track:t4';
  static const String activeDeviceId = 'mock-phone';
  static const String forcedPhoneDeviceId = 'mock-forced-phone';
  static const String queueEndpoint = 'POST /me/player/queue';
  static const List<String> defaultQueueRequestQueryKeys = <String>['uri'];
  static const Map<String, String> defaultAutomaticNextQueryParameters =
      <String, String>{};
  static const Map<String, String> forcedAutomaticNextQueryParameters =
      <String, String>{'device_id': forcedPhoneDeviceId};
  static const String playerReadEndpoint = 'GET /me/player/currently-playing';
  static const String firstReadAction = 'first-read';
  static const String secondReadAction = 'second-read';
  static const Duration firstTrackDuration = Duration(minutes: 3);
  static const Duration queuedTrackDuration = Duration(minutes: 2, seconds: 30);
  static const Duration acknowledgementDelay = Duration(milliseconds: 40);
  static const Duration mutationObservationDelay = Duration(milliseconds: 20);
  static const int firstRetryAfterSeconds = 2;
  static const int secondRetryAfterSeconds = 5;
  static const int thirdRetryAfterSeconds = 7;
  static const int cancellationRetryAfterSeconds = 2;
  static const int deadlineRetryAfterSeconds = 20;
  static const Duration deadlineRetryAfter = Duration(
    seconds: deadlineRetryAfterSeconds,
  );

  static const List<String> expectedQueueThenCatalogActions = <String>[
    'PUT /me/player/play',
    'POST /me/player/queue',
    'POST /me/player/queue',
    'POST /me/player/next',
    'queue-transition',
    'POST /me/player/next',
    'queue-transition',
    'POST /me/player/next',
    'catalog-transition',
  ];

  static const List<String> expectedNaturalCompletionActions = <String>[
    'PUT /me/player/play',
    'POST /me/player/queue',
    'POST /me/player/queue',
    'queue-transition',
    'queue-transition',
    'catalog-transition',
  ];

  static const List<String> expectedNaturalCompletionRequests = <String>[
    'PUT /me/player/play',
    queueEndpoint,
    queueEndpoint,
    playerReadEndpoint,
    playerReadEndpoint,
  ];
}
