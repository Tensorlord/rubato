// The 429 patience shared by the Spotify client and the cloud STT engines. Flutter-free so host tools can use it;
// AppConfig exposes the same values to the app.

/// 429 backoff ladder, walked after the Retry-After-aware first retry:
/// 1/2/4/8/30 s, then the request fails.
const List<Duration> rateLimitBackoffLadder = <Duration>[
  Duration(seconds: 1),
  Duration(seconds: 2),
  Duration(seconds: 4),
  Duration(seconds: 8),
  Duration(seconds: 30),
];

/// Upper bound for the Retry-After-aware first retry wait: a 60 s
/// `Retry-After` is capped here so a command never blocks for minutes.
const Duration rateLimitRetryAfterCap = Duration(seconds: 30);
