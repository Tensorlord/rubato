import 'dart:async';

import 'package:dio/dio.dart';
import 'package:flutter/foundation.dart';

import '../core/config.dart';
import '../spotify/guarded_mutation.dart';
import '../spotify/spotify_api.dart';
import '../trackwatch/playback_observation_owner.dart';
import '../trackwatch/track_event.dart';
import 'auto_skip_recovery_scheduler.dart';
import 'blacklist_repository.dart';
import 'current_playback_exemption.dart';
import 'policy/playback_policy_configuration.dart';
import 'track_name_match.dart';

/// Readable service health for UI/logging. A degraded decision is fail-closed:
/// it has sent no automatic mutation and the next fresh event can recover it.
enum AutoSkipServiceHealth { active, degraded }

enum AutoSkipDegradation { livePlaybackRead, durableBlacklistRead }

/// Non-secret authorization/device evidence held only for one automatic
/// operation. It is captured at decision time and compared again at the final
/// guarded adapter gate.
class AutomaticNextAuthorizationContext {
  const AutomaticNextAuthorizationContext({
    required this.authorizationSessionId,
    required this.authorizationGeneration,
    required this.targetDeviceId,
    this.forcedDeviceId,
  });

  final String authorizationSessionId;
  final int authorizationGeneration;
  final String? targetDeviceId;
  final String? forcedDeviceId;
}

typedef AutomaticNextAuthorizationReader =
    AutomaticNextAuthorizationContext? Function();

/// Result of asking the automatic arbiter to reconsider a capture-pinned
/// occurrence after its blacklist row committed. It never bypasses guarded
/// dispatch or turns a transport acknowledgement into observed playback.
enum PinnedAutoSkipDisposition {
  accepted,
  rejected,
  unconfirmed,
  deferred,
  alreadyMoved,
}

class PinnedAutoSkipResult {
  const PinnedAutoSkipResult(this.kind);

  final PinnedAutoSkipDisposition kind;
}

/// The playing track as `currently-playing` reports it.
typedef _LiveTrack = ({
  String uri,
  String name,
  List<String> artistNames,
  bool isPlaying,
  int? progressMs,
});

/// How the row that applies to a playing track was found; the value's name
/// appears in the `[autoskip]` trace.
enum _MatchedBy { uri, title, version }

typedef _ListedTrack = ({BlacklistEntry entry, _MatchedBy matchedBy});

/// The auto-skip loop: consumes deduped
/// [TrackEvent]s from trackwatch, identifies the playing track against the
/// blacklist and skips it via `POST /me/player/next`.
///
/// Skip-storm protection, evaluated in this order:
/// 1. **manual-command guard** — no auto-skip while a manual playback
///    command is in flight ([isManualCommandInFlight], wired to
///    `PlaybackController.commandInFlight`);
/// 2. **global gap** — at least the validated policy gap between ANY two
///    consecutive skips;
/// 3. **per-URI cooldown** — the same track is not skipped again within the
///    validated policy cooldown (duplicate metadata events).
///
/// The two timestamps are recorded BEFORE the skip request completes so a
/// burst of events arriving mid-request cannot each pass the guards. Events
/// are handled strictly in arrival order (one at a time), so guard state is
/// never racy within the isolate. A failed skip still records its window —
/// an unanswered request may have advanced playback anyway.
///
/// Track identification: `GET /me/player/currently-playing` is the only
/// identity. The live URI is looked up first; when that finds no row and the
/// global "match by name and versions" setting is on, the LIVE title and the
/// LIVE artists are matched against the rows ([matchTrackName]): the listed
/// title itself, or the listed title followed by a dash after whitespace or by
/// an opening bracket (a version of the listed song), in both cases with at
/// least one artist in common, so a cover by other artists never matches. A
/// listed remix skips neither the base song nor the base song's other
/// versions. The one chosen row decides alone: with its `autoSkip` off nothing
/// is skipped. The skip, the per-URI cooldown and the awaiting-successor state
/// use the live URI, whichever row matched. When the live lookup fails or
/// nothing is playing, nothing is skipped in either setting: identity is never
/// guessed from event metadata.
/// Optional un-like fires best-effort AFTER the skip is initiated (it only
/// shapes recommendations), on the live URI,
/// and only for a row found by URI or by title: a track matched as a version
/// is never un-liked.
///
/// **Exemption.** A track the voice blacklist has just blocked keeps playing:
/// while [exemption] covers the playback, a matching row does not skip it,
/// whichever queued event reaches the handler. The decision is made after the
/// row was read and without an await before the skip request is sent, so the
/// exemption registered before the row was written is always visible to a
/// handler that saw the row. It is cleared by a different track, the end of
/// the session, or a confirmed new epoch of the same uri
/// ([CurrentPlaybackExemption]).
class AutoSkipService {
  AutoSkipService({
    this.events,
    required this.repository,
    required this.api,
    required PlaybackPolicyConfiguration policy,
    bool Function()? isManualCommandInFlight,
    this.recoverySchedulerFactory,
    AutomaticNextAuthorizationReader? currentAuthorization,
    this.exemption,
    Future<void> Function(Duration wait)? delay,
    DateTime Function()? now,
  }) : _isManualCommandInFlight = isManualCommandInFlight ?? (() => false),
       _now = now ?? DateTime.now,
       _fastReconsiderationCadence = policy.globalAutoSkipGap,
       _degradedRecoveryCadence = policy.degradedRecoveryInterval,
       _fastReconsiderationBurstDecisions =
           policy.fastReconsiderationBurstDecisions,
       _globalSkipGap = policy.globalAutoSkipGap,
       _uriCooldown = policy.sameUriAutoSkipCooldown,
       _delay = delay ?? Future<void>.delayed,
       _currentAuthorization = currentAuthorization ?? (() => null),
       _guardedDispatchPolicy = GuardedMutationDispatchPolicy(
         foregroundDeadline: policy.foregroundMutationAdmissionDeadline,
         missingHeaderBackoff: policy.missingHeaderBackoffLadder,
       );

  /// The deduped track-change stream (TrackChangeService.events).
  final Stream<TrackEvent>? events;

  /// Persistence boundary (public like the other controllers' deps).
  final BlacklistRepository repository;

  final SpotifyApi api;

  /// The playback epoch that must not be skipped (voice blacklist); null when
  /// nothing registers exemptions.
  final CurrentPlaybackExemption? exemption;

  final bool Function() _isManualCommandInFlight;
  final DateTime Function() _now;
  final Duration _fastReconsiderationCadence;
  final Duration _degradedRecoveryCadence;
  final int _fastReconsiderationBurstDecisions;
  final Duration _globalSkipGap;
  final Duration _uriCooldown;
  final AutoSkipRecoveryScheduler Function(Future<void> Function())?
  recoverySchedulerFactory;
  final AutomaticNextAuthorizationReader _currentAuthorization;
  final GuardedMutationDispatchPolicy _guardedDispatchPolicy;
  final Future<void> Function(Duration wait) _delay;

  StreamSubscription<TrackEvent>? _subscription;
  Future<void> _chain = Future<void>.value();
  DateTime? _lastSkipAt;
  final Map<String, DateTime> _lastSkipByUri = <String, DateTime>{};
  AutoSkipRecoveryScheduler? _recovery;

  /// Skips initiated so far (successful or not — see class docs). Test seam
  /// for "exactly once" assertions alongside the mocked API.
  int get skipCount => _skipCount;
  int _skipCount = 0;

  AutoSkipServiceHealth get health => _health;
  AutoSkipServiceHealth _health = AutoSkipServiceHealth.active;
  AutoSkipDegradation? get degradation => _degradation;
  AutoSkipDegradation? _degradation;
  var _contextAvailable = true;
  PlaybackObservation? _latestObservation;
  String? _awaitingSuccessorUri;
  String? _rejectedUri;
  GuardedMutationOutcome? get lastOutcome => _lastOutcome;
  GuardedMutationOutcome? _lastOutcome;
  var _requestSequence = 0;
  static const String _automaticNextRequestPrefix = 'automatic-next-';
  final Set<Future<void>> _unlikeOperations = <Future<void>>{};

  /// Starts consuming [events]; safe to call once (idempotent no-op after).
  void start([Stream<TrackEvent>? eventSource]) {
    if (_subscription != null) return;
    final source = eventSource ?? events;
    if (source == null) {
      throw StateError('automatic skip requires a deduped event source');
    }
    _subscription = source.listen(_enqueue);
    _recovery ??=
        recoverySchedulerFactory?.call(_reconsiderFresh) ??
        AutoSkipRecoveryScheduler(
          fastReconsiderationCadence: _fastReconsiderationCadence,
          degradedRecoveryCadence: _degradedRecoveryCadence,
          fastReconsiderationBurstDecisions: _fastReconsiderationBurstDecisions,
          reconsider: _reconsiderFresh,
        );
  }

  /// Stops consuming; an in-flight handler still finishes.
  Future<void> stop() async {
    await _subscription?.cancel();
    _subscription = null;
    await _chain;
    await _recovery?.dispose();
  }

  /// Context takeover must not allow an old suppression callback to make a
  /// later decision. The next current event establishes a fresh context.
  void cancelPendingRecovery() => _recovery?.cancelPendingRecovery();

  /// Authorization or source takeover fail-closes automatic mutations until
  /// the runtime establishes a fresh available context.
  void setContextAvailable(bool available) {
    _contextAvailable = available;
    if (!available) cancelPendingRecovery();
  }

  /// The runtime supplies raw observations, including display duplicates and
  /// progress updates. This state is policy evidence, not a UI snapshot.
  void observePlaybackObservation(PlaybackObservation observation) {
    _latestObservation = observation;
  }

  /// Resolves when every enqueued event handler has finished (test/teardown
  /// seam — production never waits on it).
  Future<void> get idle => _chain;

  /// Re-enters the existing serialized automatic arbitration for a durable
  /// blacklist-current commit. The capture receipt must still be the latest
  /// exact playing observation; a successor, duplicate uncertainty or an
  /// unavailable context therefore sends no next.
  Future<PinnedAutoSkipResult> reconsiderPinnedCurrent(
    PlaybackObservation pinned, {
    bool Function()? isValid,
    Future<void>? cancelled,
  }) {
    final readToken = cancelled == null ? null : CancelToken();
    if (readToken != null) {
      unawaited(cancelled!.then((_) => readToken.cancel()));
    }
    final result = _chain.then(
      (_) => _reconsiderPinnedCurrent(
        pinned,
        isValid: isValid,
        cancelled: cancelled,
        readToken: readToken,
      ),
    );
    _chain = result.then<void>(
      (_) {},
      onError: (Object error, _) {
        _markDegraded(AutoSkipDegradation.durableBlacklistRead, error);
      },
    );
    return result;
  }

  Future<PinnedAutoSkipResult> _reconsiderPinnedCurrent(
    PlaybackObservation pinned, {
    bool Function()? isValid,
    Future<void>? cancelled,
    CancelToken? readToken,
  }) async {
    if (isValid?.call() == false) {
      return const PinnedAutoSkipResult(PinnedAutoSkipDisposition.deferred);
    }
    if (!_isPinnedOccurrenceStillCurrent(pinned)) {
      return const PinnedAutoSkipResult(PinnedAutoSkipDisposition.alreadyMoved);
    }
    final priorOutcome = _lastOutcome;
    await _handle(
      const TrackEvent(state: PlaybackState.playing),
      pinnedOccurrence: pinned,
      isValid: isValid,
      cancelled: cancelled,
      readToken: readToken,
    );
    if (!_isPinnedOccurrenceStillCurrent(pinned) &&
        identical(priorOutcome, _lastOutcome)) {
      return const PinnedAutoSkipResult(PinnedAutoSkipDisposition.alreadyMoved);
    }
    final outcome = _lastOutcome;
    if (identical(priorOutcome, outcome) || outcome == null) {
      return const PinnedAutoSkipResult(PinnedAutoSkipDisposition.deferred);
    }
    return PinnedAutoSkipResult(switch (outcome.delivery) {
      GuardedMutationDelivery.accepted => PinnedAutoSkipDisposition.accepted,
      GuardedMutationDelivery.rejected => PinnedAutoSkipDisposition.rejected,
      GuardedMutationDelivery.uncertain =>
        PinnedAutoSkipDisposition.unconfirmed,
      GuardedMutationDelivery.cancelledBeforeDispatch ||
      GuardedMutationDelivery.localFailure =>
        PinnedAutoSkipDisposition.deferred,
    });
  }

  /// Serializes handlers so events are processed strictly in arrival order.
  void _enqueue(TrackEvent event) {
    final generation = ++_generation;
    final trace = _Trace(_now());
    _chain = _chain
        .then(
          (_) => _handle(
            event,
            trace: trace,
            generation: generation,
            rechecksLeft: AppConfig.autoSkipRecheckLimit,
          ),
        )
        .catchError((Object error) {
          _markDegraded(AutoSkipDegradation.durableBlacklistRead, error);
        });
  }

  /// The newest event received. A handler or a pending re-check of an older
  /// event stops when this has moved on: the newer event describes what is
  /// playing now.
  int _generation = 0;

  Future<void> _handle(
    TrackEvent event, {
    PlaybackObservation? pinnedOccurrence,
    bool Function()? isValid,
    Future<void>? cancelled,
    CancelToken? readToken,
    _Trace? trace,
    int? generation,
    int rechecksLeft = 0,
  }) async {
    trace ??= _Trace(_now());
    debugPrint(
      '[autoskip] ${trace.at(_now(), 'handling')} ${event.state.name} '
      'pos=${event.positionMs}',
    );
    // A session boundary is applied even when a newer event has overtaken it:
    // the newer event does not undo that the session ended, and the chain is
    // serialized, so the boundary still lands before the newer event's turn.
    // An event without an available player (a session end or a poll that
    // found none) is such a boundary.
    if (!event.hasAvailablePlayer || event.state == PlaybackState.stopped) {
      exemption?.endSession();
    }
    // An occurrence-pinned decision is not an event of the stream: only a
    // streamed event is superseded by a newer one.
    bool superseded() => generation != null && generation != _generation;
    if (superseded()) return;
    if (isValid?.call() == false ||
        !_contextAvailable ||
        _unskippableState(event)) {
      return;
    }
    if (pinnedOccurrence != null &&
        !_isPinnedOccurrenceStillCurrent(pinnedOccurrence)) {
      return;
    }

    // --- Identify the playing track against the blacklist. ---
    // Right after a track change Spotify's currently-playing answer can still
    // name the previous track (0.5 to 1.4 s on a phone), and the push
    // path sends no further event for it: ask again until the answer names
    // the track the event reported.
    var live = await _currentViaApi(cancelToken: readToken);
    for (
      var attempt = 0;
      live != null &&
          !_namesEventTrack(live, event) &&
          attempt < AppConfig.autoSkipLookupRetryAttempts;
      attempt++
    ) {
      debugPrint(
        '[autoskip] ${trace.at(_now(), 'lookup stale')} '
        'attempt=${attempt + 1}',
      );
      await _delay(AppConfig.autoSkipLookupRetryInterval);
      if (superseded()) return;
      live = await _currentViaApi(cancelToken: readToken);
    }
    if (superseded()) return;
    debugPrint(
      '[autoskip] ${trace.at(_now(), 'lookup done')} '
      'found=${live != null} pos=${live?.progressMs}',
    );
    _ListedTrack? listed;
    // Automatic enforcement never guesses identity from event metadata.
    // A live, exact URI is the only input eligible to consume policy or send
    // next; stale X events and lookup outages must remain read-only, with
    // the name matching setting on or off.
    if (live == null ||
        !live.isPlaying ||
        (pinnedOccurrence != null && live.uri != pinnedOccurrence.uri) ||
        (pinnedOccurrence != null &&
            !_isPinnedOccurrenceStillCurrent(pinnedOccurrence))) {
      return;
    }
    final liveUri = live.uri;
    try {
      listed = await _entryForLiveTrack(live);
      _markRecovered();
    } on Object catch (error) {
      _markDegraded(AutoSkipDegradation.durableBlacklistRead, error);
      return;
    }
    if (listed != null) {
      debugPrint(
        '[autoskip] ${trace.at(_now(), 'row found')} '
        'matched=${listed.matchedBy.name}',
      );
    }
    // The observation of the playing track also settles the exemption (a
    // different track or a new epoch clears it), whether or not it is listed.
    final exempt =
        exemption?.coversPlayback(
          trackUri: live.uri,
          title: live.name,
          artist: live.artistNames.join(', '),
          positionMs: live.progressMs ?? event.positionMs,
        ) ??
        false;
    if (listed == null ||
        !listed.entry.autoSkip ||
        exempt ||
        (pinnedOccurrence != null &&
            !_isPinnedOccurrenceStillCurrent(pinnedOccurrence))) {
      return;
    }

    if (_awaitingSuccessorUri == liveUri || _rejectedUri == liveUri) return;
    if (_awaitingSuccessorUri != null && _awaitingSuccessorUri != liveUri) {
      _awaitingSuccessorUri = null;
      _recovery?.resetAfterConfirmedTransition();
    }
    if (_rejectedUri != null && _rejectedUri != liveUri) _rejectedUri = null;

    // --- Skip-storm guards (order documented in the class contract). ---
    // A suppressed track is looked at again when its guard can have opened;
    // the push path sends no further event for a track that keeps playing.
    final now = _now();
    if (_isManualCommandInFlight()) {
      debugPrint('[autoskip] suppressed — manual command in flight');
      _recovery?.requestRecovery();
      _recheckLater(
        event,
        generation,
        rechecksLeft,
        AppConfig.autoSkipRecheckInterval,
      );
      return;
    }
    final last = _lastSkipAt;
    if (last != null && now.difference(last) < _globalSkipGap) {
      debugPrint('[autoskip] suppressed — global gap');
      _recovery?.requestRecovery();
      _recheckLater(
        event,
        generation,
        rechecksLeft,
        _globalSkipGap - now.difference(last),
      );
      return;
    }
    final lastForUri = _lastSkipByUri[liveUri];
    if (lastForUri != null && now.difference(lastForUri) < _uriCooldown) {
      debugPrint('[autoskip] suppressed — per-uri cooldown');
      _recovery?.requestRecovery();
      _recheckLater(
        event,
        generation,
        rechecksLeft,
        _uriCooldown - now.difference(lastForUri),
      );
      return;
    }
    final authorization = _currentAuthorization();
    final observation = pinnedOccurrence ?? _latestObservation;
    if (authorization == null ||
        observation == null ||
        observation.uri != liveUri ||
        observation.isPlaying != true ||
        (pinnedOccurrence != null &&
            !_isPinnedOccurrenceStillCurrent(pinnedOccurrence))) {
      return;
    }
    final command = GuardedMutationCommand(
      requestId: '$_automaticNextRequestPrefix${++_requestSequence}',
      kind: GuardedMutationKind.next,
      authorizationSessionId: authorization.authorizationSessionId,
      authorizationGeneration: authorization.authorizationGeneration,
      target: GuardedMutationTarget(
        uri: liveUri,
        // The active player remains context evidence, while a configured
        // force-this-phone target is the only value eligible for the query.
        deviceId: authorization.forcedDeviceId ?? authorization.targetDeviceId,
        forceDeviceId: authorization.forcedDeviceId != null,
      ),
      policy: _guardedDispatchPolicy,
      cancelled: cancelled,
      isStillValid: () async {
        if (isValid?.call() == false) {
          return const GuardedMutationInvalidation('voice command cancelled');
        }
        final invalidation = await _validateAutomaticNext(
          authorization: authorization,
          observation: observation,
          expectedUri: liveUri,
          pinnedOccurrence: pinnedOccurrence,
          cancelToken: readToken,
        );
        if (isValid?.call() == false) {
          return const GuardedMutationInvalidation('voice command cancelled');
        }
        return invalidation;
      },
    );
    final outcome = await api.dispatchGuardedMutation(command);
    _lastOutcome = outcome;
    final delivered = outcome.delivery;
    if (delivered == GuardedMutationDelivery.accepted ||
        delivered == GuardedMutationDelivery.uncertain) {
      _recordSkip(liveUri, now);
      _skipCount++;
      _awaitingSuccessorUri = liveUri;
      _recovery?.requestRecovery(completedAutomaticDecision: true);
    } else if (delivered == GuardedMutationDelivery.rejected) {
      _rejectedUri = liveUri;
    } else if (outcome.cancelsUnboundAllowance &&
        outcome.cancellationReason ==
            GuardedMutationInvalidationReasons.foregroundDeadlineElapsed) {
      // Nothing was sent: a rate-limit wait (or slow validation) ran past the
      // foreground deadline. The push path sends no further event for a track
      // that keeps playing, so look at it again after the slow recovery
      // interval; the dispatch is refused again until the wait has passed.
      // Other not-sent reasons (a cancelled voice command, a changed
      // authorization or observation) have a fresher event or owner to
      // supersede them.
      debugPrint('[autoskip] next not sent past the deadline, recovery asked');
      _recovery?.requestRecovery(slowCadenceOnly: true);
    }
    // A version match skips only: the row's un-like does not extend to
    // another recording of the listed song.
    if (delivered == GuardedMutationDelivery.accepted &&
        listed.entry.unlike &&
        listed.matchedBy != _MatchedBy.version) {
      if (isValid == null) {
        _scheduleUnlike(liveUri);
      } else if (isValid()) {
        _scheduleGuardedVoiceUnlike(
          liveUri,
          authorization,
          isValid,
          cancelled,
        );
      }
    }
  }

  void _scheduleGuardedVoiceUnlike(
    String uri,
    AutomaticNextAuthorizationContext authorization,
    bool Function() isValid,
    Future<void>? cancelled,
  ) {
    late final Future<void> operation;
    operation =
        () async {
              Future<GuardedMutationOutcome> send(
                String path,
                Map<String, dynamic> query,
              ) => api.dispatchGuardedMutation(
                GuardedMutationCommand(
                  requestId:
                      '$_automaticNextRequestPrefix${++_requestSequence}',
                  kind: GuardedMutationKind.voice,
                  authorizationSessionId: authorization.authorizationSessionId,
                  authorizationGeneration:
                      authorization.authorizationGeneration,
                  target: GuardedMutationTarget(uri: uri),
                  policy: _guardedDispatchPolicy,
                  cancelled: cancelled,
                  voiceRequest: GuardedVoiceRequest(
                    method: 'DELETE',
                    path: path,
                    query: query,
                  ),
                  isStillValid: () {
                    final current = _currentAuthorization();
                    if (!isValid() ||
                        current == null ||
                        current.authorizationSessionId !=
                            authorization.authorizationSessionId ||
                        current.authorizationGeneration !=
                            authorization.authorizationGeneration) {
                      return const GuardedMutationInvalidation(
                        'voice command or context invalidated',
                      );
                    }
                    return null;
                  },
                ),
              );
              final outcome = await send('/me/library', {'uris': uri});
              if (isValid() &&
                  outcome.delivery == GuardedMutationDelivery.rejected &&
                  outcome.evidence.statusCode == 404) {
                await send('/me/tracks', {'ids': uri.split(':').last});
              }
            }()
            .catchError((Object error) {
              debugPrint(
                '[autoskip] guarded un-like failed: ${error.runtimeType}',
              );
            })
            .whenComplete(() => _unlikeOperations.remove(operation));
    _unlikeOperations.add(operation);
  }

  /// The blacklist row that applies to the [live] track: the row of its URI,
  /// else (setting "match by name and versions" on) the row that names the
  /// live title and artists ([matchTrackName]). Never reads event metadata.
  Future<_ListedTrack?> _entryForLiveTrack(_LiveTrack live) async {
    final byUri = await repository.byUri(live.uri);
    if (byUri != null) return (entry: byUri, matchedBy: _MatchedBy.uri);
    final defaults = await repository.defaults();
    if (!defaults.matchByNameOnly) return null;
    final match = matchTrackName(
      rows: await repository.list(),
      title: live.name,
      artistNames: live.artistNames,
    );
    if (match == null) return null;
    return (
      entry: match.entry,
      matchedBy: switch (match.kind) {
        TrackNameMatchKind.title => _MatchedBy.title,
        TrackNameMatchKind.version => _MatchedBy.version,
      },
    );
  }

  /// Recovery never reuses event metadata; it performs a live lookup and only
  /// re-enters the decision path when the player is still identified (by the
  /// live URI, or by the live title and artists with the name setting on).
  Future<void> _reconsiderFresh() async {
    final live = await _currentViaApi();
    if (live == null || !live.isPlaying) return;
    _ListedTrack? listed;
    try {
      listed = await _entryForLiveTrack(live);
      _markRecovered();
    } on Object catch (error) {
      _markDegraded(AutoSkipDegradation.durableBlacklistRead, error);
      return;
    }
    if (listed == null || !listed.entry.autoSkip) return;
    await _refreshRecoveryObservation(live.uri);
    _enqueue(TrackEvent(state: PlaybackState.playing));
  }

  Future<void> _refreshRecoveryObservation(String expectedUri) async {
    final prior = _latestObservation;
    if (prior == null) return;
    try {
      final player = await api.getPlayerState();
      if (player == null ||
          player.item?.uri != expectedUri ||
          !player.isPlaying) {
        return;
      }
      _latestObservation = PlaybackObservation(
        health: PlaybackObservationHealth.active,
        source: prior.source,
        sourceGeneration: prior.sourceGeneration,
        authorizationGeneration: prior.authorizationGeneration,
        receiptOrder: prior.receiptOrder,
        localReadStartedAt: prior.localReadStartedAt,
        localReadCompletedAt: prior.localReadCompletedAt,
        item: player.item,
        isPlaying: player.isPlaying,
        activeDevice: player.device,
      );
    } on Exception catch (error) {
      _markDegraded(AutoSkipDegradation.livePlaybackRead, error);
    }
  }

  /// Whether the live answer is about the track the event reported. An event
  /// without a title cannot be compared and is taken as agreeing.
  bool _namesEventTrack(_LiveTrack live, TrackEvent event) {
    final title = event.title;
    if (title == null || title.isEmpty) return true;
    return normalizeForNameMatch(live.name) == normalizeForNameMatch(title);
  }

  /// Looks at [event]'s track again after [wait], unless a newer event has
  /// arrived by then (it describes what is playing) or [rechecksLeft] is used
  /// up.
  void _recheckLater(
    TrackEvent event,
    int? generation,
    int rechecksLeft,
    Duration wait,
  ) {
    // Only a streamed event is looked at again; a pinned occurrence has its
    // own recovery owner.
    if (generation == null) return;
    if (rechecksLeft <= 0) {
      debugPrint('[autoskip] re-checks used up, the track keeps playing');
      return;
    }
    unawaited(
      _delay(wait).then((_) {
        if (_subscription == null || generation != _generation) return;
        _chain = _chain.then(
          (_) => _handle(
            event,
            trace: _Trace(_now()),
            generation: generation,
            rechecksLeft: rechecksLeft - 1,
          ),
        );
      }),
    );
  }

  /// Only audible playback is acted on: player-unavailable / paused / stopped
  /// events must not advance the player (buffering counts as about-to-play;
  /// `unknown` arrives from wire payloads without a state field).
  bool _unskippableState(TrackEvent event) =>
      !event.hasAvailablePlayer ||
      event.state == PlaybackState.paused ||
      event.state == PlaybackState.stopped;

  Future<_LiveTrack?> _currentViaApi({CancelToken? cancelToken}) async {
    try {
      final current = await api.getCurrentlyPlaying(cancelToken: cancelToken);
      if (current == null ||
          current.track == null ||
          current.track!.uri.isEmpty) {
        return null;
      }
      final track = current.track!;
      return (
        uri: track.uri,
        name: track.name,
        artistNames: <String>[for (final a in track.artists) a.name],
        isPlaying: current.isPlaying,
        progressMs: current.progressMs,
      );
    } on Exception catch (e) {
      if (cancelToken?.isCancelled == true) return null;
      _markDegraded(AutoSkipDegradation.livePlaybackRead, e);
      debugPrint(
        '[autoskip] currently-playing lookup failed: ${e.runtimeType}',
      );
      return null;
    }
  }

  void _recordSkip(String uri, DateTime at) {
    _lastSkipAt = at;
    _lastSkipByUri[uri] = at;
    // Bound the map: anything past its cooldown can never suppress again.
    _lastSkipByUri.removeWhere(
      (_, time) => at.difference(time) >= _uriCooldown * 2,
    );
  }

  /// Unlike is recommendation-only and may take an arbitrarily long provider
  /// retry. Keep it observed and error-contained, but never behind the
  /// serialized automatic-next decision chain.
  void _scheduleUnlike(String uri) {
    late final Future<void> operation;
    operation = api
        .removeTracks(<String>[uri])
        .catchError((Object error) {
          debugPrint('[autoskip] un-like failed: ${error.runtimeType}');
        })
        .whenComplete(() {
          _unlikeOperations.remove(operation);
        });
    _unlikeOperations.add(operation);
  }

  Future<GuardedMutationInvalidation?> _validateAutomaticNext({
    required AutomaticNextAuthorizationContext authorization,
    required PlaybackObservation observation,
    required String expectedUri,
    PlaybackObservation? pinnedOccurrence,
    CancelToken? cancelToken,
  }) async {
    final currentAuthorization = _currentAuthorization();
    if (!_contextAvailable || currentAuthorization == null) {
      return const GuardedMutationInvalidation(
        GuardedMutationInvalidationReasons.authorizationContextChanged,
      );
    }
    final currentObservation = _latestObservation;
    if (currentAuthorization.authorizationSessionId !=
            authorization.authorizationSessionId ||
        currentAuthorization.authorizationGeneration !=
            authorization.authorizationGeneration ||
        currentAuthorization.targetDeviceId != authorization.targetDeviceId ||
        currentAuthorization.forcedDeviceId != authorization.forcedDeviceId ||
        currentObservation == null ||
        currentObservation.sourceGeneration != observation.sourceGeneration ||
        currentObservation.uri != expectedUri ||
        currentObservation.isPlaying != true) {
      return const GuardedMutationInvalidation(
        GuardedMutationInvalidationReasons.authorizationContextChanged,
      );
    }
    if (pinnedOccurrence != null &&
        !_isPinnedOccurrenceStillCurrent(pinnedOccurrence)) {
      return const GuardedMutationInvalidation(
        GuardedMutationInvalidationReasons.authorizationContextChanged,
      );
    }
    try {
      final player = await api.getPlayerState(cancelToken: cancelToken);
      if (pinnedOccurrence != null &&
          !_isPinnedOccurrenceStillCurrent(pinnedOccurrence)) {
        return const GuardedMutationInvalidation(
          GuardedMutationInvalidationReasons.authorizationContextChanged,
        );
      }
      if (player == null ||
          player.item?.uri != expectedUri ||
          !player.isPlaying ||
          player.device?.id != currentObservation.activeDevice?.id ||
          (authorization.targetDeviceId != null &&
              player.device?.id != authorization.targetDeviceId)) {
        return const GuardedMutationInvalidation(
          GuardedMutationInvalidationReasons.authorizationContextChanged,
        );
      }
    } on Exception catch (error) {
      if (cancelToken?.isCancelled == true) {
        return const GuardedMutationInvalidation('voice command cancelled');
      }
      _markDegraded(AutoSkipDegradation.livePlaybackRead, error);
      return const GuardedMutationInvalidation(
        GuardedMutationInvalidationReasons.authorizationContextChanged,
      );
    }
    return null;
  }

  /// A pinned command is valid only while the raw owner still reports the
  /// same locally observed occurrence, not merely the same URI.
  bool _isPinnedOccurrenceStillCurrent(PlaybackObservation pinned) {
    final current = _latestObservation;
    return _contextAvailable &&
        current != null &&
        current.authorizationGeneration == pinned.authorizationGeneration &&
        current.sourceGeneration == pinned.sourceGeneration &&
        current.receiptOrder == pinned.receiptOrder &&
        current.uri == pinned.uri &&
        current.isPlaying == true &&
        current.activeDevice?.id == pinned.activeDevice?.id;
  }

  void _markDegraded(AutoSkipDegradation kind, Object error) {
    _health = AutoSkipServiceHealth.degraded;
    _degradation = kind;
    debugPrint('[autoskip] degraded ${kind.name}: ${error.runtimeType}');
  }

  void _markRecovered() {
    _health = AutoSkipServiceHealth.active;
    _degradation = null;
  }
}

/// Elapsed time since a track-change event reached the auto-skip loop, for the
/// `[autoskip]` trace lines (where the latency of one skip goes). Reads the
/// service clock, so a test with a fake clock sees fake time.
class _Trace {
  _Trace(this._enqueuedAt);

  final DateTime _enqueuedAt;

  String at(DateTime now, String stage) =>
      '+${now.difference(_enqueuedAt).inMilliseconds}ms $stage:';
}
