// Unit tests for the auto-skip loop: skip
// decision, per-URI cooldown (15s), global gap (3s), manual-command
// guard, and the optional un-like — all under an INJECTED CLOCK so no
// test sleeps.
//
// Negative-control duty: these are the guards' only tests. Removing any
// one of the guards from AutoSkipService._handle must turn its specific
// test red — that is the property these tests pin (each suppression branch
// has exactly one test that fails without it).
import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/blacklist/auto_skip_recovery_scheduler.dart';
import 'package:rubato/blacklist/auto_skip_service.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/blacklist/current_playback_exemption.dart';
import 'package:rubato/blacklist/in_memory_blacklist_repository.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/spotify/guarded_mutation.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/trackwatch/track_event.dart';
import 'package:rubato/trackwatch/playback_observation_owner.dart';

import '../fixtures/blacklist_auto_skip/auto_skip_failure_fixtures.dart';
import '../fixtures/blacklist_auto_skip/auto_skip_scheduling_fixtures.dart';
import '../fixtures/blacklist_current/blacklist_current_fixtures.dart';
import '../helpers/captured_debug_print.dart';

class _MockApi extends Mock implements SpotifyApi {}

class _MockRepository extends Mock implements BlacklistRepository {}

class _GuardedMutationCommandFake extends Fake
    implements GuardedMutationCommand {}

const String _uriA = 'spotify:track:aaa';
const String _uriB = 'spotify:track:bbb';

TrackEvent _playing(String title, String artist) => TrackEvent(
  title: title,
  artist: artist,
  durationMs: 180000,
  state: PlaybackState.playing,
);

CurrentlyPlaying _current(
  String uri,
  String name,
  String artist, {
  int? progressMs,
}) =>
    CurrentlyPlaying(
      track: TrackSummary(
        id: uri.split(':').last,
        uri: uri,
        name: name,
        artists: <ArtistSummary>[
          ArtistSummary(id: 'a', uri: 'spotify:artist:a', name: artist),
        ],
        durationMs: 180000,
      ),
      isPlaying: true,
      progressMs: progressMs,
    );

PlayerSnapshot _activePlayer(String uri) => PlayerSnapshot(
  isPlaying: true,
  shuffleState: false,
  repeatState: RepeatMode.off,
  item: PlaybackItem(
    kind: PlaybackItemKind.track,
    id: uri.split(':').last,
    uri: uri,
    name: 'Fixture active track',
  ),
);

PlaybackObservation _activeObservation(String uri) => PlaybackObservation(
  health: PlaybackObservationHealth.active,
  source: TrackEventSource.activePlayerPoll,
  sourceGeneration: 1,
  authorizationGeneration: 'fixture-automatic-session',
  receiptOrder: 1,
  localReadStartedAt: DateTime.utc(2026),
  localReadCompletedAt: DateTime.utc(2026),
  item: _activePlayer(uri).item,
  isPlaying: true,
);

void main() {
  setUpAll(() {
    registerFallbackValue(<String>['spotify:track:x']);
    registerFallbackValue(_GuardedMutationCommandFake());
  });

  late _MockApi api;
  late InMemoryBlacklistRepository repo;
  late StreamController<TrackEvent> events;
  late DateTime now;
  late bool manualCommandInFlight;
  late String observedUri;

  int nextCalls = 0;

  /// Delays the service asked for and has not been given yet; the test
  /// decides when each one elapses (no test sleeps).
  final List<({Duration wait, Completer<void> done})> pendingDelays =
      <({Duration wait, Completer<void> done})>[];

  setUp(() {
    api = _MockApi();
    repo = InMemoryBlacklistRepository();
    // Sync delivery: events.add() runs the service's _enqueue inline, so
    // awaiting service.idle right after covers the whole chain including
    // this event (the production stream is async-delivered; ordering
    // guarantees are identical).
    events = StreamController<TrackEvent>.broadcast(sync: true);
    now = DateTime(2026, 8, 24);
    manualCommandInFlight = false;
    nextCalls = 0;
    observedUri = _uriA;

    when(() => api.getCurrentlyPlaying())
        .thenAnswer((_) async => _current(_uriA, 'Bad Song', 'Artist A'));
    when(() => api.getPlayerState())
        .thenAnswer((_) async => _activePlayer(observedUri));

    when(() => api.dispatchGuardedMutation(any()))
        .thenAnswer((invocation) async {
          final command =
              invocation.positionalArguments.single as GuardedMutationCommand;
          final invalidation = await command.isStillValid();
          if (invalidation != null) {
            return GuardedMutationOutcome(
              command: command,
              delivery: GuardedMutationDelivery.cancelledBeforeDispatch,
              evidence: const GuardedMutationDispatchEvidence(
                adapterSendCount: 0,
                mutationMayHaveBeenDelivered: false,
              ),
              cancellationReason: invalidation.reason,
            );
          }
          nextCalls++;
          return GuardedMutationOutcome(
            command: command,
            delivery: GuardedMutationDelivery.accepted,
            evidence: const GuardedMutationDispatchEvidence(
              adapterSendCount: 1,
              mutationMayHaveBeenDelivered: true,
            ),
          );
        });
    pendingDelays.clear();
    when(() => api.removeTracks(any())).thenAnswer((_) async {});
  });

  AutoSkipService build({
    BlacklistRepository? repository,
    CurrentPlaybackExemption? exemption,
    AutoSkipRecoveryScheduler Function(Future<void> Function())?
    recoverySchedulerFactory,
  }) =>
      AutoSkipService(
          events: events.stream,
          repository: repository ?? repo,
          api: api,
          exemption: exemption,
          recoverySchedulerFactory: recoverySchedulerFactory,
          policy: AutoSkipSchedulingFixtures.servicePolicy,
          isManualCommandInFlight: () => manualCommandInFlight,
          now: () => now,
          delay: (wait) {
            final done = Completer<void>();
            pendingDelays.add((wait: wait, done: done));
            return done.future;
          },
          currentAuthorization: () => const AutomaticNextAuthorizationContext(
            authorizationSessionId: 'fixture-automatic-session',
            authorizationGeneration: 1,
            targetDeviceId: null,
          ),
        )
        ..observePlaybackObservation(_activeObservation(observedUri))
        ..start();

  /// Lets every delay of [wait] elapse, advancing the clock by it, and lets
  /// the loop run on.
  Future<void> elapse(Duration wait) async {
    final due = pendingDelays.where((d) => d.wait == wait).toList();
    pendingDelays.removeWhere((d) => d.wait == wait);
    now = now.add(wait);
    for (final d in due) {
      d.done.complete();
    }
    await pumpEventQueue();
  }

  /// Emits an event and waits until the loop has fully handled it
  /// (handlers run strictly in arrival order).
  Future<void> emit(TrackEvent event, AutoSkipService service) async {
    service.observePlaybackObservation(_activeObservation(observedUri));
    events.add(event);
    await service.idle;
  }

  group('skip decision', () {
    test(
      'blacklisted playing event → exactly one POST next, immediately',
      () async {
        final service = build();
        await repo.add(
          BlacklistEntry(
            trackUri: _uriA,
            trackName: 'Bad Song',
            artistName: 'Artist A',
            addedAt: now,
          ),
        );

        await emit(_playing('Bad Song', 'Artist A'), service);

        expect(nextCalls, 1);
        expect(service.skipCount, 1);
        // No artificial delay sits between event and request: the clock did
        // not move while handling.
        expect(now, DateTime(2026, 8, 24));
        await service.stop();
      },
    );

    test('pinned X after successor Y never reaches a guarded next', () async {
      final service = AutoSkipService(
        repository: repo,
        api: api,
        policy: AutoSkipSchedulingFixtures.servicePolicy,
        currentAuthorization: () => const AutomaticNextAuthorizationContext(
          authorizationSessionId:
              BlacklistCurrentFixtures.authorizationGeneration,
          authorizationGeneration: 1,
          targetDeviceId: BlacklistCurrentFixtures.activeDeviceId,
        ),
      )..observePlaybackObservation(BlacklistCurrentFixtures.successor());

      final result = await service.reconsiderPinnedCurrent(
        BlacklistCurrentFixtures.captured(),
      );

      expect(result.kind, PinnedAutoSkipDisposition.alreadyMoved);
      verifyNever(() => api.getCurrentlyPlaying());
      verifyNever(() => api.dispatchGuardedMutation(any()));
      await service.stop();
    });

    test(
      'pinned X cannot retarget Y while the durable lookup is in flight',
      () async {
        final delayedRepository = _MockRepository();
        final lookupStarted = Completer<void>();
        final releaseLookup = Completer<void>();
        when(() => delayedRepository.byUri(BlacklistCurrentFixtures.trackUri))
            .thenAnswer((_) async {
              lookupStarted.complete();
              await releaseLookup.future;
              return BlacklistEntry(
                trackUri: BlacklistCurrentFixtures.trackUri,
                trackName: BlacklistCurrentFixtures.trackName,
                artistName: BlacklistCurrentFixtures.artistName,
                addedAt: BlacklistCurrentFixtures.admittedAt,
              );
            });
        when(() => api.getCurrentlyPlaying()).thenAnswer(
          (_) async => _current(
            BlacklistCurrentFixtures.trackUri,
            BlacklistCurrentFixtures.trackName,
            BlacklistCurrentFixtures.artistName,
          ),
        );
        final service = AutoSkipService(
          repository: delayedRepository,
          api: api,
          policy: AutoSkipSchedulingFixtures.servicePolicy,
          currentAuthorization: () => const AutomaticNextAuthorizationContext(
            authorizationSessionId:
                BlacklistCurrentFixtures.authorizationGeneration,
            authorizationGeneration: 1,
            targetDeviceId: BlacklistCurrentFixtures.activeDeviceId,
          ),
        )..observePlaybackObservation(BlacklistCurrentFixtures.captured());

        final result = service.reconsiderPinnedCurrent(
          BlacklistCurrentFixtures.captured(),
        );
        await lookupStarted.future;
        service.observePlaybackObservation(
          BlacklistCurrentFixtures.successor(),
        );
        releaseLookup.complete();

        expect((await result).kind, PinnedAutoSkipDisposition.alreadyMoved);
        verifyNever(() => api.dispatchGuardedMutation(any()));
        await service.stop();
      },
    );

    test('unblacklisted track → no skip', () async {
      when(() => api.getCurrentlyPlaying()).thenAnswer(
        (_) async => _current('spotify:track:zzz', 'Fine Song', 'Artist Z'),
      );
      final service = build();
      await emit(_playing('Fine Song', 'Artist Z'), service);

      expect(nextCalls, 0);
      await service.stop();
    });

    test('row with auto_skip off → no skip', () async {
      final service = build();
      await repo.add(
        BlacklistEntry(
          trackUri: _uriA,
          trackName: 'Bad Song',
          artistName: 'Artist A',
          addedAt: now,
          autoSkip: false,
        ),
      );

      await emit(_playing('Bad Song', 'Artist A'), service);

      expect(nextCalls, 0);
      await service.stop();
    });

    test(
      'player-unavailable / paused / stopped never even look up the player',
      () async {
        final service = build();
        await repo.add(
          BlacklistEntry(
            trackUri: _uriA,
            trackName: 'Bad Song',
            artistName: 'Artist A',
            addedAt: now,
          ),
        );

        await emit(const TrackEvent.sessionGone(), service);
        await emit(const TrackEvent.nullPlayerRead(), service);
        await emit(const TrackEvent(state: PlaybackState.paused), service);
        await emit(const TrackEvent(state: PlaybackState.stopped), service);

        expect(nextCalls, 0);
        verifyNever(() => api.getCurrentlyPlaying());
        await service.stop();
      },
    );
  });

  group('per-event degraded recovery', () {
    test(
      'durable lookup failure fails closed and a later fresh event recovers',
      () async {
        final flakyRepository = _MockRepository();
        var lookupCount = 0;
        when(() => flakyRepository.byUri(_uriA)).thenAnswer((_) async {
          lookupCount++;
          if (lookupCount == 1) {
            throw StateError('fixture durable lookup unavailable');
          }
          return BlacklistEntry(
            trackUri: _uriA,
            trackName: 'Bad Song',
            artistName: 'Artist A',
            addedAt: now,
          );
        });
        final service = build(repository: flakyRepository);

        await emit(_playing('Bad Song', 'Artist A'), service);
        expect(nextCalls, AutoSkipFailureFixtures.noAutomaticMutation);
        expect(service.health, AutoSkipFailureFixtures.expectedDegradedHealth);
        expect(
          service.degradation,
          AutoSkipFailureFixtures.expectedStoreDegradation,
        );

        await emit(
          _playing(
            'Bad Song',
            'Artist A',
          ).copyWith(state: PlaybackState.buffering),
          service,
        );
        expect(
          nextCalls,
          AutoSkipFailureFixtures.oneRecoveredAutomaticMutation,
        );
        expect(service.health, AutoSkipFailureFixtures.expectedRecoveredHealth);
        expect(service.degradation, isNull);
        await service.stop();
      },
    );

    test(
      'live-player read failure fails closed and a later fresh event recovers',
      () async {
        await repo.add(
          BlacklistEntry(
            trackUri: _uriA,
            trackName: 'Bad Song',
            artistName: 'Artist A',
            addedAt: now,
          ),
        );
        var readCount = 0;
        when(() => api.getCurrentlyPlaying()).thenAnswer((_) async {
          readCount++;
          if (readCount == 1) {
            throw Exception('fixture live-player read unavailable');
          }
          return _current(_uriA, 'Bad Song', 'Artist A');
        });
        final service = build();

        await emit(_playing('Bad Song', 'Artist A'), service);
        expect(nextCalls, AutoSkipFailureFixtures.noAutomaticMutation);
        expect(service.health, AutoSkipFailureFixtures.expectedDegradedHealth);
        expect(
          service.degradation,
          AutoSkipFailureFixtures.expectedLiveReadDegradation,
        );

        await emit(
          _playing(
            'Bad Song',
            'Artist A',
          ).copyWith(state: PlaybackState.buffering),
          service,
        );
        expect(
          nextCalls,
          AutoSkipFailureFixtures.oneRecoveredAutomaticMutation,
        );
        expect(service.health, AutoSkipFailureFixtures.expectedRecoveredHealth);
        await service.stop();
      },
    );
  });

  group('next not sent by the transport', () {
    // The transport ended the request without sending it. A track that keeps
    // playing raises no further event on the push path, so only a recovery
    // owned by the service can end the playback of a blacklisted track.
    final scheduledCadences = <Duration>[];
    final firePending = <void Function()>[];

    AutoSkipRecoveryScheduler fixtureScheduler(Future<void> Function() run) =>
        AutoSkipRecoveryScheduler(
          fastReconsiderationCadence:
              AutoSkipSchedulingFixtures.fastReconsiderationCadence,
          degradedRecoveryCadence:
              AutoSkipSchedulingFixtures.degradedRecoveryCadence,
          fastReconsiderationBurstDecisions:
              AutoSkipSchedulingFixtures.fastBurstDecisionLimit,
          reconsider: run,
          scheduleTimer: (cadence, callback) {
            scheduledCadences.add(cadence);
            firePending.add(callback);
            return Timer(const Duration(days: 1), () {});
          },
        );

    /// The first dispatch is refused for [reason] with nothing sent; later
    /// ones are accepted.
    void refuseFirstDispatch(String reason, {Duration? notBefore}) {
      var refused = false;
      when(() => api.dispatchGuardedMutation(any())).thenAnswer((
        invocation,
      ) async {
        final command =
            invocation.positionalArguments.single as GuardedMutationCommand;
        if (!refused) {
          refused = true;
          return GuardedMutationOutcome(
            command: command,
            delivery: GuardedMutationDelivery.cancelledBeforeDispatch,
            evidence: GuardedMutationDispatchEvidence(
              adapterSendCount: 1,
              mutationMayHaveBeenDelivered: false,
              statusCode: 429,
              notBefore: notBefore,
            ),
            cancellationReason: reason,
          );
        }
        nextCalls++;
        return GuardedMutationOutcome(
          command: command,
          delivery: GuardedMutationDelivery.accepted,
          evidence: const GuardedMutationDispatchEvidence(
            adapterSendCount: 1,
            mutationMayHaveBeenDelivered: true,
          ),
        );
      });
    }

    setUp(() {
      scheduledCadences.clear();
      firePending.clear();
    });

    test(
      'a rate-limit wait past the foreground deadline is looked at again '
      'after the slow recovery interval and then skips',
      () async {
        refuseFirstDispatch(
          GuardedMutationInvalidationReasons.foregroundDeadlineElapsed,
          notBefore: const Duration(seconds: 45),
        );
        final service = build(recoverySchedulerFactory: fixtureScheduler);
        await repo.add(
          BlacklistEntry(
            trackUri: _uriA,
            trackName: 'Bad Song',
            artistName: 'Artist A',
            addedAt: now,
          ),
        );

        await emit(_playing('Bad Song', 'Artist A'), service);

        expect(nextCalls, 0);
        expect(service.skipCount, 0);
        expect(scheduledCadences, <Duration>[
          AutoSkipSchedulingFixtures.degradedRecoveryCadence,
        ]);

        firePending.single();
        await pumpEventQueue();
        await service.idle;

        expect(nextCalls, 1);
        expect(service.skipCount, 1);
        await service.stop();
      },
    );

    for (final reason in <String>[
      'voice command cancelled',
      GuardedMutationInvalidationReasons.authorizationContextChanged,
    ]) {
      test('"$reason" asks for no recovery', () async {
        refuseFirstDispatch(reason);
        final service = build(recoverySchedulerFactory: fixtureScheduler);
        await repo.add(
          BlacklistEntry(
            trackUri: _uriA,
            trackName: 'Bad Song',
            artistName: 'Artist A',
            addedAt: now,
          ),
        );

        await emit(_playing('Bad Song', 'Artist A'), service);

        expect(nextCalls, 0);
        expect(scheduledCadences, isEmpty);
        await service.stop();
      });
    }
  });

  group('skip-storm protection', () {
    BlacklistEntry entry(String uri, String name) => BlacklistEntry(
      trackUri: uri,
      trackName: name,
      artistName: 'Artist',
      addedAt: now,
    );

    void advance(Duration d) => now = now.add(d);

    test('per-uri cooldown: duplicate metadata events → ONE skip', () async {
      final service = build();
      await repo.add(entry(_uriA, 'Bad Song'));

      // A storm of duplicates, each past the GLOBAL gap but well inside
      // the per-URI cooldown window.
      for (var i = 0; i < 5; i++) {
        advance(
          AutoSkipSchedulingFixtures.fastReconsiderationCadence +
              const Duration(milliseconds: 500),
        );
        await emit(_playing('Bad Song', 'Artist A'), service);
      }

      expect(nextCalls, 1, reason: 'the per-URI cooldown dedupes the storm');
      await service.stop();
    });

    test(
      'accepted next never repeats unchanged track after cooldown',
      () async {
        final service = build();
        await repo.add(entry(_uriA, 'Bad Song'));

        await emit(_playing('Bad Song', 'Artist A'), service);
        expect(nextCalls, 1);

        // Past the global gap but still inside the per-URI cooldown.
        advance(
          AutoSkipSchedulingFixtures.fastReconsiderationCadence +
              const Duration(seconds: 1),
        );
        await emit(_playing('Bad Song', 'Artist A'), service);
        expect(nextCalls, 1);

        advance(AutoSkipSchedulingFixtures.uriCooldown);
        await emit(_playing('Bad Song', 'Artist A'), service);
        expect(nextCalls, 1);
        await service.stop();
      },
    );

    test(
      'global gap: a DIFFERENT blacklisted track within 3s is suppressed',
      () async {
        final service = build();
        await repo.add(entry(_uriA, 'Bad Song'));
        await repo.add(entry(_uriB, 'Awful Song'));

        // The live lookup is authoritative about WHAT is playing: the first
        // event catches track A playing, later ones track B.
        var liveCalls = 0;
        when(() => api.getCurrentlyPlaying()).thenAnswer((_) async {
          liveCalls++;
          return liveCalls == 1
              ? _current(_uriA, 'Bad Song', 'Artist A')
              : _current(_uriB, 'Awful Song', 'Artist B');
        });

        await emit(_playing('Bad Song', 'Artist A'), service);
        expect(nextCalls, 1);
        observedUri = _uriB;

        // A different uri (the per-URI cooldown would not apply) inside the
        // global gap.
        advance(
          AutoSkipSchedulingFixtures.fastReconsiderationCadence -
              const Duration(milliseconds: 100),
        );
        await emit(_playing('Awful Song', 'Artist B'), service);
        expect(nextCalls, 1, reason: 'global gap bounds consecutive skips');

        advance(const Duration(seconds: 1));
        await emit(_playing('Awful Song', 'Artist B'), service);
        expect(nextCalls, 2);
        await service.stop();
      },
    );

    test('manual command in flight: NO skip during the window', () async {
      final service = build();
      await repo.add(entry(_uriA, 'Bad Song'));

      manualCommandInFlight = true;
      await emit(_playing('Bad Song', 'Artist A'), service);
      expect(nextCalls, 0);

      // Guard released AND windows expired → the same event skips.
      manualCommandInFlight = false;
      advance(AutoSkipSchedulingFixtures.uriCooldown);
      await emit(_playing('Bad Song', 'Artist A'), service);
      expect(nextCalls, 1);
      await service.stop();
    });
  });

  group('session end while events are queued', () {
    // A poll that finds no player forwards nullPlayerRead, not sessionGone;
    // both are the end of the session, and so is a stopped event.
    final sessionEnds = <String, TrackEvent>{
      'sessionGone': const TrackEvent.sessionGone(),
      'nullPlayerRead': const TrackEvent.nullPlayerRead(),
      'stopped': const TrackEvent(state: PlaybackState.stopped),
    };
    for (final MapEntry(key: kind, value: sessionEnd) in sessionEnds.entries) {
    test(
        'a session end ($kind) overtaken by a newer event still clears the '
        'exemption, so the resumed track is skipped', () async {
      final exemption = CurrentPlaybackExemption()
        ..register(
          trackUri: _uriA,
          name: 'Bad Song',
          artist: 'Artist A',
          positionMs: 90000,
        );
      final service = build(exemption: exemption);
      await repo.add(BlacklistEntry(
        trackUri: _uriA,
        trackName: 'Bad Song',
        artistName: 'Artist A',
        addedAt: now,
      ));
      // The lookup of the first event stays open; the session end and the
      // resumed playback queue behind it.
      final firstLookup = Completer<CurrentlyPlaying?>();
      var asked = 0;
      when(() => api.getCurrentlyPlaying()).thenAnswer((_) {
        asked++;
        return asked == 1
            ? firstLookup.future
            : Future<CurrentlyPlaying?>.value(
                _current(_uriA, 'Bad Song', 'Artist A', progressMs: 95000),
              );
      });

      events.add(_playing('Bad Song', 'Artist A'));
      await pumpEventQueue();
      events.add(sessionEnd);
      events.add(_playing('Bad Song', 'Artist A'));
      firstLookup.complete(
        _current(_uriA, 'Bad Song', 'Artist A', progressMs: 90000),
      );
      await service.idle;

      expect(exemption.exemptTrackUri, isNull);
      expect(nextCalls, 1);
      await service.stop();
    });
    }
  });

  group('release log lines of the handling path', () {
    test('a stale lookup, the lookup result and the skip log timings and '
        'counts only, never the track uri, name or artist', () async {
      final lines = captureDebugPrint();
      final service = build();
      await repo.add(BlacklistEntry(
        trackUri: _uriA,
        trackName: 'Secret Title',
        artistName: 'Secret Artist',
        addedAt: now,
      ));
      var asked = 0;
      when(() => api.getCurrentlyPlaying()).thenAnswer((_) async {
        asked++;
        return asked == 1
            ? _current(_uriB, 'Stale Title', 'Stale Artist', progressMs: 100)
            : _current(_uriA, 'Secret Title', 'Secret Artist', progressMs: 200);
      });

      events.add(_playing('Secret Title', 'Secret Artist'));
      await pumpEventQueue();
      await elapse(AppConfig.autoSkipLookupRetryInterval);
      await service.idle;

      expect(nextCalls, 1);
      expect(lines.take(3), <String>[
        '[autoskip] +0ms handling: playing pos=null',
        '[autoskip] +0ms lookup stale: attempt=1',
        '[autoskip] +${AppConfig.autoSkipLookupRetryInterval.inMilliseconds}ms '
            'lookup done: found=true pos=200',
      ]);
      final everything = lines.join(' | ');
      for (final secret in <String>[
        _uriA,
        _uriB,
        'Secret',
        'Stale',
      ]) {
        expect(everything, isNot(contains(secret)), reason: secret);
      }
      await service.stop();
    });
  });

  group('latency of a skip', () {
    BlacklistEntry entry(String uri, String name) => BlacklistEntry(
          trackUri: uri,
          trackName: name,
          artistName: 'Artist',
          addedAt: now,
        );

    void advance(Duration d) => now = now.add(d);

    test(
        'the lookup still names the previous track: it is asked again until '
        'it names the playing one, then the track is skipped', () async {
      // Measured on a phone: right after a track change the Web API
      // answered with the previous track for 0.5 to 1.4 s, and no later
      // event came to look again.
      final service = build();
      await repo.add(entry(_uriA, 'Bad Song'));
      var asked = 0;
      when(() => api.getCurrentlyPlaying()).thenAnswer((_) async {
        asked++;
        return asked <= 2
            ? _current(_uriB, 'Fine Song', 'Artist B')
            : _current(_uriA, 'Bad Song', 'Artist A');
      });

      events.add(_playing('Bad Song', 'Artist A'));
      await pumpEventQueue();
      expect(nextCalls, 0);
      await elapse(AppConfig.autoSkipLookupRetryInterval);
      expect(nextCalls, 0);
      await elapse(AppConfig.autoSkipLookupRetryInterval);

      expect(nextCalls, 1);
      expect(asked, 3);
      await service.stop();
    });

    test('a lookup that never agrees with the event stops after its attempts',
        () async {
      final service = build();
      await repo.add(entry(_uriA, 'Bad Song'));
      when(() => api.getCurrentlyPlaying()).thenAnswer(
        (_) async => _current(_uriB, 'Fine Song', 'Artist B'),
      );

      events.add(_playing('Bad Song', 'Artist A'));
      for (var i = 0; i < AppConfig.autoSkipLookupRetryAttempts + 2; i++) {
        await pumpEventQueue();
        await elapse(AppConfig.autoSkipLookupRetryInterval);
      }

      verify(() => api.getCurrentlyPlaying()).called(
        AppConfig.autoSkipLookupRetryAttempts + 1,
      );
      expect(nextCalls, 0);
      await service.stop();
    });

    test('a newer event ends the retries of an older one', () async {
      final service = build();
      await repo.add(entry(_uriA, 'Bad Song'));
      when(() => api.getCurrentlyPlaying()).thenAnswer(
        (_) async => _current(_uriB, 'Fine Song', 'Artist B'),
      );

      events.add(_playing('Bad Song', 'Artist A'));
      await pumpEventQueue();
      events.add(_playing('Fine Song', 'Artist B'));
      await elapse(AppConfig.autoSkipLookupRetryInterval);
      await pumpEventQueue();

      // The first handler gave up at once; the second found its track.
      verify(() => api.getCurrentlyPlaying()).called(2);
      expect(nextCalls, 0);
      await service.stop();
    });

    test(
        'manual command in flight: the track is skipped when the command '
        'ends, without another event', () async {
      final service = build();
      await repo.add(entry(_uriA, 'Bad Song'));

      manualCommandInFlight = true;
      events.add(_playing('Bad Song', 'Artist A'));
      await pumpEventQueue();
      expect(nextCalls, 0);

      await elapse(AppConfig.autoSkipRecheckInterval);
      expect(nextCalls, 0, reason: 'the command is still running');

      manualCommandInFlight = false;
      await elapse(AppConfig.autoSkipRecheckInterval);
      expect(nextCalls, 1);
      await service.stop();
    });

    test(
        'global gap: the second blacklisted track is skipped when the gap '
        'ends, without another event', () async {
      final service = build();
      await repo.add(entry(_uriA, 'Bad Song'));
      await repo.add(entry(_uriB, 'Awful Song'));
      var liveCalls = 0;
      when(() => api.getCurrentlyPlaying()).thenAnswer((_) async {
        liveCalls++;
        return liveCalls == 1
            ? _current(_uriA, 'Bad Song', 'Artist A')
            : _current(_uriB, 'Awful Song', 'Artist B');
      });

      await emit(_playing('Bad Song', 'Artist A'), service);
      expect(nextCalls, 1);

      advance(const Duration(milliseconds: 400));
      observedUri = _uriB;
      service.observePlaybackObservation(_activeObservation(_uriB));
      events.add(_playing('Awful Song', 'Artist B'));
      await pumpEventQueue();
      expect(nextCalls, 1, reason: 'inside the global gap');

      await elapse(AppConfig.blacklistGlobalSkipGap -
          const Duration(milliseconds: 400));
      expect(nextCalls, 2);
      await service.stop();
    });

    test(
        'per-uri cooldown: the same track played again is skipped when the '
        'cooldown ends, without another event', () async {
      final service = build();
      await repo.add(entry(_uriA, 'Bad Song'));
      await repo.add(entry(_uriB, 'Awful Song'));
      var live = _uriA;
      when(() => api.getCurrentlyPlaying()).thenAnswer(
        (_) async => live == _uriA
            ? _current(_uriA, 'Bad Song', 'Artist A')
            : _current(_uriB, 'Awful Song', 'Artist B'),
      );

      // A is skipped, then B (a different track confirms the transition).
      await emit(_playing('Bad Song', 'Artist A'), service);
      expect(nextCalls, 1);
      advance(AppConfig.blacklistGlobalSkipGap + const Duration(seconds: 1));
      live = _uriB;
      observedUri = _uriB;
      await emit(_playing('Awful Song', 'Artist B'), service);
      expect(nextCalls, 2);

      // A plays again inside its cooldown (and past the global gap).
      final sinceSkipA =
          AppConfig.blacklistGlobalSkipGap * 2 + const Duration(seconds: 2);
      advance(AppConfig.blacklistGlobalSkipGap + const Duration(seconds: 1));
      live = _uriA;
      observedUri = _uriA;
      await emit(_playing('Bad Song', 'Artist A'), service);
      expect(nextCalls, 2, reason: 'inside the per-uri cooldown');

      await elapse(AppConfig.blacklistUriCooldown - sinceSkipA);
      expect(nextCalls, 3);
      await service.stop();
    });

    test('a newer event replaces the pending re-check', () async {
      final service = build();
      await repo.add(entry(_uriA, 'Bad Song'));

      manualCommandInFlight = true;
      events.add(_playing('Bad Song', 'Artist A'));
      await pumpEventQueue();
      // The track changed to one that is not listed before the command ended.
      when(() => api.getCurrentlyPlaying()).thenAnswer(
        (_) async => _current(_uriB, 'Fine Song', 'Artist B'),
      );
      events.add(_playing('Fine Song', 'Artist B'));
      await pumpEventQueue();

      manualCommandInFlight = false;
      await elapse(AppConfig.autoSkipRecheckInterval);

      expect(nextCalls, 0);
      await service.stop();
    });
  });

  group('optional un-like', () {
    test('row with unlike on → library removal fires with the uri', () async {
      final service = build();
      await repo.add(
        BlacklistEntry(
          trackUri: _uriA,
          trackName: 'Bad Song',
          artistName: 'Artist A',
          addedAt: now,
          unlike: true,
        ),
      );

      await emit(_playing('Bad Song', 'Artist A'), service);

      expect(nextCalls, 1);
      verify(() => api.removeTracks(<String>[_uriA])).called(1);
      await service.stop();
    });

    test('row with unlike off → no library call', () async {
      final service = build();
      await repo.add(
        BlacklistEntry(
          trackUri: _uriA,
          trackName: 'Bad Song',
          artistName: 'Artist A',
          addedAt: now,
        ),
      );

      await emit(_playing('Bad Song', 'Artist A'), service);

      verifyNever(() => api.removeTracks(any()));
      await service.stop();
    });

    test('slow unlike does not block the later automatic decision', () async {
      final unlikeGate = Completer<void>();
      when(() => api.removeTracks(<String>[_uriA]))
          .thenAnswer((_) => unlikeGate.future);
      var liveCalls = 0;
      when(() => api.getCurrentlyPlaying()).thenAnswer((_) async {
        liveCalls++;
        return liveCalls == 1
            ? _current(_uriA, 'Bad Song', 'Artist A')
            : _current(_uriB, 'Awful Song', 'Artist B');
      });
      final service = build();
      await repo.add(
        BlacklistEntry(
          trackUri: _uriA,
          trackName: 'Bad Song',
          artistName: 'Artist A',
          addedAt: now,
          unlike: true,
        ),
      );
      await repo.add(
        BlacklistEntry(
          trackUri: _uriB,
          trackName: 'Awful Song',
          artistName: 'Artist B',
          addedAt: now,
        ),
      );

      await emit(_playing('Bad Song', 'Artist A'), service);
      expect(nextCalls, 1);
      expect(unlikeGate.isCompleted, isFalse);

      observedUri = _uriB;
      now = now.add(AutoSkipSchedulingFixtures.fastReconsiderationCadence);
      await emit(_playing('Awful Song', 'Artist B'), service);

      expect(nextCalls, 2);
      unlikeGate.complete();
      await Future<void>.delayed(Duration.zero);
      await service.stop();
    });
  });

  group('identification by name on the live track', () {
    // The live
    // currently-playing answer is the only identity. byUri first; with the
    // setting on and no row for that URI, the normalized title and artist of
    // the LIVE track are looked up. Event metadata never identifies.
    const String liveName = "Don't Stop Me Now";
    const String liveArtist = 'Queen';

    // The same song under another URI (a re-release): the row is _uriB, the
    // track that plays is _uriA.
    BlacklistEntry songRow({
      String uri = _uriB,
      bool autoSkip = true,
    }) => BlacklistEntry(
      trackUri: uri,
      trackName: 'dont stop me now!',
      artistName: 'QUEEN',
      addedAt: now,
      autoSkip: autoSkip,
    );

    void live(
      String uri, {
      String name = liveName,
      String artist = liveArtist,
    }) => when(() => api.getCurrentlyPlaying()).thenAnswer(
      (_) async => _current(uri, name, artist, progressMs: 95000),
    );

    /// The URIs the guarded next commands were sent for, in order.
    List<String?> nextTargets() => verify(
      () => api.dispatchGuardedMutation(captureAny()),
    ).captured.cast<GuardedMutationCommand>().map((c) => c.target.uri).toList();

    setUp(() => live(_uriA));

    test('setting ON, live track has another URI but the same title and '
        'artist → exactly one next, for the live URI', () async {
      final service = build();
      await repo.setMatchByNameOnly(enabled: true);
      await repo.add(songRow());

      await emit(_playing(liveName, liveArtist), service);

      expect(nextCalls, 1);
      expect(service.skipCount, 1);
      expect(nextTargets(), <String>[_uriA]);
      await service.stop();
    });

    test('setting OFF, same title and artist under another URI → no next',
        () async {
      final service = build();
      await repo.add(songRow());

      await emit(_playing(liveName, liveArtist), service);

      expect(nextCalls, 0);
      expect(service.skipCount, 0);
      await service.stop();
    });

    for (final enabled in <bool>[true, false]) {
      test('live lookup returns nothing, setting ${enabled ? 'ON' : 'OFF'}, '
          'event metadata names the row → no next', () async {
        when(() => api.getCurrentlyPlaying()).thenAnswer((_) async => null);
        final service = build();
        await repo.setMatchByNameOnly(enabled: enabled);
        await repo.add(songRow());

        await emit(_playing(liveName, liveArtist), service);

        expect(nextCalls, 0);
        await service.stop();
      });
    }

    test('setting ON, same title by another artist (a cover) → no next',
        () async {
      live(_uriA, artist: 'Panic! At The Disco');
      final service = build();
      await repo.setMatchByNameOnly(enabled: true);
      await repo.add(songRow());

      await emit(_playing(liveName, 'Panic! At The Disco'), service);

      expect(nextCalls, 0);
      await service.stop();
    });

    test('setting ON, the matching row has auto-skip off → no next', () async {
      final service = build();
      await repo.setMatchByNameOnly(enabled: true);
      await repo.add(songRow(autoSkip: false));

      await emit(_playing(liveName, liveArtist), service);

      expect(nextCalls, 0);
      await service.stop();
    });

    test('setting ON, an exemption for the live URI still protects the name '
        'match', () async {
      final exemption = CurrentPlaybackExemption()
        ..register(
          trackUri: _uriA,
          name: liveName,
          artist: liveArtist,
          positionMs: 90000,
        );
      final service = build(exemption: exemption);
      await repo.setMatchByNameOnly(enabled: true);
      await repo.add(songRow());

      await emit(_playing(liveName, liveArtist), service);

      expect(nextCalls, 0);
      await service.stop();
    });

    test('the awaiting-successor state keys on the live URI: the same live '
        'track is not skipped again once its cooldown is over', () async {
      final service = build();
      await repo.setMatchByNameOnly(enabled: true);
      await repo.add(songRow());

      await emit(_playing(liveName, liveArtist), service);
      expect(nextCalls, 1);

      now = now.add(AutoSkipSchedulingFixtures.uriCooldown * 2);
      await emit(_playing(liveName, liveArtist), service);

      expect(nextCalls, 1, reason: 'still waiting for a successor of A');
      await service.stop();
    });

    test('the per-URI cooldown keys on the live URI, not on the matched row: '
        'another live URI of the same song is skipped after the global gap',
        () async {
      const String uriC = 'spotify:track:ccc';
      final service = build();
      await repo.setMatchByNameOnly(enabled: true);
      await repo.add(songRow());

      await emit(_playing(liveName, liveArtist), service);
      expect(nextCalls, 1);

      live(uriC);
      observedUri = uriC;
      now = now.add(
        AutoSkipSchedulingFixtures.fastReconsiderationCadence +
            const Duration(seconds: 1),
      );
      await emit(_playing(liveName, liveArtist), service);

      expect(nextCalls, 2);
      expect(nextTargets(), <String>[_uriA, uriC]);
      await service.stop();
    });

    test('a URI row still wins: the live URI listed with auto-skip off is '
        'not overridden by a name match on another row', () async {
      final service = build();
      await repo.setMatchByNameOnly(enabled: true);
      await repo.add(songRow(uri: _uriA, autoSkip: false));
      await repo.add(songRow());

      await emit(_playing(liveName, liveArtist), service);

      expect(nextCalls, 0);
      await service.stop();
    });

    group('recovery reconsideration', () {
      final scheduledCadences = <Duration>[];
      final firePending = <void Function()>[];

      AutoSkipRecoveryScheduler fixtureScheduler(
        Future<void> Function() run,
      ) => AutoSkipRecoveryScheduler(
        fastReconsiderationCadence:
            AutoSkipSchedulingFixtures.fastReconsiderationCadence,
        degradedRecoveryCadence:
            AutoSkipSchedulingFixtures.degradedRecoveryCadence,
        fastReconsiderationBurstDecisions:
            AutoSkipSchedulingFixtures.fastBurstDecisionLimit,
        reconsider: run,
        scheduleTimer: (cadence, callback) {
          scheduledCadences.add(cadence);
          firePending.add(callback);
          return Timer(const Duration(days: 1), () {});
        },
      );

      /// The first dispatch is refused with nothing sent (a rate-limit wait
      /// past the foreground deadline); that asks for one recovery.
      void refuseFirstDispatch() {
        var refused = false;
        when(() => api.dispatchGuardedMutation(any())).thenAnswer((
          invocation,
        ) async {
          final command =
              invocation.positionalArguments.single as GuardedMutationCommand;
          if (!refused) {
            refused = true;
            return GuardedMutationOutcome(
              command: command,
              delivery: GuardedMutationDelivery.cancelledBeforeDispatch,
              evidence: const GuardedMutationDispatchEvidence(
                adapterSendCount: 1,
                mutationMayHaveBeenDelivered: false,
                statusCode: 429,
              ),
              cancellationReason:
                  GuardedMutationInvalidationReasons.foregroundDeadlineElapsed,
            );
          }
          nextCalls++;
          return GuardedMutationOutcome(
            command: command,
            delivery: GuardedMutationDelivery.accepted,
            evidence: const GuardedMutationDispatchEvidence(
              adapterSendCount: 1,
              mutationMayHaveBeenDelivered: true,
            ),
          );
        });
      }

      setUp(() {
        scheduledCadences.clear();
        firePending.clear();
      });

      test('setting ON: the fresh reconsideration identifies the live track '
          'by name and the skip goes to the live URI', () async {
        refuseFirstDispatch();
        final service = build(recoverySchedulerFactory: fixtureScheduler);
        await repo.setMatchByNameOnly(enabled: true);
        await repo.add(songRow());

        await emit(_playing(liveName, liveArtist), service);
        expect(nextCalls, 0);
        expect(firePending, hasLength(1), reason: 'one recovery was asked');

        firePending.single();
        await pumpEventQueue();
        await service.idle;

        expect(nextCalls, 1);
        expect(service.skipCount, 1);
        expect(nextTargets(), <String>[_uriA, _uriA]);
        await service.stop();
      });

      test('setting ON: the fresh reconsideration matches a version of a '
          'listed song and the skip goes to the live URI', () async {
        const String versionName = "Don't Stop Me Now - Remastered 2011";
        live(_uriA, name: versionName);
        refuseFirstDispatch();
        final service = build(recoverySchedulerFactory: fixtureScheduler);
        await repo.setMatchByNameOnly(enabled: true);
        await repo.add(songRow());

        await emit(_playing(versionName, liveArtist), service);
        expect(nextCalls, 0);
        expect(firePending, hasLength(1), reason: 'one recovery was asked');

        firePending.single();
        await pumpEventQueue();
        await service.idle;

        expect(nextCalls, 1);
        expect(nextTargets(), <String>[_uriA, _uriA]);
        await service.stop();
      });

      test('setting ON, the live lookup returns nothing at the '
          'reconsideration → no next', () async {
        refuseFirstDispatch();
        final service = build(recoverySchedulerFactory: fixtureScheduler);
        await repo.setMatchByNameOnly(enabled: true);
        await repo.add(songRow());

        await emit(_playing(liveName, liveArtist), service);
        when(() => api.getCurrentlyPlaying()).thenAnswer((_) async => null);

        firePending.single();
        await pumpEventQueue();
        await service.idle;

        expect(nextCalls, 0);
        await service.stop();
      });
    });
  });

  group('versions of a listed song', () {
    // Which titles are
    // versions is tabled in track_name_match_test.dart; here: what the loop
    // does with a match.
    const String uriC = 'spotify:track:ccc';

    /// A listed song "Song" by A and B, with un-like on.
    BlacklistEntry row({
      String uri = _uriB,
      String title = 'Song',
      bool autoSkip = true,
      bool unlike = true,
    }) => BlacklistEntry(
      trackUri: uri,
      trackName: title,
      artistName: 'A, B',
      addedAt: now,
      autoSkip: autoSkip,
      unlike: unlike,
    );

    /// [uri] plays as [title]; by default one listed artist and a remixer.
    void playing(
      String title, {
      String uri = _uriA,
      List<String> artists = const <String>['A', 'C'],
    }) => when(() => api.getCurrentlyPlaying()).thenAnswer(
      (_) async => CurrentlyPlaying(
        track: TrackSummary(
          id: uri.split(':').last,
          uri: uri,
          name: title,
          artists: <ArtistSummary>[
            for (final artist in artists)
              ArtistSummary(id: artist, uri: 'spotify:artist:x', name: artist),
          ],
          durationMs: 180000,
        ),
        isPlaying: true,
        progressMs: 1000,
      ),
    );

    List<GuardedMutationCommand> commands() => verify(
      () => api.dispatchGuardedMutation(captureAny()),
    ).captured.cast<GuardedMutationCommand>();

    Future<AutoSkipService> matching(List<BlacklistEntry> rows) async {
      final service = build();
      await repo.setMatchByNameOnly(enabled: true);
      for (final entry in rows) {
        await repo.add(entry);
      }
      return service;
    }

    test('a version of a listed song → one next for the live URI and no '
        'un-like, although the row has un-like on', () async {
      playing('Song - Remix');
      final service = await matching(<BlacklistEntry>[row()]);

      await emit(_playing('Song - Remix', 'A, C'), service);
      await pumpEventQueue();

      expect(nextCalls, 1);
      expect(commands().map((c) => c.target.uri), <String>[_uriA]);
      verifyNever(() => api.removeTracks(any()));
      await service.stop();
    });

    test('the listed title under another URI with un-like on → next and '
        'un-like of the live URI', () async {
      playing('Song');
      final service = await matching(<BlacklistEntry>[row()]);

      await emit(_playing('Song', 'A, C'), service);
      await pumpEventQueue();

      expect(nextCalls, 1);
      verify(() => api.removeTracks(<String>[_uriA])).called(1);
      await service.stop();
    });

    test('setting OFF, a version of a listed song → no next', () async {
      playing('Song - Remix');
      final service = build();
      await repo.add(row());

      await emit(_playing('Song - Remix', 'A, C'), service);

      expect(nextCalls, 0);
      await service.stop();
    });

    for (final title in <String>['Song - Remix', 'Song - Remix - Edit']) {
      test('the more specific row with auto-skip off decides "$title": '
          'nothing is skipped although the base row would skip', () async {
        playing(title);
        final service = await matching(<BlacklistEntry>[
          row(uri: uriC, title: 'Song - Remix', autoSkip: false),
          row(),
        ]);

        await emit(_playing(title, 'A, C'), service);

        expect(nextCalls, 0);
        await service.stop();
      });
    }

    test('a version listed by its own URI with auto-skip off is decided by '
        'that row, not by the base row', () async {
      playing('Song - Remix');
      final service = await matching(<BlacklistEntry>[
        row(uri: _uriA, title: 'Stored under an older title', autoSkip: false),
        row(),
      ]);

      await emit(_playing('Song - Remix', 'A, C'), service);

      expect(nextCalls, 0);
      await service.stop();
    });

    test('a version listed by its own URI with un-like on is un-liked: the '
        'URI match comes first', () async {
      playing('Song - Remix');
      final service = await matching(<BlacklistEntry>[
        row(uri: _uriA, title: 'Song - Remix'),
        row(),
      ]);

      await emit(_playing('Song - Remix', 'A, C'), service);
      await pumpEventQueue();

      expect(nextCalls, 1);
      verify(() => api.removeTracks(<String>[_uriA])).called(1);
      await service.stop();
    });

    test('two versions in a row are each skipped, the second no earlier than '
        'the global gap', () async {
      playing('Song - Remix');
      final service = await matching(<BlacklistEntry>[row()]);
      await emit(_playing('Song - Remix', 'A, C'), service);
      expect(nextCalls, 1);

      playing('Song (Live)', uri: uriC);
      observedUri = uriC;
      now = now.add(
        AutoSkipSchedulingFixtures.fastReconsiderationCadence -
            const Duration(milliseconds: 1),
      );
      await emit(_playing('Song (Live)', 'A, C'), service);
      expect(nextCalls, 1, reason: 'inside the global gap');

      await elapse(const Duration(milliseconds: 1));
      await service.idle;

      expect(nextCalls, 2);
      expect(commands().map((c) => c.target.uri), <String>[_uriA, uriC]);
      await service.stop();
    });

    // The voice-commanded decision un-likes through its own guarded request.
    for (final (title, kinds) in <(String, List<GuardedMutationKind>)>[
      ('Song - Remix', <GuardedMutationKind>[GuardedMutationKind.next]),
      (
        'Song',
        <GuardedMutationKind>[
          GuardedMutationKind.next,
          GuardedMutationKind.voice,
        ],
      ),
    ]) {
      test('a pinned voice decision on "$title" with un-like on sends '
          '${kinds.map((k) => k.name).join(' then ')}', () async {
        playing(title);
        final service = await matching(<BlacklistEntry>[row()]);

        final result = await service.reconsiderPinnedCurrent(
          _activeObservation(_uriA),
          isValid: () => true,
        );
        await pumpEventQueue();

        expect(result.kind, PinnedAutoSkipDisposition.accepted);
        expect(commands().map((c) => c.kind), kinds);
        verifyNever(() => api.removeTracks(any()));
        await service.stop();
      });
    }

    for (final (found, uri, title) in <(String, String, String)>[
      ('uri', _uriA, 'Secret Title'),
      ('title', _uriB, 'Secret Title'),
      ('version', _uriB, 'Secret Title - Secret Remix'),
    ]) {
      test('the decision trace says matched=$found and carries no URI, title '
          'or artist', () async {
        final lines = captureDebugPrint();
        playing(title, artists: <String>['Secret Artist']);
        final service = await matching(<BlacklistEntry>[
          BlacklistEntry(
            trackUri: uri,
            trackName: 'Secret Title',
            artistName: 'Secret Artist',
            addedAt: now,
          ),
        ]);

        await emit(_playing(title, 'Secret Artist'), service);

        expect(nextCalls, 1);
        expect(
          lines.where((line) => line.contains('matched=')),
          <String>['[autoskip] +0ms row found: matched=$found'],
        );
        final everything = lines.join(' | ');
        for (final secret in <String>[_uriA, _uriB, 'Secret']) {
          expect(everything, isNot(contains(secret)), reason: secret);
        }
        await service.stop();
      });
    }
  });
}
