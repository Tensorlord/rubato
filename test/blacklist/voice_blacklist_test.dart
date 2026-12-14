// The voice blacklist: the policy, the typed result read back from the
// repository, and the order against the auto-skip loop. Expected outcomes are
// written from the intended behaviour, not from the code under test.
import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/blacklist/auto_skip_service.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/blacklist/current_playback_exemption.dart';
import 'package:rubato/blacklist/current_track_resolver.dart';
import 'package:rubato/blacklist/in_memory_blacklist_repository.dart';
import 'package:rubato/blacklist/voice_blacklist.dart';
import 'package:rubato/playback/mutation_fence.dart';
import 'package:rubato/spotify/guarded_mutation.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/spotify/spotify_exceptions.dart';
import 'package:rubato/trackwatch/playback_observation_owner.dart';
import 'package:rubato/trackwatch/track_event.dart';

import '../fixtures/blacklist_auto_skip/auto_skip_scheduling_fixtures.dart';
import '../helpers/captured_debug_print.dart';

class _MockApi extends Mock implements SpotifyApi {}

class _GuardedMutationCommandFake extends Fake
    implements GuardedMutationCommand {}

/// The observation the automatic loop holds for the track that is playing.
PlaybackObservation _activeObservation(String uri) => PlaybackObservation(
  health: PlaybackObservationHealth.active,
  source: TrackEventSource.activePlayerPoll,
  sourceGeneration: 1,
  authorizationGeneration: 'fixture-automatic-session',
  receiptOrder: 1,
  localReadStartedAt: DateTime.utc(2026),
  localReadCompletedAt: DateTime.utc(2026),
  item: PlaybackItem(
    kind: PlaybackItemKind.track,
    id: uri.split(':').last,
    uri: uri,
    name: 'Fixture active track',
  ),
  isPlaying: true,
);

const String _uriA = 'spotify:track:aaa';
const String _uriB = 'spotify:track:bbb';

CurrentlyPlaying _playing(
  String uri, {
  String name = 'Bad Song',
  String artist = 'Artist A',
  int progressMs = 90000,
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

BlacklistEntry _row({
  String uri = _uriA,
  bool autoSkip = true,
  bool unlike = false,
  DateTime? addedAt,
}) =>
    BlacklistEntry(
      trackUri: uri,
      trackName: 'Bad Song',
      artistName: 'Artist A',
      addedAt: addedAt ?? DateTime(2026, 1, 1),
      autoSkip: autoSkip,
      unlike: unlike,
    );

class _StoreFailure implements Exception {
  const _StoreFailure(this.message);

  final String message;
}

/// A repository with one change per failure fixture.
class _Repository extends InMemoryBlacklistRepository {
  _Repository({super.seedEntries, super.initialDefaults});

  void Function(BlacklistEntry entry)? onAdd;
  Future<void> Function()? afterAdd;
  bool dropWrites = false;
  bool throwOnAdd = false;
  bool throwOnRead = false;
  bool throwOnFirstRead = false;
  void Function()? afterRead;
  int writes = 0;

  @override
  Future<void> add(BlacklistEntry entry) async {
    onAdd?.call(entry);
    if (throwOnAdd) throw const _StoreFailure('disk full');
    writes++;
    if (dropWrites) return;
    await super.add(entry);
    await afterAdd?.call();
  }

  @override
  Future<BlacklistEntry?> byUri(String trackUri) async {
    if (throwOnFirstRead && writes == 0) {
      afterRead?.call();
      throw const _StoreFailure('read failed');
    }
    if (throwOnRead && writes > 0) throw const _StoreFailure('read failed');
    final row = await super.byUri(trackUri);
    afterRead?.call();
    return row;
  }
}

/// Counts the awaits of one call and closes the fence right after the
/// [after]-th one: a Stop that arrives at that point.
class _Stop {
  _Stop(this.after);

  final int after;
  int awaits = 0;

  bool fence() => awaits < after;

  void tick() => awaits++;
}

class _TickingResolver extends CurrentTrackResolver {
  _TickingResolver(SpotifyApi api, this.stop) : super(api: api);

  final _Stop stop;

  @override
  Future<ResolvedCurrentTrack> resolve({TrackSummary? mediaSessionHint}) async {
    final resolved = await super.resolve(mediaSessionHint: mediaSessionHint);
    stop.tick();
    return resolved;
  }
}

class _HintResolver extends CurrentTrackResolver {
  _HintResolver(SpotifyApi api) : super(api: api);

  @override
  Future<ResolvedCurrentTrack> resolve({TrackSummary? mediaSessionHint}) async =>
      const ResolvedTrack(
        uri: _uriA,
        name: 'Bad Song',
        artist: 'Artist A',
        via: CurrentTrackSource.hint,
      );
}

void main() {
  setUpAll(() {
    registerFallbackValue(<String>['spotify:track:x']);
    registerFallbackValue(_GuardedMutationCommandFake());
  });

  late _MockApi api;
  late _Repository repository;
  late CurrentPlaybackExemption exemption;
  late VoiceMutationLog log;
  late int nextCalls;
  late int unlikeCalls;

  setUp(() {
    api = _MockApi();
    repository = _Repository();
    exemption = CurrentPlaybackExemption();
    log = VoiceMutationLog();
    nextCalls = 0;
    unlikeCalls = 0;
    when(() => api.getCurrentlyPlaying())
        .thenAnswer((_) async => _playing(_uriA));
    when(() => api.getPlayerState()).thenAnswer(
      (_) async => PlayerSnapshot(
        isPlaying: true,
        shuffleState: false,
        repeatState: RepeatMode.off,
        item: _activeObservation(_uriA).item,
      ),
    );
    // The automatic next leaves through the guarded transport; the stub
    // counts the sends that passed the final validity check.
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
    when(() => api.removeTracks(any())).thenAnswer((_) async => unlikeCalls++);
  });

  VoiceBlacklistService service({CurrentTrackResolver? resolver}) =>
      VoiceBlacklistService(
        repository: repository,
        resolver: resolver ?? CurrentTrackResolver(api: api),
        exemption: exemption,
        log: log,
        now: () => DateTime(2026, 11, 11, 12),
      );

  group('the voice policy', () {
    test('skips and does not un-like', () {
      final policy = VoiceBlacklistPolicy();

      expect(policy.autoSkip, isTrue);
      expect(policy.unlike, isFalse);
    });

    test('rejects a policy that would not skip', () {
      expect(() => VoiceBlacklistPolicy(autoSkip: false), throwsArgumentError);
    });

    test('rejects a policy that would un-like', () {
      expect(() => VoiceBlacklistPolicy(unlike: true), throwsArgumentError);
    });
  });

  group('blacklisting the current track', () {
    test('a new track is added with skip on and un-like off', () async {
      // The Home defaults say the opposite; the voice policy ignores them.
      repository = _Repository(
        initialDefaults: const BlacklistDefaults(
          autoSkipNewTracks: false,
          unlikeNewTracks: true,
        ),
      );

      final outcome = await service().blacklistCurrentTrack();

      expect(outcome, isA<VoiceBlacklistApplied>());
      final applied = outcome as VoiceBlacklistApplied;
      expect(applied.status, VoiceBlacklistStatus.added);
      final stored = await repository.byUri(_uriA);
      expect(stored!.autoSkip, isTrue);
      expect(stored.unlike, isFalse);
      expect(stored.trackName, 'Bad Song');
      expect(stored.artistName, 'Artist A');
      expect(stored.addedAt, DateTime(2026, 11, 11, 12));
      expect(unlikeCalls, 0);
    });

    test('a row set up differently converges to the policy and keeps its date',
        () async {
      final before = _row(autoSkip: false, unlike: true);
      repository = _Repository(seedEntries: <BlacklistEntry>[before]);

      final outcome = await service().blacklistCurrentTrack();

      expect(
        (outcome as VoiceBlacklistApplied).status,
        VoiceBlacklistStatus.updatedToVoicePolicy,
      );
      final stored = await repository.byUri(_uriA);
      expect(stored!.autoSkip, isTrue);
      expect(stored.unlike, isFalse);
      expect(stored.addedAt, before.addedAt);
      expect(unlikeCalls, 0);
    });

    test('a row already at the policy is left alone', () async {
      repository = _Repository(seedEntries: <BlacklistEntry>[_row()]);

      final outcome = await service().blacklistCurrentTrack();

      expect(
        (outcome as VoiceBlacklistApplied).status,
        VoiceBlacklistStatus.alreadyConfigured,
      );
      expect(repository.writes, 0);
    });

    test('an added row is offered for undo as an addition', () async {
      await service().blacklistCurrentTrack();

      final record = log.latest!;
      expect(record.trackUri, _uriA);
      expect(record.previous, isNull);
    });

    test('a converged row is offered for undo with the row it replaced',
        () async {
      final before = _row(autoSkip: false);
      repository = _Repository(seedEntries: <BlacklistEntry>[before]);

      await service().blacklistCurrentTrack();

      final previous = log.latest!.previous!;
      expect(previous.autoSkip, isFalse);
      expect(previous.addedAt, before.addedAt);
    });

    test('a repeated command changes nothing and keeps the earlier undo',
        () async {
      await service().blacklistCurrentTrack();
      final earlier = log.latest;

      final outcome = await service().blacklistCurrentTrack();

      expect(
        (outcome as VoiceBlacklistApplied).status,
        VoiceBlacklistStatus.alreadyConfigured,
      );
      expect(log.latest, same(earlier));
    });

    test('the exemption is registered before the row is written', () async {
      String? exemptWhenWriting;
      repository.onAdd = (_) => exemptWhenWriting = exemption.exemptTrackUri;

      await service().blacklistCurrentTrack();

      expect(exemptWhenWriting, _uriA);
    });

    test('the exemption holds for a row that was already at the policy',
        () async {
      repository = _Repository(seedEntries: <BlacklistEntry>[_row()]);

      await service().blacklistCurrentTrack();

      expect(exemption.exemptTrackUri, _uriA);
    });
  });

  group('release log lines of the failure paths', () {
    // Each failure logs the exception type only: no track uri and no text of
    // the exception message.
    final cases = <String, ({void Function(_Repository) fail, String line})>{
      'the read of the existing row fails': (
        fail: (r) => r.throwOnFirstRead = true,
        line: '[voice-blacklist] read failed: _StoreFailure',
      ),
      'the write fails': (
        fail: (r) => r.throwOnAdd = true,
        line: '[voice-blacklist] repository failed: _StoreFailure',
      ),
      'the read-back fails': (
        fail: (r) => r.throwOnRead = true,
        line: '[voice-blacklist] repository failed: _StoreFailure',
      ),
    };
    for (final entry in cases.entries) {
      test('${entry.key}: one line with the exception type', () async {
        final lines = captureDebugPrint();
        entry.value.fail(repository);

        await service().blacklistCurrentTrack();

        expect(lines, <String>[entry.value.line]);
      });
    }
  });

  group('when the result cannot be confirmed', () {
    final cases = <String, void Function(_Repository)>{
      'the write is lost': (r) => r.dropWrites = true,
      'the write fails': (r) => r.throwOnAdd = true,
      'the read-back fails': (r) => r.throwOnRead = true,
    };
    for (final entry in cases.entries) {
      test('${entry.key}: reported unconfirmed, no undo, exemption kept',
          () async {
        entry.value(repository);

        final outcome = await service().blacklistCurrentTrack();

        expect(outcome, isA<VoiceBlacklistUnconfirmed>());
        expect(log.latest, isNull);
        expect(exemption.exemptTrackUri, _uriA);
      });
    }
  });

  group('when the current track cannot be settled', () {
    test('a track change between two reads is ambiguous and writes nothing',
        () async {
      var reads = 0;
      when(() => api.getCurrentlyPlaying()).thenAnswer(
        (_) async => _playing(reads++ == 0 ? _uriA : _uriB),
      );

      final outcome = await service().blacklistCurrentTrack();

      expect(
        (outcome as VoiceBlacklistRefused).reason,
        VoiceBlacklistRefusal.ambiguousTrack,
      );
      expect(repository.writes, 0);
      expect(exemption.exemptTrackUri, isNull);
    });

    test('a track that did not come from the API is not accepted', () async {
      final outcome =
          await service(resolver: _HintResolver(api)).blacklistCurrentTrack();

      expect(
        (outcome as VoiceBlacklistRefused).reason,
        VoiceBlacklistRefusal.ambiguousTrack,
      );
      expect(repository.writes, 0);
    });

    final refusals =
        <String, (Future<CurrentlyPlaying?> Function(), VoiceBlacklistRefusal)>{
      'nothing playing': (
        () async => null,
        VoiceBlacklistRefusal.nothingPlaying,
      ),
      'rate limited': (
        () async => throw const RateLimitedException(),
        VoiceBlacklistRefusal.rateLimited,
      ),
      'session expired': (
        () async => throw const AuthRequiredException(),
        VoiceBlacklistRefusal.authRequired,
      ),
      'api error': (
        () async => throw const SpotifyApiException('boom'),
        VoiceBlacklistRefusal.lookupFailed,
      ),
    };
    for (final entry in refusals.entries) {
      test('${entry.key}: refused, nothing written, nothing exempt', () async {
        when(() => api.getCurrentlyPlaying())
            .thenAnswer((_) => entry.value.$1());

        final outcome = await service().blacklistCurrentTrack();

        expect((outcome as VoiceBlacklistRefused).reason, entry.value.$2);
        expect(repository.writes, 0);
        expect(exemption.exemptTrackUri, isNull);
        expect(log.latest, isNull);
      });
    }
  });

  group('against the auto-skip loop', () {
    late StreamController<TrackEvent> events;
    late AutoSkipService autoSkip;

    setUp(() {
      events = StreamController<TrackEvent>.broadcast(sync: true);
      autoSkip = AutoSkipService(
        events: events.stream,
        repository: repository,
        api: api,
        exemption: exemption,
        policy: AutoSkipSchedulingFixtures.servicePolicy,
        now: () => DateTime(2026, 11, 11, 12),
        currentAuthorization: () => const AutomaticNextAuthorizationContext(
          authorizationSessionId: 'fixture-automatic-session',
          authorizationGeneration: 1,
          targetDeviceId: null,
        ),
      )
        ..observePlaybackObservation(_activeObservation(_uriA))
        ..start();
      addTearDown(autoSkip.stop);
    });

    Future<void> emit(TrackEvent event) async {
      events.add(event);
      await autoSkip.idle;
    }

    const playingA = TrackEvent(
      title: 'Bad Song',
      artist: 'Artist A',
      durationMs: 180000,
      state: PlaybackState.playing,
    );

    test('a queued event for the exempted playback cannot call next', () async {
      // The auto-skip handler is inside its live lookup when the voice
      // command runs; it reads the row only after the voice write.
      final gate = Completer<CurrentlyPlaying?>();
      var lookups = 0;
      when(() => api.getCurrentlyPlaying()).thenAnswer(
        (_) => lookups++ == 0 ? gate.future : Future.value(_playing(_uriA)),
      );
      events.add(playingA);
      await Future<void>.delayed(Duration.zero);

      final outcome = await service().blacklistCurrentTrack();
      gate.complete(_playing(_uriA));
      await autoSkip.idle;

      expect(outcome, isA<VoiceBlacklistApplied>());
      expect(nextCalls, 0);
    });

    test('an event handled the moment the row is written cannot call next',
        () async {
      // The row is already eligible when this event is handled in full.
      repository.afterAdd = () async {
        events.add(playingA);
        await autoSkip.idle;
      };

      await service().blacklistCurrentTrack();

      expect(nextCalls, 0);
    });

    test('the same row without an exemption is skipped (control)', () async {
      await repository.add(_row());

      await emit(playingA);

      expect(nextCalls, 1);
    });

    test('a later restart of the same uri is skipped', () async {
      when(() => api.getCurrentlyPlaying())
          .thenAnswer((_) async => _playing(_uriA, progressMs: 150000));
      await service().blacklistCurrentTrack();
      await emit(playingA);
      expect(nextCalls, 0);

      when(() => api.getCurrentlyPlaying())
          .thenAnswer((_) async => _playing(_uriA, progressMs: 1000));
      await emit(playingA);

      expect(nextCalls, 1);
    });

    test('the uri is skipped when it returns after another track', () async {
      await service().blacklistCurrentTrack();
      when(() => api.getCurrentlyPlaying()).thenAnswer(
        (_) async => _playing(_uriB, name: 'Fine Song', artist: 'Artist B'),
      );
      await emit(const TrackEvent(
        title: 'Fine Song',
        artist: 'Artist B',
        durationMs: 200000,
        state: PlaybackState.playing,
      ));
      expect(nextCalls, 0);

      when(() => api.getCurrentlyPlaying())
          .thenAnswer((_) async => _playing(_uriA));
      await emit(playingA);

      expect(nextCalls, 1);
    });

    test('the uri is skipped when it plays after the session ended', () async {
      await service().blacklistCurrentTrack();
      await emit(const TrackEvent.sessionGone());
      expect(nextCalls, 0);

      await emit(playingA);

      expect(nextCalls, 1);
    });

    test('pausing and resuming the exempt playback is not a boundary',
        () async {
      await service().blacklistCurrentTrack();
      await emit(const TrackEvent(
        title: 'Bad Song',
        artist: 'Artist A',
        durationMs: 180000,
        state: PlaybackState.paused,
      ));

      await emit(playingA);

      expect(nextCalls, 0);
    });

    test('later skipping never un-likes', () async {
      await service().blacklistCurrentTrack();
      await emit(const TrackEvent.sessionGone());

      await emit(playingA);

      expect(nextCalls, 1);
      expect(unlikeCalls, 0);
    });
  });

  group('when the run is stopped (the fence closes)', () {
    // The awaits of a new row, in order: two reads of the playing track, the
    // read of the existing row, the write, the read back.
    Future<(VoiceBlacklistOutcome?, MutationFenced?)> blacklistWithStopAfter(
      int after,
    ) async {
      final stop = _Stop(after);
      repository.afterRead = stop.tick;
      repository.afterAdd = () async => stop.tick();
      try {
        final outcome = await service(
          resolver: _TickingResolver(api, stop),
        ).blacklistCurrentTrack(fence: stop.fence);
        return (outcome, null);
      } on MutationFenced catch (fenced) {
        return (null, fenced);
      }
    }

    for (final (after, what) in <(int, String)>[
      (1, 'the first read of the playing track'),
      (2, 'the second read of the playing track'),
      (3, 'the read of the existing row'),
    ]) {
      test('a Stop during $what writes nothing and registers no exemption',
          () async {
        final (outcome, fenced) = await blacklistWithStopAfter(after);

        expect(outcome, isNull);
        expect(fenced, isNotNull);
        expect(fenced!.earlierSent, isFalse);
        expect(repository.writes, 0);
        expect(exemption.exemptTrackUri, isNull);
        expect(log.latest, isNull);
      });
    }

    test('a Stop during the existing-row read of a row off the policy '
        'leaves the row as it was', () async {
      final before = _row(autoSkip: false);
      repository = _Repository(seedEntries: <BlacklistEntry>[before]);

      final (outcome, fenced) = await blacklistWithStopAfter(3);

      expect(outcome, isNull);
      expect(fenced, isNotNull);
      expect(repository.writes, 0);
      expect(exemption.exemptTrackUri, isNull);
      expect((await repository.byUri(_uriA))!.autoSkip, isFalse);
    });

    test('a Stop during the write itself does not undo it: the call '
        'completes and the undo is recorded', () async {
      final (outcome, fenced) = await blacklistWithStopAfter(4);

      expect(fenced, isNull);
      expect(
        (outcome as VoiceBlacklistApplied).status,
        VoiceBlacklistStatus.added,
      );
      expect(repository.writes, 1);
      expect(log.latest!.trackUri, _uriA);
    });

    test('a Stop during the read back leaves the completed write reported',
        () async {
      final (outcome, fenced) = await blacklistWithStopAfter(5);

      expect(fenced, isNull);
      expect(outcome, isA<VoiceBlacklistApplied>());
      expect(log.latest, isNotNull);
    });

    test('a failing read of the existing row writes nothing, registers no '
        'exemption and is unconfirmed', () async {
      repository.throwOnFirstRead = true;

      final outcome = await service().blacklistCurrentTrack();

      expect(outcome, isA<VoiceBlacklistUnconfirmed>());
      expect(repository.writes, 0);
      expect(exemption.exemptTrackUri, isNull);
    });

    test('a Stop during a failing read of the existing row is fenced, not '
        'unconfirmed', () async {
      repository.throwOnFirstRead = true;
      final stop = _Stop(3);
      repository.afterRead = stop.tick;

      await expectLater(
        service(resolver: _TickingResolver(api, stop))
            .blacklistCurrentTrack(fence: stop.fence),
        throwsA(isA<MutationFenced>()),
      );
      expect(exemption.exemptTrackUri, isNull);
    });
  });
}
