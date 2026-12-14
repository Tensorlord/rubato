// The blacklist tool reports to the model only what the repository read-back
// confirmed. Each
// row of the matrix is one typed outcome of the voice blacklist.
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/blacklist/current_playback_exemption.dart';
import 'package:rubato/blacklist/current_track_resolver.dart';
import 'package:rubato/blacklist/in_memory_blacklist_repository.dart';
import 'package:rubato/blacklist/voice_blacklist.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/spotify/spotify_exceptions.dart';
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/blacklist_tool_capability.dart';
import 'package:rubato/voice/voice_tool_registry.dart';

import '../helpers/agent_test_support.dart';

class _MockApi extends Mock implements SpotifyApi {}

class _LossyRepository extends InMemoryBlacklistRepository {
  @override
  Future<void> add(BlacklistEntry entry) async {}
}

CurrentlyPlaying _playing(String uri) => CurrentlyPlaying(
      track: TrackSummary(
        id: 'x',
        uri: uri,
        name: 'Bad Song',
        artists: const <ArtistSummary>[
          ArtistSummary(id: 'a', uri: 'spotify:artist:a', name: 'Artist A'),
        ],
      ),
      isPlaying: true,
      progressMs: 1000,
    );

void main() {
  late _MockApi api;

  setUp(() {
    api = _MockApi();
    when(() => api.getCurrentlyPlaying())
        .thenAnswer((_) async => _playing('spotify:track:aaa'));
  });

  BlacklistToolCapability capability(BlacklistRepository repository) =>
      BlacklistToolCapability(VoiceBlacklistService(
        repository: repository,
        resolver: CurrentTrackResolver(api: api),
        exemption: CurrentPlaybackExemption(),
        log: VoiceMutationLog(),
      ));

  test('a new row is reported as added with the track as detail', () async {
    final outcome =
        await capability(InMemoryBlacklistRepository()).invoke(const {}, liveRun());

    expect(outcome.status, ToolStatus.added);
    expect(outcome.detail, {'track': 'Bad Song', 'artist': 'Artist A'});
  });

  test('a row converged to the voice policy is reported as updated', () async {
    final repository = InMemoryBlacklistRepository(
      seedEntries: <BlacklistEntry>[
        BlacklistEntry(
          trackUri: 'spotify:track:aaa',
          trackName: 'Bad Song',
          artistName: 'Artist A',
          addedAt: DateTime(2026, 1, 1),
          autoSkip: false,
        ),
      ],
    );

    final outcome = await capability(repository).invoke(const {}, liveRun());

    expect(outcome.status, ToolStatus.updatedToVoicePolicy);
    expect(outcome.status.isDone, isTrue);
  });

  test('a row already at the policy is reported as already configured',
      () async {
    final repository = InMemoryBlacklistRepository(
      seedEntries: <BlacklistEntry>[
        BlacklistEntry(
          trackUri: 'spotify:track:aaa',
          trackName: 'Bad Song',
          artistName: 'Artist A',
          addedAt: DateTime(2026, 1, 1),
        ),
      ],
    );

    final outcome = await capability(repository).invoke(const {}, liveRun());

    expect(outcome.status, ToolStatus.alreadyConfigured);
  });

  test('a write that cannot be read back is reported as unknown, not done',
      () async {
    final outcome = await capability(_LossyRepository()).invoke(const {}, liveRun());

    expect(outcome.status, ToolStatus.unknown);
    expect(outcome.status.isDone, isFalse);
  });

  test('a track that changed while resolving is reported as ambiguous',
      () async {
    var reads = 0;
    when(() => api.getCurrentlyPlaying()).thenAnswer(
      (_) async => _playing(reads++ == 0 ? 'spotify:track:aaa' : 'spotify:track:bbb'),
    );

    final outcome =
        await capability(InMemoryBlacklistRepository()).invoke(const {}, liveRun());

    expect(outcome.status, ToolStatus.ambiguous);
  });

  test('a refusal is reported as failed with its reason', () async {
    when(() => api.getCurrentlyPlaying())
        .thenAnswer((_) async => throw const RateLimitedException());

    final outcome =
        await capability(InMemoryBlacklistRepository()).invoke(const {}, liveRun());

    expect(outcome.status, ToolStatus.failed);
    expect(outcome.detail, {'reason': 'rate_limited'});
  });

  test('the registry dispatches blacklist_current_track to it', () async {
    final descriptions = (await loadShippedAssets()).toolDescriptions;
    final registry = VoiceToolRegistry(
      descriptions: descriptions,
      capabilities: <String, ToolCapability>{
        for (final schema in VoiceToolRegistry.schemas.where((s) => s.mutating))
          schema.name: const UnavailableToolCapability(),
        'blacklist_current_track': capability(InMemoryBlacklistRepository()),
      },
      dialogue: FakeDialoguePort(),
    );

    final outcome = await registry.dispatch(
      const ModelToolCall(
        id: 'call-1',
        name: 'blacklist_current_track',
        arguments: <String, Object?>{},
      ),
      liveRun(),
    );

    expect(outcome.status, ToolStatus.added);
  });
}
