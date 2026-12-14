// Rate-limit guard for the voice blacklist. The service sends no
// Spotify request that changes something: it reads the playing track twice
// (GET, through the rate-limit interceptor) and then changes the local
// repository and the exemption. The run ticket is therefore checked after
// every read, a wait for a 429 included, and before the first local change.
// Closing it during the wait must leave no row, no exemption and no undo, and
// no Spotify request that changes something.
import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/blacklist/current_playback_exemption.dart';
import 'package:rubato/blacklist/current_track_resolver.dart';
import 'package:rubato/blacklist/in_memory_blacklist_repository.dart';
import 'package:rubato/blacklist/voice_blacklist.dart';
import 'package:rubato/playback/mutation_fence.dart';
import 'package:rubato/spotify/rate_limit_interceptor.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/blacklist_tool_capability.dart';
import 'package:rubato/voice/voice_run_guard.dart';

import '../helpers/fake_dio_adapter.dart';
import '../helpers/fake_player.dart';

void main() {
  late VoiceRunGuard guard;
  late VoiceRunTicket ticket;
  late List<String> requests;
  late int rateLimited;
  late InMemoryBlacklistRepository repository;
  late CurrentPlaybackExemption exemption;
  late VoiceMutationLog log;
  late VoiceBlacklistService service;

  /// The first read of the playing track is answered 429 with Retry-After;
  /// [onWait] runs in the interceptor's wait.
  void compose({required void Function() onWait}) {
    guard = VoiceRunGuard();
    ticket = guard.begin();
    requests = <String>[];
    rateLimited = 0;
    final adapter = FakeDioAdapter((options) async {
      requests.add('${options.method} ${options.uri.path}');
      if (rateLimited == 0) {
        rateLimited++;
        return FakeDioAdapter.json(
          429,
          <String, dynamic>{
            'error': <String, dynamic>{'status': 429, 'message': 'x'},
          },
          headers: <String, String>{'retry-after': '1'},
        );
      }
      return FakeDioAdapter.json(200, <String, dynamic>{
        'is_playing': true,
        'progress_ms': 1000,
        'item': FakePlayer.track('a', name: 'Song'),
      });
    });
    final dio = Dio(BaseOptions(baseUrl: 'http://test/v1'))
      ..httpClientAdapter = adapter;
    dio.interceptors.add(RateLimitInterceptor(
      dio: dio,
      sleep: (_) async => onWait(),
    ));
    repository = InMemoryBlacklistRepository();
    exemption = CurrentPlaybackExemption();
    log = VoiceMutationLog();
    service = VoiceBlacklistService(
      repository: repository,
      resolver: CurrentTrackResolver(api: SpotifyApi(dio)),
      exemption: exemption,
      log: log,
    );
  }

  test('a ticket closed during the 429 wait of the read changes nothing',
      () async {
    compose(onWait: () => guard.retire(VoiceRunRetirement.stop));

    await expectLater(
      service.blacklistCurrentTrack(fence: () => ticket.isCurrent),
      throwsA(isA<MutationFenced>()
          .having((e) => e.earlierSent, 'earlierSent', isFalse)),
    );

    expect(await repository.list(), isEmpty);
    expect(exemption.exemptTrackUri, isNull);
    expect(log.latest, isNull);
    expect(requests.where((r) => !r.startsWith('GET')), isEmpty);
  });

  test('the tool reports the closed ticket as a rejected mutation, not as a '
      'result', () async {
    compose(onWait: () => guard.retire(VoiceRunRetirement.stop));

    final dispatch = await guard.dispatchMutation<ToolOutcome>(
      ticket,
      () => BlacklistToolCapability(service)
          .invoke(const <String, Object?>{}, ticket),
    );

    expect(dispatch, isA<MutationRejected<ToolOutcome>>());
    expect(await repository.list(), isEmpty);
  });

  test('the same wait with the ticket still open completes the blacklist',
      () async {
    compose(onWait: () {});

    final outcome =
        await service.blacklistCurrentTrack(fence: () => ticket.isCurrent);

    expect(outcome, isA<VoiceBlacklistApplied>());
    expect(rateLimited, 1);
    expect(await repository.list(), hasLength(1));
  });
}
