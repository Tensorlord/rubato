// Stop inside a capability (the fence is checked after every await and
// immediately before every mutating dispatch). The real request_song and playback capabilities run behind the registry in
// an agent run over the real playback ports and a fake Spotify. The run is
// retired while the capability awaits; no transfer and no command leaves after
// that.
import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/blacklist/current_playback_exemption.dart';
import 'package:rubato/blacklist/current_track_resolver.dart';
import 'package:rubato/blacklist/in_memory_blacklist_repository.dart';
import 'package:rubato/blacklist/voice_blacklist.dart';
import 'package:rubato/playback/playback_actions.dart';
import 'package:rubato/playback/playback_controller.dart';
import 'package:rubato/playback/playback_start.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/agent_runner.dart';
import 'package:rubato/voice/blacklist_tool_capability.dart';
import 'package:rubato/voice/library_matcher.dart';
import 'package:rubato/voice/model_provider.dart';
import 'package:rubato/voice/playback_tool_capabilities.dart';
import 'package:rubato/voice/song_request_capability.dart';
import 'package:rubato/voice/voice_run_guard.dart';
import 'package:rubato/voice/voice_tool_registry.dart';

import '../helpers/fake_player.dart';
import '../helpers/authenticated_spotify_api.dart';
import 'agent_runner_test.dart'
    show RecordingCapability, Rig, call, finish, reply, statuses;

const String _phoneName = 'Pixel';

/// Runs the real capability behind the registry slot of its tool.
class _Real extends RecordingCapability {
  _Real(this._real) : super(const ToolOutcome(ToolStatus.started));

  final ToolCapability _real;

  @override
  Future<ToolOutcome> invoke(
    Map<String, Object?> arguments,
    VoiceRunTicket run,
  ) {
    invocations.add(arguments);
    return _real.invoke(arguments, run);
  }
}

class _Source implements KindCandidateSource {
  _Source([this.onSearch]);

  final void Function()? onSearch;

  @override
  Future<CandidateSearch> find(String query, LibraryCandidateKind kind) async {
    await Future<void>.delayed(Duration.zero);
    onSearch?.call();
    return const CandidatesFound(<LibraryCandidate>[
      LibraryCandidate(
        name: 'Sanah',
        uri: 'spotify:artist:sanah',
        kind: LibraryCandidateKind.artist,
      ),
    ]);
  }
}

const String _trackUri = 'spotify:track:aaa';

/// Resolves the playing track without a network and tells the test after
/// each answer.
class _Resolver extends CurrentTrackResolver {
  _Resolver(SpotifyApi api, this.onResolved) : super(api: api);

  final void Function() onResolved;

  @override
  Future<ResolvedCurrentTrack> resolve({TrackSummary? mediaSessionHint}) async {
    await Future<void>.delayed(Duration.zero);
    onResolved();
    return const ResolvedTrack(
      uri: _trackUri,
      name: 'Bad Song',
      artist: 'Artist A',
      via: CurrentTrackSource.api,
      progressMs: 1000,
    );
  }
}

/// An in-memory blacklist that tells the test after each read and records
/// each write.
class _Repository extends InMemoryBlacklistRepository {
  _Repository({this.onRead});

  final void Function()? onRead;
  final List<String> writes = <String>[];

  @override
  Future<BlacklistEntry?> byUri(String trackUri) async {
    final row = await super.byUri(trackUri);
    onRead?.call();
    return row;
  }

  @override
  Future<void> add(BlacklistEntry entry) {
    writes.add(entry.trackUri);
    return super.add(entry);
  }
}

void main() {
  late FakePlayer player;
  late Rig rig;
  late VoiceRunTicket ticket;

  void stop() => rig.guard.retire(VoiceRunRetirement.stop);

  /// Wires the real playback over a fake Spotify with the phone listed and
  /// inactive: [onSleep] runs at every wait of the activation, [onNames] at the
  /// look-up of the names of the phone.
  Future<void> compose({
    required KindCandidateSource source,
    void Function()? onSleep,
    void Function()? onNames,
  }) async {
    player = FakePlayer();
    player.devices = <Map<String, Object?>>[
      FakePlayer.device(name: _phoneName, active: false),
    ];
    player.notYetActiveReads = 3;
    final api = authenticatedSpotifyApi(player.adapter);
    Future<List<String>> names() async {
      onNames?.call();
      return <String>[_phoneName];
    }

    Future<void> sleep(Duration _) async => onSleep?.call();
    final controller = PlaybackController(
      api: api,
      phoneNames: names,
      starter: PlaybackStarter(
        api: api,
        forcedDeviceId: () => null,
        phoneNames: names,
        sleep: sleep,
      ),
      actions: PlaybackActionRunner(
        api: api,
        forcedDeviceId: () => null,
        phoneNames: names,
        sleep: sleep,
      ),
    );
    rig = await Rig.create(capabilityOverrides: <String, RecordingCapability>{
      'request_song': _Real(
        SongRequestCapability(candidates: source, playback: controller),
      ),
      for (final entry in playbackToolCapabilities(controller).entries)
        entry.key: _Real(entry.value),
    });
    ticket = rig.guard.begin();
  }

  const requestSong = <String, Object?>{'query': 'Sanah', 'kind': 'artist'};

  List<ModelResult> script(String tool, [Map<String, Object?>? arguments]) =>
      <ModelResult>[
        call('c1', tool, arguments ?? const <String, Object?>{}),
        finish('c2'),
        reply(),
      ];

  group('request_song', () {
    test('Stop during the Spotify search sends no transfer and no start',
        () async {
      await compose(source: _Source(() => stop()));
      rig.script(script('request_song', requestSong));

      final result = await rig.run(ticket: ticket);

      expect(result.end, AgentRunEnd.cancelled);
      expect(player.commands, isEmpty);
      expect(result.outcomes, isEmpty,
          reason: 'nothing was sent: the mutation is rejected, not recorded');
    });

    test('Stop while the names of the phone are looked up sends no transfer',
        () async {
      await compose(source: _Source(), onNames: () => stop());
      rig.script(script('request_song', requestSong));

      final result = await rig.run(ticket: ticket);

      expect(result.end, AgentRunEnd.cancelled);
      expect(player.commands, isEmpty);
      expect(result.outcomes, isEmpty);
    });

    test('Stop during the wait for the transfer sends no start; the transfer '
        'that left is reported as unknown', () async {
      await compose(source: _Source(), onSleep: () => stop());
      rig.script(script('request_song', requestSong));

      final result = await rig.run(ticket: ticket);

      expect(result.end, AgentRunEnd.cancelled);
      expect(player.commands, <String>['PUT /v1/me/player']);
      expect(statuses(result), <ToolStatus>[ToolStatus.unknown]);
    });

    test('without a Stop the same run starts after the transfer', () async {
      await compose(source: _Source());
      rig.script(script('request_song', requestSong));

      final result = await rig.run(ticket: ticket);

      expect(result.end, AgentRunEnd.replied);
      expect(player.commands, <String>[
        'PUT /v1/me/player',
        'PUT /v1/me/player/play',
      ]);
    });
  });

  group('playback tools', () {
    for (final tool in <String>[
      'pause_playback',
      'resume_playback',
      'skip_to_next',
    ]) {
      test('Stop while the names of the phone are looked up: $tool sends '
          'nothing', () async {
        await compose(source: _Source(), onNames: () => stop());
        rig.script(script(tool));

        final result = await rig.run(ticket: ticket);

        expect(result.end, AgentRunEnd.cancelled);
        expect(player.commands, isEmpty);
        expect(result.outcomes, isEmpty);
      });

      test('Stop during the wait for the transfer: $tool sends no command',
          () async {
        await compose(source: _Source(), onSleep: () => stop());
        rig.script(script(tool));

        final result = await rig.run(ticket: ticket);

        expect(result.end, AgentRunEnd.cancelled);
        expect(player.commands, <String>['PUT /v1/me/player']);
        expect(statuses(result), <ToolStatus>[ToolStatus.unknown]);
      });
    }
  });

  group('blacklist_current_track', () {
    late _Repository repository;
    late CurrentPlaybackExemption exemption;
    late VoiceMutationLog log;

    /// The real capability over an in-memory repository. [onResolved] runs
    /// after each of the two reads of the playing track, [onRead] after each
    /// read of the repository.
    Future<void> composeBlacklist({
      void Function(int resolved)? onResolved,
      void Function(int reads)? onRead,
    }) async {
      var resolved = 0;
      var reads = 0;
      repository = _Repository(onRead: () => onRead?.call(++reads));
      exemption = CurrentPlaybackExemption();
      log = VoiceMutationLog();
      final api = SpotifyApi(Dio(BaseOptions(baseUrl: 'http://test/v1')));
      rig = await Rig.create(capabilityOverrides: <String, RecordingCapability>{
        'blacklist_current_track': _Real(BlacklistToolCapability(
          VoiceBlacklistService(
            repository: repository,
            resolver: _Resolver(api, () => onResolved?.call(++resolved)),
            exemption: exemption,
            log: log,
          ),
        )),
      });
      ticket = rig.guard.begin();
    }

    void expectNothingChanged(AgentRunResult result) {
      expect(result.end, AgentRunEnd.cancelled);
      expect(result.outcomes, isEmpty,
          reason: 'nothing was written: the mutation is rejected, not recorded');
      expect(repository.writes, isEmpty);
      expect(exemption.exemptTrackUri, isNull);
      expect(log.latest, isNull);
    }

    test('Stop during the first read of the playing track writes nothing',
        () async {
      await composeBlacklist(onResolved: (n) => n == 1 ? stop() : null);
      rig.script(script('blacklist_current_track'));

      expectNothingChanged(await rig.run(ticket: ticket));
    });

    test('Stop during the second read of the playing track writes nothing',
        () async {
      await composeBlacklist(onResolved: (n) => n == 2 ? stop() : null);
      rig.script(script('blacklist_current_track'));

      expectNothingChanged(await rig.run(ticket: ticket));
    });

    test('Stop during the read of the existing row writes nothing and '
        'registers no exemption', () async {
      await composeBlacklist(onRead: (n) => n == 1 ? stop() : null);
      rig.script(script('blacklist_current_track'));

      expectNothingChanged(await rig.run(ticket: ticket));
    });

    test('Stop after the row was written leaves the mutation recorded',
        () async {
      await composeBlacklist(onRead: (n) => n == 2 ? stop() : null);
      rig.script(script('blacklist_current_track'));

      final result = await rig.run(ticket: ticket);

      expect(result.end, AgentRunEnd.cancelled);
      expect(statuses(result), <ToolStatus>[ToolStatus.added]);
      expect(await repository.byUri(_trackUri), isNotNull);
    });

    test('without a Stop the same run adds the row and exempts the track',
        () async {
      await composeBlacklist();
      rig.script(script('blacklist_current_track'));

      final result = await rig.run(ticket: ticket);

      expect(
        statuses(result),
        <ToolStatus>[ToolStatus.added, ToolStatus.finished],
      );
      expect(repository.writes, <String>[_trackUri]);
      expect(exemption.exemptTrackUri, _trackUri);
      expect(log.latest, isNotNull);
    });
  });
}
