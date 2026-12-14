// The run fence of every mutating tool (checked after every await and
// immediately before every mutating dispatch). The tool list comes from the registry, not from a list kept
// here: a mutating tool without a scenario fails the first test, and a
// mutating tool whose capability does not check the fence fails the others.
//
// For each tool the real capability runs behind the runner over instrumented
// fakes (Spotify, the phone names, the activation wait, the candidate search,
// the blacklist repository and the playback exemption). The run is retired
// right after the k-th await of the capability, for k = 1, 2, ... until the
// call ends before the Stop, on an active and on an inactive phone. After the
// Stop nothing that changes something may leave: no Spotify request other
// than a GET, no blacklist row, no exemption. A call in which nothing was
// sent before the Stop records no outcome.
//
// The side effects it can see are Spotify writes, repository writes and
// exemption registrations. A new kind of side effect (a new port) must be
// added to the instruments below.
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
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/agent_runner.dart';
import 'package:rubato/voice/blacklist_tool_capability.dart';
import 'package:rubato/voice/library_matcher.dart';
import 'package:rubato/voice/model_provider.dart';
import 'package:rubato/voice/playback_tool_capabilities.dart';
import 'package:rubato/voice/song_request_capability.dart';
import 'package:rubato/voice/voice_run_guard.dart';
import 'package:rubato/voice/voice_tool_registry.dart';

import '../helpers/fake_dio_adapter.dart';
import '../helpers/fake_player.dart';
import '../helpers/authenticated_spotify_api.dart';
import 'agent_runner_test.dart'
    show RecordingCapability, Rig, call, finish, reply, statuses;

const String _phone = 'Pixel';

/// The arguments of one call of each mutating tool. The key set must equal
/// the mutating tools of the registry.
const Map<String, Map<String, Object?>> _scenarios =
    <String, Map<String, Object?>>{
      'pause_playback': <String, Object?>{},
      'resume_playback': <String, Object?>{},
      'skip_to_next': <String, Object?>{},
      'request_song': <String, Object?>{'query': 'Sanah', 'kind': 'artist'},
      'blacklist_current_track': <String, Object?>{},
    };

class _Stop {
  _Stop(this.after);
  final int after;
  int awaits = 0;
  bool stopped = false;
  late Rig rig;
  final List<String> late = <String>[];
  final List<String> sentBefore = <String>[];

  void tick() {
    awaits++;
    if (!stopped && awaits >= after) {
      stopped = true;
      rig.guard.retire(VoiceRunRetirement.stop);
    }
  }

  void change(String what) => (stopped ? late : sentBefore).add(what);
}

class _Repo extends InMemoryBlacklistRepository {
  _Repo(this.stop);
  final _Stop stop;

  @override
  Future<void> add(BlacklistEntry entry) async {
    stop.change('repository.add');
    await super.add(entry);
    stop.tick();
  }

  @override
  Future<BlacklistEntry?> byUri(String trackUri) async {
    final row = await super.byUri(trackUri);
    stop.tick();
    return row;
  }
}

class _Exemption extends CurrentPlaybackExemption {
  _Exemption(this.stop);
  final _Stop stop;

  @override
  void register({
    required String trackUri,
    required String name,
    required String artist,
    int? positionMs,
  }) {
    stop.change('exemption.register');
    super.register(
      trackUri: trackUri,
      name: name,
      artist: artist,
      positionMs: positionMs,
    );
  }
}

class _Source implements KindCandidateSource {
  _Source(this.stop);
  final _Stop stop;

  @override
  Future<CandidateSearch> find(String query, LibraryCandidateKind kind) async {
    await Future<void>.delayed(Duration.zero);
    stop.tick();
    return const CandidatesFound(<LibraryCandidate>[
      LibraryCandidate(
        name: 'Sanah',
        uri: 'spotify:artist:sanah',
        kind: LibraryCandidateKind.artist,
      ),
    ]);
  }
}

class _Real extends RecordingCapability {
  _Real(this._real) : super(const ToolOutcome(ToolStatus.started));
  final ToolCapability _real;
  @override
  Future<ToolOutcome> invoke(Map<String, Object?> a, VoiceRunTicket run) =>
      _real.invoke(a, run);
}

Future<(_Stop, AgentRunResult)> _runOnce(
  String tool, {
  required int after,
  required bool phoneActive,
}) async {
  final stop = _Stop(after);
  final player = FakePlayer();
  player.devices = <Map<String, Object?>>[
    FakePlayer.device(name: _phone, active: phoneActive),
  ];
  if (!phoneActive) player.notYetActiveReads = 2;
  final inner = player.adapter.handler;
  player.adapter.handler = (options) async {
    if (options.method != 'GET') {
      stop.change('${options.method} ${options.uri.path}');
    }
    final ResponseBody response;
    if (options.uri.path == '/v1/me/player/currently-playing') {
      player.log.add('GET ${options.uri.path}');
      response = FakeDioAdapter.json(200, player.state!);
    } else {
      response = await inner(options);
    }
    stop.tick();
    return response;
  };
  final api = authenticatedSpotifyApi(player.adapter);
  Future<List<String>> names() async {
    stop.tick();
    return <String>[_phone];
  }

  Future<void> sleep(Duration _) async => stop.tick();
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
  // The production composition (lib/main.dart:222-227), over fakes.
  final real = <String, ToolCapability>{
    ...playbackToolCapabilities(controller),
    'request_song': SongRequestCapability(
      candidates: _Source(stop),
      playback: controller,
    ),
    'blacklist_current_track': BlacklistToolCapability(
      VoiceBlacklistService(
        repository: _Repo(stop),
        resolver: CurrentTrackResolver(api: api),
        exemption: _Exemption(stop),
        log: VoiceMutationLog(),
      ),
    ),
  };
  final rig = await Rig.create(
    capabilityOverrides: <String, RecordingCapability>{
      for (final e in real.entries) e.key: _Real(e.value),
    },
  );
  stop.rig = rig;
  rig.script(<ModelResult>[
    call('c1', tool, _scenarios[tool]!),
    finish('c2'),
    reply(),
  ]);
  final result = await rig.run(ticket: rig.guard.begin());
  return (stop, result);
}

void main() {
  final mutating = VoiceToolRegistry.schemas
      .where((s) => s.mutating)
      .map((s) => s.name)
      .toList();

  test('a scenario exists for every mutating tool of the registry and for '
      'no other', () {
    expect(_scenarios.keys.toSet(), mutating.toSet());
  });

  for (final tool in mutating) {
    for (final phoneActive in <bool>[true, false]) {
      test('$tool (phone ${phoneActive ? 'active' : 'inactive'}): nothing '
          'changes after a Stop at any await', () async {
        final violations = <String>[];
        var points = 0;
        for (var after = 1; after < 60; after++) {
          final (stop, result) = await _runOnce(
            tool,
            after: after,
            phoneActive: phoneActive,
          );
          if (!stop.stopped) break;
          points++;
          final line =
              'stop after await $after: end=${result.end.name} '
              'sentBefore=${stop.sentBefore} late=${stop.late} '
              'outcomes=${statuses(result)}';
          if (stop.late.isNotEmpty) violations.add(line);
          if (stop.sentBefore.isEmpty && result.outcomes.isNotEmpty) {
            violations.add('$line (outcome recorded with nothing sent)');
          }
          if (stop.sentBefore.isNotEmpty && result.outcomes.isEmpty) {
            violations.add('$line (sent, but no outcome recorded)');
          }
          if (result.end != AgentRunEnd.cancelled) {
            violations.add('$line (the run did not end cancelled)');
          }
        }
        expect(points, greaterThan(0), reason: 'the tool awaited nothing');
        expect(violations, isEmpty);
      });
    }
  }
}
