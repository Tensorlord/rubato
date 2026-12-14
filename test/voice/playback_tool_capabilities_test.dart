// Playback tools: every typed playback outcome
// maps onto the tool status vocabulary, only a verified outcome counts as
// done, and a track name reaches the model only from a verified skip.
import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/playback/mutation_fence.dart';
import 'package:rubato/playback/playback_actions.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/playback_tool_capabilities.dart';
import 'package:rubato/voice/voice_tool_registry.dart';

import '../helpers/agent_test_support.dart';

class _ScriptedPlayback implements PlaybackActionPort {
  _ScriptedPlayback(this.result);

  PlaybackOutcome Function(PlaybackAction action) result;
  final List<PlaybackAction> performed = <PlaybackAction>[];
  final List<MutationFence> fences = <MutationFence>[];

  @override
  Future<PlaybackOutcome> perform(
    PlaybackAction action, {
    MutationFence fence = openFence,
  }) async {
    fences.add(fence);
    performed.add(action);
    return result(action);
  }
}

const TrackSummary _nowPlaying = TrackSummary(
  id: 'b',
  uri: 'spotify:track:b',
  name: 'Next song',
  artists: <ArtistSummary>[
    ArtistSummary(id: 'ar', uri: 'spotify:artist:ar', name: 'Band'),
  ],
);

void main() {
  group('outcome mapping', () {
    final cases = <String, (PlaybackOutcome, ToolStatus, String?)>{
      'verified pause': (
        const PlaybackVerified(PlaybackAction.pause),
        ToolStatus.verified,
        null,
      ),
      'accepted but contradicted': (
        const PlaybackAccepted(
          PlaybackAction.pause,
          MissingObservation.contradicted,
        ),
        ToolStatus.unknown,
        'not_changed',
      ),
      'accepted and unreadable': (
        const PlaybackAccepted(
          PlaybackAction.resume,
          MissingObservation.unreadable,
        ),
        ToolStatus.unknown,
        'unreadable',
      ),
      'unknown': (
        const PlaybackUnknown(PlaybackAction.skipToNext),
        ToolStatus.unknown,
        null,
      ),
      'no device': (
        const PlaybackUnavailable(
          PlaybackAction.pause,
          UnavailableReason.noDevice,
        ),
        ToolStatus.unavailable,
        'no_device',
      ),
      'restricted device': (
        const PlaybackUnavailable(
          PlaybackAction.pause,
          UnavailableReason.deviceRestricted,
        ),
        ToolStatus.unavailable,
        'device_restricted',
      ),
      'no active device': (
        const PlaybackUnavailable(
          PlaybackAction.pause,
          UnavailableReason.noActiveDevice,
        ),
        ToolStatus.unavailable,
        'no_active_device',
      ),
      'phone not listed': (
        const PlaybackUnavailable(
          PlaybackAction.pause,
          UnavailableReason.phoneNotListed,
        ),
        ToolStatus.unavailable,
        'phone_not_listed',
      ),
      'nothing to play': (
        const PlaybackUnavailable(
          PlaybackAction.resume,
          UnavailableReason.nothingToPlay,
        ),
        ToolStatus.unavailable,
        'nothing_to_play',
      ),
      'volume not controllable': (
        const PlaybackUnavailable(
          PlaybackAction.volumeUp,
          UnavailableReason.volumeNotControllable,
        ),
        ToolStatus.unavailable,
        'volume_not_controllable',
      ),
      'authorisation': (
        const PlaybackAuthorizationRequired(PlaybackAction.pause),
        ToolStatus.unavailable,
        'authorization_required',
      ),
      'rate limit': (
        const PlaybackRateLimited(PlaybackAction.pause),
        ToolStatus.unavailable,
        'rate_limited',
      ),
      'access denied': (
        const PlaybackAccessDenied(PlaybackAction.pause),
        ToolStatus.failed,
        'access_denied',
      ),
      'rejected': (
        const PlaybackRejected(PlaybackAction.pause, statusCode: 400),
        ToolStatus.failed,
        'rejected',
      ),
    };

    for (final entry in cases.entries) {
      test('${entry.key} maps to a status the reply can rely on', () {
        final (outcome, status, detail) = entry.value;

        final mapped = toolOutcomeOf(outcome);

        expect(mapped.status, status);
        if (detail != null) expect(jsonEncode(mapped.detail), contains(detail));
        // Only a verified outcome may be reported as done.
        expect(mapped.status.isDone, outcome is PlaybackVerified);
      });
    }

    test('a verified request that needed no change says so', () {
      final mapped = toolOutcomeOf(const PlaybackVerified(
        PlaybackAction.pause,
        alreadyInState: true,
      ));

      expect(mapped.status, ToolStatus.verified);
      expect(mapped.status.isDone, isTrue);
      expect(mapped.detail, <String, Object?>{'no_change_needed': true});
    });

    test('a verified request that changed the state has no such note', () {
      final mapped = toolOutcomeOf(const PlaybackVerified(PlaybackAction.pause));

      expect(mapped.detail, isNull);
    });

    test('an accepted request says it was accepted, an unknown one does not',
        () {
      final accepted = toolOutcomeOf(const PlaybackAccepted(
        PlaybackAction.pause,
        MissingObservation.noState,
      ));
      final unknown =
          toolOutcomeOf(const PlaybackUnknown(PlaybackAction.pause));

      expect(accepted.detail?['accepted'], isTrue);
      expect(unknown.detail?['accepted'], isFalse);
    });

    test('a verified skip carries the observed title and artists', () {
      final mapped = toolOutcomeOf(const PlaybackVerified(
        PlaybackAction.skipToNext,
        nowPlaying: _nowPlaying,
      ));

      expect(mapped.detail, <String, Object?>{
        'now_playing': <String, Object?>{
          'title': 'Next song',
          'artists': <String>['Band'],
        },
      });
    });

    test('a long title is bounded and at most three artists are named', () {
      final mapped = toolOutcomeOf(PlaybackVerified(
        PlaybackAction.skipToNext,
        nowPlaying: TrackSummary(
          id: 'x',
          uri: 'spotify:track:x',
          name: 'n' * 500,
          artists: <ArtistSummary>[
            for (var i = 0; i < 6; i++)
              ArtistSummary(id: '$i', uri: 'u$i', name: 'Artist $i'),
          ],
        ),
      ));

      final now = mapped.detail!['now_playing']! as Map<String, Object?>;
      expect((now['title']! as String).length, 120);
      expect((now['artists']! as List<Object?>).length, 3);
    });

    test('no outcome other than a verified skip carries a track name', () {
      for (final entry in cases.entries) {
        final mapped = toolOutcomeOf(entry.value.$1);
        expect(mapped.detail?.containsKey('now_playing') ?? false, isFalse,
            reason: entry.key);
      }
    });
  });

  group('registry wiring', () {
    late _ScriptedPlayback port;
    late VoiceToolRegistry registry;

    setUp(() async {
      port = _ScriptedPlayback((action) => PlaybackVerified(action));
      final descriptions = (await loadShippedAssets()).toolDescriptions;
      registry = VoiceToolRegistry(
        descriptions: descriptions,
        capabilities: <String, ToolCapability>{
          ...playbackToolCapabilities(port),
          'request_song': const UnavailableToolCapability(),
          'blacklist_current_track': const UnavailableToolCapability(),
        },
        dialogue: FakeDialoguePort(),
      );
    });

    ModelToolCall call(String name) =>
        ModelToolCall(id: 'c1', name: name, arguments: const {});

    test('each playback tool runs its own action', () async {
      await registry.dispatch(call('pause_playback'), liveRun());
      await registry.dispatch(call('resume_playback'), liveRun());
      await registry.dispatch(call('skip_to_next'), liveRun());

      expect(port.performed, <PlaybackAction>[
        PlaybackAction.pause,
        PlaybackAction.resume,
        PlaybackAction.skipToNext,
      ]);
    });

    test('the registry reports the status of the capability', () async {
      port.result = (action) => PlaybackUnavailable(
            action,
            UnavailableReason.noDevice,
          );

      final outcome = await registry.dispatch(call('pause_playback'), liveRun());

      expect(outcome.status, ToolStatus.unavailable);
    });

    test('a capability that throws leaves the exception to the caller',
        () async {
      port.result = (_) => throw StateError('boom');

      expect(registry.dispatch(call('skip_to_next'), liveRun()), throwsStateError);
    });

    test('the capabilities cover exactly the three playback tools', () {
      expect(playbackToolCapabilities(port).keys, <String>{
        'pause_playback',
        'resume_playback',
        'skip_to_next',
      });
    });
  });
}
