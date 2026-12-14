import '../playback/playback_actions.dart';
import '../spotify/models.dart';
import 'agent_protocol.dart';
import 'fenced_mutation.dart';
import 'voice_run_guard.dart';
import 'voice_tool_registry.dart';

/// The playback tools of the agent as capabilities of the registry: each tool
/// runs one [PlaybackAction] and its typed [PlaybackOutcome] is mapped onto the
/// model-facing status vocabulary. Only `verified` lets the reply claim the
/// command; a track name appears in the result only when the state observed
/// after the skip showed it.

/// Longest title or artist name passed to the model; the names are untrusted
/// data from Spotify.
const int _maxNameRunes = 120;
const int _maxArtists = 3;

/// The capabilities of `pause_playback`, `resume_playback` and `skip_to_next`.
Map<String, ToolCapability> playbackToolCapabilities(PlaybackActionPort port) =>
    <String, ToolCapability>{
      'pause_playback': _PlaybackToolCapability(port, PlaybackAction.pause),
      'resume_playback': _PlaybackToolCapability(port, PlaybackAction.resume),
      'skip_to_next':
          _PlaybackToolCapability(port, PlaybackAction.skipToNext),
    };

class _PlaybackToolCapability implements ToolCapability {
  const _PlaybackToolCapability(this._port, this._action);

  final PlaybackActionPort _port;
  final PlaybackAction _action;

  @override
  Future<ToolOutcome> invoke(
    Map<String, Object?> arguments,
    VoiceRunTicket run,
  ) =>
      sendFenced(
        run,
        (fence) async =>
            toolOutcomeOf(await _port.perform(_action, fence: fence)),
      );
}

/// Maps a playback outcome onto the tool status and its detail. Accepted
/// without observed effect and unknown are both `unknown` (the command was
/// sent and is not confirmed); the detail says which. A pause or resume that
/// found the player already in the requested state is `verified` with
/// `no_change_needed`.
ToolOutcome toolOutcomeOf(PlaybackOutcome outcome) => switch (outcome) {
      PlaybackVerified(:final nowPlaying, :final alreadyInState) => ToolOutcome(
          ToolStatus.verified,
          detail: switch ((nowPlaying, alreadyInState)) {
            (final track?, _) => <String, Object?>{
                'now_playing': _trackDetail(track),
              },
            (_, true) => const <String, Object?>{'no_change_needed': true},
            _ => null,
          },
        ),
      PlaybackAccepted(:final missing) => ToolOutcome(
          ToolStatus.unknown,
          detail: <String, Object?>{
            'accepted': true,
            'observed': switch (missing) {
              MissingObservation.contradicted => 'not_changed',
              MissingObservation.noState => 'no_state',
              MissingObservation.unreadable => 'unreadable',
            },
          },
        ),
      PlaybackUnknown() => const ToolOutcome(
          ToolStatus.unknown,
          detail: <String, Object?>{'accepted': false},
        ),
      PlaybackUnavailable(:final reason) => ToolOutcome(
          ToolStatus.unavailable,
          detail: <String, Object?>{
            'reason': switch (reason) {
              UnavailableReason.noDevice => 'no_device',
              UnavailableReason.noActiveDevice => 'no_active_device',
              UnavailableReason.phoneNotListed => 'phone_not_listed',
              UnavailableReason.deviceRestricted => 'device_restricted',
              UnavailableReason.nothingToPlay => 'nothing_to_play',
              UnavailableReason.volumeNotControllable =>
                'volume_not_controllable',
            },
          },
        ),
      PlaybackAuthorizationRequired() => const ToolOutcome(
          ToolStatus.unavailable,
          detail: <String, Object?>{'reason': 'authorization_required'},
        ),
      PlaybackRateLimited() => const ToolOutcome(
          ToolStatus.unavailable,
          detail: <String, Object?>{'reason': 'rate_limited'},
        ),
      PlaybackAccessDenied() => const ToolOutcome(
          ToolStatus.failed,
          detail: <String, Object?>{'reason': 'access_denied'},
        ),
      PlaybackRejected() => const ToolOutcome(
          ToolStatus.failed,
          detail: <String, Object?>{'reason': 'rejected'},
        ),
    };

Map<String, Object?> _trackDetail(TrackSummary track) => <String, Object?>{
      'title': _bounded(track.name),
      'artists': <String>[
        for (final artist in track.artists.take(_maxArtists))
          _bounded(artist.name),
      ],
    };

String _bounded(String text) {
  final runes = text.runes;
  if (runes.length <= _maxNameRunes) return text;
  return String.fromCharCodes(runes.take(_maxNameRunes));
}
