import '../playback/playback_actions.dart';
import '../playback/playback_start.dart';
import 'agent_protocol.dart';
import 'fenced_mutation.dart';
import 'library_matcher.dart';
import 'voice_run_guard.dart';
import 'voice_tool_registry.dart';

/// The `request_song` tool: the name the user spoke is resolved locally to one
/// track, artist, album or playlist, and only a unique resolution is started.
/// Ambiguous and unmatched requests change nothing and give the agent typed
/// information it can use for `ask_user` and a second call. Nothing is ever
/// substituted for what was asked, and nothing is queued.
///
/// One call sends at most one start command. It is never repeated here: a
/// start whose result is not known is reported as `unknown`, and the agent
/// loop then refuses further mutations.

/// Most candidates reported for an ambiguous request: enough for one short
/// spoken question.
const int maxReportedCandidates = 3;

/// Longest title or name passed to the model; the names are untrusted data
/// from Spotify.
const int _maxNameRunes = 120;
const int _maxCreators = 3;

class SongRequestCapability implements ToolCapability {
  const SongRequestCapability({
    required this._candidates,
    required this._playback,
    this._matcher = const LibraryMatcher(),
  });

  final KindCandidateSource _candidates;
  final PlaybackStartPort _playback;
  final LibraryMatcher _matcher;

  @override
  Future<ToolOutcome> invoke(
    Map<String, Object?> arguments,
    VoiceRunTicket run,
  ) async {
    final query = arguments['query'];
    final kindName = arguments['kind'];
    final kind = LibraryCandidateKind.values
        .where((candidate) => candidate.name == kindName)
        .firstOrNull;
    if (query is! String || kind == null) {
      return const ToolOutcome(
        ToolStatus.failed,
        detail: <String, Object?>{'reason': 'invalid_arguments'},
      );
    }

    // Nothing was named: nothing to search for and nothing to start.
    if (query.trim().isEmpty) return const ToolOutcome(ToolStatus.notFound);

    final search = await _candidates.find(query, kind);
    // Stop, permission loss or a replaced service during the search: nothing
    // has been sent, and nothing is started for a run that was retired.
    run.ensureCurrent();
    final List<LibraryCandidate> found;
    switch (search) {
      case CandidatesFound(:final candidates):
        found = candidates;
      case CandidateSearchFailed(:final reason):
        return ToolOutcome(
          ToolStatus.unavailable,
          detail: <String, Object?>{
            'reason': switch (reason) {
              CandidateSearchFailure.authorizationRequired =>
                'authorization_required',
              CandidateSearchFailure.rateLimited => 'rate_limited',
              CandidateSearchFailure.unavailable => 'search_unavailable',
            },
          },
        );
    }

    switch (_matcher.resolve(query, found)) {
      case MatchNone():
        return const ToolOutcome(ToolStatus.notFound);
      case MatchAmbiguous(:final candidates):
        return ToolOutcome(
          ToolStatus.ambiguous,
          detail: <String, Object?>{
            'candidates': <Map<String, Object?>>[
              for (final candidate in candidates.take(maxReportedCandidates))
                _candidateDetail(candidate),
            ],
          },
        );
      case MatchUnique(:final candidate):
        return sendFenced(run, (fence) async {
          final outcome = await _playback.start(
            kind == LibraryCandidateKind.track
                ? StartTrack(candidate.uri)
                : StartContext(candidate.uri),
            fence: fence,
          );
          return _toolOutcomeOf(outcome, candidate);
        });
    }
  }

  /// Maps a start outcome onto the tool status. Only a verified start is
  /// `started` and names what was started; accepted without the target
  /// observed and unknown are both `unknown` (the command was sent and is not
  /// confirmed), the detail says which.
  static ToolOutcome _toolOutcomeOf(
    PlaybackStartOutcome outcome,
    LibraryCandidate candidate,
  ) =>
      switch (outcome) {
        StartVerified() => ToolOutcome(
            ToolStatus.started,
            detail: <String, Object?>{'resolved': _candidateDetail(candidate)},
          ),
        StartAccepted(:final missing) => ToolOutcome(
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
        StartUnknown() => const ToolOutcome(
            ToolStatus.unknown,
            detail: <String, Object?>{'accepted': false},
          ),
        StartUnavailable(:final reason) => ToolOutcome(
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
        StartAuthorizationRequired() => const ToolOutcome(
            ToolStatus.unavailable,
            detail: <String, Object?>{'reason': 'authorization_required'},
          ),
        StartRateLimited() => const ToolOutcome(
            ToolStatus.unavailable,
            detail: <String, Object?>{'reason': 'rate_limited'},
          ),
        StartAccessDenied() => const ToolOutcome(
            ToolStatus.failed,
            detail: <String, Object?>{'reason': 'access_denied'},
          ),
        StartRejected() => const ToolOutcome(
            ToolStatus.failed,
            detail: <String, Object?>{'reason': 'rejected'},
          ),
      };

  /// What the agent may say about a candidate: its name, its kind and who made
  /// it. The URI stays inside the host.
  static Map<String, Object?> _candidateDetail(LibraryCandidate candidate) =>
      <String, Object?>{
        'name': _bounded(candidate.name),
        'kind': candidate.kind.name,
        if (candidate.creators.isNotEmpty)
          'by': <String>[
            for (final creator in candidate.creators.take(_maxCreators))
              _bounded(creator),
          ],
      };

  static String _bounded(String text) {
    final runes = text.runes;
    if (runes.length <= _maxNameRunes) return text;
    return String.fromCharCodes(runes.take(_maxNameRunes));
  }
}
