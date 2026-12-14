import '../blacklist/voice_blacklist.dart';
import 'agent_protocol.dart';
import 'fenced_mutation.dart';
import 'voice_run_guard.dart';
import 'voice_tool_registry.dart';

/// The `blacklist_current_track` tool over the voice blacklist: maps its typed
/// outcome to the model-facing status. Only a row read back at the voice
/// policy is reported as done; an unconfirmed write is `unknown`.
class BlacklistToolCapability implements ToolCapability {
  const BlacklistToolCapability(this._service);

  final VoiceBlacklistService _service;

  @override
  Future<ToolOutcome> invoke(
    Map<String, Object?> arguments,
    VoiceRunTicket run,
  ) async {
    // The service checks the run fence after each await and before its first
    // change; a Stop before that is a rejected mutation (VoiceRunRetired).
    return sendFenced(run, (fence) async {
      return _toolOutcome(await _service.blacklistCurrentTrack(fence: fence));
    });
  }

  static ToolOutcome _toolOutcome(VoiceBlacklistOutcome outcome) {
    return switch (outcome) {
      VoiceBlacklistApplied(:final status, :final entry) => ToolOutcome(
          switch (status) {
            VoiceBlacklistStatus.added => ToolStatus.added,
            VoiceBlacklistStatus.updatedToVoicePolicy =>
              ToolStatus.updatedToVoicePolicy,
            VoiceBlacklistStatus.alreadyConfigured =>
              ToolStatus.alreadyConfigured,
          },
          detail: <String, Object?>{
            'track': entry.trackName,
            'artist': entry.artistName,
          },
        ),
      VoiceBlacklistRefused(:final reason) => switch (reason) {
          VoiceBlacklistRefusal.ambiguousTrack =>
            const ToolOutcome(ToolStatus.ambiguous),
          _ => ToolOutcome(
              ToolStatus.failed,
              detail: <String, Object?>{'reason': _reasonName(reason)},
            ),
        },
      VoiceBlacklistUnconfirmed() => const ToolOutcome(ToolStatus.unknown),
    };
  }

  static String _reasonName(VoiceBlacklistRefusal reason) => switch (reason) {
        VoiceBlacklistRefusal.nothingPlaying => 'nothing_playing',
        VoiceBlacklistRefusal.ambiguousTrack => 'ambiguous_track',
        VoiceBlacklistRefusal.rateLimited => 'rate_limited',
        VoiceBlacklistRefusal.authRequired => 'auth_required',
        VoiceBlacklistRefusal.lookupFailed => 'lookup_failed',
      };
}
