import '../playback/mutation_fence.dart';
import 'agent_protocol.dart';
import 'voice_run_guard.dart';

/// Runs the Spotify requests of one capability call under the fence of [run]
/// (the fence is checked after every await and immediately before every
/// mutating dispatch). [send] receives the fence to hand to the
/// playback port.
///
/// When the run is retired before any request of the call left, nothing was
/// sent: [VoiceRunRetired] is thrown, which
/// [VoiceRunGuard.dispatchMutation] reports as a rejected mutation. When the
/// run is retired after the transfer that makes the phone active but before
/// the command, one request did leave and its effect is not confirmed: the
/// result is `unknown`.
Future<ToolOutcome> sendFenced(
  VoiceRunTicket run,
  Future<ToolOutcome> Function(MutationFence fence) send,
) async {
  try {
    return await send(() => run.isCurrent);
  } on MutationFenced catch (fenced) {
    if (fenced.earlierSent) {
      return const ToolOutcome(
        ToolStatus.unknown,
        detail: <String, Object?>{'accepted': false},
      );
    }
    run.ensureCurrent();
    rethrow;
  }
}
