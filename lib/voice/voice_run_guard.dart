import 'dart:async';

/// Why the current voice run was retired.
enum VoiceRunRetirement {
  /// The user stopped listening (in-app toggle or notification action).
  stop,

  /// RECORD_AUDIO was revoked.
  permissionLoss,

  /// The microphone service instance that owned the run was destroyed or
  /// replaced (OEM or Android terminal stop).
  serviceReplacement,
}

/// Thrown by [VoiceRunTicket.ensureCurrent] and [VoiceRunGuard.checked] when
/// the run was retired before the fence was reached. Nothing after the fence
/// may run.
class VoiceRunRetired implements Exception {
  const VoiceRunRetired(this.reason);

  final VoiceRunRetirement reason;

  @override
  String toString() => 'VoiceRunRetired(${reason.name})';
}

/// One utterance run's membership in a generation. Everything that continues
/// asynchronously on behalf of a run (awaits, cooldown timers, track-session
/// continuations, tool dispatch) holds the ticket and consults it before it
/// acts.
class VoiceRunTicket {
  VoiceRunTicket._(this._guard, this.number, this._generation);

  final VoiceRunGuard _guard;

  /// Monotonic run number (diagnostics; never reused).
  final int number;
  final int _generation;

  VoiceRunRetirement? _withdrawn;

  /// True until Stop, permission loss, service replacement or the withdrawal
  /// of this run alone ([withdraw]) retires the run.
  bool get isCurrent => _withdrawn == null && _guard._admits(_generation);

  /// Why the run is no longer current; meaningful once [isCurrent] is false.
  VoiceRunRetirement get retirement => _withdrawn ?? _guard._lastRetirement;

  /// Retires this run only (reported as [VoiceRunRetirement.stop]: the
  /// command was cancelled by a call, a lost headset input, the Activity
  /// leaving the screen or sign-out, which all end the run like a Stop). The
  /// command session of the run calls it the moment it is cancelled, so the
  /// fence closes for every cancellation source, not only for the three
  /// generation-wide retirements. No other run is touched.
  void withdraw([VoiceRunRetirement reason = VoiceRunRetirement.stop]) {
    _withdrawn ??= reason;
  }

  /// Throws [VoiceRunRetired] when the run was retired.
  void ensureCurrent() {
    if (!isCurrent) throw VoiceRunRetired(retirement);
  }
}

/// Result of [VoiceRunGuard.dispatchMutation]. There is deliberately no
/// "cancelled" member: a mutation either never left, or it was sent and its
/// effect is completed or unknown.
sealed class MutationDispatch<T> {
  const MutationDispatch();
}

/// The run was retired before the mutation left; nothing was sent.
final class MutationRejected<T> extends MutationDispatch<T> {
  const MutationRejected(this.reason);

  final VoiceRunRetirement reason;
}

/// The mutation was sent and returned [result], even if the run was retired
/// while it was in flight.
final class MutationCompleted<T> extends MutationDispatch<T> {
  const MutationCompleted(this.result);

  final T result;
}

/// The mutation was sent but its result is not known (the send failed after
/// leaving). It is never replayed.
final class MutationUnknown<T> extends MutationDispatch<T> {
  const MutationUnknown(this.error);

  final Object error;
}

/// Run-generation fence for hidden background voice runs.
///
/// [retire] bumps the generation; every ticket issued before it fails its next
/// check, whether the run is mid-capture, mid-request or already finished and
/// only a cooldown timer still references it.
class VoiceRunGuard {
  int _generation = 0;
  int _runNumber = 0;
  VoiceRunRetirement _lastRetirement = VoiceRunRetirement.stop;
  final StreamController<VoiceRunRetirement> _retirements =
      StreamController<VoiceRunRetirement>.broadcast(sync: true);

  /// Fires synchronously inside [retire], before it returns, so subscribers
  /// can release resources (capture, wake engine) in the same turn.
  Stream<VoiceRunRetirement> get retirements => _retirements.stream;

  /// Opens a new run in the current generation.
  VoiceRunTicket begin() => VoiceRunTicket._(this, ++_runNumber, _generation);

  /// Invalidates every ticket issued so far.
  void retire(VoiceRunRetirement reason) {
    _generation++;
    _lastRetirement = reason;
    _retirements.add(reason);
  }

  bool _admits(int generation) => generation == _generation;

  /// Runs [step] for [run]: the fence is consulted before it starts and again
  /// after its await, so a retired run never observes the step's value.
  Future<T> checked<T>(VoiceRunTicket run, Future<T> Function() step) async {
    run.ensureCurrent();
    final value = await step();
    run.ensureCurrent();
    return value;
  }

  /// Sends one mutation for [run] if, and only if, the run is still current at
  /// the moment of dispatch. After the send the outcome is reported as
  /// completed or unknown regardless of retirement. A [send] that throws
  /// [VoiceRunRetired] states that its own fence closed before any request
  /// left (a capability awaits a search or a device wait before its first
  /// request): that is [MutationRejected], not unknown.
  Future<MutationDispatch<T>> dispatchMutation<T>(
    VoiceRunTicket run,
    Future<T> Function() send,
  ) async {
    if (!run.isCurrent) return MutationRejected<T>(run.retirement);
    try {
      return MutationCompleted<T>(await send());
    } on VoiceRunRetired catch (retired) {
      return MutationRejected<T>(retired.reason);
    } on Object catch (error) {
      return MutationUnknown<T>(error);
    }
  }
}
