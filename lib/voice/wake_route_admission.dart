import 'dart:async';

import 'android_pcm_stream.dart';
import 'voice_service_channel.dart';

/// The command route lifecycle now admits a wake start (Released, or the wake
/// re-arm deadline in Unavailable, mode recovery, a finished command). An offer
/// is only a prompt to try again: the native wake gate still admits or refuses
/// the start itself.
final class WakeRouteOffer {
  const WakeRouteOffer();
}

/// The controller's view of the route lifecycle that governs wake re-arm.
///
/// Re-arm rule: after a command, wake re-arms only from Released, or after the
/// wake re-arm deadline on the built-in microphone with every earlier reader
/// exited; the re-arm does not leave Unavailable. The lifecycle (native) owns
/// those rules; the controller waits for [offers] instead of treating a
/// premature start as a failure. No lease or lifetime authority lives here.
abstract interface class WakeRouteAdmissionSource {
  /// One event each time the lifecycle offers a wake re-arm.
  Stream<WakeRouteOffer> get offers;

  /// True when another app takes the headset communication device while the
  /// app holds no route (wake pauses: it never listens on the headset), false
  /// when that app releases it. Each edge is reported once.
  Stream<bool> get foreignHolderChanges;

  /// The controller's busy span ended (capture start through execution and
  /// feedback). [wakeWanted] is its wake intent at that moment: a lifecycle
  /// offers a re-arm only when wake is wanted.
  Future<void> commandFinished({required bool wakeWanted});
}

/// Production source: offers arrive on the voice service channel and the busy
/// span is reported over the command PCM channel. Inert while headset command
/// capture is off (native opens no route session and sends no offer).
final class AndroidWakeRouteAdmission implements WakeRouteAdmissionSource {
  AndroidWakeRouteAdmission({
    required this.serviceChannel,
    required this.transport,
    required this.engineGeneration,
  });

  final VoiceServiceChannel serviceChannel;
  final AndroidPcmTransport transport;

  /// Generation from the service handshake; an old engine's offers cannot
  /// trigger a wake start in the current engine.
  final int? Function() engineGeneration;

  @override
  Stream<WakeRouteOffer> get offers => serviceChannel.events
      .where((event) {
        final generation = engineGeneration();
        return event.type == VoiceServiceEventType.wakeRearmAllowed &&
            generation != null &&
            event.engineGeneration == generation;
      })
      .map((_) => const WakeRouteOffer());

  @override
  Stream<bool> get foreignHolderChanges => serviceChannel.events
      .where((event) {
        final generation = engineGeneration();
        return event.type == VoiceServiceEventType.foreignHolderChanged &&
            generation != null &&
            event.engineGeneration == generation;
      })
      .map((event) => event.foreignHolderHeld);

  @override
  Future<void> commandFinished({required bool wakeWanted}) =>
      transport.commandFinished(wakeWanted: wakeWanted);
}
