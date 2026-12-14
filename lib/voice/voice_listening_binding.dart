import 'dart:async';

import 'package:flutter/foundation.dart';

import 'voice_controller.dart';
import 'voice_service_supervisor.dart';

/// Makes [controller] follow [supervisor]: the supervisor is the single source
/// of truth for the wish to listen and for the confirmed health of the
/// microphone foreground service (the permission and health gates both derive
/// from [VoiceServiceLifecycle.running]).
///
/// Because the controller mirrors the supervisor, a Stop, a permission loss or
/// an external stop of the service (Active apps Stop, an OEM kill) leaves the
/// controller disarmed, and nothing re-arms it until a visible enable changes
/// the wish. The foreground notification shows the controller's phase, and a
/// new service instance starts from "stopped", so the phase is republished on
/// every supervisor change.
///
/// Returns a handle that detaches both listeners.
VoidCallback bindVoiceListening({
  required VoiceServiceSupervisor supervisor,
  required VoiceController controller,
}) {
  var lastDesiredListening = false;
  void followSupervisor() {
    final healthy = supervisor.lifecycle == VoiceServiceLifecycle.running;
    final desired = supervisor.desiredListening;
    if (desired != lastDesiredListening) {
      lastDesiredListening = desired;
      unawaited(controller.setListeningWanted(desired));
    }
    unawaited(controller.setMicrophoneGranted(supervisor.microphoneGranted));
    unawaited(controller.setForegroundServiceHealthy(healthy));
    unawaited(supervisor.publishListeningPhase(controller.listeningPhase));
  }

  void publishControllerPhase() {
    unawaited(supervisor.publishListeningPhase(controller.listeningPhase));
  }

  supervisor.addListener(followSupervisor);
  controller.addListener(publishControllerPhase);
  return () {
    supervisor.removeListener(followSupervisor);
    controller.removeListener(publishControllerPhase);
  };
}
