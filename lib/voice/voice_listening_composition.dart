import 'dart:async';

import 'package:flutter/foundation.dart';

import '../core/permissions_hub.dart';
import 'voice_controller.dart';
import 'voice_listening_binding.dart';
import 'voice_run_guard.dart';
import 'voice_service_channel.dart';
import 'voice_service_supervisor.dart';
import 'voice_session_coordinator.dart';

/// What the supervisor lends to the controller it is composed with. The
/// controller shares the supervisor's coordinator and run guard, so its
/// lifetime and generation fences are the ones the supervisor reconciles.
class VoiceControllerLinks {
  const VoiceControllerLinks({
    required this.coordinator,
    required this.runGuard,
    required this.onLeaseChanged,
    required this.engineGeneration,
  });

  final VoiceSessionCoordinator coordinator;
  final VoiceRunGuard runGuard;

  /// A capture lease changed: the supervisor reconciles the native service.
  final void Function() onLeaseChanged;

  /// The engine generation the native service last confirmed.
  final int? Function() engineGeneration;
}

/// A supervisor and a controller wired the way the app runs them.
class VoiceListeningComposition {
  VoiceListeningComposition({
    required this.supervisor,
    required this.controller,
    required this.unbind,
  });

  final VoiceServiceSupervisor supervisor;
  final VoiceController controller;

  /// Detaches the controller from the supervisor.
  final VoidCallback unbind;
}

/// Builds the supervisor-controller wiring of the app: the supervisor with its
/// coordinator, run guard and capture release, the controller built by
/// [buildController] from the supervisor's [VoiceControllerLinks], and
/// [bindVoiceListening] between them.
///
/// The controller is built first and the supervisor second, because the
/// supervisor releases the controller's capture and a visible enable starts
/// the controller; the links reach the supervisor lazily for the opposite
/// direction.
VoiceListeningComposition composeVoiceListening({
  required VoiceServiceChannel channel,
  required VoiceSessionCoordinator coordinator,
  required VoiceRunGuard runGuard,
  required VoiceController Function(VoiceControllerLinks links) buildController,
  PermissionHub? permissionHub,
  bool Function()? activityVisible,
}) {
  late final VoiceServiceSupervisor supervisor;
  final controller = buildController(
    VoiceControllerLinks(
      coordinator: coordinator,
      runGuard: runGuard,
      onLeaseChanged: () => unawaited(supervisor.leaseChanged()),
      engineGeneration: () => supervisor.engineGeneration,
    ),
  );
  supervisor = VoiceServiceSupervisor(
    channel: channel,
    permissionHub: permissionHub,
    coordinator: coordinator,
    onUserStart: () => unawaited(controller.start()),
    onServiceLost: controller.invalidateServiceSession,
    runGuard: runGuard,
    // Stop releases Dart capture and the wake engine before the native
    // ACTION_STOP is issued.
    releaseCapture: controller.releaseCapture,
    activityVisible: activityVisible,
  );
  // The controller follows the supervisor (desired listening and confirmed
  // microphone FGS health): a Stop, a permission loss or an external stop
  // cannot be undone by the controller's own gates, and only a visible enable
  // arms it again.
  final unbind = bindVoiceListening(
    supervisor: supervisor,
    controller: controller,
  );
  return VoiceListeningComposition(
    supervisor: supervisor,
    controller: controller,
    unbind: unbind,
  );
}
