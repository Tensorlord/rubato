import 'package:android_intent_plus/android_intent.dart';
import 'package:permission_handler/permission_handler.dart';

import '../trackwatch/media_session_channel.dart';
import 'config.dart';

/// Coarse permission state for the Settings permissions hub.
/// The fine-grained platform statuses collapse here — the hub only needs
/// granted / not-granted / cannot-tell.
enum PermissionState { granted, denied, unknown }

/// Seam behind the Settings permissions hub so widget tests never touch
/// platform channels (the same injectable-function pattern the startup gate
/// uses for its grant check).
abstract interface class PermissionHub {
  /// Microphone recording permission (voice pipeline).
  Future<PermissionState> microphone();

  /// Notification-listener access for the track-change push path.
  Future<PermissionState> notifications();

  /// Requests the microphone permission and returns the resulting state.
  Future<PermissionState> requestMicrophone();

  /// Opens the system notification-listener settings screen.
  Future<void> openNotificationSettings();

  /// Whether the app is exempted from battery optimizations (OEM kill
  /// protection for the voice FGS).
  Future<PermissionState> batteryOptimizationExemption();

  /// Fires `ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS` (system dialog)
  /// and returns the resulting state.
  Future<PermissionState> requestBatteryOptimizationExemption();
}

/// Real hub over permission_handler + the media-session status channel +
/// the system-settings intent. Every read fails to [PermissionState.unknown]
/// when the channel is unavailable (tests, unsupported platforms).
class PlatformPermissionHub implements PermissionHub {
  PlatformPermissionHub({MediaSessionChannel? channel})
      : _channel = channel ?? MediaSessionChannel();

  final MediaSessionChannel _channel;

  @override
  Future<PermissionState> microphone() async {
    try {
      return _collapse(await Permission.microphone.status);
    } on Exception {
      return PermissionState.unknown;
    }
  }

  @override
  Future<PermissionState> requestMicrophone() async {
    try {
      return _collapse(await Permission.microphone.request());
    } on Exception {
      return PermissionState.unknown;
    }
  }

  @override
  Future<PermissionState> notifications() async {
    try {
      final granted = await _channel.checkNotificationAccess();
      return granted ? PermissionState.granted : PermissionState.denied;
    } on Exception {
      return PermissionState.unknown;
    }
  }

  @override
  Future<void> openNotificationSettings() => const AndroidIntent(
        action: AppConfig.notificationListenerSettingsAction,
      ).launch();

  // The exemption request is permission_handler's
  // `ignoreBatteryOptimizations` — it launches the system
  // ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS dialog (requires the
  // REQUEST_IGNORE_BATTERY_OPTIMIZATIONS manifest permission). Android-only;
  // any failure collapses to unknown like the other probes.
  @override
  Future<PermissionState> batteryOptimizationExemption() async {
    try {
      return _collapse(await Permission.ignoreBatteryOptimizations.status);
    } on Exception {
      return PermissionState.unknown;
    }
  }

  @override
  Future<PermissionState> requestBatteryOptimizationExemption() async {
    try {
      return _collapse(await Permission.ignoreBatteryOptimizations.request());
    } on Exception {
      return PermissionState.unknown;
    }
  }

  /// Collapses permission_handler's statuses onto the coarse tri-state.
  static PermissionState _collapse(PermissionStatus status) =>
      switch (status) {
        PermissionStatus.granted ||
        PermissionStatus.provisional =>
          PermissionState.granted,
        PermissionStatus.denied ||
        PermissionStatus.permanentlyDenied ||
        PermissionStatus.restricted ||
        PermissionStatus.limited =>
          PermissionState.denied,
      };
}
