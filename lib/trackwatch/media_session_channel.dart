import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import 'track_event.dart';

/// Push-path availability as reported by the platform
/// (`pushStatus` events).
@immutable
class PushStatus {
  const PushStatus({
    required this.accessGranted,
    required this.tokenObserved,
  });

  /// Notification-access granted to SpotifyMediaSessionListener in system
  /// settings.
  final bool accessGranted;

  /// The listener currently holds a MediaController for Spotify's session
  /// (i.e. the EXTRA_MEDIA_SESSION token was actually seen — false when the
  /// notification lacks the token).
  final bool tokenObserved;

  /// True when the push path is authoritative and polling can stop.
  bool get active => accessGranted && tokenObserved;

  @override
  String toString() =>
      'PushStatus(accessGranted: $accessGranted, tokenObserved: $tokenObserved)';
}

/// Dart side of the platform bridge.
///
/// Event channel `rubato/media_session/events` carries one stream with
/// a `type` discriminator; this class splits it into typed [TrackEvent]s and
/// [PushStatus] updates. Method channel `rubato/media_session/status`
/// exposes the notification-access check used by the startup gate.
class MediaSessionChannel {
  static const String eventChannelName = 'rubato/media_session/events';
  static const String methodChannelName = 'rubato/media_session/status';
  static const String _grantMethod = 'notificationAccessGranted';

  MediaSessionChannel({
    EventChannel? eventChannel,
    MethodChannel? methodChannel,
  })  : _eventChannel = eventChannel ?? const EventChannel(eventChannelName),
        _methodChannel =
            methodChannel ?? const MethodChannel(methodChannelName);

  final EventChannel _eventChannel;
  final MethodChannel _methodChannel;

  Stream<Map<Object?, Object?>> get _raw =>
      _eventChannel.receiveBroadcastStream().cast<Map<Object?, Object?>>();

  /// Track-change events from the MediaSession push path.
  Stream<TrackEvent> get mediaEvents => _raw
      .where((map) => map['type'] != 'pushStatus')
      .map(TrackEvent.fromWire);

  /// Push-path availability updates.
  Stream<PushStatus> get pushStatus => _raw
      .where((map) => map['type'] == 'pushStatus')
      .map(
        (map) => PushStatus(
          accessGranted: map['accessGranted'] == true,
          tokenObserved: map['tokenObserved'] == true,
        ),
      );

  /// Whether notification access is granted.
  ///
  /// Fails open: a null answer or platform error is treated as granted,
  /// because the polling fallback still detects track changes — a channel
  /// hiccup must not block the app into the grant screen.
  Future<bool> checkNotificationAccess() async {
    try {
      return (await _methodChannel.invokeMethod<bool>(_grantMethod)) ?? true;
    } on PlatformException {
      return true;
    }
  }
}
