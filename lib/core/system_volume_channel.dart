import 'package:flutter/services.dart';

import '../playback/playback_actions.dart';

/// Native boundary for the Android music stream of this phone
/// (`AudioManager.STREAM_MUSIC`), the volume the Home buttons step when
/// Spotify refuses its own volume control. Registered on every engine that runs the playback controller.
class SystemVolumeChannel implements SystemVolumePort {
  SystemVolumeChannel({MethodChannel? channel})
      : _channel = channel ?? const MethodChannel(channelName);

  static const String channelName = 'rubato/system_volume';

  final MethodChannel _channel;

  /// Moves the music stream by [deltaPercent] of its range and returns the
  /// level read back as a percent; null when the native side cannot change it
  /// or does not answer.
  @override
  Future<int?> step(int deltaPercent) async {
    try {
      return await _channel.invokeMethod<int>(
        'stepMusicVolume',
        <String, Object?>{'deltaPercent': deltaPercent},
      );
    } on PlatformException {
      return null;
    } on MissingPluginException {
      return null;
    }
  }
}
