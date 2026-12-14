import 'package:flutter/services.dart';

/// Native boundary for the names under which Spotify may list this phone as a
/// Connect device: the model (`Build.MODEL`) and the user-visible device name
/// (`Settings.Global.DEVICE_NAME`). Registered on every engine that runs voice
/// commands, unlike the Activity-only Spotify launch channel.
class DeviceIdentityChannel {
  DeviceIdentityChannel({MethodChannel? channel})
    : _channel = channel ?? const MethodChannel(channelName);

  static const String channelName = 'rubato/device_identity';

  final MethodChannel _channel;

  /// The phone's own names, read on every call because the device name is
  /// user-editable; empty when the native side does not answer or reports
  /// nothing. Blank entries are dropped.
  Future<List<String>> deviceNames() async {
    try {
      final names = await _channel.invokeListMethod<String>('deviceNames');
      return (names ?? const <String>[])
          .where((name) => name.isNotEmpty)
          .toList(growable: false);
    } on PlatformException {
      return const <String>[];
    } on MissingPluginException {
      return const <String>[];
    }
  }
}
