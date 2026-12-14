import 'package:flutter/services.dart';

/// Dart side of the Quick Settings tile / "Talk" notification entry point.
///
/// Wire contract (channel `rubato/quick_talk`):
///  - native → Dart `talk`: fired when MainActivity receives
///    `ACTION_QUICK_TALK` (tile tap, or the FGS "Talk" action — both use
///    the same intent). Dart then calls [consumePendingTalk] so a stale
///    flag can never double-fire.
///  - Dart → native `consumePendingTalk` → Boolean: returns and clears the
///    pending flag. Cold start (tile tap with the process dead) sets the
///    flag before any Dart handler exists, so main() consumes it once
///    after the pipeline is up.
///
/// Fails open off-Android: [consumePendingTalk] returns false when the
/// channel is missing.
class QuickTalkChannel {
  QuickTalkChannel({MethodChannel? channel})
      : _channel = channel ?? const MethodChannel(channelName);

  static const String channelName = 'rubato/quick_talk';

  final MethodChannel _channel;

  /// Registers the `talk` handler. [onTalk] fires only when a pending
  /// intent is actually consumed (dedupes a native invoke + a later
  /// startup consume of the same tap).
  void attach(Future<void> Function() onTalk) {
    _channel.setMethodCallHandler((call) async {
      if (call.method != 'talk') return null;
      if (await consumePendingTalk()) await onTalk();
      return null;
    });
  }

  /// Returns true (once) when a tile/"Talk" tap is waiting to be consumed.
  Future<bool> consumePendingTalk() async {
    try {
      return await _channel.invokeMethod<bool>('consumePendingTalk') ?? false;
    } on PlatformException {
      return false; // fail open
    } on MissingPluginException {
      return false; // off-Android / channel not registered
    }
  }
}
