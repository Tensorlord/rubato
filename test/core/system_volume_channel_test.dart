// The music stream of this phone is stepped by the native side; a missing or
// failing native side is "cannot be changed", never an error.
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/system_volume_channel.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  final messenger =
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
  const channel = MethodChannel(SystemVolumeChannel.channelName);

  tearDown(() => messenger.setMockMethodCallHandler(channel, null));

  test('the step is sent as a percent and the level read back is returned',
      () async {
    messenger.setMockMethodCallHandler(channel, (call) async {
      expect(call.method, 'stepMusicVolume');
      expect(call.arguments, <String, Object?>{'deltaPercent': -10});
      return 40;
    });

    expect(await SystemVolumeChannel().step(-10), 40);
  });

  test('a native side that cannot change the stream answers null', () async {
    messenger.setMockMethodCallHandler(channel, (call) async => null);

    expect(await SystemVolumeChannel().step(10), isNull);
  });

  test('a missing native side cannot change the stream', () async {
    expect(await SystemVolumeChannel().step(10), isNull);
  });

  test('a native failure cannot change the stream', () async {
    messenger.setMockMethodCallHandler(
      channel,
      (call) async => throw PlatformException(code: 'failed'),
    );

    expect(await SystemVolumeChannel().step(10), isNull);
  });
}
