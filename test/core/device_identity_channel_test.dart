// The phone's own names (model, device name) come from the native side; a
// missing or failing native side is "unknown" (no names), never an error.
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/device_identity_channel.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  final messenger =
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
  const channel = MethodChannel(DeviceIdentityChannel.channelName);

  tearDown(() => messenger.setMockMethodCallHandler(channel, null));

  test(
    'the names are the ones the native side reports, in its order',
    () async {
      messenger.setMockMethodCallHandler(channel, (call) async {
        expect(call.method, 'deviceNames');
        return <String>['model-x', 'Owner phone'];
      });

      expect(await DeviceIdentityChannel().deviceNames(), <String>[
        'model-x',
        'Owner phone',
      ]);
    },
  );

  test(
    'the names are read on each call, a renamed phone is picked up',
    () async {
      var names = <String>['model-x', 'Old name'];
      messenger.setMockMethodCallHandler(channel, (call) async => names);
      final identity = DeviceIdentityChannel();

      expect(await identity.deviceNames(), <String>['model-x', 'Old name']);
      names = <String>['model-x', 'New name'];
      expect(await identity.deviceNames(), <String>['model-x', 'New name']);
    },
  );

  test('empty entries are dropped and no answer is no names', () async {
    messenger.setMockMethodCallHandler(
      channel,
      (call) async => <String>['', 'model-x'],
    );
    expect(await DeviceIdentityChannel().deviceNames(), <String>['model-x']);

    messenger.setMockMethodCallHandler(channel, (call) async => null);
    expect(await DeviceIdentityChannel().deviceNames(), isEmpty);
  });

  test('a missing native side is no names', () async {
    expect(await DeviceIdentityChannel().deviceNames(), isEmpty);
  });

  test('a native failure is no names', () async {
    messenger.setMockMethodCallHandler(
      channel,
      (call) async => throw PlatformException(code: 'failed'),
    );

    expect(await DeviceIdentityChannel().deviceNames(), isEmpty);
  });
}
