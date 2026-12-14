import 'dart:convert';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/voice/openwakeword.dart';
import 'package:rubato/voice/personal_wake_word.dart';
import 'package:rubato/voice/wake_word.dart';

import '../fixtures/personal_wake_word_fixture.dart';
import '../helpers/captured_debug_print.dart';

const String fixturePersonalWakeWordManifestAsset =
    'assets/models/personal/test-fixtures/manifest.json';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test(
    'forwards an opaque personal manifest and shared admission bound',
    () async {
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      Map<Object?, Object?>? initialization;
      messenger.setMockStreamHandler(
        const EventChannel(OpenWakeWordDetector.eventChannelName),
        MockStreamHandler.inline(onListen: (_, _) {}, onCancel: (_) {}),
      );
      messenger.setMockMethodCallHandler(
        const MethodChannel(OpenWakeWordDetector.channelName),
        (call) async {
          if (call.method == 'initialize') {
            initialization = Map<Object?, Object?>.from(call.arguments as Map);
          }
          return null;
        },
      );

      final engine = await PersonalWakeWordEngine.fromAsset(
        fixturePersonalWakeWordManifestAsset,
        assetLoader: (_) async => jsonEncode(personalWakeWordFixture),
      );
      try {
        await engine.start((_) {});
        final forwarded = initialization;
        expect(forwarded, isNotNull);
        expect(forwarded!.keys, containsAll(personalWakeWordFixture.keys));
        expect(
          forwarded['opaqueMarker'],
          personalWakeWordFixture['opaqueMarker'],
        );
        expect(
          forwarded[AppConfig.openWakeWordMaxPendingAdmissionsField],
          AppConfig.openWakeWordMaxPendingAdmissions,
        );
      } finally {
        await engine.dispose();
        messenger.setMockStreamHandler(
          const EventChannel(OpenWakeWordDetector.eventChannelName),
          null,
        );
        messenger.setMockMethodCallHandler(
          const MethodChannel(OpenWakeWordDetector.channelName),
          null,
        );
      }
    },
  );

  // Native loads the models on `initialize`: a refused load is not reported,
  // and a later start reuses the loaded model.
  test('logs the model version once, when the model has loaded', () async {
    final messenger =
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
    var refuseModelLoad = true;
    messenger.setMockStreamHandler(
      const EventChannel(OpenWakeWordDetector.eventChannelName),
      MockStreamHandler.inline(onListen: (_, _) {}, onCancel: (_) {}),
    );
    messenger.setMockMethodCallHandler(
      const MethodChannel(OpenWakeWordDetector.channelName),
      (call) async {
        if (call.method == 'initialize' && refuseModelLoad) {
          throw PlatformException(code: 'OWW_MODEL_LOAD', message: 'refused');
        }
        return null;
      },
    );
    addTearDown(() {
      messenger.setMockStreamHandler(
        const EventChannel(OpenWakeWordDetector.eventChannelName),
        null,
      );
      messenger.setMockMethodCallHandler(
        const MethodChannel(OpenWakeWordDetector.channelName),
        null,
      );
    });
    final lines = captureDebugPrint();
    final engine = await PersonalWakeWordEngine.fromAsset(
      fixturePersonalWakeWordManifestAsset,
      assetLoader: (_) async => jsonEncode(personalWakeWordFixture),
    );
    addTearDown(engine.dispose);

    await expectLater(
      engine.start((_) {}),
      throwsA(isA<OpenWakeWordException>()),
    );
    expect(lines, isEmpty);

    refuseModelLoad = false;
    await engine.start((_) {});
    await engine.stop();
    await engine.start((_) {});

    expect(lines, <String>[
      '[voice] personal wake-word model loaded: version=1.4.2',
    ]);
  });

  // Native refuses a wake start that the microphone-route lifecycle does not
  // admit (code from the native channel contract). It is a refusal to retry,
  // not a capture failure: no terminal event may reach the controller.
  for (final scenario in <(String, bool)>[
    ('OWW_WAKE_NOT_ADMITTED', true),
    ('OWW_CAPTURE', false),
  ]) {
    test('start refused with ${scenario.$1} '
        '${scenario.$2 ? 'is a retriable refusal' : 'stays a failure'}', () async {
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      messenger.setMockStreamHandler(
        const EventChannel(OpenWakeWordDetector.eventChannelName),
        MockStreamHandler.inline(onListen: (_, _) {}, onCancel: (_) {}),
      );
      messenger.setMockMethodCallHandler(
        const MethodChannel(OpenWakeWordDetector.channelName),
        (call) async {
          if (call.method == 'startCapture') {
            throw PlatformException(code: scenario.$1, message: 'refused');
          }
          return null;
        },
      );
      final engine = await PersonalWakeWordEngine.fromAsset(
        fixturePersonalWakeWordManifestAsset,
        assetLoader: (_) async => jsonEncode(personalWakeWordFixture),
      );
      final terminations = <WakeCaptureTermination>[];
      engine.setCaptureTerminationHandler(terminations.add);
      try {
        await expectLater(
          engine.start((_) {}),
          throwsA(
            scenario.$2
                ? isA<WakeStartNotAdmittedException>()
                : isA<OpenWakeWordException>(),
          ),
        );
        await Future<void>.delayed(Duration.zero);
        // Only a capture failure is a terminal event; a refusal opened nothing.
        expect(terminations, scenario.$2 ? isEmpty : hasLength(1));
      } finally {
        await engine.dispose();
        messenger.setMockStreamHandler(
          const EventChannel(OpenWakeWordDetector.eventChannelName),
          null,
        );
        messenger.setMockMethodCallHandler(
          const MethodChannel(OpenWakeWordDetector.channelName),
          null,
        );
      }
    });
  }
}
