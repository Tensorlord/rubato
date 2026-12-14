// The Dart end of the native voice-service channel: payloads the Kotlin side
// sends become typed events, and a start names the Stop generation native
// reported (native refuses a start without it).
import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/voice_service_channel.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  const name = 'rubato/voice_service';
  const codec = StandardMethodCodec();
  final messenger =
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;

  Future<void> nativeCalls(String method, Object? arguments) {
    final reply = Completer<void>();
    messenger.handlePlatformMessage(
      name,
      codec.encodeMethodCall(MethodCall(method, arguments)),
      (_) => reply.complete(),
    );
    return reply.future;
  }

  tearDown(() {
    messenger.setMockMethodCallHandler(const MethodChannel(name), null);
  });

  test('routeSettled carries the capture and engine generations', () async {
    final channel = VoiceServiceChannel();
    final events = <VoiceServiceEvent>[];
    final subscription = channel.events.listen(events.add);
    addTearDown(subscription.cancel);

    await nativeCalls('routeSettled', {
      'captureGeneration': 41,
      'released': false,
      'engineGeneration': 3,
    });

    expect(events, hasLength(1));
    expect(events.single.type, VoiceServiceEventType.routeSettled);
    expect(events.single.captureGeneration, 41);
    expect(events.single.routeReleased, isFalse);
    expect(events.single.engineGeneration, 3);
  });

  test('wakeRearmAllowed becomes a typed offer event', () async {
    final channel = VoiceServiceChannel();
    final events = <VoiceServiceEvent>[];
    final subscription = channel.events.listen(events.add);
    addTearDown(subscription.cancel);

    await nativeCalls('wakeRearmAllowed', {'engineGeneration': 3});

    expect(events, hasLength(1));
    expect(events.single.type, VoiceServiceEventType.wakeRearmAllowed);
    expect(events.single.engineGeneration, 3);
  });

  for (final held in [true, false]) {
    test('foreignHolderChanged held=$held becomes a typed edge with the engine '
        'generation', () async {
      final channel = VoiceServiceChannel();
      final events = <VoiceServiceEvent>[];
      final subscription = channel.events.listen(events.add);
      addTearDown(subscription.cancel);

      // The payload native sends: the edge and the engine generation.
      await nativeCalls('foreignHolderChanged', {
        'held': held,
        'engineGeneration': 3,
      });

      expect(events, hasLength(1));
      expect(events.single.type, VoiceServiceEventType.foreignHolderChanged);
      expect(events.single.foreignHolderHeld, held);
      expect(events.single.engineGeneration, 3);
    });
  }

  test('a foreignHolderChanged without a held flag is not a hold', () async {
    final channel = VoiceServiceChannel();
    final events = <VoiceServiceEvent>[];
    final subscription = channel.events.listen(events.add);
    addTearDown(subscription.cancel);

    await nativeCalls('foreignHolderChanged', {'engineGeneration': 3});

    expect(events.single.foreignHolderHeld, isFalse);
  });

  test('a routeSettled without a capture generation is not an event', () async {
    final channel = VoiceServiceChannel();
    final events = <VoiceServiceEvent>[];
    final subscription = channel.events.listen(events.add);
    addTearDown(subscription.cancel);

    await nativeCalls('routeSettled', {'released': true});

    expect(events, isEmpty);
  });

  test('a start names the Stop generation native reported', () async {
    final calls = <MethodCall>[];
    messenger.setMockMethodCallHandler(const MethodChannel(name), (call) async {
      calls.add(call);
      return switch (call.method) {
        'initialState' => {'stopGeneration': 3},
        'start' => true,
        _ => null,
      };
    });

    final started = await VoiceServiceChannel().startService();

    expect(started, isTrue);
    final start = calls.singleWhere((call) => call.method == 'start');
    expect((start.arguments as Map)['stopGeneration'], 3);
  });
}
