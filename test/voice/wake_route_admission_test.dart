import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/android_pcm_stream.dart';
import 'package:rubato/voice/voice_service_channel.dart';
import 'package:rubato/voice/wake_route_admission.dart';

class _ServiceChannel extends VoiceServiceChannel {
  final controller = StreamController<VoiceServiceEvent>.broadcast(sync: true);

  @override
  Stream<VoiceServiceEvent> get events => controller.stream;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test(
    'offers require the current engine and command completion carries intent',
    () async {
      final channel = _ServiceChannel();
      const method = MethodChannel('rubato/command_pcm');
      final calls = <MethodCall>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(method, (call) async {
            calls.add(call);
            return null;
          });
      addTearDown(() async {
        await channel.controller.close();
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(method, null);
      });

      int? generation;
      final admission = AndroidWakeRouteAdmission(
        serviceChannel: channel,
        transport: AndroidPcmTransport(),
        engineGeneration: () => generation,
      );
      final offers = <WakeRouteOffer>[];
      final subscription = admission.offers.listen(offers.add);
      addTearDown(subscription.cancel);
      const current = 7;
      channel.controller.add(
        VoiceServiceEvent.wakeRearmAllowed(engineGeneration: current),
      );
      generation = current;
      channel.controller.add(
        VoiceServiceEvent.wakeRearmAllowed(engineGeneration: 6),
      );
      channel.controller.add(
        VoiceServiceEvent.wakeRearmAllowed(engineGeneration: current),
      );
      expect(offers.length, 1);

      await admission.commandFinished(wakeWanted: true);
      expect(calls.single.method, 'commandFinished');
      expect((calls.single.arguments as Map)['wakeWanted'], true);
    },
  );

  test('foreign-holder edges are reported only for the current engine, with '
      'their held flag', () async {
    final channel = _ServiceChannel();
    addTearDown(channel.controller.close);
    int? generation;
    final admission = AndroidWakeRouteAdmission(
      serviceChannel: channel,
      transport: AndroidPcmTransport(),
      engineGeneration: () => generation,
    );
    final edges = <bool>[];
    final subscription = admission.foreignHolderChanges.listen(edges.add);
    addTearDown(subscription.cancel);
    const current = 7;

    // No engine generation is known yet: no edge counts.
    channel.controller.add(
      const VoiceServiceEvent.foreignHolderChanged(
        held: true,
        engineGeneration: current,
      ),
    );
    generation = current;
    // An old engine's edge, an edge without generation, and another event of
    // the current engine are all ignored.
    channel.controller.add(
      const VoiceServiceEvent.foreignHolderChanged(
        held: true,
        engineGeneration: current - 1,
      ),
    );
    channel.controller.add(
      const VoiceServiceEvent.foreignHolderChanged(held: true),
    );
    channel.controller.add(
      const VoiceServiceEvent.wakeRearmAllowed(engineGeneration: current),
    );
    expect(edges, isEmpty);

    channel.controller.add(
      const VoiceServiceEvent.foreignHolderChanged(
        held: true,
        engineGeneration: current,
      ),
    );
    channel.controller.add(
      const VoiceServiceEvent.foreignHolderChanged(
        held: false,
        engineGeneration: current,
      ),
    );
    expect(edges, [true, false]);
  });
}
