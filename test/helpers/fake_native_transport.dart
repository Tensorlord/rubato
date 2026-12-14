import 'dart:async';
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/android_pcm_stream.dart';

/// Native side of the PCM transport: credits are reserved per batch,
/// only an acknowledgement of the exact reservation returns one, and a batch
/// without a credit ends the capture with a discontinuity.
class FakeNativeTransport {
  FakeNativeTransport({this.credits = 8});

  final int credits;
  final messenger =
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
  final opens = <Map<Object?, Object?>>[];
  final acknowledged = <(String, int, int)>[];
  final cancels = <int>[];
  final finished = <Object?>[];
  final outstanding = <(String, int, int)>{};
  MockStreamHandlerEventSink? sink;
  var nextGeneration = 1;
  var nextSequence = <(String, int), int>{};
  Map<String, Object?>? openReply;
  var released = true;
  Completer<void>? holdOpen;

  /// A reader of an earlier capture still runs: native's idle gate ends an
  /// explicit command start as `microphone_owner` and opens nothing.
  var readerRunning = false;

  /// Answer of the `routing` query: whether native routes command captures.
  bool routingInUse = false;
  final routingQueries = <Map<Object?, Object?>>[];

  static const batchSamples = 1280;

  void install() {
    messenger.setMockMethodCallHandler(
      const MethodChannel(AndroidPcmTransport.channelName),
      (call) async {
        switch (call.method) {
          case 'routing':
            routingQueries.add(
              Map<Object?, Object?>.from(call.arguments as Map),
            );
            return {'inUse': routingInUse};
          case 'open':
            opens.add(Map<Object?, Object?>.from(call.arguments as Map));
            await holdOpen?.future;
            if (readerRunning &&
                (call.arguments as Map)['purpose'] == 'command') {
              return {'status': 'unavailable', 'reason': 'microphone_owner'};
            }
            return openReply ?? startedReply(call.arguments as Map);
          case 'acknowledge':
            final args = call.arguments as Map;
            final id = (
              args['purpose']! as String,
              args['generation']! as int,
              args['sequence']! as int,
            );
            acknowledged.add(id);
            outstanding.remove(id);
            return null;
          case 'cancel':
            cancels.add((call.arguments as Map)['generation']! as int);
            return {'released': released};
          case 'commandFinished':
            finished.add((call.arguments as Map)['wakeWanted']);
            return null;
        }
        return null;
      },
    );
    messenger.setMockStreamHandler(
      const EventChannel(AndroidPcmTransport.eventChannelName),
      MockStreamHandler.inline(
        onListen: (_, events) => sink = events,
        onCancel: (_) => sink = null,
      ),
    );
  }

  void uninstall() {
    messenger.setMockMethodCallHandler(
      const MethodChannel(AndroidPcmTransport.channelName),
      null,
    );
    messenger.setMockStreamHandler(
      const EventChannel(AndroidPcmTransport.eventChannelName),
      null,
    );
  }

  Map<String, Object?> startedReply(
    Map arguments, {
    String route = 'bluetooth_sco',
  }) {
    final purpose = arguments['purpose'] as String;
    return {
      'status': 'started',
      'schemaVersion': 1,
      'purpose': purpose,
      'generation': nextGeneration++,
      'route': purpose == 'wake' ? 'built_in' : route,
      'phoneFallback': false,
      'inputVerified': true,
      'batchSamples': batchSamples,
      'maxOutstandingCredits': credits,
    };
  }

  /// A batch of consecutive sample values starting at [first]; it takes a credit.
  void batch(
    int generation, {
    String purpose = 'command',
    int first = 0,
    int samples = batchSamples,
    int? sequence,
  }) {
    final key = (purpose, generation);
    final number = sequence ?? (nextSequence[key] ?? 0);
    nextSequence[key] = number + 1;
    if (outstanding.length >= credits) {
      sink!.success({
        'type': 'discontinuity',
        'schemaVersion': 1,
        'purpose': purpose,
        'generation': generation,
        'reason': 'no_credit',
      });
      return;
    }
    outstanding.add((purpose, generation, number));
    final pcm = ByteData(samples * 2);
    for (var i = 0; i < samples; i++) {
      pcm.setInt16(i * 2, first + i, Endian.little);
    }
    sink!.success({
      'type': 'batch',
      'schemaVersion': 1,
      'purpose': purpose,
      'generation': generation,
      'sequence': number,
      'route': 'bluetooth_sco',
      'phoneFallback': false,
      'inputVerified': true,
      'captureStartUs': 1000000 + first * 1000000 ~/ 16000,
      'samples': samples,
      'pcm': pcm.buffer.asUint8List(),
    });
  }

  void send(Map<String, Object?> event) => sink!.success(event);

  void end(
    int generation, {
    String purpose = 'command',
    String reason = 'captured',
  }) => send({
    'type': 'end',
    'schemaVersion': 1,
    'purpose': purpose,
    'generation': generation,
    'reason': reason,
  });

  Iterable<int> acksFor(int generation, {String purpose = 'command'}) =>
      acknowledged
          .where((id) => id.$1 == purpose && id.$2 == generation)
          .map((id) => id.$3);
}
