

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/trackwatch/media_session_channel.dart';
import 'package:rubato/trackwatch/track_event.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late MediaSessionChannel channel;
  MockStreamHandlerEventSink? sink;

  setUp(() {
    channel = MediaSessionChannel();
    final messenger =
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
    messenger.setMockStreamHandler(
      const EventChannel(MediaSessionChannel.eventChannelName),
      MockStreamHandler.inline(
        onListen: (arguments, events) {
          sink = events;
        },
        onCancel: (arguments) {
          sink = null;
        },
      ),
    );
    messenger.setMockMethodCallHandler(
      const MethodChannel(MediaSessionChannel.methodChannelName),
      (call) async {
        if (call.method == 'notificationAccessGranted') return true;
        return null;
      },
    );
  });

  test('mediaEvents decodes typed events from the wire', () async {
    final events = <TrackEvent>[];
    channel.mediaEvents.listen(events.add);
    await pumpEventQueue();

    sink!.success({
      'type': 'metadataChanged',
      'title': 'Song A',
      'artist': 'Artist A',
      'durationMs': 200000,
      'positionMs': 1000,
      'state': 'playing',
    });
    await pumpEventQueue();

    expect(events.single.title, 'Song A');
    expect(events.single.artist, 'Artist A');
    expect(events.single.durationMs, 200000);
    expect(events.single.positionMs, 1000);
    expect(events.single.state, PlaybackState.playing);
    expect(events.single.sessionGone, isFalse);
  });

  test('sessionGone wire event decodes', () async {
    final events = <TrackEvent>[];
    channel.mediaEvents.listen(events.add);
    await pumpEventQueue();

    sink!.success({'type': 'sessionGone'});
    await pumpEventQueue();

    expect(events.single.sessionGone, isTrue);
  });

  test('unmapped state maps to PlaybackState.unknown', () async {
    final events = <TrackEvent>[];
    channel.mediaEvents.listen(events.add);
    await pumpEventQueue();

    sink!.success({'type': 'playbackStateChanged', 'state': 'weird'});
    await pumpEventQueue();

    expect(events.single.state, PlaybackState.unknown);
  });

  test('pushStatus wire events are split off the media stream', () async {
    final media = <TrackEvent>[];
    final statuses = <PushStatus>[];
    channel.mediaEvents.listen(media.add);
    channel.pushStatus.listen(statuses.add);
    await pumpEventQueue();

    sink!.success({'type': 'pushStatus', 'accessGranted': true, 'tokenObserved': false});
    await pumpEventQueue();

    expect(statuses.single.accessGranted, isTrue);
    expect(statuses.single.tokenObserved, isFalse);
    expect(statuses.single.active, isFalse);
    expect(media, isEmpty);

    sink!.success({'type': 'pushStatus', 'accessGranted': true, 'tokenObserved': true});
    await pumpEventQueue();

    expect(statuses.last.active, isTrue);
  });

  test('checkNotificationAccess returns the platform answer', () async {
    expect(await channel.checkNotificationAccess(), isTrue);
  });

  test('checkNotificationAccess surfaces a real denial', () async {
    final messenger =
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
    messenger.setMockMethodCallHandler(
      const MethodChannel(MediaSessionChannel.methodChannelName),
      (call) async {
        if (call.method == 'notificationAccessGranted') return false;
        return null;
      },
    );
    expect(await channel.checkNotificationAccess(), isFalse);
  });

  test('checkNotificationAccess fails open on null and on errors', () async {
    final messenger =
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
    messenger.setMockMethodCallHandler(
      const MethodChannel(MediaSessionChannel.methodChannelName),
      (call) async => null,
    );
    expect(await channel.checkNotificationAccess(), isTrue);

    messenger.setMockMethodCallHandler(
      const MethodChannel(MediaSessionChannel.methodChannelName),
      (call) async => throw PlatformException(code: 'missing'),
    );
    expect(await channel.checkNotificationAccess(), isTrue);
  });
}
