import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/voice/wake_word.dart';

/// Fake [KwsStream] that records fed frames and reports a canned keyword.
class FakeKwsStream implements KwsStream {
  FakeKwsStream();

  final List<Float32List> accepted = <Float32List>[];
  var freed = 0;

  @override
  void acceptWaveform(Float32List frame) {
    accepted.add(frame);
  }

  @override
  void free() {
    freed++;
  }
}

/// Fake [KwsSpotter] that drives a single stream through the
/// isReady→decode→getResult loop and reports [keyword] on the first decode.
///
/// Mirrors the real sherpa contract: [isReady] is true only while a chunk of
/// audio is buffered (set by [acceptWaveform]) and flips false after one
/// [decode] — so the engine's `while (isReady)` loop terminates.
class FakeKwsSpotter implements KwsSpotter {
  FakeKwsSpotter({this.keyword = 'WAKE_PHRASE'});

  final String keyword;
  FakeKwsStream? stream;
  var decodes = 0;
  var resets = 0;
  var freed = 0;
  var _ready = false;

  @override
  KwsStream createStream() => stream = FakeKwsStream();

  @override
  bool isReady(KwsStream stream) => _ready;

  @override
  void decode(KwsStream stream) {
    decodes++;
    _ready = false;
  }

  @override
  String getResult(KwsStream stream) => decodes == 1 ? keyword : '';

  @override
  void reset(KwsStream stream) {
    resets++;
  }

  @override
  void free() {
    freed++;
  }

  /// Marks a chunk of audio as buffered so the next [isReady] is true.
  void markReady() {
    _ready = true;
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('SherpaKwsWakeWord (frame-fed)', () {
    test('acceptFrame feeds the recognizer and a match fires onWake with the '
        'EN keyword index', () async {
      final spotter = FakeKwsSpotter();
      final sink = SherpaKwsWakeWord(spotter);
      final wakes = <int>[];
      await sink.start(wakes.add);

      final frame = Float32List(AppConfig.voiceFrameLength);
      spotter.markReady();
      await sink.acceptFrame(frame);

      expect(spotter.stream, isNotNull);
      expect(spotter.stream!.accepted, hasLength(1));
      expect(spotter.decodes, greaterThanOrEqualTo(1));
      expect(wakes, <int>[AppConfig.sherpaKwsKeywordIndex]);

      await sink.dispose();
    });

    test('a non-matching decode does not fire onWake', () async {
      final spotter = FakeKwsSpotter(keyword: '');
      final sink = SherpaKwsWakeWord(spotter);
      final wakes = <int>[];
      await sink.start(wakes.add);

      spotter.markReady();
      await sink.acceptFrame(Float32List(AppConfig.voiceFrameLength));

      expect(wakes, isEmpty);

      await sink.dispose();
    });

    test('acceptFrame before start() is a no-op (no stream)', () async {
      final spotter = FakeKwsSpotter();
      final sink = SherpaKwsWakeWord(spotter);
      final wakes = <int>[];

      await sink.acceptFrame(Float32List(AppConfig.voiceFrameLength));
      expect(wakes, isEmpty);
      expect(spotter.stream, isNull);

      await sink.dispose();
    });

    test('stop() frees the stream; dispose() frees the spotter', () async {
      final spotter = FakeKwsSpotter();
      final sink = SherpaKwsWakeWord(spotter);
      await sink.start((_) {});

      await sink.stop();
      expect(spotter.stream!.freed, 1);

      await sink.dispose();
      expect(spotter.freed, 1);
    });

    test('create() without bundled model assets converts the rootBundle '
        'FlutterError (an Error) to a typed WakeWordException — the startup '
        'guard (main.dart, `on Exception`) catches it and degrades to '
        'tap-to-talk (model setup in assets/models/README.md)', () {
      expect(
        () => SherpaKwsWakeWord.create(keywords: 'W EY1 K @WAKE_PHRASE'),
        throwsA(isA<WakeWordException>()),
      );
    });

    test('create() without a configured keyword line refuses to start', () {
      expect(
        () => SherpaKwsWakeWord.create(keywords: ''),
        throwsA(
          isA<WakeWordException>().having(
            (e) => e.message,
            'message',
            contains('SHERPA_KWS_KEYWORDS'),
          ),
        ),
      );
    });
  });
}
