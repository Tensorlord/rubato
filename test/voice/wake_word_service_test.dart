import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/voice/voice_service_channel.dart';
import 'package:rubato/voice/wake_word.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('wake-word seam', () {
    test('sensitivity range constants bound the Settings slider value', () {
      // The plumbed path: Settings slider (0..1) → AppSettingsController.
      // Pin the range contract the UI slider enforces.
      expect(AppConfig.wakeSensitivityMin, 0.0);
      expect(AppConfig.wakeSensitivityMax, 1.0);
      expect(AppConfig.wakeSensitivityDefault,
          inInclusiveRange(0.0, 1.0));
    });
  });

  group('VoiceServiceChannel (FGS control)', () {
    test('start/stop fail open without the Android side', () async {
      final channel = VoiceServiceChannel();
      expect(await channel.startService(), isFalse);
      await channel.stopService(); // must not throw
    });
  });

  group('sherpa KWS wake word (English-only)', () {
    test('fires the EN keyword index on a frame-fed match', () async {
      // English-only wake word: the frame-fed SherpaKws sink fires index 1
      // (the EN wake phrase) on a match. There is no second provider to
      // coexist with; this proves the single sherpa engine's contract.
      final spotter = _FakeKwsSpotter();
      final sherpaSink = SherpaKwsWakeWord(spotter);
      final wakes = <int>[];
      await sherpaSink.start(wakes.add);

      final frame = Float32List(AppConfig.voiceFrameLength);
      spotter.markReady();
      await sherpaSink.acceptFrame(frame);

      expect(wakes, <int>[AppConfig.sherpaKwsKeywordIndex]);

      await sherpaSink.dispose();
    });
  });
}

class _FakeKwsStream implements KwsStream {
  @override
  void acceptWaveform(Float32List frame) {}

  @override
  void free() {}
}

class _FakeKwsSpotter implements KwsSpotter {
  var _decodes = 0;
  var _ready = false;

  @override
  KwsStream createStream() => _FakeKwsStream();

  @override
  bool isReady(KwsStream stream) => _ready;

  @override
  void decode(KwsStream stream) {
    _decodes++;
    _ready = false;
  }

  @override
  String getResult(KwsStream stream) => _decodes == 1 ? 'WAKE_PHRASE' : '';

  @override
  void reset(KwsStream stream) {}

  @override
  void free() {}

  void markReady() {
    _ready = true;
  }
}
