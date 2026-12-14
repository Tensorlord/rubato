import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/utterance_buffer.dart';

/// Frame = 32 ms (512 samples @ 16 kHz).
Float32List frame() => Float32List(frameLength);

const frameLength = 512; // 512 samples @ 16 kHz = 32 ms

void main() {
  // 32 ms frames; tail 500 ms ≈ 15.6 → 16 frames; min 200 ms = 6.25 → 7
  // frames; cap 10 s = 312.5 → 313 frames.
  UtteranceBuffer makeBuffer() => UtteranceBuffer();

  group('UtteranceBuffer', () {
    test('ends after 500 ms trailing silence, speech content returned', () {
      final buffer = makeBuffer();
      // 20 speech frames (640 ms) then 16 silence frames (512 ms).
      for (var i = 0; i < 20; i++) {
        expect(buffer.addFrame(frame(), isSpeech: true),
            isA<UtteranceOngoing>());
      }
      for (var i = 0; i < 15; i++) {
        expect(buffer.addFrame(frame(), isSpeech: false),
            isA<UtteranceOngoing>());
      }
      final result = buffer.addFrame(frame(), isSpeech: false);
      expect(result, isA<UtteranceComplete>());
      final complete = result as UtteranceComplete;
      // Trailing silence trimmed: exactly the 20 speech frames ship.
      expect(complete.samples.length, 20 * frameLength);
      expect(complete.speechDuration, const Duration(milliseconds: 640));
    });

    test('interleaved silence inside the utterance does not end it', () {
      final buffer = makeBuffer();
      for (var i = 0; i < 10; i++) {
        buffer.addFrame(frame(), isSpeech: true);
      }
      // 10 silence frames (320 ms) — under the 500 ms tail.
      for (var i = 0; i < 10; i++) {
        expect(buffer.addFrame(frame(), isSpeech: false),
            isA<UtteranceOngoing>());
      }
      for (var i = 0; i < 10; i++) {
        buffer.addFrame(frame(), isSpeech: true);
      }
      for (var i = 0; i < 15; i++) {
        buffer.addFrame(frame(), isSpeech: false);
      }
      final result = buffer.addFrame(frame(), isSpeech: false);
      expect(result, isA<UtteranceComplete>());
      expect((result as UtteranceComplete).speechDuration,
          const Duration(milliseconds: 640));
    });

    test('burst shorter than 200 ms of speech is discarded', () {
      final buffer = makeBuffer();
      // 6 speech frames (192 ms) then silence to the tail.
      for (var i = 0; i < 6; i++) {
        buffer.addFrame(frame(), isSpeech: true);
      }
      UtteranceFrameResult? result;
      for (var i = 0; i < 16; i++) {
        result = buffer.addFrame(frame(), isSpeech: false);
      }
      expect(result, isA<UtteranceDiscarded>());
      expect(buffer.capturing, isFalse);
    });

    test('hard cap at 10 s forces completion', () {
      final buffer = makeBuffer();
      // Continuous speech: no trailing silence ever accumulates.
      UtteranceFrameResult? result;
      var frames = 0;
      while (result is! UtteranceComplete && frames < 400) {
        result = buffer.addFrame(frame(), isSpeech: true);
        frames++;
      }
      expect(result, isA<UtteranceComplete>());
      // 313 frames × 32 ms = 10016 ms ≥ 10 s cap.
      expect(frames, 313);
      expect((result as UtteranceComplete).speechDuration,
          const Duration(milliseconds: 10016));
    });

    test('hard cap with too little speech is discarded', () {
      final buffer = makeBuffer();
      // 5 speech frames then pure silence until the cap.
      for (var i = 0; i < 5; i++) {
        buffer.addFrame(frame(), isSpeech: true);
      }
      // Silence to the tail (16 frames) discards first…
      UtteranceFrameResult? result;
      for (var i = 0; i < 16; i++) {
        result = buffer.addFrame(frame(), isSpeech: false);
      }
      expect(result, isA<UtteranceDiscarded>());
    });

    test('silence-only stream never completes before the cap', () {
      final buffer = makeBuffer();
      UtteranceFrameResult? result;
      for (var i = 0; i < 312; i++) {
        result = buffer.addFrame(frame(), isSpeech: false);
        expect(result, isA<UtteranceOngoing>());
      }
      result = buffer.addFrame(frame(), isSpeech: false);
      // Zero speech at the cap → discarded, not emitted.
      expect(result, isA<UtteranceDiscarded>());
    });

    test('buffer resets after completion and can capture again', () {
      final buffer = makeBuffer();
      for (var i = 0; i < 12; i++) {
        buffer.addFrame(frame(), isSpeech: true);
      }
      for (var i = 0; i < 16; i++) {
        buffer.addFrame(frame(), isSpeech: false);
      }
      expect(buffer.capturing, isFalse);
      expect(buffer.addFrame(frame(), isSpeech: true),
          isA<UtteranceOngoing>());
      expect(buffer.capturing, isTrue);
    });
  });

  group('UtteranceBuffer.finish (the stream ends before any rule fired)', () {
    UtteranceBuffer fed({required int speech, int silence = 0}) {
      final buffer = makeBuffer();
      for (var i = 0; i < speech; i++) {
        expect(buffer.addFrame(frame(), isSpeech: true),
            isA<UtteranceOngoing>());
      }
      for (var i = 0; i < silence; i++) {
        expect(buffer.addFrame(frame(), isSpeech: false),
            isA<UtteranceOngoing>());
      }
      return buffer;
    }

    test('enough speech completes the utterance with the speech frames only',
        () {
      // 20 speech frames (640 ms) then 5 silence frames (160 ms, under the tail).
      final result = fed(speech: 20, silence: 5).finish();

      expect(result, isA<UtteranceComplete>());
      final complete = result as UtteranceComplete;
      expect(complete.samples.length, 20 * frameLength);
      expect(complete.speechDuration, const Duration(milliseconds: 640));
      expect(complete.reason, UtteranceEndReason.streamEnd);
    });

    test('7 speech frames (224 ms), the first count over the 200 ms minimum, '
        'complete', () {
      expect(fed(speech: 7).finish(), isA<UtteranceComplete>());
    });

    test('6 speech frames (192 ms) are below the minimum and are discarded',
        () {
      final result = fed(speech: 6).finish();

      expect(result, isA<UtteranceDiscarded>());
      expect((result as UtteranceDiscarded).reason,
          UtteranceEndReason.streamEnd);
    });

    test('5 speech frames are discarded', () {
      expect(fed(speech: 5).finish(), isA<UtteranceDiscarded>());
    });

    test('a stream with no speech at all is discarded', () {
      expect(fed(speech: 0, silence: 100).finish(), isA<UtteranceDiscarded>());
      expect(makeBuffer().finish(), isA<UtteranceDiscarded>());
    });

    test('the buffer is empty after finish and can capture again', () {
      final buffer = fed(speech: 20);

      buffer.finish();

      expect(buffer.capturing, isFalse);
      expect(buffer.addFrame(frame(), isSpeech: true),
          isA<UtteranceOngoing>());
    });
  });

  group('UtteranceBuffer end reasons', () {
    test('trailing silence completes with reason tail', () {
      final buffer = makeBuffer();
      for (var i = 0; i < 20; i++) {
        buffer.addFrame(frame(), isSpeech: true);
      }
      UtteranceFrameResult? result;
      for (var i = 0; i < 16; i++) {
        result = buffer.addFrame(frame(), isSpeech: false);
      }

      expect((result as UtteranceComplete).reason, UtteranceEndReason.tail);
    });

    test('the 10 s cap completes with reason hardCap', () {
      final buffer = makeBuffer();
      UtteranceFrameResult? result;
      for (var i = 0; i < 313; i++) {
        result = buffer.addFrame(frame(), isSpeech: true);
      }

      expect((result as UtteranceComplete).reason, UtteranceEndReason.hardCap);
    });

    test('a short burst followed by the tail is discarded with reason tail',
        () {
      final buffer = makeBuffer();
      for (var i = 0; i < 5; i++) {
        buffer.addFrame(frame(), isSpeech: true);
      }
      UtteranceFrameResult? result;
      for (var i = 0; i < 16; i++) {
        result = buffer.addFrame(frame(), isSpeech: false);
      }

      expect((result as UtteranceDiscarded).reason, UtteranceEndReason.tail);
    });
  });
}
