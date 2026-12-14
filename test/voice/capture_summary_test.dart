import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/capture_summary.dart';
import 'package:rubato/voice/utterance_buffer.dart';

// Expected numbers are worked out by hand from the frames fed in: a frame of
// constant amplitude a has peak and rms a, and 20 * log10(a) dBFS is rounded.

Float32List frameOf(double amplitude) =>
    Float32List(512)..fillRange(0, 512, amplitude);

void main() {
  String line(
    CaptureSummary summary, {
    CaptureEndCause cause = CaptureEndCause.streamEnd,
    CaptureRouteLabel route = CaptureRouteLabel.sco,
  }) => summary.line(cause: cause, route: route);

  test('a capture that received nothing reports zero counts and the floor', () {
    expect(
      line(CaptureSummary()),
      'capture end cause=stream_end route=sco frames=0 speech_frames=0 '
      'first_speech=-1 last_speech=-1 max_silence_run=0 '
      'peak_dbfs=-100 rms_dbfs=-100 ms_cue_to_first_speech=-1',
    );
  });

  test('counts, speech positions, the longest silence after speech and '
      'levels', () {
    final summary = CaptureSummary();
    // Frame indices: 0-1 silence (leading, not counted as a run), 2-4 speech,
    // 5-8 silence (a run of 4), 9 speech, 10-11 silence (a run of 2).
    // Speech frames are 0.5 (-6 dBFS), the others 0.
    final verdicts = <bool>[
      false, false, true, true, true, false, false, false, false, true, //
      false, false,
    ];
    for (final speech in verdicts) {
      summary.add(frameOf(speech ? 0.5 : 0.0), isSpeech: speech);
    }

    // 4 speech frames of 12: rms = sqrt(4 * 0.25 / 12) = 0.2887 = -10.8 dBFS.
    expect(
      line(summary, cause: CaptureEndCause.dartCap),
      'capture end cause=dart_cap route=sco frames=12 speech_frames=4 '
      'first_speech=2 last_speech=9 max_silence_run=4 '
      'peak_dbfs=-6 rms_dbfs=-11 ms_cue_to_first_speech=-1',
    );
  });

  test('silence only: speech positions are -1 and the run counter stays 0', () {
    final summary = CaptureSummary();
    for (var i = 0; i < 5; i++) {
      summary.add(frameOf(0), isSpeech: false);
    }

    expect(
      line(summary, route: CaptureRouteLabel.builtIn),
      'capture end cause=stream_end route=built_in frames=5 speech_frames=0 '
      'first_speech=-1 last_speech=-1 max_silence_run=0 '
      'peak_dbfs=-100 rms_dbfs=-100 ms_cue_to_first_speech=-1',
    );
  });

  test('full scale is 0 dBFS and a level below the 16-bit floor is clamped', () {
    final loud = CaptureSummary()..add(frameOf(1.0), isSpeech: true);
    final faint = CaptureSummary()..add(frameOf(1e-7), isSpeech: false);

    expect(line(loud), contains('peak_dbfs=0 rms_dbfs=0'));
    expect(line(faint), contains('peak_dbfs=-100 rms_dbfs=-100'));
  });

  group('ms_cue_to_first_speech', () {
    // Frames of 32 ms; speech frame indices are 0-based.
    CaptureSummary fed({required int framesBeforeCue, required List<bool> after}) {
      final summary = CaptureSummary();
      for (var i = 0; i < framesBeforeCue; i++) {
        summary.add(frameOf(0), isSpeech: false);
      }
      summary.noteCue();
      for (final speech in after) {
        summary.add(frameOf(speech ? 0.5 : 0.0), isSpeech: speech);
      }
      return summary;
    }

    test('counts the frames from the cue to the first speech frame', () {
      // The cue came after 3 frames; frames 3-6 are silence, frame 7 is the
      // first speech: 4 frames = 128 ms after the cue.
      final summary = fed(
        framesBeforeCue: 3,
        after: [false, false, false, false, true, true],
      );

      expect(line(summary), contains(' first_speech=7 '));
      expect(line(summary), endsWith(' ms_cue_to_first_speech=128'));
    });

    test('is 0 when speech began no later than the cue', () {
      final summary = CaptureSummary()
        ..add(frameOf(0.5), isSpeech: true)
        ..add(frameOf(0.5), isSpeech: true)
        ..noteCue()
        ..add(frameOf(0.5), isSpeech: true);

      expect(line(summary), endsWith(' ms_cue_to_first_speech=0'));
    });

    test('is -1 without speech or without a cue, and only the first cue counts',
        () {
      final silent = fed(framesBeforeCue: 2, after: [false, false]);
      final uncued = CaptureSummary()..add(frameOf(0.5), isSpeech: true);
      final twice = fed(framesBeforeCue: 1, after: [false, true])
        ..noteCue();

      expect(line(silent), endsWith(' ms_cue_to_first_speech=-1'));
      expect(line(uncued), endsWith(' ms_cue_to_first_speech=-1'));
      // The second cue (after 3 frames) changes nothing: the first speech
      // frame 2 is 1 frame = 32 ms after the first cue.
      expect(line(twice), endsWith(' ms_cue_to_first_speech=32'));
    });
  });

  test('every cause and route has its closed token', () {
    expect(
      {for (final cause in CaptureEndCause.values) cause: cause.token},
      {
        CaptureEndCause.tail: 'tail',
        CaptureEndCause.discard: 'discard',
        CaptureEndCause.dartCap: 'dart_cap',
        CaptureEndCause.streamEnd: 'stream_end',
        CaptureEndCause.cancelled: 'cancelled',
        CaptureEndCause.error: 'error',
      },
    );
    expect(
      {for (final route in CaptureRouteLabel.values) route: route.token},
      {
        CaptureRouteLabel.sco: 'sco',
        CaptureRouteLabel.builtIn: 'built_in',
        CaptureRouteLabel.fallback: 'fallback',
      },
    );
  });

  test('the cause follows the buffer decision and what ended it', () {
    CaptureEndCause cause(UtteranceEndReason r, {required bool complete}) =>
        CaptureEndCause.of(r, complete: complete);

    expect(cause(UtteranceEndReason.tail, complete: true), CaptureEndCause.tail);
    expect(
      cause(UtteranceEndReason.tail, complete: false),
      CaptureEndCause.discard,
    );
    expect(
      cause(UtteranceEndReason.hardCap, complete: true),
      CaptureEndCause.dartCap,
    );
    expect(
      cause(UtteranceEndReason.hardCap, complete: false),
      CaptureEndCause.dartCap,
    );
    expect(
      cause(UtteranceEndReason.streamEnd, complete: true),
      CaptureEndCause.streamEnd,
    );
    expect(
      cause(UtteranceEndReason.streamEnd, complete: false),
      CaptureEndCause.streamEnd,
    );
  });
}
