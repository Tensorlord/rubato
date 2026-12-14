import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:path/path.dart' as p;

import '../core/config.dart';
import 'wav_pcm16.dart';

/// Saves a captured utterance, exactly as the speech engine receives it, with
/// a JSON sidecar, into a directory under app private storage.
///
/// This is a measurement aid: the recordings are the user's own voice, they
/// stay in private storage and leave the phone only by `adb`. The composition builds a
/// recorder only in a debug build, and [VoiceController] calls it only behind
/// `kDebugMode`, so a release build contains no recording path.
///
/// Recording is best effort: [record] never throws and never changes the run.
class UtteranceRecorder {
  UtteranceRecorder({
    required this.storageRoot,
    required this.enabled,
    required this.backend,
    this.clock = DateTime.now,
  });

  /// Folder under the storage root; pull it from the device with `adb pull`.
  static const String directoryName = 'utterance_recordings';

  /// Sidecar schema version, a field inside the file (not in the name).
  static const int sidecarVersion = 1;

  /// App private storage root (the application support directory).
  final Future<Directory> Function() storageRoot;

  /// The Settings switch, read at each utterance.
  final bool Function() enabled;

  /// The selected speech backend's stored name, read at each utterance.
  final String Function() backend;

  final DateTime Function() clock;

  /// Writes `<stamp>.wav` and `<stamp>.json` for [samples] when the switch is
  /// on. The sidecar is written last, so a sidecar always has its audio.
  Future<void> record(Float32List samples) async {
    if (!enabled() || samples.isEmpty) return;
    try {
      final recordedAt = clock().toUtc();
      final root = await storageRoot();
      final directory = Directory(p.join(root.path, directoryName));
      await directory.create(recursive: true);
      final stem = _stem(recordedAt);
      await File(
        p.join(directory.path, '$stem.wav'),
      ).writeAsBytes(encodeWavPcm16(samples), flush: true);
      final sidecar = <String, Object?>{
        'version': sidecarVersion,
        'recorded_at': recordedAt.toIso8601String(),
        'duration_ms': samples.length * 1000 ~/ AppConfig.voiceSampleRate,
        'sample_count': samples.length,
        'sample_rate': AppConfig.voiceSampleRate,
        'backend': backend(),
      };
      await File(
        p.join(directory.path, '$stem.json'),
      ).writeAsString(jsonEncode(sidecar), flush: true);
    } on Exception catch (e) {
      // Never the audio or its content, only that the write failed.
      debugPrint('[voice] debug utterance recording failed: ${e.runtimeType}');
    }
  }

  /// `20250101T120000000Z`: sortable, unique per utterance, no separators the
  /// shell would need to quote.
  static String _stem(DateTime utc) {
    String two(int v) => v.toString().padLeft(2, '0');
    final ms = utc.millisecond.toString().padLeft(3, '0');
    return '${utc.year.toString().padLeft(4, '0')}${two(utc.month)}'
        '${two(utc.day)}T${two(utc.hour)}${two(utc.minute)}'
        '${two(utc.second)}${ms}Z';
  }
}
