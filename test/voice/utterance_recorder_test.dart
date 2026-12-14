import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/utterance_recorder.dart';

void main() {
  late Directory root;

  setUp(() {
    root = Directory.systemTemp.createTempSync('utterance_recorder_test_');
  });
  tearDown(() => root.deleteSync(recursive: true));

  UtteranceRecorder recorder({
    bool enabled = true,
    String backend = 'groq',
    DateTime? at,
  }) => UtteranceRecorder(
    storageRoot: () async => root,
    enabled: () => enabled,
    backend: () => backend,
    clock: () => at ?? DateTime.utc(2026, 11, 19, 10, 15, 2, 123),
  );

  Directory recordings() =>
      Directory('${root.path}/${UtteranceRecorder.directoryName}');

  /// 0, half scale, minus half scale, full scale, minus full scale, and a
  /// sample beyond full scale (the PCM16 contract clamps it).
  Float32List knownSamples() =>
      Float32List.fromList(<double>[0, 0.5, -0.5, 1, -1, 2]);

  test('a known buffer becomes a PCM16 16 kHz mono WAV with the same values',
      () async {
    await recorder().record(knownSamples());

    final wav = File('${recordings().path}/20261119T101502123Z.wav')
        .readAsBytesSync();
    final data = ByteData.sublistView(wav);
    String ascii(int offset, int length) =>
        String.fromCharCodes(wav.sublist(offset, offset + length));

    expect(ascii(0, 4), 'RIFF');
    expect(data.getUint32(4, Endian.little), wav.length - 8);
    expect(ascii(8, 8), 'WAVEfmt ');
    expect(data.getUint16(20, Endian.little), 1, reason: 'PCM');
    expect(data.getUint16(22, Endian.little), 1, reason: 'mono');
    expect(data.getUint32(24, Endian.little), 16000);
    expect(data.getUint16(34, Endian.little), 16, reason: 'bits per sample');
    expect(ascii(36, 4), 'data');
    expect(data.getUint32(40, Endian.little), 12);
    expect(wav.length, 44 + 12);
    expect(
      <int>[
        for (var i = 0; i < 6; i++) data.getInt16(44 + i * 2, Endian.little),
      ],
      <int>[0, 16384, -16384, 32767, -32767, 32767],
    );
  });

  test('the sidecar describes the utterance', () async {
    await recorder(backend: 'ctc').record(Float32List(16000 + 8000));

    final sidecar = jsonDecode(
      File('${recordings().path}/20261119T101502123Z.json').readAsStringSync(),
    );
    expect(sidecar, <String, Object?>{
      'version': 1,
      'recorded_at': '2026-11-19T10:15:02.123Z',
      'duration_ms': 1500,
      'sample_count': 24000,
      'sample_rate': 16000,
      'backend': 'ctc',
    });
  });

  test('the switch off writes nothing, not even the directory', () async {
    await recorder(enabled: false).record(knownSamples());

    expect(recordings().existsSync(), isFalse);
    expect(root.listSync(), isEmpty);
  });

  test('an empty buffer writes nothing', () async {
    await recorder().record(Float32List(0));

    expect(root.listSync(), isEmpty);
  });

  test('two utterances make two pairs of files', () async {
    await recorder(
      at: DateTime.utc(2026, 11, 19, 10, 15, 2, 123),
    ).record(knownSamples());
    await recorder(
      at: DateTime.utc(2026, 11, 19, 10, 15, 9, 7),
    ).record(knownSamples());

    final names =
        recordings().listSync().map((e) => e.uri.pathSegments.last).toList()
          ..sort();
    expect(names, <String>[
      '20261119T101502123Z.json',
      '20261119T101502123Z.wav',
      '20261119T101509007Z.json',
      '20261119T101509007Z.wav',
    ]);
  });

  test('a storage failure is swallowed so the run is not affected', () async {
    final failing = UtteranceRecorder(
      storageRoot: () async => throw const FileSystemException('no storage'),
      enabled: () => true,
      backend: () => 'groq',
    );

    await failing.record(knownSamples());
  });
}
