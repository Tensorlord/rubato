// A/B scorer CLI. Pure Dart - run
// with:
//
//   dart run tool/stt_ab_score.dart \
//     --references <utterances.jsonl> \
//     --engine groq=<groq.jsonl> --engine other=<other.jsonl> \
//     [--price groq=<usd per audio hour>] [--out report.md]
//
// Input formats (one JSON object per line):
//   references: {"id": "u01", "text": "puść Metallica", "lang_hint": "mixed",
//                "names": ["Metallica"]}
//   engine set: {"id": "u01", "text": "puść metalika", "language": "Polish",
//                "latency_ms": 812, "error": null}
//
// `tool/stt_bake_off.dart` writes the engine sets and the same report; this
// CLI scores transcript sets again, for example after the owner corrected a
// reference.

import 'dart:convert';
import 'dart:io';

import 'package:rubato/voice/stt_ab_scoring.dart';

const String _usage =
    'usage: dart run tool/stt_ab_score.dart --references <refs.jsonl> '
    '--engine name=<engine.jsonl> [--engine name=<engine.jsonl>] '
    '[--price name=<usd per audio hour>] [--out report.md]';

Future<void> main(List<String> args) async {
  String? referencesPath;
  String? outPath;
  final enginePaths = <String, String>{};
  final prices = <String, double>{};
  for (var i = 0; i < args.length; i++) {
    switch (args[i]) {
      case '--references' when i + 1 < args.length:
        referencesPath = args[++i];
      case '--engine' when i + 1 < args.length:
        final spec = _split(args[++i]);
        if (spec == null) return _fail('bad --engine spec (want name=path)');
        enginePaths[spec.$1] = spec.$2;
      case '--price' when i + 1 < args.length:
        final spec = _split(args[++i]);
        final price = spec == null ? null : double.tryParse(spec.$2);
        if (spec == null || price == null) {
          return _fail('bad --price spec (want name=number)');
        }
        prices[spec.$1] = price;
      case '--out' when i + 1 < args.length:
        outPath = args[++i];
      default:
        return _fail('bad argument ${args[i]}\n$_usage');
    }
  }
  if (referencesPath == null || enginePaths.isEmpty) return _fail(_usage);

  try {
    final references = await _readJsonl(referencesPath, AbUtterance.fromJson);
    final transcriptions = <String, List<AbTranscription>>{
      for (final entry in enginePaths.entries)
        entry.key: await _readJsonl(entry.value, AbTranscription.fromJson),
    };
    final text = renderAbReport(
      references,
      transcriptions,
      pricePerAudioHour: prices,
    );
    stdout.write(text);
    if (outPath != null) {
      await File(outPath).writeAsString(text);
      stdout.writeln('\nwritten to $outPath');
    }
  } on FormatException catch (e) {
    _fail(e.message);
  } on FileSystemException catch (e) {
    _fail('cannot read ${e.path}');
  }
}

(String, String)? _split(String spec) {
  final split = spec.indexOf('=');
  if (split <= 0) return null;
  return (spec.substring(0, split), spec.substring(split + 1));
}

Future<List<T>> _readJsonl<T>(
  String path,
  T Function(Map<String, dynamic>) parse,
) async {
  final lines = await File(path).readAsLines();
  return <T>[
    for (final line in lines)
      if (line.trim().isNotEmpty)
        parse(jsonDecode(line) as Map<String, dynamic>),
  ];
}

void _fail(String message) {
  stderr.writeln(message);
  exitCode = 2;
}
