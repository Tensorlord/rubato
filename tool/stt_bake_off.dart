// STT bake-off runner. Pure Dart, no Flutter. Normally started through
// tool/stt_bake_off.ps1, which sets the provider keys from Doppler; run with:
//
//   dart run tool/stt_bake_off.dart \
//     --corpus <utterances.jsonl> --config <bake_off.json> \
//     --vocabulary <terms.txt> --out-dir <directory> [--limit N] \
//     [--min-request-interval-ms N] \
//     [--device-transcripts <candidate id>=<transcripts.jsonl>]...
//
// A candidate with a `device_recognizer` section (the Android system
// recognizer) is not run here: the debug harness on the phone produced its
// transcripts from the same recordings, and `--device-transcripts` names the
// file (required for each such candidate).
//
// Corpus rows: {"id", "text", "lang_hint", "names", "audio_path"}; the
// recordings are 16 kHz mono PCM16 WAV files. The configuration, corpus,
// recordings, vocabulary and the output directory are personal data and stay
// outside the repository; the tool refuses an output directory inside it.
// Keys come from the environment only and are never printed.
//
// Exit codes: 0 done, 2 bad usage or input.

import 'dart:io';

import 'package:rubato/core/rate_limit_backoff.dart';
import 'package:rubato/voice/bake_off_engine_factory.dart';
import 'package:rubato/voice/speech_vocabulary.dart';
import 'package:rubato/voice/stt_bake_off.dart';
import 'package:rubato/voice/stt_engine.dart';

const String _usage =
    'usage: dart run tool/stt_bake_off.dart --corpus <utterances.jsonl> '
    '--config <bake_off.json> --vocabulary <terms.txt> --out-dir <dir> '
    '[--limit N] [--min-request-interval-ms N] '
    '[--device-transcripts <candidate id>=<transcripts.jsonl>]...';

Future<void> main(List<String> args) async {
  final options = <String, String>{};
  final deviceTranscripts = <String, String>{};
  const flags = <String>{
    '--corpus',
    '--config',
    '--vocabulary',
    '--out-dir',
    '--limit',
    '--min-request-interval-ms',
  };
  for (var i = 0; i < args.length; i++) {
    if (args[i] == '--device-transcripts' && i + 1 < args.length) {
      final spec = args[++i];
      final split = spec.indexOf('=');
      if (split <= 0 || split == spec.length - 1) {
        return _fail('bad --device-transcripts (want <id>=<file>)\n$_usage');
      }
      deviceTranscripts[spec.substring(0, split)] = spec.substring(split + 1);
      continue;
    }
    if (!flags.contains(args[i]) || i + 1 >= args.length) {
      return _fail('bad argument ${args[i]}\n$_usage');
    }
    options[args[i]] = args[++i];
  }
  for (final required in const [
    '--corpus',
    '--config',
    '--vocabulary',
    '--out-dir',
  ]) {
    if (!options.containsKey(required)) {
      return _fail('missing $required\n$_usage');
    }
  }
  final limitText = options['--limit'];
  final limit = limitText == null ? null : int.tryParse(limitText);
  if (limitText != null && (limit == null || limit < 1)) {
    return _fail('--limit must be a positive integer');
  }

  final intervalText = options['--min-request-interval-ms'];
  final intervalMs = intervalText == null ? 0 : int.tryParse(intervalText);
  if (intervalMs == null || intervalMs < 0) {
    return _fail('--min-request-interval-ms must be a non-negative integer');
  }

  final packageRoot = _packageRoot();
  final outDir = Directory(options['--out-dir']!);
  if (isPathInside(outDir.path, packageRoot)) {
    return _fail(
      'the output directory is inside the repository; transcripts hold '
      'personal speech, choose a directory outside it',
    );
  }

  final List<BakeOffUtterance> corpus;
  final List<BakeOffCandidate> candidates;
  final List<String> terms;
  try {
    final corpusFile = File(options['--corpus']!);
    final all = parseBakeOffCorpus(
      await corpusFile.readAsString(),
      baseDirectory: corpusFile.absolute.parent.path,
    );
    corpus = limit == null ? all : all.take(limit).toList();
    candidates = parseBakeOffConfig(
      await File(options['--config']!).readAsString(),
    );
    terms = parseVocabularyFile(
      await File(options['--vocabulary']!).readAsString(),
    );
  } on BakeOffInputException catch (e) {
    return _fail(e.message);
  } on FileSystemException catch (e) {
    return _fail('cannot read ${e.path}');
  }

  // Fail closed before any request: every provider in use needs its key.
  final environment = Platform.environment;
  final secrets = <String>[];
  for (final candidate in candidates) {
    if (candidate.isDeviceRecognizer) continue;
    final keyName = bakeOffProviderKeyNames[candidate.providerId];
    if (keyName == null) {
      return _fail(
        'candidate ${candidate.id}: no engine for provider '
        '${candidate.providerId}',
      );
    }
    final key = environment[keyName] ?? '';
    if (key.isEmpty) {
      return _fail('missing environment variable $keyName');
    }
    if (!secrets.contains(key)) secrets.add(key);
  }

  final runner = BakeOffRunner(
    engineFactory: (candidate, vocabulary) =>
        _buildEngine(candidate, vocabulary, environment),
    minRequestInterval: Duration(milliseconds: intervalMs),
    vocabularyTerms: terms,
    secrets: secrets,
    log: stdout.writeln,
  );
  try {
    final result = await runner.run(
      corpus: corpus,
      candidates: candidates,
      outputDirectory: outDir,
      deviceTranscriptFiles: deviceTranscripts,
    );
    stdout
      ..writeln()
      ..write(result.report)
      ..writeln('\nwritten to ${outDir.path}');
  } on BakeOffInputException catch (e) {
    return _fail(e.message);
  }
}

SttEngine _buildEngine(
  BakeOffCandidate candidate,
  SpeechVocabulary vocabulary,
  Map<String, String> environment,
) => buildBakeOffEngine(
  candidate: candidate,
  vocabulary: vocabulary,
  environment: environment,
  backoffLadder: rateLimitBackoffLadder,
  retryAfterCap: rateLimitRetryAfterCap,
  onRateLimited: (wait) => stdout.writeln(
    '${candidate.id}: RATE LIMITED (429), retrying after '
    '${wait.inMilliseconds} ms',
  ),
);

/// The folder with the `pubspec.yaml` above this script.
String _packageRoot() {
  var directory = File.fromUri(Platform.script).absolute.parent;
  while (!File('${directory.path}/pubspec.yaml').existsSync()) {
    final parent = directory.parent;
    if (parent.path == directory.path) return Directory.current.path;
    directory = parent;
  }
  return directory.path;
}

void _fail(String message) {
  stderr.writeln(message);
  exitCode = 2;
}
