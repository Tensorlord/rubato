import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'speech_recognition_config.dart';
import 'speech_vocabulary.dart';
import 'stt_ab_scoring.dart';
import 'stt_engine.dart';
import 'wav_pcm16.dart';

// The host bake-off runner: the speaker's
// recordings go through every candidate configuration, each through the
// production engine of its provider, and the transcripts are scored. No
// Flutter import: `tool/stt_bake_off.dart` runs this with `dart run`. The
// recordings, the vocabulary and the outputs are personal data and live
// outside the repository.

/// Fault in the corpus, the bake-off configuration or a recording. The
/// message names the file part or the utterance id, never a secret.
class BakeOffInputException implements Exception {
  const BakeOffInputException(this.message);

  final String message;

  @override
  String toString() => 'BakeOffInputException($message)';
}

/// One row of `utterances.jsonl`: the reference and where its audio is.
class BakeOffUtterance {
  const BakeOffUtterance({required this.reference, required this.audioPath});

  final AbUtterance reference;
  final String audioPath;
}

/// Reads `utterances.jsonl` (`id`, `text`, `lang_hint`, `names`,
/// `audio_path`). A relative `audio_path` is resolved against
/// [baseDirectory], the folder of the corpus file.
List<BakeOffUtterance> parseBakeOffCorpus(
  String jsonl, {
  required String baseDirectory,
}) {
  final rows = <BakeOffUtterance>[];
  final ids = <String>{};
  var lineNumber = 0;
  for (final line in const LineSplitter().convert(jsonl)) {
    lineNumber++;
    if (line.trim().isEmpty) continue;
    final Object? decoded;
    try {
      decoded = jsonDecode(line);
    } on FormatException {
      throw BakeOffInputException('corpus line $lineNumber: not valid JSON');
    }
    if (decoded is! Map<String, dynamic>) {
      throw BakeOffInputException('corpus line $lineNumber: not an object');
    }
    final AbUtterance reference;
    try {
      reference = AbUtterance.fromJson(decoded);
    } on FormatException catch (e) {
      throw BakeOffInputException('corpus line $lineNumber: ${e.message}');
    }
    final audioPath = decoded['audio_path'];
    if (audioPath is! String || audioPath.trim().isEmpty) {
      throw BakeOffInputException(
        'utterance ${reference.id}: "audio_path" must be a non-empty string',
      );
    }
    if (!ids.add(reference.id)) {
      throw BakeOffInputException('utterance ${reference.id}: repeated id');
    }
    rows.add(
      BakeOffUtterance(
        reference: reference,
        audioPath: _resolve(baseDirectory, audioPath),
      ),
    );
  }
  if (rows.isEmpty) {
    throw const BakeOffInputException('corpus: no utterances');
  }
  return rows;
}

String _resolve(String baseDirectory, String path) {
  final file = File(path);
  return file.isAbsolute ? path : File('$baseDirectory/$path').path;
}

/// Grammar of a candidate id: it names the transcript file.
final RegExp _candidateId = RegExp(r'^[a-z0-9][a-z0-9_-]{0,63}$');

/// How the debug harness on the phone runs the Android system speech
/// recognizer over the recordings (the `device_recognizer` section of a
/// candidate). The harness validates the same fields again and has no
/// defaults of its own.
class DeviceRecognizerSettings {
  const DeviceRecognizerSettings({
    required this.mode,
    required this.languageTag,
    required this.detectLanguages,
    required this.vocabularyLimit,
    required this.trailingSilenceMs,
    required this.resultTimeoutS,
    required this.segmentedSession,
    required this.partialResults,
  });

  /// The recognizer the system gives by default (what the app's system
  /// backend uses).
  static const String modeDefault = 'default';

  /// The recognizer made by `SpeechRecognizer.createOnDeviceSpeechRecognizer`.
  static const String modeOnDevice = 'on_device';

  /// `default` or `on_device`.
  final String mode;

  /// The recognition language, an IETF tag such as `pl-PL`.
  final String languageTag;

  /// Languages the recognizer may report; empty switches detection off.
  final List<String> detectLanguages;

  /// How many terms of the vocabulary file go in as biasing strings.
  final int vocabularyLimit;

  /// Silence appended after the recording so the recognizer can end the
  /// utterance by itself.
  final int trailingSilenceMs;

  /// How long the harness waits for one result.
  final int resultTimeoutS;

  /// Ask for a segmented session (`EXTRA_SEGMENTED_SESSION` = the audio
  /// source): the recognizer then returns its text per segment, and the
  /// harness joins the segments into the transcript.
  final bool segmentedSession;

  /// Ask for partial results; the harness uses the last one only when no
  /// final result carried text, and records which callback produced the text.
  final bool partialResults;
}

/// One candidate configuration of the bake-off: a cloud engine run by this
/// tool, or a recognizer on the phone whose transcripts are read from a file
/// ([isDeviceRecognizer]).
class BakeOffCandidate {
  const BakeOffCandidate({
    required this.id,
    required SpeechRecognitionConfig config,
    required this.useVocabulary,
    this.pricePerAudioHour,
  }) : engineConfig = config,
       deviceRecognizer = null;

  const BakeOffCandidate.deviceRecognizer({
    required this.id,
    required DeviceRecognizerSettings settings,
    required this.useVocabulary,
    this.pricePerAudioHour,
  }) : engineConfig = null,
       deviceRecognizer = settings;

  /// Names the candidate in the transcript file and the report.
  final String id;

  final SpeechRecognitionConfig? engineConfig;

  /// The phone-side settings; null for a cloud engine candidate.
  final DeviceRecognizerSettings? deviceRecognizer;

  /// A complete, validated speech recognition configuration; the provider
  /// under test is its [SpeechRecognitionConfig.defaultBackend]. Only a cloud
  /// engine candidate has one.
  SpeechRecognitionConfig get config =>
      engineConfig ??
      (throw StateError('candidate $id runs on the phone: no engine config'));

  /// Whether the engine receives the vocabulary file's terms. The baseline
  /// (today's behaviour) goes without.
  final bool useVocabulary;

  /// Price per hour of audio in one currency for all candidates; used only to
  /// break a tie of the decision rule.
  final double? pricePerAudioHour;

  bool get isDeviceRecognizer => deviceRecognizer != null;

  String get providerId => config.defaultBackend;
}

/// Reads the bake-off configuration: `{"version": 1, "candidates": [...]}`.
/// Each candidate has `id`, `use_vocabulary`, optional
/// `price_usd_per_audio_hour` and `speech_recognition`, a complete
/// `speech_recognition.json` document validated by the production loader.
List<BakeOffCandidate> parseBakeOffConfig(String text) {
  const file = 'bake-off configuration';
  final Object? decoded;
  try {
    decoded = jsonDecode(text);
  } on FormatException {
    throw const BakeOffInputException('$file: not valid JSON');
  }
  if (decoded is! Map<String, dynamic>) {
    throw const BakeOffInputException('$file: must be an object');
  }
  _exactKeys(decoded, const {'version', 'candidates'}, const {}, file);
  if (decoded['version'] != 1) {
    throw const BakeOffInputException('$file: unsupported version');
  }
  final list = decoded['candidates'];
  if (list is! List<dynamic> || list.isEmpty) {
    throw const BakeOffInputException(
      '$file: "candidates" must be a non-empty list',
    );
  }
  final candidates = <BakeOffCandidate>[];
  final ids = <String>{};
  for (var i = 0; i < list.length; i++) {
    final where = 'candidates[$i]';
    final entry = list[i];
    if (entry is! Map<String, dynamic>) {
      throw BakeOffInputException('$where: must be an object');
    }
    final onDevice = entry.containsKey('device_recognizer');
    _exactKeys(
      entry,
      <String>{
        'id',
        'use_vocabulary',
        onDevice ? 'device_recognizer' : 'speech_recognition',
      },
      const {'price_usd_per_audio_hour'},
      where,
    );
    final id = entry['id'];
    if (id is! String || !_candidateId.hasMatch(id)) {
      throw BakeOffInputException(
        '$where.id: must be lower-case letters, digits, "-" or "_"',
      );
    }
    if (!ids.add(id)) {
      throw BakeOffInputException('$where.id: repeated candidate id');
    }
    final useVocabulary = entry['use_vocabulary'];
    if (useVocabulary is! bool) {
      throw BakeOffInputException('$where.use_vocabulary: must be a boolean');
    }
    final price = entry['price_usd_per_audio_hour'];
    if (price != null && (price is! num || price < 0)) {
      throw BakeOffInputException(
        '$where.price_usd_per_audio_hour: must be a number from 0',
      );
    }
    final pricePerHour = (price as num?)?.toDouble();
    if (onDevice) {
      candidates.add(
        BakeOffCandidate.deviceRecognizer(
          id: id,
          settings: _parseDeviceRecognizer(
            entry['device_recognizer'],
            '$where.device_recognizer',
          ),
          useVocabulary: useVocabulary,
          pricePerAudioHour: pricePerHour,
        ),
      );
      continue;
    }
    final SpeechRecognitionConfig config;
    try {
      config = SpeechRecognitionConfig.parse(
        jsonEncode(entry['speech_recognition']),
      );
    } on SpeechRecognitionConfigException catch (e) {
      throw BakeOffInputException('$where.speech_recognition: ${e.message}');
    }
    candidates.add(
      BakeOffCandidate(
        id: id,
        config: config,
        useVocabulary: useVocabulary,
        pricePerAudioHour: pricePerHour,
      ),
    );
  }
  return candidates;
}

/// Regex decision record: the grammar is an IETF language tag (letters, then
/// subtags of letters and digits joined by `-`), a closed identifier format
/// handed to the Android recognizer.
final RegExp _ietfLanguageTag = RegExp(
  r'^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$',
);

DeviceRecognizerSettings _parseDeviceRecognizer(Object? json, String where) {
  if (json is! Map<String, dynamic>) {
    throw BakeOffInputException('$where: must be an object');
  }
  _exactKeys(
    json,
    const {
      'mode',
      'language_tag',
      'detect_languages',
      'vocabulary_limit',
      'trailing_silence_ms',
      'result_timeout_s',
      'segmented_session',
      'partial_results',
    },
    const {},
    where,
  );
  final mode = json['mode'];
  if (mode != DeviceRecognizerSettings.modeDefault &&
      mode != DeviceRecognizerSettings.modeOnDevice) {
    throw BakeOffInputException(
      '$where.mode: must be "${DeviceRecognizerSettings.modeDefault}" or '
      '"${DeviceRecognizerSettings.modeOnDevice}"',
    );
  }
  String tag(Object? value, String field) {
    if (value is! String || !_ietfLanguageTag.hasMatch(value)) {
      throw BakeOffInputException('$field: must be an IETF language tag');
    }
    return value;
  }

  int bounded(String key, int min, int max) {
    final value = json[key];
    if (value is! int || value < min || value > max) {
      throw BakeOffInputException(
        '$where.$key: must be an integer from $min to $max',
      );
    }
    return value;
  }

  bool flag(String key) {
    final value = json[key];
    if (value is! bool) {
      throw BakeOffInputException('$where.$key: must be true or false');
    }
    return value;
  }

  final detect = json['detect_languages'];
  if (detect is! List<dynamic>) {
    throw BakeOffInputException('$where.detect_languages: must be a list');
  }
  return DeviceRecognizerSettings(
    mode: mode as String,
    languageTag: tag(json['language_tag'], '$where.language_tag'),
    detectLanguages: List<String>.unmodifiable(<String>[
      for (final value in detect) tag(value, '$where.detect_languages'),
    ]),
    vocabularyLimit: bounded('vocabulary_limit', 1, 200),
    trailingSilenceMs: bounded('trailing_silence_ms', 0, 10000),
    resultTimeoutS: bounded('result_timeout_s', 1, 120),
    segmentedSession: flag('segmented_session'),
    partialResults: flag('partial_results'),
  );
}

void _exactKeys(
  Map<String, dynamic> json,
  Set<String> required,
  Set<String> optional,
  String where,
) {
  for (final key in required) {
    if (!json.containsKey(key)) {
      throw BakeOffInputException('$where: missing $key');
    }
  }
  for (final key in json.keys) {
    if (!required.contains(key) && !optional.contains(key)) {
      throw BakeOffInputException('$where: unknown key $key');
    }
  }
}

/// The vocabulary file: one term per line, best first; blank lines are
/// skipped.
List<String> parseVocabularyFile(String text) => <String>[
  for (final line in const LineSplitter().convert(text))
    if (line.trim().isNotEmpty) line.trim(),
];

/// A vocabulary that returns the same terms every time.
final class FixedSpeechVocabulary implements SpeechVocabulary {
  FixedSpeechVocabulary(List<String> terms)
    : _terms = List<String>.unmodifiable(terms);

  final List<String> _terms;

  @override
  List<String> currentTerms() => _terms;
}

/// Decodes the WAV the debug recording writes and the engines upload: PCM16,
/// 16 kHz, mono. The samples are the exact inverse of `encodeWavPcm16`, so
/// the engine uploads the recorded bytes again. Throws [FormatException].
Float32List decodeWavPcm16(Uint8List bytes) {
  final data = ByteData.sublistView(bytes);
  String tag(int offset) => String.fromCharCodes(bytes, offset, offset + 4);
  if (bytes.length < 12 || tag(0) != 'RIFF' || tag(8) != 'WAVE') {
    throw const FormatException('not a RIFF/WAVE file');
  }
  var offset = 12;
  var formatSeen = false;
  while (offset + 8 <= bytes.length) {
    final id = tag(offset);
    final size = data.getUint32(offset + 4, Endian.little);
    final body = offset + 8;
    if (id == 'fmt ') {
      if (size < 16 || body + 16 > bytes.length) {
        throw const FormatException('truncated fmt chunk');
      }
      final format = data.getUint16(body, Endian.little);
      final channels = data.getUint16(body + 2, Endian.little);
      final rate = data.getUint32(body + 4, Endian.little);
      final bits = data.getUint16(body + 14, Endian.little);
      if (format != 1 ||
          channels != 1 ||
          bits != 16 ||
          rate != pipelineSampleRate) {
        throw const FormatException(
          'WAV must be PCM16, mono, $pipelineSampleRate Hz',
        );
      }
      formatSeen = true;
    } else if (id == 'data') {
      if (!formatSeen) throw const FormatException('data before fmt chunk');
      final available = bytes.length - body;
      final length = (size > available ? available : size) ~/ 2;
      final samples = Float32List(length);
      for (var i = 0; i < length; i++) {
        samples[i] = data.getInt16(body + i * 2, Endian.little) / 32767;
      }
      return samples;
    }
    offset = body + size + (size.isOdd ? 1 : 0);
  }
  throw const FormatException('no data chunk');
}

/// Creates the production engine of a candidate's provider.
typedef BakeOffEngineFactory = SttEngine Function(
  BakeOffCandidate candidate,
  SpeechVocabulary vocabulary,
);

/// What a run produced.
class BakeOffResult {
  const BakeOffResult({required this.transcriptions, required this.report});

  /// The transcripts of each candidate, in configuration order.
  final Map<String, List<AbTranscription>> transcriptions;

  /// The Markdown report, also written to `report.md`.
  final String report;
}

/// File name of the transcripts of a candidate.
String transcriptFileName(String candidateId) => '$candidateId.jsonl';

/// File name of the report.
const String bakeOffReportFileName = 'report.md';

/// Sends every recording to every candidate, one request at a time, and
/// writes `<candidate>.jsonl` and `report.md` into [outputDirectory]. A
/// candidate that runs on the phone (the Android system recognizer) is not
/// run here: its transcripts, produced by the debug harness from the same
/// recordings, are read from a file and scored like the others.
class BakeOffRunner {
  BakeOffRunner({
    required this.engineFactory,
    required this.vocabularyTerms,
    this.secrets = const <String>[],
    this.minRequestInterval = Duration.zero,
    Future<void> Function(Duration)? delay,
    void Function(String line)? log,
  }) : _delay = delay ?? Future<void>.delayed,
       _log = log ?? ((_) {});

  final BakeOffEngineFactory engineFactory;

  /// The terms given to candidates with `use_vocabulary`.
  final List<String> vocabularyTerms;

  /// Values that must never reach a transcript file: replaced in error text.
  final List<String> secrets;

  /// The least time between the starts of two consecutive requests, over all
  /// candidates. A provider limits requests per minute per model (observed:
  /// Groq answered 429 from the 21st request of one model within a minute),
  /// and the engines then wait and retry, so the measured latency would
  /// contain the wait. A pause above 60 s / limit keeps the requests under
  /// the limit and the latency a pure recognition latency.
  final Duration minRequestInterval;

  final Future<void> Function(Duration) _delay;
  final void Function(String line) _log;
  final Stopwatch _clock = Stopwatch()..start();
  Duration? _lastRequestStart;

  /// Waits until [minRequestInterval] has passed since the previous request
  /// started, then marks the start of the next one.
  Future<void> _paceRequest() async {
    final last = _lastRequestStart;
    if (last != null && minRequestInterval > Duration.zero) {
      final wait = minRequestInterval - (_clock.elapsed - last);
      if (wait > Duration.zero) await _delay(wait);
    }
    _lastRequestStart = _clock.elapsed;
  }

  /// [deviceTranscriptFiles] maps the id of each phone-side candidate to its
  /// transcripts file (JSONL rows `id`, `text`, `language`, `latency_ms`,
  /// `error`). Rows for ids outside the corpus are ignored (the trial runs
  /// part of it); a corpus id without a row counts as an error.
  Future<BakeOffResult> run({
    required List<BakeOffUtterance> corpus,
    required List<BakeOffCandidate> candidates,
    required Directory outputDirectory,
    Map<String, String> deviceTranscriptFiles = const <String, String>{},
  }) async {
    // Everything is read and checked before the first request: a bad file
    // must not surface after paid requests were made.
    final deviceTranscripts = await _readDeviceTranscripts(
      candidates,
      deviceTranscriptFiles,
    );
    final audio = <String, Float32List>{};
    final faults = <String>[];
    for (final row in corpus) {
      try {
        audio[row.reference.id] = decodeWavPcm16(
          await File(row.audioPath).readAsBytes(),
        );
      } on FormatException catch (e) {
        faults.add('${row.reference.id}: ${e.message}');
      } on FileSystemException {
        faults.add('${row.reference.id}: recording cannot be read');
      }
    }
    if (faults.isNotEmpty) {
      throw BakeOffInputException(
        'recordings are not usable: ${faults.join('; ')}',
      );
    }

    await outputDirectory.create(recursive: true);
    final transcriptions = <String, List<AbTranscription>>{};
    for (final candidate in candidates) {
      if (candidate.isDeviceRecognizer) {
        final byId = deviceTranscripts[candidate.id]!;
        final results = <AbTranscription>[
          for (final row in corpus)
            byId[row.reference.id] ??
                AbTranscription(
                  id: row.reference.id,
                  text: '',
                  latencyMs: 0,
                  error: 'no transcript recorded on the phone',
                ),
        ];
        await File(
          '${outputDirectory.path}/${transcriptFileName(candidate.id)}',
        ).writeAsString('${results.map((r) => r.toJsonLine()).join('\n')}\n');
        transcriptions[candidate.id] = results;
        _log('${candidate.id}: ${results.length}/${corpus.length} read');
        continue;
      }
      final engine = engineFactory(
        candidate,
        candidate.useVocabulary
            ? FixedSpeechVocabulary(vocabularyTerms)
            : const EmptySpeechVocabulary(),
      );
      final results = <AbTranscription>[];
      final sink = File(
        '${outputDirectory.path}/${transcriptFileName(candidate.id)}',
      ).openWrite();
      try {
        for (final row in corpus) {
          await _paceRequest();
          final result = await _transcribe(
            engine,
            row,
            audio[row.reference.id]!,
          );
          results.add(result);
          sink.writeln(result.toJsonLine());
          _log(
            '${candidate.id}: ${results.length}/${corpus.length}'
            '${result.error == null ? '' : ' (error)'}',
          );
        }
      } finally {
        await sink.close();
      }
      transcriptions[candidate.id] = results;
    }

    final report = renderAbReport(
      <AbUtterance>[for (final row in corpus) row.reference],
      transcriptions,
      pricePerAudioHour: <String, double>{
        for (final c in candidates)
          if (c.pricePerAudioHour != null) c.id: c.pricePerAudioHour!,
      },
    );
    await File('${outputDirectory.path}/$bakeOffReportFileName')
        .writeAsString(report);
    return BakeOffResult(transcriptions: transcriptions, report: report);
  }

  Future<Map<String, Map<String, AbTranscription>>> _readDeviceTranscripts(
    List<BakeOffCandidate> candidates,
    Map<String, String> files,
  ) async {
    final deviceIds = <String>{
      for (final c in candidates)
        if (c.isDeviceRecognizer) c.id,
    };
    for (final id in files.keys) {
      if (!deviceIds.contains(id)) {
        throw BakeOffInputException(
          'transcripts given for "$id", which is not a phone-side candidate',
        );
      }
    }
    final result = <String, Map<String, AbTranscription>>{};
    for (final id in deviceIds) {
      final path = files[id];
      if (path == null) {
        throw BakeOffInputException(
          'candidate $id runs on the phone: pass its transcripts file '
          '(--device-transcripts $id=<file>)',
        );
      }
      final String text;
      try {
        text = await File(path).readAsString();
      } on FileSystemException {
        throw BakeOffInputException('candidate $id: cannot read $path');
      }
      final rows = <String, AbTranscription>{};
      var lineNumber = 0;
      for (final line in const LineSplitter().convert(text)) {
        lineNumber++;
        if (line.trim().isEmpty) continue;
        try {
          final decoded = jsonDecode(line);
          if (decoded is! Map<String, dynamic>) {
            throw const FormatException('not an object');
          }
          final row = AbTranscription.fromJson(decoded);
          rows[row.id] = row;
        } on FormatException catch (e) {
          throw BakeOffInputException(
            'candidate $id transcripts line $lineNumber: ${e.message}',
          );
        } on TypeError {
          throw BakeOffInputException(
            'candidate $id transcripts line $lineNumber: wrong field type',
          );
        }
      }
      result[id] = rows;
    }
    return result;
  }

  Future<AbTranscription> _transcribe(
    SttEngine engine,
    BakeOffUtterance row,
    Float32List samples,
  ) async {
    final stopwatch = Stopwatch()..start();
    try {
      final result = await engine.transcribe(samples);
      return AbTranscription(
        id: row.reference.id,
        text: result.text,
        latencyMs: result.latency.inMilliseconds,
        language: result.language?.name,
      );
    } on SttException catch (e) {
      return _failure(row, stopwatch, e.message);
    } on Object catch (e) {
      // The type only: the text of an unexpected error is not known to be
      // free of request data.
      return _failure(row, stopwatch, 'unexpected ${e.runtimeType}');
    }
  }

  AbTranscription _failure(
    BakeOffUtterance row,
    Stopwatch stopwatch,
    String message,
  ) => AbTranscription(
    id: row.reference.id,
    text: '',
    latencyMs: stopwatch.elapsedMilliseconds,
    error: _redact(message),
  );

  String _redact(String message) {
    var result = message;
    for (final secret in secrets) {
      if (secret.isNotEmpty) result = result.replaceAll(secret, '***');
    }
    return result;
  }
}

/// Whether [path] is [root] or lies below it, after resolving both to
/// absolute paths. The tool refuses outputs inside the repository: the
/// transcripts hold the speaker's words.
bool isPathInside(String path, String root) {
  String normal(String value) {
    var absolute = Directory(value).absolute.path.replaceAll('\\', '/');
    while (absolute.endsWith('/') && absolute.length > 1) {
      absolute = absolute.substring(0, absolute.length - 1);
    }
    return Platform.isWindows ? absolute.toLowerCase() : absolute;
  }

  final child = normal(path);
  final parent = normal(root);
  return child == parent || child.startsWith('$parent/');
}
