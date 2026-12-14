// A/B evaluation scoring for the STT bake-off Pure Dart — no Flutter, no audio — so the
// scorer runs both in unit tests and via `tool/stt_ab_score.dart` against the
// human-recorded corpus.
//
// The measure is transcription accuracy: how close each engine's text is to
// what the human said. What the text means is the agent's business and is not
// scored here.
//
// Stage flow: the human records `utterances.jsonl`
// ({id, text, lang_hint, names, audio_path}) and transcribes each with both
// engines on-device; this module consumes the two transcript sets and
// produces the accuracy + latency table (`tool/stt_ab_score.dart` writes the
// report).
//
// Primary measures: name accuracy and language accuracy, then WER, exact
// match and latency percentiles. The decision rule is [decideWinner]; the
// owner confirms the winner from the report.

import 'dart:convert';

import 'utterance_language.dart';
import 'voice_text.dart';

/// The language hints a reference utterance may carry.
const List<String> abLangHints = <String>['pl', 'en', 'mixed'];

/// The languages a transcription may report for each hint (`mixed`
/// counts as correct for `pl` or `en`). English names of the fixed table in
/// `utterance_language.dart`.
const Map<String, Set<String>> _acceptedLanguages = <String, Set<String>>{
  'pl': <String>{'Polish'},
  'en': <String>{'English'},
  'mixed': <String>{'Polish', 'English'},
};

/// Decision rule: only candidates whose STT p95 is at or under this
/// many milliseconds can win.
const int sttLatencyBudgetMs = 1500;

/// Decision rule: name accuracies closer than this many percentage
/// points are a tie, decided by WER and then by price.
const int nameAccuracyTiePoints = 3;

/// One reference utterance from the golden script.
class AbUtterance {
  const AbUtterance({
    required this.id,
    required this.text,
    required this.langHint,
    this.names = const <String>[],
  });

  /// Reads one row of `utterances.jsonl`: `id`, `text` (the reference
  /// transcript), `lang_hint` (`pl`, `en` or `mixed`) and `names` (the artist
  /// and track names the row contains, possibly none). Throws
  /// [FormatException] naming the field when the row is not valid.
  factory AbUtterance.fromJson(Map<String, dynamic> json) {
    final id = json['id'];
    if (id is! String || id.isEmpty) {
      throw const FormatException('utterance row: "id" must be a string');
    }
    final text = json['text'];
    if (text is! String || transcriptWords(text).isEmpty) {
      throw FormatException('utterance $id: "text" must hold words');
    }
    final hint = json['lang_hint'];
    if (hint is! String || !abLangHints.contains(hint)) {
      throw FormatException(
        'utterance $id: "lang_hint" must be one of ${abLangHints.join(', ')}',
      );
    }
    final names = json['names'];
    if (names is! List<dynamic> ||
        names.any((n) => n is! String || foldedNameWords(n).isEmpty)) {
      throw FormatException(
        'utterance $id: "names" must be a list of non-empty names',
      );
    }
    return AbUtterance(
      id: id,
      text: text,
      langHint: hint,
      names: List<String>.unmodifiable(names.cast<String>()),
    );
  }

  final String id;

  /// Reference transcript (what the human actually said).
  final String text;
  final String langHint; // pl | en | mixed

  /// The names the utterance contains, as written in the library.
  final List<String> names;
}

/// One engine's attempt at one utterance.
class AbTranscription {
  const AbTranscription({
    required this.id,
    required this.text,
    required this.latencyMs,
    this.error,
    this.language,
  });

  /// Reads one line of a transcript set: `id`, `text`, `language`,
  /// `latency_ms`, `error`.
  factory AbTranscription.fromJson(Map<String, dynamic> json) =>
      AbTranscription(
        id: json['id'] as String,
        text: json['text'] as String? ?? '',
        latencyMs: json['latency_ms'] as int? ?? 0,
        error: json['error'] as String?,
        language: json['language'] as String?,
      );

  final String id;
  final String text;
  final int latencyMs;
  final String? error;

  /// The language the engine reported, as a name or code of the fixed table
  /// (`Polish`, `pl`); null when it reported none.
  final String? language;

  Map<String, Object?> toJson() => <String, Object?>{
    'id': id,
    'text': text,
    'language': language,
    'latency_ms': latencyMs,
    'error': error,
  };

  String toJsonLine() => jsonEncode(toJson());
}

/// Aggregate for one engine.
class AbEngineScore {
  const AbEngineScore({
    required this.engine,
    required this.utterances,
    required this.exactMatches,
    required this.referenceWords,
    required this.wordErrors,
    required this.errors,
    required this.latenciesMs,
    this.referenceNames = 0,
    this.namesFound = 0,
    this.languageMatches = 0,
    this.languageReported = true,
  });

  final String engine;
  final int utterances;

  /// Transcripts equal to the reference as word sequences (case and
  /// punctuation ignored, diacritics kept).
  final int exactMatches;

  /// Words in the references of every utterance.
  final int referenceWords;

  /// Word edits (substitutions, insertions, deletions) over the scored
  /// utterances, plus every reference word of an utterance that produced no
  /// transcript.
  final int wordErrors;

  /// Utterances without a transcript: an engine error or a missing id.
  final int errors;
  final List<int> latenciesMs;

  /// Names in the references of every utterance.
  final int referenceNames;

  /// Reference names that appear in the transcript (folded, whole words).
  /// Every name of an utterance without a transcript is missed.
  final int namesFound;

  /// Utterances whose reported language is accepted for their `lang_hint`.
  /// An utterance without a transcript or without a report is a miss.
  final int languageMatches;

  /// Whether the engine reported a language for any utterance of the whole
  /// run. An engine that reports none (the Android recognizer without
  /// language detection) cannot be measured on language: the report shows
  /// `n/a`, not a 0% that would only count the missing field.
  final bool languageReported;

  /// Share of reference names found; null when the references hold no names.
  double? get nameAccuracy =>
      referenceNames == 0 ? null : namesFound / referenceNames;

  /// Share of utterances whose reported language matches the hint.
  double get languageAccuracy =>
      utterances == 0 ? 0 : languageMatches / utterances;

  double get exactMatchRate => utterances == 0 ? 0 : exactMatches / utterances;

  /// Decision-driving metric: word error rate over
  /// the whole corpus, lower is better. An utterance without a transcript
  /// counts all its words as errors, so an engine cannot lower its rate by
  /// failing. It can exceed 1 when an engine adds many words.
  double get wordErrorRate =>
      referenceWords == 0 ? 0 : wordErrors / referenceWords;

  double get errorRate => utterances == 0 ? 0 : errors / utterances;

  int? get p50LatencyMs => _percentile(0.5);
  int? get p95LatencyMs => _percentile(0.95);

  int? _percentile(double fraction) {
    if (latenciesMs.isEmpty) return null;
    final sorted = List<int>.of(latenciesMs)..sort();
    final index = ((sorted.length - 1) * fraction).round();
    return sorted[index];
  }
}

/// The words of a transcript: lower-case letters and digits, punctuation and
/// spacing ignored, diacritics kept (a dropped diacritic is a transcription
/// error).
///
/// Regex decision record: the grammar is the closed character classes `\p{L}`
/// and `\p{N}`; the result is a comparison key for scoring and decides
/// nothing about meaning; transcripts are one utterance long.
List<String> transcriptWords(String text) => text
    .toLowerCase()
    .split(RegExp(r'[^\p{L}\p{N}]+', unicode: true))
    .where((word) => word.isNotEmpty)
    .toList();

/// The combining diacritical marks block (U+0300 to U+036F): a transcript in
/// decomposed form carries the accent as a separate code point.
bool _isCombiningMark(int rune) => rune >= 0x0300 && rune <= 0x036F;

/// The words of a name or transcript for name matching: case, punctuation and
/// diacritics folded away. A comparison key only; it decides nothing about
/// meaning. A transcript in decomposed form has its accents stripped here;
/// [normalizeVoiceText] folds the precomposed letters.
List<String> foldedNameWords(String text) {
  final buffer = StringBuffer();
  for (final rune in text.runes) {
    if (_isCombiningMark(rune)) continue;
    buffer.writeCharCode(rune);
  }
  final folded = normalizeVoiceText(buffer.toString());
  return folded.isEmpty ? const <String>[] : folded.split(' ');
}

/// Whether [name] appears in [transcript] after folding: its words must be
/// present next to each other, in order, as whole words. A partial name
/// ("Daft" for "Daft Punk") or a name inside a longer word does not count.
bool transcriptContainsName(String transcript, String name) {
  final words = foldedNameWords(transcript);
  final wanted = foldedNameWords(name);
  if (wanted.isEmpty) return false;
  for (var start = 0; start + wanted.length <= words.length; start++) {
    var matches = true;
    for (var i = 0; i < wanted.length; i++) {
      if (words[start + i] != wanted[i]) {
        matches = false;
        break;
      }
    }
    if (matches) return true;
  }
  return false;
}

/// Whether the reported language is accepted for the hint (`mixed` accepts
/// Polish and English). A missing or unknown report never matches.
bool languageMatchesHint(String? reported, String langHint) {
  final accepted = _acceptedLanguages[langHint];
  final name = UtteranceLanguage.fromReport(reported)?.name;
  return accepted != null && name != null && accepted.contains(name);
}

/// Word-level edit distance (Levenshtein over words).
int wordEditDistance(List<String> reference, List<String> hypothesis) {
  var previous = List<int>.generate(hypothesis.length + 1, (j) => j);
  for (var i = 1; i <= reference.length; i++) {
    final current = List<int>.filled(hypothesis.length + 1, 0)..[0] = i;
    for (var j = 1; j <= hypothesis.length; j++) {
      final substitution =
          previous[j - 1] + (reference[i - 1] == hypothesis[j - 1] ? 0 : 1);
      final deletion = previous[j] + 1;
      final insertion = current[j - 1] + 1;
      current[j] = [
        substitution,
        deletion,
        insertion,
      ].reduce((a, b) => a < b ? a : b);
    }
    previous = current;
  }
  return previous[hypothesis.length];
}

/// Scores one engine's transcription set against the references.
class AbScorer {
  const AbScorer();

  AbEngineScore score(
    String engine,
    List<AbUtterance> references,
    List<AbTranscription> transcriptions,
  ) {
    final byId = <String, AbTranscription>{
      for (final t in transcriptions) t.id: t,
    };
    var exact = 0;
    var referenceWords = 0;
    var wordErrors = 0;
    var errors = 0;
    var referenceNames = 0;
    var namesFound = 0;
    var languageMatches = 0;
    final latencies = <int>[];
    for (final ref in references) {
      final expected = transcriptWords(ref.text);
      referenceWords += expected.length;
      referenceNames += ref.names.length;
      final attempt = byId[ref.id];
      if (attempt == null || attempt.error != null) {
        errors++;
        wordErrors += expected.length;
        continue;
      }
      latencies.add(attempt.latencyMs);
      final distance = wordEditDistance(
        expected,
        transcriptWords(attempt.text),
      );
      wordErrors += distance;
      if (distance == 0) exact++;
      for (final name in ref.names) {
        if (transcriptContainsName(attempt.text, name)) namesFound++;
      }
      if (languageMatchesHint(attempt.language, ref.langHint)) {
        languageMatches++;
      }
    }
    return AbEngineScore(
      engine: engine,
      utterances: references.length,
      exactMatches: exact,
      referenceWords: referenceWords,
      wordErrors: wordErrors,
      errors: errors,
      latenciesMs: latencies,
      referenceNames: referenceNames,
      namesFound: namesFound,
      languageMatches: languageMatches,
      languageReported: transcriptions.any(
        (t) => t.error == null && t.language != null,
      ),
    );
  }

  /// The same score per `lang_hint` present in [references], in the order of
  /// [abLangHints].
  Map<String, AbEngineScore> scoreByLangHint(
    String engine,
    List<AbUtterance> references,
    List<AbTranscription> transcriptions,
  ) => <String, AbEngineScore>{
    for (final hint in abLangHints)
      if (references.any((r) => r.langHint == hint))
        hint: score(
          engine,
          references.where((r) => r.langHint == hint).toList(),
          transcriptions,
        ),
  };
}

/// The outcome of the decision rule.
class AbDecision {
  const AbDecision({required this.winner, required this.explanation});

  /// The winning candidate; null when no candidate qualifies or the rule
  /// leaves a tie the owner must settle.
  final String? winner;

  /// The steps of the rule, one line each, for the report.
  final List<String> explanation;
}

/// The decision rule (the owner confirms the winner): among
/// candidates with STT p95 at or under [sttLatencyBudgetMs], the highest name
/// accuracy wins; accuracies less than [nameAccuracyTiePoints] percentage
/// points below the best are a tie, decided by lower WER, then by lower
/// price ([pricePerAudioHour], any unit common to all candidates).
AbDecision decideWinner(
  List<AbEngineScore> scores, {
  Map<String, double> pricePerAudioHour = const <String, double>{},
}) {
  final steps = <String>[];
  final eligible = <AbEngineScore>[];
  for (final s in scores) {
    final p95 = s.p95LatencyMs;
    if (p95 == null) {
      steps.add('${s.engine}: excluded, no successful request.');
    } else if (p95 > sttLatencyBudgetMs) {
      steps.add(
        '${s.engine}: excluded, p95 $p95 ms is over the $sttLatencyBudgetMs ms '
        'budget.',
      );
    } else {
      eligible.add(s);
    }
  }
  if (eligible.isEmpty) {
    steps.add('No candidate is within the latency budget: no winner.');
    return AbDecision(winner: null, explanation: steps);
  }

  // Name accuracy as whole basis points, so the tie margin is not decided by
  // floating-point noise. A corpus without names ties everyone on this step.
  int basisPoints(AbEngineScore s) => ((s.nameAccuracy ?? 0) * 10000).round();
  final best = eligible.map(basisPoints).reduce((a, b) => a > b ? a : b);
  final contenders = eligible
      .where((s) => best - basisPoints(s) < nameAccuracyTiePoints * 100)
      .toList();
  steps.add(
    'Name accuracy: best is ${(best / 100).toStringAsFixed(1)}%; candidates '
    'less than $nameAccuracyTiePoints points behind: '
    '${contenders.map((s) => s.engine).join(', ')}.',
  );
  if (contenders.length == 1) {
    return AbDecision(winner: contenders.single.engine, explanation: steps);
  }

  final bestWordErrorRate = contenders
      .map((s) => s.wordErrorRate)
      .reduce((a, b) => a < b ? a : b);
  final byWordErrors = contenders
      .where((s) => s.wordErrorRate == bestWordErrorRate)
      .toList();
  steps.add(
    'Tie decided by word error rate: lowest is '
    '${(bestWordErrorRate * 100).toStringAsFixed(1)}%; candidates: '
    '${byWordErrors.map((s) => s.engine).join(', ')}.',
  );
  if (byWordErrors.length == 1) {
    return AbDecision(winner: byWordErrors.single.engine, explanation: steps);
  }

  final unpriced = byWordErrors
      .where((s) => !pricePerAudioHour.containsKey(s.engine))
      .map((s) => s.engine)
      .toList();
  if (unpriced.isNotEmpty) {
    steps.add(
      'Still tied; no price given for ${unpriced.join(', ')}: '
      'the owner decides.',
    );
    return AbDecision(winner: null, explanation: steps);
  }
  final lowestPrice = byWordErrors
      .map((s) => pricePerAudioHour[s.engine]!)
      .reduce((a, b) => a < b ? a : b);
  final byPrice = byWordErrors
      .where((s) => pricePerAudioHour[s.engine] == lowestPrice)
      .toList();
  steps.add(
    'Tie decided by price: lowest is $lowestPrice per audio hour; '
    'candidates: ${byPrice.map((s) => s.engine).join(', ')}.',
  );
  if (byPrice.length == 1) {
    return AbDecision(winner: byPrice.single.engine, explanation: steps);
  }
  steps.add('Still tied: the owner decides.');
  return AbDecision(winner: null, explanation: steps);
}

String _percent(double? value) =>
    value == null ? '-' : '${(value * 100).toStringAsFixed(1)}%';

/// Renders the accuracy + latency table (Markdown): one row per engine.
String renderAbReportTable(List<AbEngineScore> scores) {
  final buffer = StringBuffer()
    ..writeln(
      '| Engine | Utterances | Name accuracy | Language accuracy | '
      'Exact match | Word error rate | Errors | p50 ms | p95 ms |',
    )
    ..writeln('|---|---|---|---|---|---|---|---|---|');
  for (final s in scores) {
    final names = s.referenceNames == 0
        ? '-'
        : '${s.namesFound}/${s.referenceNames} (${_percent(s.nameAccuracy)})';
    final language = !s.languageReported
        ? 'n/a'
        : '${s.languageMatches}/${s.utterances} '
              '(${_percent(s.languageAccuracy)})';
    buffer.writeln(
      '| ${s.engine} | ${s.utterances} | $names | $language | '
      '${s.exactMatches} (${_percent(s.exactMatchRate)}) | '
      '${s.wordErrors}/${s.referenceWords} (${_percent(s.wordErrorRate)}) | '
      '${s.errors} | ${s.p50LatencyMs ?? '-'} | ${s.p95LatencyMs ?? '-'} |',
    );
  }
  return buffer.toString();
}

/// Renders the whole bake-off report: the table over every utterance, one per
/// `lang_hint`, and the decision rule result. [transcriptions] maps each
/// candidate to its transcript set, in report order.
String renderAbReport(
  List<AbUtterance> references,
  Map<String, List<AbTranscription>> transcriptions, {
  Map<String, double> pricePerAudioHour = const <String, double>{},
}) {
  const scorer = AbScorer();
  final overall = <AbEngineScore>[
    for (final entry in transcriptions.entries)
      scorer.score(entry.key, references, entry.value),
  ];
  final buffer = StringBuffer()
    ..writeln('# STT bake-off report')
    ..writeln()
    ..writeln(
      '${references.length} reference utterances; every candidate got the '
      'same audio. Name accuracy: reference names found after case, '
      'punctuation and diacritic folding. Language accuracy: reported '
      'language matches `lang_hint` (`mixed` accepts pl and en); `n/a` marks '
      'a candidate that reports no language, so it is not scored on it.',
    )
    ..writeln()
    ..writeln('## All utterances')
    ..writeln()
    ..write(renderAbReportTable(overall));
  for (final hint in abLangHints) {
    if (!references.any((r) => r.langHint == hint)) continue;
    final rows = <AbEngineScore>[
      for (final entry in transcriptions.entries)
        scorer.scoreByLangHint(entry.key, references, entry.value)[hint]!,
    ];
    buffer
      ..writeln()
      ..writeln('## lang_hint: $hint')
      ..writeln()
      ..write(renderAbReportTable(rows));
  }
  final decision = decideWinner(overall, pricePerAudioHour: pricePerAudioHour);
  buffer
    ..writeln()
    ..writeln('## Decision rule')
    ..writeln()
    ..writeln(
      'Among candidates with STT p95 at or under $sttLatencyBudgetMs ms: '
      'highest name accuracy; a difference under $nameAccuracyTiePoints '
      'points is decided by lower WER, then by price. The owner confirms '
      'the winner.',
    )
    ..writeln();
  for (final step in decision.explanation) {
    buffer.writeln('- $step');
  }
  buffer
    ..writeln()
    ..writeln(
      decision.winner == null
          ? '**Result: no winner from the rule; the owner decides.**'
          : '**Result: ${decision.winner}.**',
    );
  return buffer.toString();
}
