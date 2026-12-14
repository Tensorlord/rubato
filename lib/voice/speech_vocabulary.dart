/// The read port through which the STT engines obtain the names they should
/// expect: ranked, de-duplicated terms, most important first. Engines take
/// the current terms at each request, so `transcribe` keeps its signature and
/// the offline engines ignore the vocabulary. No Flutter import.
abstract interface class SpeechVocabulary {
  /// The terms right now, best first; empty when nothing is known. Reading
  /// never waits for a refresh and never throws.
  List<String> currentTerms();
}

/// A vocabulary with no terms: recognition then goes without a prompt.
final class EmptySpeechVocabulary implements SpeechVocabulary {
  const EmptySpeechVocabulary();

  @override
  List<String> currentTerms() => const <String>[];
}
