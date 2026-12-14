// The language of an utterance as the host knows it.
//
// An STT backend that reports a language puts it in `SttResult.language`; the
// request builder renders it as data in the request line. The table below is
// the only way in, so no recognised text can ever become the value.

/// The English language name the host passes to the model as data. The only
/// way to obtain one is [UtteranceLanguage.fromReport], which looks the
/// backend's report up in a fixed table; no STT text can enter the name.
final class UtteranceLanguage {
  const UtteranceLanguage._(this.name);

  /// The English name from the table, for example `Polish`.
  final String name;

  /// Maps what an STT backend reports (a name such as `polish` or a code such
  /// as `pl`, any case) to its table entry. Null when the report is absent or
  /// not in the table: the language field is then omitted.
  ///
  /// A BCP 47 tag with a region or script (`pl-PL`, `en_US`), as the Android
  /// recognizer reports it, is read by its primary language subtag.
  static UtteranceLanguage? fromReport(String? reported) {
    if (reported == null) return null;
    final key = reported.trim().toLowerCase();
    final name = _languageTable[key] ?? _languageTable[_primarySubtag(key)];
    return name == null ? null : UtteranceLanguage._(name);
  }

  /// Regex decision record: the grammar is a language tag (two or three
  /// letters, then subtags of letters and digits joined by `-` or `_`), a
  /// closed identifier format; the result is only a key into the fixed table.
  static final RegExp _languageTag = RegExp(
    r'^([a-z]{2,3})(?:[-_][a-z0-9]{2,8})+$',
  );

  static String? _primarySubtag(String key) =>
      _languageTag.firstMatch(key)?.group(1);

  @override
  bool operator ==(Object other) =>
      other is UtteranceLanguage && other.name == name;

  @override
  int get hashCode => name.hashCode;

  @override
  String toString() => 'UtteranceLanguage($name)';
}

/// Protocol constant: report (ISO-639-1 or ISO-639-3 code, or lower-case name)
/// to English name. Groq reports names, ElevenLabs reports ISO-639-3 codes
/// (`eng`, `pol`) whatever the request used (seen in recorded responses).
const Map<String, String> _languageTable = <String, String>{
  'pl': 'Polish',
  'pol': 'Polish',
  'polish': 'Polish',
  'en': 'English',
  'eng': 'English',
  'english': 'English',
  'de': 'German',
  'deu': 'German',
  'german': 'German',
  'fr': 'French',
  'fra': 'French',
  'french': 'French',
  'es': 'Spanish',
  'spa': 'Spanish',
  'spanish': 'Spanish',
  'it': 'Italian',
  'ita': 'Italian',
  'italian': 'Italian',
  'pt': 'Portuguese',
  'por': 'Portuguese',
  'portuguese': 'Portuguese',
  'nl': 'Dutch',
  'nld': 'Dutch',
  'dutch': 'Dutch',
  'cs': 'Czech',
  'ces': 'Czech',
  'czech': 'Czech',
  'sk': 'Slovak',
  'slk': 'Slovak',
  'slovak': 'Slovak',
  'uk': 'Ukrainian',
  'ukr': 'Ukrainian',
  'ukrainian': 'Ukrainian',
  'ru': 'Russian',
  'rus': 'Russian',
  'russian': 'Russian',
};
