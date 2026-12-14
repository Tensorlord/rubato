// Text comparison form for recognised and catalogue names.
//
// Used where two spellings of the same words are compared (library
// matching). The result is a comparison key only: it never decides what an
// utterance means and never reaches the model.

/// Maps lower-case letters with diacritics to their ASCII base letters: the
/// Polish alphabet and the Latin letters that commonly occur in artist and
/// track names (Spanish, French, German, Scandinavian, Czech and the like).
const Map<String, String> _diacriticFold = <String, String>{
  'ą': 'a', 'ć': 'c', 'ę': 'e', 'ł': 'l', 'ń': 'n',
  'ó': 'o', 'ś': 's', 'ź': 'z', 'ż': 'z',
  'à': 'a', 'á': 'a', 'â': 'a', 'ã': 'a', 'ä': 'a', 'å': 'a', 'ā': 'a',
  'ă': 'a', 'æ': 'ae', 'ç': 'c', 'č': 'c', 'ď': 'd', 'đ': 'd',
  'è': 'e', 'é': 'e', 'ê': 'e', 'ë': 'e', 'ē': 'e', 'ė': 'e', 'ě': 'e',
  'ğ': 'g', 'ì': 'i', 'í': 'i', 'î': 'i', 'ï': 'i', 'ī': 'i', 'ı': 'i',
  'ň': 'n', 'ñ': 'n', 'ò': 'o', 'ô': 'o', 'õ': 'o', 'ö': 'o', 'ø': 'o',
  'ő': 'o', 'œ': 'oe', 'ř': 'r', 'š': 's', 'ş': 's', 'ß': 'ss', 'ť': 't',
  'ù': 'u', 'ú': 'u', 'û': 'u', 'ü': 'u', 'ū': 'u', 'ů': 'u', 'ű': 'u',
  'ý': 'y', 'ÿ': 'y', 'ž': 'z',
};

/// Folds diacritics in an already lower-case string.
String _foldDiacritics(String input) {
  final buffer = StringBuffer();
  for (final char in input.split('')) {
    buffer.write(_diacriticFold[char] ?? char);
  }
  return buffer.toString();
}

/// Lower-case, fold diacritics, replace everything that is not a letter, digit
/// or space with a space, collapse whitespace.
///
/// Regex decision record: the grammar is the closed character classes `\p{L}`,
/// `\p{N}` and whitespace; the result is a non-authoritative comparison key;
/// the cost is linear in the input, which is a recognised utterance or a
/// catalogue name of bounded length; a character scanner would need the same
/// Unicode category tables the engine already has.
String normalizeVoiceText(String input) {
  final folded = _foldDiacritics(input.toLowerCase());
  final cleaned = folded.replaceAll(RegExp(r'[^\p{L}\p{N} ]', unicode: true), ' ');
  return cleaned.replaceAll(RegExp(r'\s+'), ' ').trim();
}
