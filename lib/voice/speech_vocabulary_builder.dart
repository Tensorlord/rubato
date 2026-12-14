import 'library_names.dart';
import 'voice_text.dart';

// The rules that turn library names into the ranked speech vocabulary.
// Pure functions: no I/O, no clock. The result is the full
// ranked list; each STT engine takes the first terms its own limit allows and
// leaves out the terms its provider rejects (`vocabulary_limit` in
// speech_recognition.json, GroqSttEngine and its prompt budget), so the cut
// per provider keeps the best-ranked names.

/// The most terms the vocabulary keeps: the largest `vocabulary_limit` the
/// configuration loader accepts, so no provider can ask for more.
const int maxVocabularyTerms = 1000;

/// Ranks the names of the library.
///
/// Order: top artists (most listened first), then followed artists, then the
/// artist names and track titles of the liked tracks by how many liked tracks
/// carry them (an artist with 12 liked tracks before a title that occurs once;
/// equal counts keep the order Spotify returned, newest first). A name that
/// folds (case, diacritics, punctuation) to one already ranked is dropped; the
/// first spelling wins. At most [maxVocabularyTerms] terms.
List<String> rankLibraryTerms(LibraryNames names) {
  final liked = _countedLikedNames(names.likedTracks);
  return _distinct(<String>[
    ...names.topArtists,
    ...names.followedArtists,
    ...liked,
  ]);
}

/// Appends the names seen in the session (search results) after [ranked]:
/// names the library does not already give. Session names never displace a
/// ranked name; they are the whole vocabulary only when no source was read.
List<String> mergeSessionNames(
  List<String> ranked,
  Iterable<String> sessionNames,
) => _distinct(<String>[...ranked, ...sessionNames]);

/// Artist names and track titles of [tracks], most frequent first. Spellings
/// that fold to the same key are one name; its first spelling is kept.
List<String> _countedLikedNames(List<LikedTrackNames> tracks) {
  final spelling = <String, String>{};
  final counts = <String, int>{};
  final order = <String>[]; // keys by first appearance
  for (final track in tracks) {
    final keysInTrack = <String>{};
    for (final raw in <String>[...track.artists, track.title]) {
      final name = _clean(raw);
      if (name.isEmpty) continue;
      final key = _foldKey(name);
      if (!keysInTrack.add(key)) continue; // once per track
      if (!counts.containsKey(key)) {
        spelling[key] = name;
        order.add(key);
      }
      counts[key] = (counts[key] ?? 0) + 1;
    }
  }
  // List.sort is not guaranteed stable; the position keeps equal counts in
  // the order of first appearance.
  final position = <String, int>{
    for (var i = 0; i < order.length; i++) order[i]: i,
  };
  final keys = List<String>.of(order)
    ..sort((a, b) {
      final byCount = counts[b]!.compareTo(counts[a]!);
      return byCount != 0 ? byCount : position[a]!.compareTo(position[b]!);
    });
  return <String>[for (final key in keys) spelling[key]!];
}

/// Trims [names], drops blanks and names that fold to one already seen, and
/// stops at [maxVocabularyTerms].
List<String> _distinct(Iterable<String> names) {
  final seen = <String>{};
  final terms = <String>[];
  for (final raw in names) {
    final name = _clean(raw);
    if (name.isEmpty) continue;
    if (!seen.add(_foldKey(name))) continue;
    terms.add(name);
    if (terms.length == maxVocabularyTerms) break;
  }
  return terms;
}

String _clean(String name) => name.trim();

/// The comparison key of a name. A name made only of punctuation folds to
/// nothing, so it is compared by its lower-case spelling instead of being
/// merged with every other such name.
String _foldKey(String name) {
  final key = normalizeVoiceText(name);
  return key.isEmpty ? name.toLowerCase() : key;
}
