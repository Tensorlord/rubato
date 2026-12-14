/// Matching a playing track to blacklist rows by name: its title, a version
/// of its title, and its artists.
library;

import 'blacklist_repository.dart';

/// How a blacklist row names the playing track.
enum TrackNameMatchKind {
  /// The playing title equals the row title.
  title,

  /// The playing title starts with the row title at a version boundary: the
  /// track is a version of the listed song.
  version,
}

typedef TrackNameMatch = ({BlacklistEntry entry, TrackNameMatchKind kind});

/// The row of [rows] (in repository list order) that names the track playing
/// as [title] by [artistNames], or null.
///
/// A row matches by title when both titles are equal after
/// [normalizeForNameMatch], and as a version when the part of [title] before
/// one of its version boundaries equals the row title after the same
/// normalization. Either way the row's artists must share at least one name
/// with [artistNames], the live track's artists one by one
/// ([artistNamesOverlap]). A title or row title that normalizes to nothing
/// carries no identity.
///
/// Among several matching rows a title match comes before a version match, a
/// version match with a longer normalized row title before a shorter one, and
/// otherwise the earlier row.
TrackNameMatch? matchTrackName({
  required List<BlacklistEntry> rows,
  required String title,
  required List<String> artistNames,
}) {
  final playingTitle = normalizeForNameMatch(title);
  final baseTitles = _candidateBaseTitles(title)
      .map(normalizeForNameMatch)
      .toSet();
  BlacklistEntry? version;
  var versionTitleLength = 0;
  for (final row in rows) {
    final rowTitle = normalizeForNameMatch(row.trackName);
    if (rowTitle.isEmpty) continue;
    final sameTitle = rowTitle == playingTitle;
    if (!sameTitle && !baseTitles.contains(rowTitle)) continue;
    if (!artistNamesOverlap(artistNames, <String>[row.artistName])) continue;
    if (sameTitle) return (entry: row, kind: TrackNameMatchKind.title);
    if (rowTitle.length > versionTitleLength) {
      version = row;
      versionTitleLength = rowTitle.length;
    }
  }
  if (version == null) return null;
  return (entry: version, kind: TrackNameMatchKind.version);
}

// The version boundary reads Spotify's display title, which is open text, so
// it is decided by character category, never by a word list, which would miss
// any phrasing it did not anticipate. Each pattern tests one character
// for membership in a complete Unicode general category or in whitespace; no
// character is listed and no word is read.
final RegExp _dash = RegExp(r'\p{Pd}', unicode: true);
final RegExp _openingBracket = RegExp(r'\p{Ps}', unicode: true);
final RegExp _whitespace = RegExp(r'\s', unicode: true);

/// The parts of [title] before each version boundary: a dash directly preceded
/// by whitespace, or an opening bracket. One pass over the code points of the
/// title, at most one candidate per boundary character.
Iterable<String> _candidateBaseTitles(String title) sync* {
  var offset = 0;
  var afterWhitespace = false;
  for (final codePoint in title.runes) {
    final character = String.fromCharCode(codePoint);
    if (_openingBracket.hasMatch(character) ||
        (afterWhitespace && _dash.hasMatch(character))) {
      yield title.substring(0, offset);
    }
    afterWhitespace = _whitespace.hasMatch(character);
    offset += character.length;
  }
}
