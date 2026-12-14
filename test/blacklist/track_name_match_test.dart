// Matching a playing track to blacklist rows by name: title, version
// boundary and artists.
//
// Every expected outcome is written down here by hand from the matching rules
// and their edge cases. None is computed with the code under test.
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/blacklist/track_name_match.dart';

BlacklistEntry _row(String title, String artist, {int id = 0}) =>
    BlacklistEntry(
      trackUri: 'spotify:track:row$id',
      trackName: title,
      artistName: artist,
      addedAt: DateTime.utc(2026),
    );

/// One playing track against a list of rows. The defaults are a valid case
/// (row "Song" by A, a remix of it by A playing); each case changes what it
/// is about.
class _Case {
  _Case(
    this.name, {
    this.rowTitle = 'Song',
    this.rowArtist = 'A',
    List<BlacklistEntry>? rows,
    this.playing = 'Song - Remix',
    this.artists = const <String>['A'],
    required this.expected,
  }) : rows = rows ?? <BlacklistEntry>[_row(rowTitle, rowArtist)];

  final String name;
  final String rowTitle;
  final String rowArtist;

  /// The rows in the repository's list order (newest first).
  final List<BlacklistEntry> rows;
  final String playing;
  final List<String> artists;

  /// The chosen row's index in [rows] and how it matched; null for no match.
  final ({int row, TrackNameMatchKind kind})? expected;
}

const ({int row, TrackNameMatchKind kind}) _version = (
  row: 0,
  kind: TrackNameMatchKind.version,
);
const ({int row, TrackNameMatchKind kind}) _title = (
  row: 0,
  kind: TrackNameMatchKind.title,
);
const ({int row, TrackNameMatchKind kind}) _secondVersion = (
  row: 1,
  kind: TrackNameMatchKind.version,
);
const ({int row, TrackNameMatchKind kind}) _secondTitle = (
  row: 1,
  kind: TrackNameMatchKind.title,
);

const String _tamagotchiArtists = 'TACONAFIDE, Quebonafide, Taco Hemingway';

/// Worked examples of the matching rules.
final List<_Case> _examples = <_Case>[
  _Case(
    'Tamagotchi remix with one more artist',
    rowTitle: 'Tamagotchi',
    rowArtist: _tamagotchiArtists,
    playing: 'Tamagotchi - Remix - 0,25 mg',
    artists: <String>[
      'TACONAFIDE',
      'Quebonafide',
      'Taco Hemingway',
      'Dawid Podsiadło',
    ],
    expected: _version,
  ),
  _Case(
    'Übers Meer piano version',
    rowTitle: 'Übers Meer',
    rowArtist: 'Till Lindemann',
    playing: 'Übers Meer - Piano Version',
    artists: <String>['Till Lindemann'],
    expected: _version,
  ),
  _Case(
    'Übers Meer under another URI',
    rowTitle: 'Übers Meer',
    rowArtist: 'Till Lindemann',
    playing: 'Übers Meer',
    artists: <String>['Till Lindemann'],
    expected: _title,
  ),
  _Case(
    'acoustic version by one of two artists',
    rowArtist: 'A, B',
    playing: 'Song - Acoustic',
    expected: _version,
  ),
  _Case(
    'remix with one artist dropped and the remixer added',
    rowArtist: 'A, B',
    artists: <String>['A', 'C'],
    expected: _version,
  ),
  _Case('en dash', playing: 'Song – Live', expected: _version),
  _Case(
    'wave dash attached to the word',
    playing: 'Song〜Remix〜',
    expected: null,
  ),
  _Case('wave dash after a space', playing: 'Song 〜Remix〜', expected: _version),
  _Case(
    'full-width bracket without a space',
    playing: 'Song（Live）',
    expected: _version,
  ),
  _Case(
    'word prefix: Love Story',
    rowTitle: 'Love',
    playing: 'Love Story',
    expected: null,
  ),
  _Case(
    'dash inside a word: Anti-Hero',
    rowTitle: 'Anti',
    playing: 'Anti-Hero',
    expected: null,
  ),
  _Case(
    'a comma is no boundary',
    rowTitle: 'Hello',
    playing: 'Hello, Goodbye',
    expected: null,
  ),
  _Case('a colon is no boundary', playing: 'Song: Live', expected: null),
  _Case(
    'version without a boundary',
    rowTitle: 'Übers Meer',
    rowArtist: 'Till Lindemann',
    playing: 'Übers Meer Piano Version',
    artists: <String>['Till Lindemann'],
    expected: null,
  ),
  _Case(
    'no artist in common',
    rowTitle: 'Love',
    playing: 'Love - Live',
    artists: <String>['C'],
    expected: null,
  ),
  _Case(
    'a listed remix does not match the base song',
    rowTitle: 'Tamagotchi - Remix',
    playing: 'Tamagotchi',
    expected: null,
  ),
  _Case(
    'a listed remix does not match a sibling version',
    rowTitle: 'Tamagotchi - Remix',
    playing: 'Tamagotchi - Acoustic',
    expected: null,
  ),
  _Case(
    'bracketed subtitle of another song (accepted false skip)',
    rowTitle: 'Love',
    playing: 'Love (Interlude)',
    expected: _version,
  ),
  _Case(
    'the row of the playing version decides over the base row',
    rows: <BlacklistEntry>[_row('Song', 'A'), _row('Song - Live', 'A', id: 1)],
    playing: 'Song - Live',
    expected: _secondTitle,
  ),
];

final List<_Case> _dashBoundaries = <_Case>[
  _Case('hyphen after a space', expected: _version),
  _Case('em dash after a space', playing: 'Song — Remix', expected: _version),
  _Case(
    'wave dash after a space, text attached',
    playing: 'Song 〜Remix',
    expected: _version,
  ),
  _Case(
    'full-width hyphen-minus after a space',
    playing: 'Song －Remix',
    expected: _version,
  ),
  _Case(
    'double oblique hyphen after a space',
    playing: 'Song ⸗ Remix',
    expected: _version,
  ),
  _Case(
    'space before the dash, none after',
    playing: 'Song -Remix',
    expected: _version,
  ),
  _Case(
    'no-break space before the dash',
    playing: 'Song - Remix',
    expected: _version,
  ),
  _Case(
    'ideographic space before the dash',
    playing: 'Song　- Remix',
    expected: _version,
  ),
];

final List<_Case> _bracketBoundaries = <_Case>[
  _Case(
    'round bracket after a space',
    playing: 'Song (Live)',
    expected: _version,
  ),
  _Case('round bracket attached', playing: 'Song(Live)', expected: _version),
  _Case(
    'square bracket after a space',
    playing: 'Song [Live]',
    expected: _version,
  ),
  _Case('square bracket attached', playing: 'Song[Live]', expected: _version),
  _Case('curly bracket', playing: 'Song {Live}', expected: _version),
  _Case(
    'full-width bracket after a space',
    playing: 'Song （Live）',
    expected: _version,
  ),
  _Case('lenticular bracket', playing: 'Song【Live】', expected: _version),
  _Case('corner bracket', playing: 'Song「Live」', expected: _version),
  _Case(
    'low-9 double quotation mark is an opening bracket (accepted)',
    playing: 'Song „Live”',
    expected: _version,
  ),
  _Case(
    'low-9 single quotation mark is an opening bracket (accepted)',
    playing: 'Song ‚Live‘',
    expected: _version,
  ),
];

final List<_Case> _nearMatches = <_Case>[
  _Case('dash attached on both sides', playing: 'Song-Remix', expected: null),
  _Case('dash attached to the title', playing: 'Song- Remix', expected: null),
  _Case('en dash attached', playing: 'Song–Live', expected: null),
  _Case(
    'minus sign is a math symbol, not a dash',
    playing: 'Song − Remix',
    expected: null,
  ),
  _Case('tilde', playing: 'Song ~Remix~', expected: null),
  _Case('slash', playing: 'Song / Remix', expected: null),
  _Case('comma', playing: 'Song, Remix', expected: null),
  _Case('ampersand', playing: 'Song & Remix', expected: null),
  _Case('colon after a space', playing: 'Song : Live', expected: null),
  _Case('apostrophe', playing: "Song 'Live'", expected: null),
  _Case('initial quotation mark', playing: 'Song “Live”', expected: null),
  _Case('angle quotation mark', playing: 'Song «Live»', expected: null),
  _Case('closing bracket alone', playing: 'Song) Live', expected: null),
  _Case('underscore', playing: 'Song _ Live', expected: null),
  _Case('word without a boundary', playing: 'Song Remix', expected: null),
  _Case('longer word', playing: 'Songbird', expected: null),
  _Case(
    'longer word before a boundary',
    playing: 'Songbird - Remix',
    expected: null,
  ),
  _Case(
    'row carries a suffix the version dropped',
    rowTitle: 'Song (feat. B)',
    expected: null,
  ),
];

final List<_Case> _candidates = <_Case>[
  _Case(
    'any boundary counts: the row of a version matches its longer form',
    rowTitle: 'X - Remix',
    playing: 'X - Remix - Radio Edit',
    expected: _version,
  ),
  _Case(
    'any boundary counts: the base row matches a version of a version',
    rowTitle: 'X',
    playing: 'X - Remix - Radio Edit',
    expected: _version,
  ),
  _Case(
    'row with a suffix matches a longer title that starts with it',
    rowTitle: 'Song (feat. B)',
    playing: 'Song (feat. B) - Remix',
    expected: _version,
  ),
  _Case(
    'candidate compared after normalization',
    rowTitle: "Don't Stop!",
    playing: 'DONT   STOP - Live',
    expected: _version,
  ),
  _Case(
    'diacritics survive normalization',
    rowTitle: 'Übers Meer',
    playing: 'übers meer - piano version',
    expected: _version,
  ),
  _Case(
    'a title without the diacritics is another title',
    rowTitle: 'Übers Meer',
    playing: 'Ubers Meer - Piano Version',
    expected: null,
  ),
  _Case(
    'characters outside the basic plane before the boundary',
    rowTitle: '𝔸𝔹 Song',
    playing: '𝔸𝔹 Song (Live)',
    expected: _version,
  ),
];

final List<_Case> _malformed = <_Case>[
  _Case('bracket at position 0', playing: '(Intro) Song', expected: null),
  _Case('dash at position 0', playing: '- Intro Song', expected: null),
  _Case(
    'only a space before the first dash',
    playing: ' - Intro Song',
    expected: null,
  ),
  _Case('title that is only a bracket', playing: '(', expected: null),
  _Case('title that is only a dash', playing: '-', expected: null),
  _Case(
    'a bracket title against a row of the same bracket',
    rowTitle: '(',
    playing: '(',
    expected: null,
  ),
  _Case(
    'rows and titles that normalize to nothing are never equal',
    rowTitle: '!!!',
    playing: '???',
    expected: null,
  ),
  _Case(
    'a row with an empty title against a boundary at position 0',
    rowTitle: '',
    playing: '(Intro)',
    expected: null,
  ),
  _Case('empty playing title', playing: '', expected: null),
  _Case(
    'empty row title and empty playing title',
    rowTitle: '',
    playing: '',
    expected: null,
  ),
  _Case(
    'empty live artist list, equal title',
    playing: 'Song',
    artists: <String>[],
    expected: null,
  ),
  _Case('empty live artist list, version', artists: <String>[], expected: null),
  _Case('blank live artist name', artists: <String>[''], expected: null),
  _Case('blank row artist', rowArtist: '', expected: null),
];

final List<_Case> _titleMatches = <_Case>[
  _Case(
    'case and punctuation ignored',
    rowTitle: "Don't Stop Me Now!",
    rowArtist: 'Queen',
    playing: 'dont stop me now',
    artists: <String>['QUEEN'],
    expected: _title,
  ),
  _Case(
    'apostrophes and spacing ignored',
    rowTitle: "Don't Stop Me Now!",
    rowArtist: 'Queen',
    playing: "don't   stop me now",
    artists: <String>['queen.'],
    expected: _title,
  ),
  _Case(
    'same title by another artist (a cover)',
    rowTitle: "Don't Stop Me Now!",
    rowArtist: 'Queen',
    playing: 'dont stop me now',
    artists: <String>['someone else'],
    expected: null,
  ),
  _Case(
    'equal title with one artist in common',
    rowArtist: 'A, B',
    playing: 'Song',
    artists: <String>['C', 'B'],
    expected: _title,
  ),
];

final List<_Case> _precedence = <_Case>[
  _Case(
    'a title match before an earlier version match',
    rows: <BlacklistEntry>[_row('Song', 'A'), _row('Song - Remix', 'A', id: 1)],
    expected: _secondTitle,
  ),
  _Case(
    'a title match before a later version match',
    rows: <BlacklistEntry>[_row('Song - Remix', 'A'), _row('Song', 'A', id: 1)],
    expected: _title,
  ),
  _Case(
    'the longer version match, listed last',
    rows: <BlacklistEntry>[_row('Song', 'A'), _row('Song - Remix', 'A', id: 1)],
    playing: 'Song - Remix - Radio Edit',
    expected: _secondVersion,
  ),
  _Case(
    'the longer version match, listed first',
    rows: <BlacklistEntry>[_row('Song - Remix', 'A'), _row('Song', 'A', id: 1)],
    playing: 'Song - Remix - Radio Edit',
    expected: _version,
  ),
  _Case(
    'length is that of the normalized title, not of the stored one',
    rows: <BlacklistEntry>[
      _row('Song!!!!!!!!!!!!!!!!!!!!', 'A'),
      _row('Song - Remix', 'A', id: 1),
    ],
    playing: 'Song - Remix - Radio Edit',
    expected: _secondVersion,
  ),
  _Case(
    'two title matches: list order',
    rows: <BlacklistEntry>[_row('Song', 'A'), _row('song!', 'A', id: 1)],
    playing: 'Song',
    expected: _title,
  ),
  _Case(
    'two version matches of one length: list order',
    rows: <BlacklistEntry>[_row('song!', 'A'), _row('Song', 'A', id: 1)],
    expected: _version,
  ),
  _Case(
    'a longer row without a common artist does not take part',
    rows: <BlacklistEntry>[_row('Song - Remix', 'C'), _row('Song', 'A', id: 1)],
    playing: 'Song - Remix - Radio Edit',
    expected: _secondVersion,
  ),
  _Case(
    'a title row without a common artist does not take part',
    rows: <BlacklistEntry>[_row('Song - Remix', 'C'), _row('Song', 'A', id: 1)],
    expected: _secondVersion,
  ),
  _Case('no rows', rows: <BlacklistEntry>[], expected: null),
];

/// 40 words with a boundary between every two: "w00 - w01 - ... - w39".
String _words(int count) =>
    <String>[for (var i = 0; i < count; i++) 'w${i.toString().padLeft(2, '0')}']
        .join(' - ');

final String _longTitle = _words(40);

final List<_Case> _longTitles = <_Case>[
  _Case(
    'the candidate equal to the row title',
    rowTitle: _words(20),
    playing: _longTitle,
    expected: _version,
  ),
  _Case(
    'the first candidate',
    rowTitle: 'w00',
    playing: _longTitle,
    expected: _version,
  ),
  _Case(
    'the last candidate',
    rowTitle: _words(39),
    playing: _longTitle,
    expected: _version,
  ),
  _Case(
    'words from the middle are no candidate',
    rowTitle: 'w01 - w02',
    playing: _longTitle,
    expected: null,
  ),
  _Case(
    'a candidate cut inside a word is none',
    rowTitle: 'w00 - w0',
    playing: _longTitle,
    expected: null,
  ),
  _Case(
    'the longest of several matching candidates',
    rows: <BlacklistEntry>[
      _row(_words(10), 'A'),
      _row(_words(30), 'A', id: 1),
      _row(_words(20), 'A', id: 2),
    ],
    playing: _longTitle,
    expected: _secondVersion,
  ),
];

void main() {
  void table(String description, List<_Case> cases) {
    group(description, () {
      for (final c in cases) {
        test(c.name, () {
          final match = matchTrackName(
            rows: c.rows,
            title: c.playing,
            artistNames: c.artists,
          );

          final expected = c.expected;
          if (expected == null) {
            expect(match?.entry.trackName, isNull);
            return;
          }
          expect(match, isNotNull);
          // By uri: BlacklistEntry equality is the uri.
          expect(match!.entry.trackUri, c.rows[expected.row].trackUri);
          expect(match.kind, expected.kind);
        });
      }
    });
  }

  table('worked examples', _examples);
  table('a dash after whitespace is a version boundary', _dashBoundaries);
  table('an opening bracket is a version boundary', _bracketBoundaries);
  table('what is no version boundary', _nearMatches);
  table('candidate base titles', _candidates);
  table('empty and malformed input', _malformed);
  table('title matches', _titleMatches);
  table('which row is chosen', _precedence);

  group('a long title with a boundary between every word', () {
    test('is at least 200 characters long', () {
      expect(_longTitle.length, greaterThanOrEqualTo(200));
    });
  });
  table('long title candidates', _longTitles);
}
