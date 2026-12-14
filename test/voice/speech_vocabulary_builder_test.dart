// Vocabulary rules. Expected lists are written from the intended ranking and
// folding rules, not produced by the builder.
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/groq_stt_engine.dart';
import 'package:rubato/voice/library_names.dart';
import 'package:rubato/voice/speech_vocabulary_builder.dart';

LikedTrackNames _liked(
  String title, [
  List<String> artists = const <String>[],
]) => LikedTrackNames(title: title, artists: artists);

LibraryNames _names({
  List<String> top = const <String>[],
  List<String> followed = const <String>[],
  List<LikedTrackNames> liked = const <LikedTrackNames>[],
}) => LibraryNames(
  likedTracks: liked,
  topArtists: top,
  followedArtists: followed,
  outcomes: const <LibrarySource, SourceOutcome>{},
);

void main() {
  group('rankLibraryTerms', () {
    test('top artists, then followed artists, then liked-track names', () {
      final terms = rankLibraryTerms(
        _names(
          top: <String>['Mata', 'Taco Hemingway'],
          followed: <String>['Quebonafide'],
          liked: <LikedTrackNames>[
            _liked('Szklanki', <String>['Dawid Podsiadło']),
          ],
        ),
      );

      expect(terms, <String>[
        'Mata',
        'Taco Hemingway',
        'Quebonafide',
        'Dawid Podsiadło',
        'Szklanki',
      ]);
    });

    test(
      'liked-track names are ordered by how many liked tracks carry them',
      () {
        // Beatles on 3 tracks, Queen on 2, every title once. Equal counts keep
        // the order Spotify returned (newest first): Hey Jude, Let It Be, ...
        final terms = rankLibraryTerms(
          _names(
            liked: <LikedTrackNames>[
              _liked('Hey Jude', <String>['The Beatles']),
              _liked('Bohemian Rhapsody', <String>['Queen']),
              _liked('Let It Be', <String>['The Beatles']),
              _liked('Radio Ga Ga', <String>['Queen']),
              _liked('Yesterday', <String>['The Beatles']),
            ],
          ),
        );

        expect(terms, <String>[
          'The Beatles',
          'Queen',
          'Hey Jude',
          'Bohemian Rhapsody',
          'Let It Be',
          'Radio Ga Ga',
          'Yesterday',
        ]);
      },
    );

    test('a track counts once for an artist listed twice on it', () {
      final terms = rankLibraryTerms(
        _names(
          liked: <LikedTrackNames>[
            _liked('Solo', <String>['Ada', 'Ada']),
            _liked('Duet', <String>['Bo']),
            _liked('Trio', <String>['Bo']),
          ],
        ),
      );

      expect(terms.first, 'Bo');
    });

    test('a name that differs only by case, diacritics or punctuation is '
        'dropped and the first spelling wins', () {
      final terms = rankLibraryTerms(
        _names(
          top: <String>['Beyoncé', 'Sigur Rós'],
          followed: <String>['BEYONCE', 'sigur ros', 'Guns N\' Roses'],
          liked: <LikedTrackNames>[
            _liked('Zażółć', <String>['Guns N Roses']),
            _liked('ZAZOLC', <String>['Motörhead']),
            _liked('Ace of Spades', <String>['MOTORHEAD']),
          ],
        ),
      );

      expect(terms, <String>[
        'Beyoncé',
        'Sigur Rós',
        'Guns N\' Roses',
        'Zażółć',
        'Motörhead',
        'Ace of Spades',
      ]);
    });

    test('spellings that fold together count as one liked name', () {
      // "Café" twice and "Cafe" once is one name on 3 tracks, ahead of
      // "Other" on 2 tracks.
      final terms = rankLibraryTerms(
        _names(
          liked: <LikedTrackNames>[
            _liked('One', <String>['Other']),
            _liked('Two', <String>['Café']),
            _liked('Three', <String>['Other']),
            _liked('Four', <String>['Cafe']),
            _liked('Five', <String>['Café']),
          ],
        ),
      );

      expect(terms.take(2), <String>['Café', 'Other']);
    });

    test('names made only of punctuation stay distinct', () {
      final terms = rankLibraryTerms(
        _names(top: <String>['!!!', '???', '!!!']),
      );

      expect(terms, <String>['!!!', '???']);
    });

    test('blank names are dropped and the others trimmed', () {
      final terms = rankLibraryTerms(
        _names(
          top: <String>['  Mata  ', '', '   '],
          liked: <LikedTrackNames>[
            _liked(' ', <String>['']),
          ],
        ),
      );

      expect(terms, <String>['Mata']);
    });

    test('nothing read gives an empty vocabulary', () {
      expect(rankLibraryTerms(_names()), isEmpty);
    });

    test('the list is cut at the largest provider limit, keeping the best', () {
      final terms = rankLibraryTerms(
        _names(top: <String>[for (var i = 0; i < 1200; i++) 'Artist $i']),
      );

      expect(terms, hasLength(1000));
      expect(terms.first, 'Artist 0');
      expect(terms.last, 'Artist 999');
    });
  });

  group('per-provider cut', () {
    test('a provider that takes n terms gets the n best-ranked', () {
      final terms = rankLibraryTerms(
        _names(
          top: <String>['Mata', 'Taco Hemingway'],
          followed: <String>['Quebonafide'],
        ),
      );

      expect(buildGroqPrompt(terms, limit: 2), 'Mata, Taco Hemingway');
    });
  });

  group('mergeSessionNames', () {
    test('session names follow the ranked names and skip the ones already '
        'there', () {
      final merged = mergeSessionNames(
        <String>['Mata', 'Quebonafide'],
        <String>['QUEBONAFIDE', 'Pezet', 'Mata '],
      );

      expect(merged, <String>['Mata', 'Quebonafide', 'Pezet']);
    });

    test('with no library names the session names are the vocabulary', () {
      expect(
        mergeSessionNames(const <String>[], <String>['Pezet', 'Sokół']),
        <String>['Pezet', 'Sokół'],
      );
    });
  });
}
