import '../core/config.dart';
import '../spotify/models.dart';
import '../spotify/spotify_api.dart';
import '../spotify/spotify_exceptions.dart';
import 'voice_text.dart';

/// What a "play X" candidate is (track → `uris`, the rest → `context_uri`).
enum LibraryCandidateKind { track, artist, album, playlist }

/// One matchable name from the user's library or a search result.
class LibraryCandidate {
  const LibraryCandidate({
    required this.name,
    required this.uri,
    required this.kind,
    this.creators = const <String>[],
  });

  final String name;
  final String uri;
  final LibraryCandidateKind kind;

  /// Who made it: the artists of a track or an album, the owner of a
  /// playlist. Lets "Yesterday Beatles" tell two tracks named "Yesterday"
  /// apart; empty for an artist and for sources that do not know it.
  final List<String> creators;
}

/// How a query resolved against a list of candidates.
sealed class MatchResolution {
  const MatchResolution();
}

/// Exactly one candidate fits.
final class MatchUnique extends MatchResolution {
  const MatchUnique(this.candidate);

  final LibraryCandidate candidate;
}

/// Several candidates fit equally well, best first (source order among equal
/// scores). Nothing may be chosen between them.
final class MatchAmbiguous extends MatchResolution {
  const MatchAmbiguous(this.candidates);

  final List<LibraryCandidate> candidates;
}

/// No candidate reaches the threshold.
final class MatchNone extends MatchResolution {
  const MatchNone();
}

/// Source of "play X" candidates. Tests inject canned lists.
abstract interface class LibraryCandidateSource {
  Future<List<LibraryCandidate>> candidates(String query);
}

/// Rhasspy-pattern fuzzy matcher: the transcript of a
/// proper noun ("play X") is matched against the user's own library/search
/// names instead of being trusted verbatim — a ~30%-misheard name still
/// scores high against the true candidate, which neutralizes most
/// code-switching WER.
///
/// Score = max(token-set overlap, normalized Levenshtein similarity) on the
/// normalized (lowercase, diacritic-folded, punctuation-stripped) forms.
/// A match is accepted only above [threshold] and unambiguous (clear of the
/// runner-up by [ambiguityGap]); otherwise null and the caller falls back
/// to the plain search top-hit flow.
class LibraryMatcher {
  const LibraryMatcher({
    this.threshold = AppConfig.libraryMatchThreshold,
    this.ambiguityGap = AppConfig.libraryMatchAmbiguityGap,
  });

  final double threshold;
  final double ambiguityGap;

  /// Best unambiguous candidate for [query], or null.
  LibraryCandidate? bestMatch(String query, List<LibraryCandidate> candidates) =>
      switch (resolve(query, candidates)) {
        MatchUnique(:final candidate) => candidate,
        _ => null,
      };

  /// Resolves [query] to one candidate, to several that cannot be told apart,
  /// or to none. A candidate is scored by its name and, when it has creators,
  /// by its name followed by them. A candidate whose normalized name (or name
  /// with creators) equals the query wins over longer names that merely
  /// contain it ("Kult" over "Kult Kazika"); two exact candidates are
  /// ambiguous. Otherwise the best is unique only when clear of the others
  /// above the threshold by [ambiguityGap]. Among candidates that tie, the
  /// score of the name with creators decides. Candidates with the same URI
  /// count once.
  MatchResolution resolve(String query, List<LibraryCandidate> candidates) {
    final normalizedQuery = normalizeVoiceText(query);
    if (normalizedQuery.isEmpty) return const MatchNone();

    final seen = <String>{};
    final scored = <_Scored>[];
    var order = 0;
    for (final candidate in candidates) {
      if (candidate.uri.isNotEmpty && !seen.add(candidate.uri)) continue;
      final result = _score(normalizedQuery, candidate, order++);
      if (result.score >= threshold) scored.add(result);
    }
    if (scored.isEmpty) return const MatchNone();
    // Best first; equal scores keep the order the source gave them.
    scored.sort((a, b) {
      final byScore = b.score.compareTo(a.score);
      return byScore != 0 ? byScore : a.order.compareTo(b.order);
    });

    final exact = scored.where((s) => s.exact).toList(growable: false);
    var tied = exact.isNotEmpty
        ? exact
        : scored
            .where((s) => scored.first.score - s.score < ambiguityGap)
            .toList(growable: false);
    if (tied.length > 1) {
      // A query that adds a creator ("yesterday beatles") ties every
      // candidate on the name alone; the full form with creators decides.
      final bestFull = tied.map((s) => s.fullScore).reduce(
            (a, b) => a > b ? a : b,
          );
      tied = tied
          .where((s) => bestFull - s.fullScore < ambiguityGap)
          .toList(growable: false);
    }
    tied = _withoutRepeatedRecordings(tied);
    if (tied.length == 1) return MatchUnique(tied.single.candidate);
    return MatchAmbiguous(
      tied.map((s) => s.candidate).toList(growable: false),
    );
  }

  /// Tracks of the same title by the same artists are one recording that
  /// Spotify lists once per release (single, album, deluxe edition): the
  /// first in the source's order stands for them, so a request that names the
  /// title and the artist is not ambiguous between releases. A track without
  /// known creators, and every other kind, is never merged.
  static List<_Scored> _withoutRepeatedRecordings(List<_Scored> tied) {
    final seen = <String>{};
    return <_Scored>[
      for (final scored in tied)
        if (scored.candidate.kind != LibraryCandidateKind.track ||
            scored.candidate.creators.isEmpty ||
            seen.add(_recordingKey(scored.candidate)))
          scored,
    ];
  }

  static String _recordingKey(LibraryCandidate candidate) {
    final creators = candidate.creators.map(normalizeVoiceText).toList()
      ..sort();
    return '${normalizeVoiceText(candidate.name)}|${creators.join('|')}';
  }

  static _Scored _score(
    String normalizedQuery,
    LibraryCandidate candidate,
    int order,
  ) {
    final names = <String>[
      normalizeVoiceText(candidate.name),
      if (candidate.creators.isNotEmpty)
        normalizeVoiceText(
          '${candidate.name} ${candidate.creators.join(' ')}',
        ),
    ];
    var score = 0.0;
    var exact = false;
    for (final name in names) {
      final value = similarity(normalizedQuery, name);
      if (value > score) score = value;
      if (name == normalizedQuery) exact = true;
    }
    return _Scored(
      candidate,
      score,
      similarity(normalizedQuery, names.last),
      exact,
      order,
    );
  }

  /// Similarity of two already-normalized strings, 0..1.
  static double similarity(String a, String b) {
    if (a == b) return 1.0;
    if (a.isEmpty || b.isEmpty) return 0.0;
    final lev =
        1.0 - _levenshtein(a, b) / (a.length > b.length ? a.length : b.length);
    final token = _tokenOverlap(a, b);
    return lev > token ? lev : token;
  }

  /// Fraction of the shorter side's tokens present in the other side
  /// ("the weeknd" vs "weeknd" → 1.0; handles STT dropping/adding filler). A
  /// token is present when the other side has it or a token within
  /// [_tokenSimilarity] of it, so one misheard letter in a name ("adel" for
  /// "adele") still counts.
  static double _tokenOverlap(String a, String b) {
    final aTokens = a.split(' ').toSet();
    final bTokens = b.split(' ').toSet();
    final smaller = aTokens.length <= bTokens.length ? aTokens : bTokens;
    final larger = identical(smaller, aTokens) ? bTokens : aTokens;
    if (smaller.isEmpty) return 0.0;
    final hits = smaller
        .where((token) => larger.any((other) => _sameToken(token, other)))
        .length;
    return hits / smaller.length;
  }

  /// Lowest character similarity at which two single words count as one: one
  /// edit in a word of five or more letters (four against five also passes).
  /// Shorter words must be equal, so "next" does not match "text".
  static const double _tokenSimilarity = 0.8;

  static bool _sameToken(String a, String b) {
    if (a == b) return true;
    final longer = a.length > b.length ? a.length : b.length;
    if (longer < 5) return false;
    return 1.0 - _levenshtein(a, b) / longer >= _tokenSimilarity;
  }

  /// Classic Levenshtein distance (O(n·m) — candidate lists are ≤ a few
  /// dozen short names, so no banding needed).
  static int _levenshtein(String a, String b) {
    var previous = List<int>.generate(b.length + 1, (i) => i);
    for (var i = 1; i <= a.length; i++) {
      final current = List<int>.filled(b.length + 1, 0)..[0] = i;
      for (var j = 1; j <= b.length; j++) {
        final substitution = previous[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1);
        final deletion = previous[j] + 1;
        final insertion = current[j - 1] + 1;
        current[j] = substitution < deletion
            ? (substitution < insertion ? substitution : insertion)
            : (deletion < insertion ? deletion : insertion);
      }
      previous = current;
    }
    return previous[b.length];
  }
}

class _Scored {
  const _Scored(
    this.candidate,
    this.score,
    this.fullScore,
    this.exact,
    this.order,
  );

  final LibraryCandidate candidate;

  /// Best score over the name alone and the name with creators.
  final double score;

  /// Score of the name with creators (the name when there are none).
  final double fullScore;
  final bool exact;
  final int order;
}

/// Why a search for candidates produced none.
enum CandidateSearchFailure { authorizationRequired, rateLimited, unavailable }

/// The result of looking for candidates of one kind: the candidates, or the
/// reason the search could not answer (which is not the same as "nothing
/// matches").
sealed class CandidateSearch {
  const CandidateSearch();
}

final class CandidatesFound extends CandidateSearch {
  const CandidatesFound(this.candidates);

  final List<LibraryCandidate> candidates;
}

final class CandidateSearchFailed extends CandidateSearch {
  const CandidateSearchFailed(this.reason);

  final CandidateSearchFailure reason;
}

/// Source of candidates of one requested kind that reports a failed search
/// instead of answering from stale names.
abstract interface class KindCandidateSource {
  Future<CandidateSearch> find(String query, LibraryCandidateKind kind);
}

/// Candidate source over `SpotifyApi.search` with an in-memory cache of
/// previously seen names (found by Search or cached): every search
/// result is remembered, so repeat commands match against the names the
/// user actually plays even when a fresh search is unavailable.
class SearchCandidateSource
    implements LibraryCandidateSource, KindCandidateSource {
  SearchCandidateSource({required this.api});

  final SpotifyApi api;

  /// Names seen in previous searches (a session cache; nothing is
  /// persisted).
  final List<LibraryCandidate> cache = <LibraryCandidate>[];

  @override
  Future<List<LibraryCandidate>> candidates(String query) async {
    try {
      final result = await api.search(query);
      final fresh = <LibraryCandidate>[
        for (final track in result.tracks)
          LibraryCandidate(
            name: track.name,
            uri: track.uri,
            kind: LibraryCandidateKind.track,
          ),
        for (final artist in result.artists)
          LibraryCandidate(
            name: artist.name,
            uri: artist.uri,
            kind: LibraryCandidateKind.artist,
          ),
        for (final album in result.albums)
          LibraryCandidate(
            name: album.name,
            uri: album.uri,
            kind: LibraryCandidateKind.album,
          ),
      ];
      for (final candidate in fresh) {
        if (!cache.any((c) => c.uri == candidate.uri)) cache.add(candidate);
      }
      return <LibraryCandidate>[
        ...fresh,
        ...cache.where((c) => !fresh.any((f) => f.uri == c.uri)),
      ];
    } on Exception {
      // Search down (offline / 429-exhausted): match against the cache.
      return List<LibraryCandidate>.of(cache);
    }
  }

  /// Live search for [kind] only (that result list alone is requested), in the
  /// order Spotify ranks them. It neither reads nor fills the session cache:
  /// a failed search is reported, never answered from names seen earlier.
  /// Entries without a name or without a URI of [kind] are dropped.
  @override
  Future<CandidateSearch> find(String query, LibraryCandidateKind kind) async {
    final SearchResponse result;
    try {
      result = await api.search(
        query,
        types: <SearchType>[SearchType.values.byName(kind.name)],
      );
    } on AuthRequiredException {
      return const CandidateSearchFailed(
        CandidateSearchFailure.authorizationRequired,
      );
    } on RateLimitedException {
      return const CandidateSearchFailed(CandidateSearchFailure.rateLimited);
    } on SpotifyApiException catch (error) {
      return CandidateSearchFailed(switch (error.statusCode) {
        401 => CandidateSearchFailure.authorizationRequired,
        429 => CandidateSearchFailure.rateLimited,
        _ => CandidateSearchFailure.unavailable,
      });
    } on Exception {
      return const CandidateSearchFailed(CandidateSearchFailure.unavailable);
    }
    final prefix = 'spotify:${kind.name}:';
    final all = switch (kind) {
      LibraryCandidateKind.track => <LibraryCandidate>[
          for (final track in result.tracks)
            LibraryCandidate(
              name: track.name,
              uri: track.uri,
              kind: kind,
              creators: _names(track.artists),
            ),
        ],
      LibraryCandidateKind.artist => <LibraryCandidate>[
          for (final artist in result.artists)
            LibraryCandidate(name: artist.name, uri: artist.uri, kind: kind),
        ],
      LibraryCandidateKind.album => <LibraryCandidate>[
          for (final album in result.albums)
            LibraryCandidate(
              name: album.name,
              uri: album.uri,
              kind: kind,
              creators: _names(album.artists),
            ),
        ],
      LibraryCandidateKind.playlist => <LibraryCandidate>[
          for (final playlist in result.playlists)
            LibraryCandidate(
              name: playlist.name,
              uri: playlist.uri,
              kind: kind,
              creators: <String>[
                if (playlist.ownerName != null) playlist.ownerName!,
              ],
            ),
        ],
    };
    return CandidatesFound(<LibraryCandidate>[
      for (final candidate in all)
        if (candidate.name.isNotEmpty && candidate.uri.startsWith(prefix))
          candidate,
    ]);
  }

  static List<String> _names(List<ArtistSummary> artists) => <String>[
        for (final artist in artists)
          if (artist.name.isNotEmpty) artist.name,
      ];
}
