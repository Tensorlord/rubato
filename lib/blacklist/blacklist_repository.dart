/// Blacklist persistence contract.
///
/// This file defines ONLY the interface and its value types — the UI
/// (lib/ui/screens/blacklist_screen.dart + BlacklistController) is written
/// against it. The real SQLite store (db `blacklist.db`, schema v4) implements this
/// interface, so composition can select durable storage without touching UI.
library;

import 'package:flutter/foundation.dart';

/// One blacklisted track — a `blacklisted_tracks` row.
@immutable
class BlacklistEntry {
  const BlacklistEntry({
    required this.trackUri,
    required this.trackName,
    required this.artistName,
    required this.addedAt,
    this.autoSkip = true,
    this.unlike = false,
  });

  /// Spotify track uri — the primary key (`track_uri TEXT PRIMARY KEY`).
  final String trackUri;

  final String trackName;

  final String artistName;

  final DateTime addedAt;

  /// Per-track `auto_skip` (schema default 1): the auto-skip loop skips this
  /// track on detection when true.
  final bool autoSkip;

  /// Per-track `unlike` (schema default 0): additionally remove the track
  /// from the user's library (recommendation signal only — never playback).
  final bool unlike;

  BlacklistEntry copyWith({bool? autoSkip, bool? unlike}) => BlacklistEntry(
    trackUri: trackUri,
    trackName: trackName,
    artistName: artistName,
    addedAt: addedAt,
    autoSkip: autoSkip ?? this.autoSkip,
    unlike: unlike ?? this.unlike,
  );

  /// Identity is the uri (the primary key) — used by list keys and tests.
  @override
  bool operator ==(Object other) =>
      other is BlacklistEntry && other.trackUri == trackUri;

  @override
  int get hashCode => trackUri.hashCode;
}

/// Global defaults applied to newly blacklisted tracks — the `settings`
/// table rows `default_auto_skip` / `default_unlike` / `match_by_name_only`
/// (schema defaults: skip on, unlike off, name matching off).
@immutable
class BlacklistDefaults {
  const BlacklistDefaults({
    this.autoSkipNewTracks = true,
    this.unlikeNewTracks = false,
    this.matchByNameOnly = false,
  });

  final bool autoSkipNewTracks;
  final bool unlikeNewTracks;

  /// "Match by name and versions": also match the LIVE playing track
  /// (`currently-playing`) against the blacklist by title and artists when no
  /// row has its uri, so another release and the versions of a listed song are
  /// skipped too. Never applied to
  /// event metadata. Opt-in because a release or version with a matching title
  /// can be one the user wants.
  final bool matchByNameOnly;

  @override
  bool operator ==(Object other) =>
      other is BlacklistDefaults &&
      other.autoSkipNewTracks == autoSkipNewTracks &&
      other.unlikeNewTracks == unlikeNewTracks &&
      other.matchByNameOnly == matchByNameOnly;

  @override
  int get hashCode =>
      Object.hash(autoSkipNewTracks, unlikeNewTracks, matchByNameOnly);
}

/// Persistence boundary for the blacklist manager screen.
///
/// Implementations: [InMemoryBlacklistRepository] for tests and the SQLite
/// store for production.
abstract interface class BlacklistRepository {
  /// All entries, newest first (display order is the repository's job so
  /// the UI stays a dumb renderer).
  Future<List<BlacklistEntry>> list();

  /// Inserts (or replaces) an entry. Re-adding a known uri resets the row
  /// (including its toggles) to the given entry — the add path applies the
  /// global defaults before calling this.
  Future<void> add(BlacklistEntry entry);

  /// Deletes the entry with this uri; unknown uris are a no-op.
  Future<void> remove(String trackUri);

  /// The entry with this uri, or null when it is not blacklisted
  /// (the auto-skip loop's authoritative lookup).
  Future<BlacklistEntry?> byUri(String trackUri);

  /// Flips the per-track auto-skip flag.
  Future<void> setAutoSkip(String trackUri, {required bool enabled});

  /// Flips the per-track unlike flag.
  Future<void> setUnlike(String trackUri, {required bool enabled});

  /// Current global defaults (new-entry flags + match-by-name mode).
  Future<BlacklistDefaults> defaults();

  /// Sets whether new entries auto-skip by default.
  Future<void> setDefaultAutoSkip({required bool enabled});

  /// Sets whether new entries are un-liked by default.
  Future<void> setDefaultUnlike({required bool enabled});

  /// Sets whether track detection may fall back to normalized name matching.
  Future<void> setMatchByNameOnly({required bool enabled});

  /// Writes a blacklist row and invalidates older receipts for its URI in one
  /// durable decision. Implementations that are only test doubles may retain
  /// this state in process, but production must make the whole change atomic.
  Future<void> addAndRevokeOlderReceipts({
    required BlacklistEntry entry,
    required int admissionSequence,
  });

  /// Allocates the next global admission sequence and writes the blacklist
  /// row plus its older-receipt revocation in one durable transaction.
  /// The returned sequence is the cutoff that was committed.
  Future<int> commitBlacklistEntryAndRevokeOlderReceipts(BlacklistEntry entry);

  /// Durably reserves a request before asynchronous resolution or dispatch.
  Future<void> admitReceipt(BlacklistRequestReceipt receipt);

  /// Persists a resolved/prepared receipt before a provider mutation begins.
  Future<void> prepareReceipt(BlacklistRequestReceipt receipt);

  /// Persists delivery/allowance and occurrence-binding changes together.
  Future<void> updateReceipt(BlacklistRequestReceipt receipt);

  /// Persists a terminal receipt and its optional single binding reassignment
  /// as one durable decision. Failure changes neither receipt, leaving later
  /// recovery able to make the same eligible reassignment.
  Future<void> updateReceiptsAtomically({
    required BlacklistRequestReceipt primary,
    BlacklistRequestReceipt? reassigned,
  });

  /// The restart seam. Consumers reconcile these records with fresh context;
  /// retrieval itself never recreates permissions or sends work.
  Future<List<BlacklistRequestReceipt>> restoreReceipts();

  /// One receipt by identity, or null when it was never admitted or has been
  /// deleted. Hot paths that act on one request use this, not the full list.
  Future<BlacklistRequestReceipt?> restoreReceipt(String requestId);

  /// Deletes, with their history, the receipts that can no longer spend or
  /// protect anything and whose own lifetime (`expiresAt`) is over at [now]:
  /// terminal, expired, and consumed with a closed binding. Receipts that are
  /// pending, provisionally bound or hold an open binding stay, as does the
  /// receipt with the highest admission sequence, so order never repeats.
  /// Returns the number of receipts deleted.
  Future<int> deleteSettledReceipts({required DateTime now});

  /// The last policy-owned playback observation. It is independent from a
  /// receipt because an ordinary track departure can be the restart baseline
  /// for a later requested track.
  Future<BlacklistPlaybackSelectionCheckpoint?>
  restorePlaybackSelectionCheckpoint();

  /// Replaces the single sanitized selection checkpoint as part of local
  /// policy reconciliation. It contains no provider payload or credential.
  Future<void> savePlaybackSelectionCheckpoint(
    BlacklistPlaybackSelectionCheckpoint checkpoint,
  );

  /// Returns the latest blacklist-command sequence for [trackUri].
  Future<int?> revocationCutoff(String trackUri);

  /// Highest durable order known to the journal or a blacklist revocation.
  /// Admission must advance beyond both, including when no earlier receipt
  /// exists yet, so a subsequent explicit request is not mistaken for older
  /// delayed work.
  Future<int> highestAdmissionSequence();
}

/// A receipt admission conflicts with an existing request identity or its
/// authorization-session admission order. This is the in-memory equivalent
/// of SQLite's primary-key and composite unique-index rejection.
class DuplicateBlacklistReceiptAdmissionException implements Exception {
  const DuplicateBlacklistReceiptAdmissionException();
}

enum BlacklistRequestKind { directPlay, queue }

enum BlacklistReceiptDelivery {
  admitted,
  prepared,
  dispatched,
  accepted,
  uncertain,
  rejected,
  cancelledBeforeDispatch,
}

enum BlacklistReceiptAllowance {
  pending,
  provisionallyBound,
  consumed,
  cancelled,
  revoked,
  expired,
}

/// Sanitized durable request-journal record. It deliberately excludes audio,
/// parser payloads and credentials.
@immutable
class BlacklistRequestReceipt {
  const BlacklistRequestReceipt({
    required this.requestId,
    required this.kind,
    required this.admissionSequence,
    required this.authorizationSessionId,
    required this.createdAt,
    required this.expiresAt,
    required this.delivery,
    required this.allowance,
    this.resolvedTrackUri,
    this.targetDeviceId,
    this.boundOccurrenceId,
    this.boundOccurrenceStartedAt,
    this.boundOccurrenceEndedAt,
    this.bindingHistory = const <BlacklistReceiptBinding>[],
    this.observationHistory = const <BlacklistReceiptObservation>[],
    this.lastCheckpointAt,
  });

  final String requestId;
  final BlacklistRequestKind kind;
  final int admissionSequence;
  final String authorizationSessionId;
  final DateTime createdAt;
  final DateTime expiresAt;
  final BlacklistReceiptDelivery delivery;
  final BlacklistReceiptAllowance allowance;
  final String? resolvedTrackUri;
  final String? targetDeviceId;
  final String? boundOccurrenceId;
  final DateTime? boundOccurrenceStartedAt;
  final DateTime? boundOccurrenceEndedAt;
  final List<BlacklistReceiptBinding> bindingHistory;
  final List<BlacklistReceiptObservation> observationHistory;
  final DateTime? lastCheckpointAt;

  BlacklistRequestReceipt copyWith({
    BlacklistReceiptDelivery? delivery,
    BlacklistReceiptAllowance? allowance,
    DateTime? expiresAt,
    String? resolvedTrackUri,
    String? targetDeviceId,
    String? boundOccurrenceId,
    DateTime? boundOccurrenceStartedAt,
    DateTime? boundOccurrenceEndedAt,
    bool clearBoundOccurrenceEndedAt = false,
    List<BlacklistReceiptBinding>? bindingHistory,
    List<BlacklistReceiptObservation>? observationHistory,
    DateTime? lastCheckpointAt,
  }) => BlacklistRequestReceipt(
    requestId: requestId,
    kind: kind,
    admissionSequence: admissionSequence,
    authorizationSessionId: authorizationSessionId,
    createdAt: createdAt,
    expiresAt: expiresAt ?? this.expiresAt,
    delivery: delivery ?? this.delivery,
    allowance: allowance ?? this.allowance,
    resolvedTrackUri: resolvedTrackUri ?? this.resolvedTrackUri,
    targetDeviceId: targetDeviceId ?? this.targetDeviceId,
    boundOccurrenceId: boundOccurrenceId ?? this.boundOccurrenceId,
    boundOccurrenceStartedAt:
        boundOccurrenceStartedAt ?? this.boundOccurrenceStartedAt,
    boundOccurrenceEndedAt: clearBoundOccurrenceEndedAt
        ? null
        : boundOccurrenceEndedAt ?? this.boundOccurrenceEndedAt,
    bindingHistory: bindingHistory ?? this.bindingHistory,
    observationHistory: observationHistory ?? this.observationHistory,
    lastCheckpointAt: lastCheckpointAt ?? this.lastCheckpointAt,
  );
}

/// One locally inferred occurrence binding. It is deliberately not a Spotify
/// queue-position or provider identity.
@immutable
class BlacklistReceiptBinding {
  const BlacklistReceiptBinding({
    required this.occurrenceId,
    required this.startedAt,
    this.endedAt,
  });
  final String occurrenceId;
  final DateTime startedAt;
  final DateTime? endedAt;
}

/// Evidence retained for restart reconciliation. This carries only local
/// occurrence metadata, never provider payloads or credentials.
@immutable
class BlacklistReceiptObservation {
  const BlacklistReceiptObservation({
    required this.observedAt,
    required this.observedOccurrenceId,
  });
  final DateTime observedAt;
  final String observedOccurrenceId;
}

/// Durable local evidence for occurrence inference after a process restart.
///
/// This is deliberately an observation checkpoint, not a claim about a
/// Spotify queue slot. It lets policy distinguish saved Y -> fresh X from a
/// duplicate saved X -> fresh X without inventing a boundary.
@immutable
class BlacklistPlaybackSelectionCheckpoint {
  const BlacklistPlaybackSelectionCheckpoint({
    required this.authorizationSessionId,
    required this.sourceGeneration,
    required this.deviceId,
    required this.observedAt,
    required this.status,
    this.trackUri,
    this.occurrenceId,
    this.progressMs,
    this.durationMs,
    this.repeatOne = false,
    this.isPlaying,
    this.ambiguityStartedAt,
  });

  final String authorizationSessionId;
  final int sourceGeneration;
  final String? deviceId;
  final DateTime observedAt;
  final BlacklistPlaybackSelectionStatus status;
  final String? trackUri;
  final String? occurrenceId;
  final int? progressMs;
  final int? durationMs;
  final bool repeatOne;
  final bool? isPlaying;
  final DateTime? ambiguityStartedAt;
}

/// The only persisted classifications needed to resume conservative local
/// occurrence handling. Source errors never become authorization failures.
enum BlacklistPlaybackSelectionStatus {
  activeTrack,
  unavailable,
  nonTrack,
  ambiguity,
  authorizationEnded,
}

/// Normalizes a title/artist string for comparison by name: case-folded,
/// apostrophes dropped, remaining punctuation/symbols turned to spaces,
/// internal whitespace collapsed. BOTH sides of every comparison (stored rows
/// and the playing track) go through this one function so there is no drift
/// between them.
String normalizeForNameMatch(String raw) => raw
    .toLowerCase()
    // Apostrophes are intra-word: dropping them keeps "don't"/"dont"
    // equal, whereas spacing them apart would produce different tokens.
    .replaceAll(RegExp("['’`´]"), '')
    .replaceAll(RegExp(r'[\p{P}\p{S}]', unicode: true), ' ')
    .replaceAll(RegExp(r'\s+'), ' ')
    .trim();

/// True when the two artist-name lists denote at least one common artist.
///
/// A pair of names overlaps when — after [normalizeForNameMatch] (case
/// folding included), same as every other comparison in this package — all
/// whitespace-separated TOKENS of either name are contained in the other's:
/// "Queen" overlaps "Queen & David Bowie" on its featured credit, while
/// "Sia" does not overlap "Asia" because tokens are compared, never
/// substrings (word boundaries must matter). Blank names carry no identity
/// and never match.
///
/// Used by the add path's search-resolve plausibility check so a cover /
/// original pair that only shares a title is rejected instead of becoming
/// a blacklist entry that skips music the user never asked to skip, by the match of the playing track
/// against the rows by name (the auto-skip loop) and by the current-playback
/// exemption.
bool artistNamesOverlap(Iterable<String> left, Iterable<String> right) {
  Set<String> tokenSet(String artist) =>
      normalizeForNameMatch(artist).split(' ').toSet()..remove('');
  final rightTokens = right.map(tokenSet).where((s) => s.isNotEmpty).toList();
  for (final l in left) {
    final lTokens = tokenSet(l);
    if (lTokens.isEmpty) continue;
    for (final rTokens in rightTokens) {
      if (lTokens.difference(rTokens).isEmpty ||
          rTokens.difference(lTokens).isEmpty) {
        return true;
      }
    }
  }
  return false;
}
