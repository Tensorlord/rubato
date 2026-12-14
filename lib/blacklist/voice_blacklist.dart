import 'package:flutter/foundation.dart';

import '../playback/mutation_fence.dart';
import 'blacklist_repository.dart';
import 'current_playback_exemption.dart';
import 'current_track_resolver.dart';

/// What a voice blacklist makes of a track: future auto-skip on, un-like off.
/// Independent of the Home-screen defaults (those are the user's choice for
/// taps; a spoken "never play this again" always means skip and nothing
/// beyond it).
@immutable
class VoiceBlacklistPolicy {
  /// Throws [ArgumentError] unless the policy skips and does not un-like: a
  /// voice blacklist that does not skip blocks nothing, and un-liking is not
  /// part of what the user asked for.
  VoiceBlacklistPolicy({this.autoSkip = true, this.unlike = false}) {
    if (!autoSkip) {
      throw ArgumentError.value(autoSkip, 'autoSkip', 'must be true');
    }
    if (unlike) {
      throw ArgumentError.value(unlike, 'unlike', 'must be false');
    }
  }

  final bool autoSkip;
  final bool unlike;

  bool isSatisfiedBy(BlacklistEntry entry) =>
      entry.autoSkip == autoSkip && entry.unlike == unlike;

  BlacklistEntry applyTo(BlacklistEntry entry) =>
      entry.copyWith(autoSkip: autoSkip, unlike: unlike);
}

/// How a verified voice blacklist changed the repository.
enum VoiceBlacklistStatus { added, updatedToVoicePolicy, alreadyConfigured }

/// Why nothing was changed.
enum VoiceBlacklistRefusal {
  /// Nothing is playing or the playing item is not a track.
  nothingPlaying,

  /// The playing track changed while it was being resolved.
  ambiguousTrack,
  rateLimited,
  authRequired,
  lookupFailed,
}

sealed class VoiceBlacklistOutcome {
  const VoiceBlacklistOutcome();
}

/// The repository, read back after the write, holds the row at the policy.
final class VoiceBlacklistApplied extends VoiceBlacklistOutcome {
  const VoiceBlacklistApplied(this.status, this.entry);

  final VoiceBlacklistStatus status;

  /// The row as read back.
  final BlacklistEntry entry;
}

/// Nothing was written.
final class VoiceBlacklistRefused extends VoiceBlacklistOutcome {
  const VoiceBlacklistRefused(this.reason);

  final VoiceBlacklistRefusal reason;
}

/// The write or its read-back failed or disagreed: the repository may or may
/// not hold the row at the policy. Reported as unknown, never as done.
final class VoiceBlacklistUnconfirmed extends VoiceBlacklistOutcome {
  const VoiceBlacklistUnconfirmed();
}

/// The latest voice mutation, kept for the session so the Blacklist screen
/// can offer to take it back.
@immutable
class VoiceMutationRecord {
  const VoiceMutationRecord({
    required this.trackUri,
    required this.trackName,
    required this.artistName,
    this.previous,
  });

  final String trackUri;
  final String trackName;
  final String artistName;

  /// The row before the mutation; null when the voice blacklist added it.
  final BlacklistEntry? previous;
}

/// Session-scoped holder of the latest voice mutation (memory only: the undo
/// is not offered after the app restarts).
class VoiceMutationLog extends ChangeNotifier {
  VoiceMutationRecord? _latest;

  VoiceMutationRecord? get latest => _latest;

  void record(VoiceMutationRecord record) {
    _latest = record;
    notifyListeners();
  }

  void clear() {
    if (_latest == null) return;
    _latest = null;
    notifyListeners();
  }
}

/// The voice blacklist capability: resolves the playing track, converges the
/// row to the [VoiceBlacklistPolicy], exempts the running playback and
/// verifies the row by reading the repository back.
///
/// Two orders are the contract. The exemption is registered BEFORE the row is
/// written and with no await between the two, so no auto-skip handler can see
/// an eligible row without also seeing the exemption of the running epoch.
/// The run fence is checked after every await and immediately before the
/// first change (the exemption registration, then the row write), so a Stop
/// that arrives before the write leaves no row, no exemption and no undo; once
/// the write started the call completes.
class VoiceBlacklistService {
  VoiceBlacklistService({
    required this.repository,
    required this.resolver,
    required this.exemption,
    required this.log,
    VoiceBlacklistPolicy? policy,
    DateTime Function()? now,
  })  : policy = policy ?? VoiceBlacklistPolicy(),
        _now = now ?? DateTime.now;

  final BlacklistRepository repository;
  final CurrentTrackResolver resolver;
  final CurrentPlaybackExemption exemption;
  final VoiceMutationLog log;
  final VoiceBlacklistPolicy policy;
  final DateTime Function() _now;

  /// Throws [MutationFenced] when [fence] closes before the first change; the
  /// caller then knows nothing was written or registered. A closed fence is
  /// never turned into an outcome before that point: not into a refusal, and
  /// not into [VoiceBlacklistUnconfirmed].
  Future<VoiceBlacklistOutcome> blacklistCurrentTrack({
    MutationFence fence = openFence,
  }) async {
    // Two reads of the authoritative answer: a track change between them
    // means "the current track" is not one track, so nothing is changed.
    final firstRead = await resolver.resolve();
    ensureFenceOpen(fence);
    final (first, firstRefusal) = _authoritative(firstRead);
    if (firstRefusal != null) return VoiceBlacklistRefused(firstRefusal);
    final secondRead = await resolver.resolve();
    ensureFenceOpen(fence);
    final (track, refusal) = _authoritative(secondRead);
    if (refusal != null) return VoiceBlacklistRefused(refusal);
    if (first!.uri != track!.uri) {
      return const VoiceBlacklistRefused(VoiceBlacklistRefusal.ambiguousTrack);
    }

    // The existing row is read before anything is changed: a failed read
    // writes and exempts nothing.
    BlacklistEntry? existing;
    Object? readFailure;
    try {
      existing = await repository.byUri(track.uri);
    } on Exception catch (e) {
      readFailure = e;
    }
    ensureFenceOpen(fence);
    if (readFailure != null) {
      debugPrint(
        '[voice-blacklist] read failed: ${readFailure.runtimeType}',
      );
      return const VoiceBlacklistUnconfirmed();
    }

    final VoiceBlacklistStatus status;
    final BlacklistEntry? toWrite;
    if (existing == null) {
      status = VoiceBlacklistStatus.added;
      toWrite = policy.applyTo(BlacklistEntry(
        trackUri: track.uri,
        trackName: track.name,
        artistName: track.artist,
        addedAt: _now(),
      ));
    } else if (policy.isSatisfiedBy(existing)) {
      status = VoiceBlacklistStatus.alreadyConfigured;
      toWrite = null;
    } else {
      status = VoiceBlacklistStatus.updatedToVoicePolicy;
      toWrite = policy.applyTo(existing);
    }

    // The last check before the first change. No await follows until the
    // write starts, so the registration and the write are covered by it.
    ensureFenceOpen(fence);
    exemption.register(
      trackUri: track.uri,
      name: track.name,
      artist: track.artist,
      positionMs: track.progressMs,
    );

    // From here a write is on its way: a Stop does not undo it, so the fence
    // is not consulted again and a MutationFenced cannot be mistaken for an
    // unconfirmed write below.
    try {
      if (toWrite != null) await repository.add(toWrite);

      final stored = await repository.byUri(track.uri);
      if (stored == null || !policy.isSatisfiedBy(stored)) {
        return const VoiceBlacklistUnconfirmed();
      }
      if (status != VoiceBlacklistStatus.alreadyConfigured) {
        log.record(VoiceMutationRecord(
          trackUri: track.uri,
          trackName: stored.trackName,
          artistName: stored.artistName,
          previous: existing,
        ));
      }
      return VoiceBlacklistApplied(status, stored);
    } on Exception catch (e) {
      debugPrint('[voice-blacklist] repository failed: ${e.runtimeType}');
      return const VoiceBlacklistUnconfirmed();
    }
  }

  /// The track when the API answered with one, else the refusal. A track that
  /// did not come from the API is not authoritative enough to change a
  /// blacklist from a spoken command.
  (ResolvedTrack?, VoiceBlacklistRefusal?) _authoritative(
    ResolvedCurrentTrack resolved,
  ) =>
      switch (resolved) {
        ResolvedTrack(via: CurrentTrackSource.api) => (resolved, null),
        ResolvedTrack() => (null, VoiceBlacklistRefusal.ambiguousTrack),
        ResolutionFailed(:final failure) => (
            null,
            switch (failure) {
              ResolutionFailure.nothingIdentified =>
                VoiceBlacklistRefusal.nothingPlaying,
              ResolutionFailure.rateLimited => VoiceBlacklistRefusal.rateLimited,
              ResolutionFailure.authRequired =>
                VoiceBlacklistRefusal.authRequired,
              ResolutionFailure.apiError => VoiceBlacklistRefusal.lookupFailed,
            },
          ),
      };
}
