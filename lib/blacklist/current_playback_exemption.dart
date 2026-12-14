import 'blacklist_repository.dart';

/// A playback is skipped from the next time the track is encountered, never
/// from the one that is running when the voice blacklist is applied.
///
/// The exemption names ONE playback epoch: a continuous playing of one track.
/// It is registered by the voice blacklist BEFORE the row becomes eligible,
/// so any auto-skip handler that sees the row also sees the exemption, and it
/// is cleared only by evidence of a boundary, seen through
/// [coversPlayback] / [endSession]:
///
/// - a different track is playing (by uri, or by normalized title and artist
///   when the uri is unknown);
/// - the session ended ([endSession]: Spotify's media session is gone or
///   playback stopped);
/// - a confirmed new epoch of the same uri: the position was seen past
///   [restartWindow] and is now back inside it (the track started again).
///
/// Pause and resume, a duplicate event, and an event without a position never
/// clear it. An event that cannot be attributed to a track at all keeps it.
class CurrentPlaybackExemption {
  /// The start-of-track window. A position inside it after a position outside
  /// it is a restart of the same uri. A named constant, not a setting: nobody
  /// sets it differently; it is about two poll intervals so a restart is seen
  /// by the polling path as well as by the MediaSession path.
  static const Duration restartWindow = Duration(seconds: 5);

  String? _trackUri;
  String _name = '';
  String _artist = '';
  int? _lastPositionMs;

  /// The exempt uri, or null when nothing is exempt (test and log seam).
  String? get exemptTrackUri => _trackUri;

  /// Exempts the playback that is running now. Replaces any earlier
  /// exemption: only one track plays at a time.
  void register({
    required String trackUri,
    required String name,
    required String artist,
    int? positionMs,
  }) {
    _trackUri = trackUri;
    _name = name;
    _artist = artist;
    _lastPositionMs = positionMs;
  }

  /// The session ended: the next playing of any track is a new encounter.
  void endSession() => _clear();

  /// Whether the playing observed now is the exempt epoch. An observation of
  /// a different track or of a new epoch of the same uri clears the exemption
  /// and answers false; otherwise it records the position and answers true.
  /// Without an exemption the answer is false.
  bool coversPlayback({
    String? trackUri,
    String? title,
    String? artist,
    int? positionMs,
  }) {
    final exempt = _trackUri;
    if (exempt == null) return false;

    final sameTrack = _isSameTrack(trackUri, title, artist);
    if (sameTrack == false) {
      _clear();
      return false;
    }
    if (sameTrack == null) return true;

    final last = _lastPositionMs;
    if (positionMs != null) {
      final window = restartWindow.inMilliseconds;
      if (last != null && last >= window && positionMs < window) {
        _clear();
        return false;
      }
      _lastPositionMs = positionMs;
    }
    return true;
  }

  /// True/false when the observation names the exempt track or another one;
  /// null when it carries nothing to compare.
  bool? _isSameTrack(String? trackUri, String? title, String? artist) {
    if (trackUri != null && trackUri.isNotEmpty) return trackUri == _trackUri;
    if (title == null || title.isEmpty) return null;
    return normalizeForNameMatch(title) == normalizeForNameMatch(_name) &&
        artistNamesOverlap(<String>[artist ?? ''], <String>[_artist]);
  }

  void _clear() {
    _trackUri = null;
    _name = '';
    _artist = '';
    _lastPositionMs = null;
  }
}
