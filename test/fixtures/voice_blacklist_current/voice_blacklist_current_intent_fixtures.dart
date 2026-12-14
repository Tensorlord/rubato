/// Sanitized PL/EN utterances and strict decoder fields for the current-track
/// blacklist intent. These state the expected intent independently of parser
/// implementation details.
abstract final class VoiceBlacklistCurrentIntentFixtures {
  static const String englishThisSong = 'blacklist this song';
  static const String englishCurrentTrack = 'block current track';
  static const String polishCurrentSong = 'zablokuj aktualny utwor';
  static const String libraryUnlike = 'unlike this song';

  static const List<String> unsafeNamedOrNegatedUtterances = <String>[
    'do not blacklist this song',
    'blacklist song by fixture artist',
    'blacklist fixture title',
  ];

  static const String intentName = 'blacklistCurrent';
  static const String forbiddenTargetField = 'query';
  static const String forbiddenTargetValue = 'fixture named track';
  static const String primaryUnavailableMessage = 'fixture cloud unavailable';
}
