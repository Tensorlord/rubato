import 'guarded_mutation.dart';

/// The Spotify player requests that change something, as values for the
/// guarded transport (`SpotifyApi.dispatchGuardedMutation`). Each one is the
/// request the same-named command method of `SpotifyApi` sends; `device_id` is
/// omitted when the device id is null.
abstract final class PlaybackRequests {
  static Map<String, dynamic> _device(String? deviceId) =>
      <String, dynamic>{'device_id': ?deviceId};

  /// `PUT /me/player`: transfer without starting playback.
  static GuardedVoiceRequest transfer(String deviceId) => GuardedVoiceRequest(
        method: 'PUT',
        path: '/me/player',
        data: <String, dynamic>{
          'device_ids': <String>[deviceId],
          'play': false,
        },
      );

  /// `PUT /me/player/play`: resume (no arguments) or start [uris] or
  /// [contextUri].
  static GuardedVoiceRequest play({
    List<String>? uris,
    String? contextUri,
    String? deviceId,
  }) =>
      GuardedVoiceRequest(
        method: 'PUT',
        path: '/me/player/play',
        query: _device(deviceId),
        data: <String, dynamic>{
          'uris': ?uris,
          'context_uri': ?contextUri,
        },
      );

  static GuardedVoiceRequest pause({String? deviceId}) => GuardedVoiceRequest(
        method: 'PUT',
        path: '/me/player/pause',
        query: _device(deviceId),
      );

  static GuardedVoiceRequest next({String? deviceId}) => GuardedVoiceRequest(
        method: 'POST',
        path: '/me/player/next',
        query: _device(deviceId),
      );

  static GuardedVoiceRequest previous({String? deviceId}) =>
      GuardedVoiceRequest(
        method: 'POST',
        path: '/me/player/previous',
        query: _device(deviceId),
      );

  static GuardedVoiceRequest seek(int positionMs, {String? deviceId}) =>
      GuardedVoiceRequest(
        method: 'PUT',
        path: '/me/player/seek',
        query: <String, dynamic>{
          'position_ms': positionMs,
          ..._device(deviceId),
        },
      );

  static GuardedVoiceRequest volume(int percent, {String? deviceId}) =>
      GuardedVoiceRequest(
        method: 'PUT',
        path: '/me/player/volume',
        query: <String, dynamic>{
          'volume_percent': percent,
          ..._device(deviceId),
        },
      );
}
