import 'package:url_launcher/url_launcher.dart';

import 'config.dart';
import 'spotify_launch_channel.dart';

enum SpotifyLaunchOutcome { opened, spotifyUnavailable }

/// External deep-links used by the UI:
/// - the no-active-device banner's user-tapped "Open Spotify" action;
/// - the battery-whitelist guide in Settings → Permissions.
///
/// The native Spotify path returns [SpotifyLaunchOutcome.spotifyUnavailable]
/// when no installed Spotify activity can be opened; it never substitutes an
/// app-store destination.
class AppLinks {
  AppLinks({
    Future<void> Function(Uri uri)? launchExternalUrl,
    SpotifyLaunchChannel? spotifyLaunchChannel,
  }) : _launchExternalUrl = launchExternalUrl ?? _defaultLaunchExternalUrl,
       _spotifyLaunchChannel = spotifyLaunchChannel ?? SpotifyLaunchChannel();

  final Future<void> Function(Uri uri) _launchExternalUrl;
  final SpotifyLaunchChannel _spotifyLaunchChannel;

  static Future<void> _defaultLaunchExternalUrl(Uri uri) =>
      launchUrl(uri, mode: LaunchMode.externalApplication);

  /// Reports whether the installed Spotify app could be opened.
  Future<SpotifyLaunchOutcome> openSpotifyApp() async =>
      await _spotifyLaunchChannel.openForRecovery()
      ? SpotifyLaunchOutcome.opened
      : SpotifyLaunchOutcome.spotifyUnavailable;

  /// Battery-optimization survival guide (dontkillmyapp.com).
  Future<void> openBatteryWhitelistGuide() =>
      _launchExternalUrl(Uri.parse(AppConfig.dontkillmyappUrl));
}
