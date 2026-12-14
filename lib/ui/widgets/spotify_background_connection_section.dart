import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../../core/config.dart';
import '../../core/spotify_launch_channel.dart';
import '../../l10n/app_localizations.dart';
import '../state/app_settings_controller.dart';

/// The one-time approval that lets a start from the launcher connect to
/// Spotify without opening Spotify's screen.
///
/// Nothing here runs by itself: one tap makes one attempt, with Spotify's
/// authorization view when Spotify still needs the approval. The control is
/// disabled while that attempt is open, and the typed result is stored by the
/// settings controller and shown under the control.
class SpotifyBackgroundConnectionSection extends StatefulWidget {
  const SpotifyBackgroundConnectionSection({
    super.key,
    this.launchChannel,
    this.clientId = AppConfig.spotifyClientId,
    this.redirectUri = AppConfig.spotifyAuthRedirectUri,
  });

  /// Native boundary; injected in tests so no platform channel is touched.
  final SpotifyLaunchChannel? launchChannel;
  final String clientId;
  final String redirectUri;

  @override
  State<SpotifyBackgroundConnectionSection> createState() =>
      _SpotifyBackgroundConnectionSectionState();
}

class _SpotifyBackgroundConnectionSectionState
    extends State<SpotifyBackgroundConnectionSection> {
  late final SpotifyLaunchChannel _channel =
      widget.launchChannel ?? SpotifyLaunchChannel();

  bool _attemptOpen = false;

  /// The result of the attempt made on this screen, including an attempt that
  /// was not made; the settings controller keeps only real results.
  SpotifyConnectOutcome? _latestHere;

  Future<void> _authorize() async {
    if (_attemptOpen) return;
    final settings = context.read<AppSettingsController>();
    setState(() => _attemptOpen = true);
    final outcome = await _channel.authorizeBackgroundConnection(
      clientId: widget.clientId,
      redirectUri: widget.redirectUri,
    );
    await settings.setSpotifyConnectOutcome(outcome);
    if (!mounted) return;
    setState(() {
      _attemptOpen = false;
      _latestHere = outcome;
    });
  }

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    final settings = context.watch<AppSettingsController>();
    final shown = _latestHere ?? settings.spotifyConnectOutcome;
    return ListTile(
      leading: const Icon(Icons.link),
      title: Text(l10n.settingsSpotifyConnectTitle),
      subtitle: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(l10n.settingsSpotifyConnectHint),
          const SizedBox(height: 4),
          Text(
            _attemptOpen
                ? l10n.settingsSpotifyStateWaiting
                : spotifyConnectStateText(l10n, shown),
            key: const Key('spotify-connect-state'),
          ),
        ],
      ),
      onTap: _attemptOpen ? null : _authorize,
    );
  }
}

/// The user-facing text of the last recorded connection result; `null` is
/// "never tried".
String spotifyConnectStateText(
  AppLocalizations l10n,
  SpotifyConnectOutcome? outcome,
) => switch (outcome) {
  null => l10n.settingsSpotifyStateNeverTried,
  SpotifyConnectOutcome.connected => l10n.settingsSpotifyStateConnected,
  SpotifyConnectOutcome.authorizationRequired =>
    l10n.settingsSpotifyStateAuthorizationRequired,
  SpotifyConnectOutcome.spotifyMissing => l10n.settingsSpotifyStateMissing,
  SpotifyConnectOutcome.notLoggedIn => l10n.settingsSpotifyStateNotLoggedIn,
  SpotifyConnectOutcome.offline => l10n.settingsSpotifyStateOffline,
  SpotifyConnectOutcome.unsupported => l10n.settingsSpotifyStateUnsupported,
  SpotifyConnectOutcome.serviceRefused =>
    l10n.settingsSpotifyStateServiceRefused,
  SpotifyConnectOutcome.timedOut => l10n.settingsSpotifyStateTimedOut,
  SpotifyConnectOutcome.notConfigured =>
    l10n.settingsSpotifyStateNotConfigured,
  SpotifyConnectOutcome.failed => l10n.settingsSpotifyStateFailed,
  SpotifyConnectOutcome.notAttempted => l10n.settingsSpotifyStateNotStarted,
};
