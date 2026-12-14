import 'package:android_intent_plus/android_intent.dart';
import 'package:flutter/material.dart';

import '../../core/config.dart';
import '../../l10n/app_localizations.dart';
import '../../trackwatch/media_session_channel.dart';

/// First-run notification-access grant screen.
///
/// Shown by the startup gate while SpotifyMediaSessionListener has no
/// notification access. Explains the trade-off (polling fallback still works
/// without it) and deep-links to
/// Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS. "Continue" re-checks the
/// grant and calls [onAccessChecked] when granted.
class NotificationAccessScreen extends StatelessWidget {
  const NotificationAccessScreen({
    super.key,
    required this.onAccessChecked,
    this.checkGranted,
    this.openSettings,
  });

  /// Called (by the startup gate) when the grant has been confirmed.
  final Future<void> Function() onAccessChecked;

  /// Grant check; defaults to the platform channel (fails open, see
  /// MediaSessionChannel.checkNotificationAccess).
  final Future<bool> Function()? checkGranted;

  /// Opens the system notification-listener settings; injectable for tests.
  final Future<void> Function()? openSettings;

  Future<void> _defaultOpenSettings() async {
    const intent = AndroidIntent(
      action: AppConfig.notificationListenerSettingsAction,
    );
    await intent.launch();
  }

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    return Scaffold(
      appBar: AppBar(title: Text(l10n.grantTitle)),
      body: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 420),
          child: Padding(
            padding: const EdgeInsets.all(24),
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Text(
                  l10n.grantMessage,
                  textAlign: TextAlign.center,
                ),
                const SizedBox(height: 24),
                FilledButton.icon(
                  onPressed: () async {
                    await (openSettings ?? _defaultOpenSettings)();
                  },
                  icon: const Icon(Icons.settings_outlined),
                  label: Text(l10n.grantOpenSettings),
                ),
                const SizedBox(height: 12),
                OutlinedButton(
                  onPressed: () async {
                    final granted = await (checkGranted ??
                        MediaSessionChannel().checkNotificationAccess)();
                    if (!context.mounted) return;
                    if (granted) {
                      await onAccessChecked();
                    } else {
                      ScaffoldMessenger.of(context)
                        ..hideCurrentSnackBar()
                        ..showSnackBar(
                          SnackBar(content: Text(l10n.grantNotGrantedYet)),
                        );
                    }
                  },
                  child: Text(l10n.grantCheckAgain),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
