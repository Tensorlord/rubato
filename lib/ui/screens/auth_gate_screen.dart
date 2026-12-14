import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../../l10n/app_localizations.dart';
import '../state/auth_controller.dart';

/// Full-screen auth gate.
///
/// Shown as the app home while [AuthController.status] is restoring,
/// signedOut or authRequired. The gate sits above all API paths — a session
/// that hits `invalid_grant` lands here with all local data preserved.
class AuthGateScreen extends StatelessWidget {
  const AuthGateScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    final controller = context.watch<AuthController>();

    final Widget body;
    if (controller.isSigningIn) {
      body = _CenteredColumn(
        children: <Widget>[
          const CircularProgressIndicator(),
          const SizedBox(height: 16),
          Text(l10n.authGateSigningIn),
        ],
      );
    } else if (controller.status == AuthStatus.restoring) {
      body = _CenteredColumn(
        children: <Widget>[
          const CircularProgressIndicator(),
          const SizedBox(height: 16),
          Text(l10n.authGateChecking),
        ],
      );
    } else {
      final subtitle = controller.status == AuthStatus.authRequired
          ? l10n.authGateSessionExpired
          : l10n.authGateMessage;
      body = _CenteredColumn(
        children: <Widget>[
          const Icon(Icons.music_note, size: 72),
          const SizedBox(height: 16),
          Text(l10n.authGateTitle, style: Theme.of(context).textTheme.headlineSmall),
          const SizedBox(height: 8),
          Text(
            subtitle,
            textAlign: TextAlign.center,
            style: Theme.of(context).textTheme.bodyMedium,
          ),
          if (controller.errorMessage != null) ...<Widget>[
            const SizedBox(height: 16),
            Text(
              l10n.authSignInError,
              textAlign: TextAlign.center,
              style: TextStyle(color: Theme.of(context).colorScheme.error),
            ),
            Text(
              controller.errorMessage!,
              textAlign: TextAlign.center,
              style: Theme.of(context).textTheme.bodySmall,
            ),
          ],
          const SizedBox(height: 24),
          FilledButton.icon(
            onPressed: controller.signIn,
            icon: const Icon(Icons.login),
            label: Text(l10n.authGateSignIn),
            style: FilledButton.styleFrom(
              minimumSize: const Size(220, 48),
            ),
          ),
        ],
      );
    }

    return Scaffold(
      body: SafeArea(
        child: Center(child: body),
      ),
    );
  }
}

class _CenteredColumn extends StatelessWidget {
  const _CenteredColumn({required this.children});

  final List<Widget> children;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.all(24),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: children,
      ),
    );
  }
}
