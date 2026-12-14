import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../../l10n/app_localizations.dart';
import '../screens/blacklist_screen.dart';
import '../screens/home_screen.dart';
import '../screens/settings_screen.dart';
import '../state/auth_controller.dart';

/// Bottom-navigation shell hosting the three main tabs.
///
/// Only the selected tab's widget is in the tree (body-swap, not
/// IndexedStack), so finders in tests see exactly one screen at a time.
class HomeShell extends StatefulWidget {
  const HomeShell({super.key});

  @override
  State<HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<HomeShell> {
  int _selectedIndex = 0;

  @override
  void initState() {
    super.initState();
    // Re-auth recovery feedback: after a
    // successful re-login the shell is freshly built over the gate, so this
    // fires exactly once.
    if (context.read<AuthController>().consumeJustReauthed()) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (!mounted) return;
        final l10n = AppLocalizations.of(context)!;
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text(l10n.authGateSignedInAgain)),
        );
      });
    }
  }

  static const List<Widget> _screens = [
    HomeScreen(),
    BlacklistScreen(),
    SettingsScreen(),
  ];

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    return Scaffold(
      body: _screens[_selectedIndex],
      bottomNavigationBar: NavigationBar(
        selectedIndex: _selectedIndex,
        onDestinationSelected: (index) =>
            setState(() => _selectedIndex = index),
        destinations: [
          NavigationDestination(
            icon: const Icon(Icons.home_outlined),
            selectedIcon: const Icon(Icons.home),
            label: l10n.tabHome,
          ),
          NavigationDestination(
            icon: const Icon(Icons.block_outlined),
            selectedIcon: const Icon(Icons.block),
            label: l10n.tabBlacklist,
          ),
          NavigationDestination(
            icon: const Icon(Icons.settings_outlined),
            selectedIcon: const Icon(Icons.settings),
            label: l10n.tabSettings,
          ),
        ],
      ),
    );
  }
}
