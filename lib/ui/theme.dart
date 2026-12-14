import 'package:flutter/material.dart';

import '../core/config.dart';

/// Material 3 dark theme, seeded from the Spotify brand color.
ThemeData buildDarkTheme() {
  return ThemeData(
    useMaterial3: true,
    colorScheme: ColorScheme.fromSeed(
      seedColor: AppConfig.seedColor,
      brightness: Brightness.dark,
    ),
  );
}
