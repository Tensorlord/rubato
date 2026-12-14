import 'package:flutter/widgets.dart';
import 'package:provider/provider.dart';

/// Returns the nearest [T] provided above [context] (listening, like
/// `context.watch<T>`), or **null** when the tree was composed without it.
///
/// Why nullable: `RubatoApp` installs every provider in production,
/// but older widget tests pump the shell with only an [AuthController], and
/// the playback controller is genuinely optional (no API session in some
/// compositions). Screens degrade instead of throwing ProviderNotFound.
T? maybeWatch<T>(BuildContext context) {
  try {
    return Provider.of<T>(context);
  } on ProviderNotFoundException {
    return null;
  }
}

/// One-shot non-listening variant for callbacks
/// (`Provider.of(context, listen: false)` without the throw).
T? maybeRead<T>(BuildContext context) {
  try {
    return Provider.of<T>(context, listen: false);
  } on ProviderNotFoundException {
    return null;
  }
}
