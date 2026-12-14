import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';

/// Collects every line the code under test sends to `debugPrint` (which
/// reaches logcat in release builds too), restoring the original sink when
/// the current test ends.
List<String> captureDebugPrint() {
  final lines = <String>[];
  final original = debugPrint;
  debugPrint = (String? message, {int? wrapWidth}) {
    lines.add(message ?? '');
  };
  addTearDown(() => debugPrint = original);
  return lines;
}
