import 'dart:io';

import 'package:flutter/services.dart' show rootBundle;
import 'package:path/path.dart' as p;

/// Extracts bundled model assets to real files.
///
/// sherpa-onnx takes filesystem paths, not Flutter asset keys, so the
/// `.onnx` / `tokens.txt` payloads are copied to the
/// system temp dir on first use (keyed by asset path + byte length, so an
/// app update shipping a changed model re-extracts).
abstract final class AssetExtractor {
  /// Extracts [assetPath] to a temp file and returns its path.
  static Future<String> extract(String assetPath) async {
    final data = await rootBundle.load(assetPath);
    final dir = Directory(p.join(Directory.systemTemp.path, 'rubato_models'));
    if (!dir.existsSync()) dir.createSync(recursive: true);
    final name = '${data.lengthInBytes}_${p.basename(assetPath)}';
    final file = File(p.join(dir.path, name));
    if (!file.existsSync() || file.lengthSync() != data.lengthInBytes) {
      await file.writeAsBytes(
        data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes),
        flush: true,
      );
    }
    return file.path;
  }

  /// Extracts every file of a bundled asset directory listed in
  /// [assetPaths] into one temp directory, returns that directory's path.
  /// (sherpa-onnx wants `model.int8.onnx` + `tokens.txt` side by side.)
  ///
  /// Callers join the returned dir with the ORIGINAL file names, so this
  /// creates original-named files (not the length-prefixed ones [extract]
  /// produces internally) — [extract] is still used to read + cache each
  /// asset, then a copy under the plain name is placed in the shared dir.
  static Future<String> extractDir(
    String assetDir,
    List<String> fileNames,
  ) async {
    String? dirPath;
    for (final name in fileNames) {
      final extracted = await extract(p.posix.join(assetDir, name));
      final dir = p.dirname(extracted);
      dirPath ??= dir;
      final target = File(p.join(dir, name));
      final src = File(extracted);
      if (!target.existsSync() ||
          target.lengthSync() != src.lengthSync()) {
        await src.copy(target.path);
      }
    }
    if (dirPath == null) {
      throw ArgumentError.value(assetDir, 'assetDir', 'no files listed');
    }
    return dirPath;
  }
}
