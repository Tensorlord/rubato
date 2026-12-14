import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

/// The harness that runs the Android system speech recognizer over recorded
/// audio is a measurement aid for debug builds (the STT bake-off). Gradle compiles `src/debug` and
/// its manifest only into debug builds, so the guard is the layout: the
/// harness lives there and nowhere else: every source set except `debug` and
/// `testDebug` is scanned. The merged release manifest was
/// checked once by hand (`processReleaseMainManifest`); this test keeps the layout from drifting.
const String _harnessName = 'RecordedAudioRecognition';
const String _appSource = 'android/app/src';

/// Source sets that Gradle compiles only into debug builds or debug unit
/// tests. Every other directory under `src` can reach a release build, so the
/// guard scans all of them, including ones added later.
const Set<String> _debugOnlySourceSets = <String>{'debug', 'testDebug'};

Set<String> _sourceSetsUnder(String directory) {
  final root = Directory(directory);
  if (!root.existsSync()) return const <String>{};
  return <String>{
    for (final entity in root.listSync())
      if (entity is Directory)
        entity.uri.pathSegments.lastWhere((s) => s.isNotEmpty),
  };
}

List<String> _filesNamingHarness(String directory) => <String>[
  for (final file in _filesUnder(directory))
    if (file.path.endsWith('.kt') ||
        file.path.endsWith('.java') ||
        file.path.endsWith('.xml'))
      if (file.readAsStringSync().contains(_harnessName)) file.path,
];

List<File> _filesUnder(String directory) {
  final root = Directory(directory);
  if (!root.existsSync()) return const <File>[];
  return <File>[
    for (final entity in root.listSync(recursive: true))
      if (entity is File) entity,
  ];
}

void main() {
  test('the harness classes and its activity declaration are in src/debug', () {
    final classes = _filesUnder('$_appSource/debug/kotlin')
        .map((f) => f.uri.pathSegments.last)
        .toSet();
    expect(classes, contains('RecordedAudioRecognition.kt'));
    expect(classes, contains('RecordedAudioRecognitionActivity.kt'));
    expect(
      File('$_appSource/debug/AndroidManifest.xml').readAsStringSync(),
      contains('.RecordedAudioRecognitionActivity'),
    );
  });

  test('the debug-only source sets are the ones the guard exempts', () {
    final sourceSets = _sourceSetsUnder(_appSource);
    expect(sourceSets, containsAll(<String>['main', 'release', 'profile']));
    expect(sourceSets.difference(_debugOnlySourceSets), isNotEmpty);
  });

  for (final variant in _sourceSetsUnder(
    _appSource,
  ).difference(_debugOnlySourceSets).toList()..sort()) {
    test('nothing in src/$variant names the harness', () {
      expect(_filesNamingHarness('$_appSource/$variant'), isEmpty);
    });
  }

  group('the scan', () {
    late Directory scratch;
    setUp(() => scratch = Directory.systemTemp.createTempSync('harness_scan'));
    tearDown(() => scratch.deleteSync(recursive: true));

    test('finds the harness name in a Kotlin, Java or manifest file', () {
      for (final name in <String>['A.kt', 'B.java', 'AndroidManifest.xml']) {
        File('${scratch.path}/nested/$name')
          ..createSync(recursive: true)
          ..writeAsStringSync('class $_harnessName');
      }
      expect(_filesNamingHarness(scratch.path), hasLength(3));
    });

    test('ignores files that do not name it', () {
      File('${scratch.path}/A.kt').writeAsStringSync('class Other');
      expect(_filesNamingHarness(scratch.path), isEmpty);
    });
  });

  test('the app code never starts the harness', () {
    final offenders = <String>[
      for (final file in _filesUnder('lib'))
        if (file.path.endsWith('.dart') &&
            file.readAsStringSync().contains(_harnessName))
          file.path,
    ];
    expect(offenders, isEmpty);
  });
}
