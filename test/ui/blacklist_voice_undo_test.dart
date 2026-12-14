// The Blacklist screen offers an explicit, session-scoped undo of the latest
// voice mutation through the normal removal path. The repository is the source of truth.
import 'dart:async';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_localizations/flutter_localizations.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:provider/provider.dart';
import 'package:rubato/blacklist/blacklist_db.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/blacklist/in_memory_blacklist_repository.dart';
import 'package:rubato/blacklist/voice_blacklist.dart';
import 'package:rubato/l10n/app_localizations.dart';
import 'package:rubato/ui/screens/blacklist_screen.dart';
import 'package:rubato/ui/state/blacklist_controller.dart';
import 'package:sqflite_common_ffi/sqflite_ffi.dart';

const String _uri = 'spotify:track:aaa';

BlacklistEntry _row({bool autoSkip = true, bool unlike = false}) =>
    BlacklistEntry(
      trackUri: _uri,
      trackName: 'Bad Song',
      artistName: 'Artist A',
      addedAt: DateTime.utc(2026, 1, 1),
      autoSkip: autoSkip,
      unlike: unlike,
    );

VoiceMutationRecord _record({BlacklistEntry? previous}) => VoiceMutationRecord(
      trackUri: _uri,
      trackName: 'Bad Song',
      artistName: 'Artist A',
      previous: previous,
    );

/// A store whose next read ends only when the test says so; the snapshot is
/// taken when the read starts, as a real store's would be.
class _HeldReadRepository extends InMemoryBlacklistRepository {
  _HeldReadRepository({super.seedEntries});

  Completer<void>? _gate;

  Completer<void> holdNextRead() => _gate = Completer<void>();

  @override
  Future<List<BlacklistEntry>> list() async {
    final gate = _gate;
    _gate = null;
    final snapshot = await super.list();
    if (gate != null) await gate.future;
    return snapshot;
  }
}

void main() {
  setUpAll(() {
    sqfliteFfiInit();
  });

  group('the controller', () {
    late VoiceMutationLog log;

    setUp(() => log = VoiceMutationLog());

    test('offers nothing before any voice mutation', () async {
      final controller = BlacklistController(
        repository: InMemoryBlacklistRepository(seedEntries: [_row()]),
        voiceMutations: log,
      );
      addTearDown(controller.dispose);

      await controller.load();

      expect(controller.undoableVoiceMutation, isNull);
    });

    test('takes back an added row by removing it and offers it once', () async {
      final repository = InMemoryBlacklistRepository(seedEntries: [_row()]);
      final controller = BlacklistController(
        repository: repository,
        voiceMutations: log,
      );
      addTearDown(controller.dispose);
      await controller.load();
      log.record(_record());
      await pumpEventQueue();
      expect(controller.undoableVoiceMutation, isNotNull);

      await controller.undoVoiceMutation();

      expect(await repository.byUri(_uri), isNull);
      expect(controller.entries, isEmpty);
      expect(controller.undoableVoiceMutation, isNull);
    });

    test('restores the row a converged track had before', () async {
      final before = _row(autoSkip: false, unlike: true);
      final repository = InMemoryBlacklistRepository(seedEntries: [_row()]);
      final controller = BlacklistController(
        repository: repository,
        voiceMutations: log,
      );
      addTearDown(controller.dispose);
      await controller.load();
      log.record(_record(previous: before));
      await pumpEventQueue();

      await controller.undoVoiceMutation();

      final restored = await repository.byUri(_uri);
      expect(restored!.autoSkip, isFalse);
      expect(restored.unlike, isTrue);
    });

    test('does not offer an undo for a row the user already removed',
        () async {
      final repository = InMemoryBlacklistRepository(seedEntries: [_row()]);
      final controller = BlacklistController(
        repository: repository,
        voiceMutations: log,
      );
      addTearDown(controller.dispose);
      await controller.load();
      log.record(_record());
      await pumpEventQueue();

      await controller.remove(_uri);

      expect(controller.undoableVoiceMutation, isNull);
    });

    test('a removal made by undo is still there after a restart', () async {
      final dir = await Directory.systemTemp.createTemp('voice_undo_test');
      addTearDown(() => dir.delete(recursive: true));
      final path = '${dir.path}${Platform.pathSeparator}blacklist.db';
      final first =
          await BlacklistDb.open(path: path, factory: databaseFactoryFfi);
      await first.add(_row());
      final controller = BlacklistController(
        repository: first,
        voiceMutations: log,
      );
      await controller.load();
      log.record(_record());
      await controller.load();

      await controller.undoVoiceMutation();
      controller.dispose();
      await first.close();

      final second =
          await BlacklistDb.open(path: path, factory: databaseFactoryFfi);
      addTearDown(second.close);
      expect(await second.list(), isEmpty);
    });
  });

  group('the controller with a read that is still running', () {
    test('shows a removal awaited during a voice-triggered read', () async {
      final repository = _HeldReadRepository(seedEntries: [_row()]);
      final log = VoiceMutationLog();
      final controller = BlacklistController(
        repository: repository,
        voiceMutations: log,
      );
      addTearDown(controller.dispose);
      await controller.load();
      final release = repository.holdNextRead();
      log.record(_record());
      expect(controller.loading, isTrue);

      final removal = controller.remove(_uri);
      release.complete();
      await removal;

      expect(await repository.byUri(_uri), isNull);
      expect(controller.entries, isEmpty);
      expect(controller.loading, isFalse);
    });

    test('is not notified by a read that ends after dispose', () async {
      final repository = _HeldReadRepository(seedEntries: [_row()]);
      final log = VoiceMutationLog();
      final controller = BlacklistController(
        repository: repository,
        voiceMutations: log,
      );
      await controller.load();
      final release = repository.holdNextRead();
      log.record(_record());
      final read = controller.load();

      controller.dispose();
      release.complete();
      await read;
      await pumpEventQueue();

      // The test fails on its own when a disposed controller notifies.
      expect(controller.loading, isFalse);
    });
  });

  group('the screen', () {
    Future<BlacklistController> pumpScreen(
      WidgetTester tester,
      InMemoryBlacklistRepository repository,
      VoiceMutationLog log,
    ) async {
      final controller = BlacklistController(
        repository: repository,
        voiceMutations: log,
      );
      addTearDown(controller.dispose);
      await tester.pumpWidget(
        ChangeNotifierProvider<BlacklistController>.value(
          value: controller,
          child: const MaterialApp(
            localizationsDelegates: <LocalizationsDelegate<dynamic>>[
              AppLocalizations.delegate,
              GlobalMaterialLocalizations.delegate,
              GlobalWidgetsLocalizations.delegate,
            ],
            supportedLocales: AppLocalizations.supportedLocales,
            locale: Locale('en'),
            home: BlacklistScreen(),
          ),
        ),
      );
      await tester.pumpAndSettle();
      return controller;
    }

    testWidgets('shows no undo until a voice mutation was made',
        (tester) async {
      await pumpScreen(
        tester,
        InMemoryBlacklistRepository(seedEntries: [_row()]),
        VoiceMutationLog(),
      );

      expect(find.byKey(const Key('blacklist-voice-undo')), findsNothing);
    });

    testWidgets('shows the voice mutation made while the screen is open and '
        'removes the row on undo', (tester) async {
      final repository = InMemoryBlacklistRepository();
      final log = VoiceMutationLog();
      await pumpScreen(tester, repository, log);
      expect(find.text('Bad Song'), findsNothing);

      await repository.add(_row());
      log.record(_record());
      await tester.pumpAndSettle();

      expect(find.text('Blocked by voice: Bad Song'), findsOneWidget);
      expect(find.text('Bad Song'), findsOneWidget);

      await tester.tap(find.byKey(const Key('blacklist-voice-undo')));
      await tester.pumpAndSettle();

      expect(await repository.byUri(_uri), isNull);
      expect(find.byKey(const Key('blacklist-voice-undo')), findsNothing);
      expect(find.text('Bad Song'), findsNothing);
    });
  });
}
