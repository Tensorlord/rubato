// Run-generation fence: Stop, permission loss and
// service replacement retire the current run; the fence is checked after every
// await and immediately before a mutating dispatch; a mutation that was
// already sent is reported completed or unknown, never cancelled.
import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/voice_run_guard.dart';

void main() {
  late VoiceRunGuard guard;

  setUp(() => guard = VoiceRunGuard());

  group('retirement', () {
    for (final reason in VoiceRunRetirement.values) {
      test('${reason.name} retires the current run', () {
        final run = guard.begin();
        expect(run.isCurrent, isTrue);

        guard.retire(reason);

        expect(run.isCurrent, isFalse);
        expect(
          run.ensureCurrent,
          throwsA(
            isA<VoiceRunRetired>().having((e) => e.reason, 'reason', reason),
          ),
        );
      });
    }

    test('a run begun after a retirement is current while the old stays '
        'retired', () {
      final old = guard.begin();
      guard.retire(VoiceRunRetirement.stop);

      final next = guard.begin();

      expect(next.isCurrent, isTrue);
      expect(old.isCurrent, isFalse);
      expect(next.number, greaterThan(old.number));
    });

    test('retiring with no run in flight still retires earlier tickets', () {
      final finished = guard.begin();
      // The run ended normally and a cooldown still holds its ticket.
      guard.retire(VoiceRunRetirement.serviceReplacement);
      expect(finished.isCurrent, isFalse);
    });

    test('retirement is announced synchronously to subscribers', () {
      final seen = <VoiceRunRetirement>[];
      final sub = guard.retirements.listen(seen.add);
      addTearDown(sub.cancel);

      guard.retire(VoiceRunRetirement.permissionLoss);

      expect(seen, [VoiceRunRetirement.permissionLoss]);
    });
  });

  group('checked steps (after every await)', () {
    test(
      'a step finishing while the run is current returns its value',
      () async {
        final run = guard.begin();
        expect(await guard.checked(run, () async => 7), 7);
      },
    );

    test(
      'a run retired while the step awaits is rejected after the await',
      () async {
        final run = guard.begin();
        final gate = Completer<int>();

        final pending = guard.checked(run, () => gate.future);
        guard.retire(VoiceRunRetirement.stop);
        gate.complete(1);

        await expectLater(pending, throwsA(isA<VoiceRunRetired>()));
      },
    );

    test('a step is not started for an already retired run', () async {
      final run = guard.begin();
      guard.retire(VoiceRunRetirement.stop);
      var started = false;

      await expectLater(
        guard.checked(run, () async {
          started = true;
          return 1;
        }),
        throwsA(isA<VoiceRunRetired>()),
      );
      expect(started, isFalse);
    });
  });

  group('mutation dispatch', () {
    test('a current run sends and reports completed', () async {
      final run = guard.begin();

      final outcome = await guard.dispatchMutation(run, () async => 'ok');

      expect(outcome, isA<MutationCompleted<String>>());
      expect((outcome as MutationCompleted<String>).result, 'ok');
    });

    for (final reason in VoiceRunRetirement.values) {
      test('${reason.name} before dispatch rejects the call and sends '
          'nothing', () async {
        final run = guard.begin();
        guard.retire(reason);
        var sent = false;

        final outcome = await guard.dispatchMutation(run, () async {
          sent = true;
          return 'ok';
        });

        expect(sent, isFalse);
        expect(outcome, isA<MutationRejected<String>>());
        expect((outcome as MutationRejected<String>).reason, reason);
      });
    }

    test('retirement while the mutation is in flight still reports '
        'completed with its result', () async {
      final run = guard.begin();
      final gate = Completer<String>();

      final pending = guard.dispatchMutation(run, () => gate.future);
      guard.retire(VoiceRunRetirement.stop);
      gate.complete('started');

      final outcome = await pending;
      expect(outcome, isA<MutationCompleted<String>>());
      expect((outcome as MutationCompleted<String>).result, 'started');
    });

    test('a send that fails after leaving is unknown, not cancelled', () async {
      final run = guard.begin();
      final failure = StateError('connection reset');

      final outcome = await guard.dispatchMutation<String>(
        run,
        () async => throw failure,
      );

      expect(outcome, isA<MutationUnknown<String>>());
      expect((outcome as MutationUnknown<String>).error, same(failure));
    });

    test('a failing send in a retired run is still unknown', () async {
      final run = guard.begin();
      final gate = Completer<String>();

      final pending = guard.dispatchMutation(run, () => gate.future);
      guard.retire(VoiceRunRetirement.permissionLoss);
      gate.completeError(StateError('timeout'));

      expect(await pending, isA<MutationUnknown<String>>());
    });

    test('a send whose own fence closed before anything left is rejected',
        () async {
      final run = guard.begin();

      final outcome = await guard.dispatchMutation<String>(run, () async {
        guard.retire(VoiceRunRetirement.serviceReplacement);
        run.ensureCurrent();
        return 'sent';
      });

      expect(outcome, isA<MutationRejected<String>>());
      expect((outcome as MutationRejected<String>).reason,
          VoiceRunRetirement.serviceReplacement);
    });
  });
}
