import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/openwakeword.dart';

import '../../tool/strict_sco_evaluation.dart';

class FakeDetector implements StrictScoDetector {
  FakeDetector(this.evaluation, this.fixture, this.scenario);
  final StrictScoEvaluation evaluation;
  final Map<String, dynamic> fixture;
  final String scenario;
  final List<String> calls = [];
  @override
  Future<void> start() async {
    calls.add('start');
    if (scenario == 'unavailable') {
      throw const OpenWakeWordException(
        OpenWakeWordCode.routeUnavailable,
        'unavailable',
      );
    }
    if (scenario == 'selection') {
      throw const OpenWakeWordException(
        OpenWakeWordCode.routeSelection,
        'selection',
      );
    }
    if (scenario == 'capture_error') {
      evaluation.error(
        const OpenWakeWordException(OpenWakeWordCode.capture, 'error'),
      );
      return;
    }
    final rows = fixture['windows'] as List;
    for (
      var i = 0;
      i < (scenario == 'incomplete' || scenario == 'short_target' ? 99 : 100);
      i++
    ) {
      final row = rows[i % rows.length];
      evaluation.score(
        OpenWakeWordScore(
          sequence: row['sequence'],
          step: 1,
          captureEndUs: 0,
          score: 0,
          inferenceMs: scenario == 'at_limit'
              ? 80.0
              : scenario == 'above_limit'
              ? 81.0
              : row['inferenceMs'],
          admissionToScoreMs: 0,
          fullWindowMs: row['fullWindowMs'],
          wake: false,
        ),
      );
    }
  }

  @override
  Future<Map<Object?, Object?>> diagnostics() async {
    calls.add('diagnostics');
    final result = Map<Object?, Object?>.from(fixture['route']);
    switch (scenario) {
      case 'wrong_route':
        result['currentRouteType'] = 'builtIn';
      case 'unvalidated':
        result['routeValidated'] = false;
      case 'queue':
        result['queueDepth'] = 1;
      case 'rejected':
        result['rejectedFrames'] = 1;
      case 'slot_wait':
        result['nativeSlotWaitingEvents'] = 1;
    }
    return result;
  }

  @override
  Future<void> stop() async {
    calls.add('stop');
  }
}

void main() {
  const fixture = <String, dynamic>{
    'targetWindows': 100,
    'timeoutMs': 20,
    'windows': [
      {'sequence': 1, 'fullWindowMs': 270.0, 'inferenceMs': 4.0},
      {'sequence': 2, 'fullWindowMs': 275.0, 'inferenceMs': 5.0},
    ],
    'route': {
      'currentRouteType': 'bluetoothSco',
      'currentRouteDeviceId': 42,
      'routeValidated': true,
      'queueDepth': 0,
      'rejectedFrames': 0,
      'nativeSlotWaitingEvents': 0,
    },
  };
  const cases = <Map<String, String>>[
    {'name': 'valid', 'expected': 'pass'},
    {'name': 'unavailable', 'expected': 'fail'},
    {'name': 'unvalidated', 'expected': 'fail'},
    {'name': 'queue', 'expected': 'fail'},
    {'name': 'rejected', 'expected': 'fail'},
    {'name': 'slot_wait', 'expected': 'pass'},
    {'name': 'capture_error', 'expected': 'fail'},
    {'name': 'incomplete', 'expected': 'fail'},
    {'name': 'selection', 'expected': 'fail'},
    {'name': 'at_limit', 'expected': 'fail'},
    {'name': 'above_limit', 'expected': 'fail'},
    {'name': 'wrong_route', 'expected': 'fail'},
    {'name': 'short_target', 'expected': 'fail'},
  ];
  for (final scenario in cases) {
    test(scenario['name']!, () async {
      final evaluation = StrictScoEvaluation(
        targetWindows: scenario['name'] == 'short_target'
            ? 99
            : fixture['targetWindows'],
        timeout: Duration(milliseconds: fixture['timeoutMs']),
      );
      final detector = FakeDetector(evaluation, fixture, scenario['name']!);
      final result = await evaluation.run(detector);
      expect(result['status'], scenario['expected']);
      expect(result.keys.toSet(), {
        'status',
        'failure',
        'requestedRoute',
        'routeKind',
        'routeId',
        'routeValidated',
        'targetWindows',
        'completedWindows',
        'captureErrors',
        'errorCodes',
        'queueDepth',
        'rejectedFrames',
        'nativeSlotWaitingEvents',
        'windows',
        'p95FullWindowMs',
        'maxFullWindowMs',
        'p95InferenceMs',
        'maxInferenceMs',
      });
      expect(detector.calls.first, 'start');
      expect(detector.calls.last, 'stop');
      if (scenario['name'] == 'valid') {
        expect(detector.calls, ['start', 'diagnostics', 'stop']);
        expect(result['completedWindows'], 100);
        expect(result['p95FullWindowMs'], 275.0);
        expect(result['maxFullWindowMs'], 275.0);
        expect((result['windows'] as List).first.keys.toSet(), {
          'sequence',
          'fullWindowMs',
          'inferenceMs',
        });
      }
      if (scenario['name'] == 'slot_wait') {
        expect(result['nativeSlotWaitingEvents'], 1);
      }
      if (scenario['name'] == 'unavailable') {
        expect(result['failure'], OpenWakeWordCode.routeUnavailable);
      }
      if (scenario['name'] == 'selection') {
        expect(result['failure'], OpenWakeWordCode.routeSelection);
      }
    });
  }
}
