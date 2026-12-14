import 'dart:async';

import 'package:rubato/voice/openwakeword.dart';

/// Metadata-only orchestration around the native strict-route detector.
abstract interface class StrictScoDetector {
  Future<void> start();
  Future<Map<Object?, Object?>> diagnostics();
  Future<void> stop();
}

final class StrictScoEvaluation {
  StrictScoEvaluation({required this.targetWindows, required this.timeout});

  final int targetWindows;
  final Duration timeout;
  final List<Map<String, Object>> _windows = [];
  final List<String> _errors = [];
  final Completer<void> _finished = Completer<void>();

  void score(OpenWakeWordScore score) {
    if (_finished.isCompleted) return;
    final full = score.fullWindowMs;
    if (full == null ||
        !full.isFinite ||
        full < 0 ||
        !score.inferenceMs.isFinite ||
        score.inferenceMs < 0) {
      error(
        const OpenWakeWordException(OpenWakeWordCode.capture, 'invalid timing'),
      );
      return;
    }
    _windows.add({
      'sequence': score.sequence,
      'fullWindowMs': full,
      'inferenceMs': score.inferenceMs,
    });
    if (_windows.length >= targetWindows) _finished.complete();
  }

  void error(OpenWakeWordException error) {
    _errors.add(error.code);
    if (!_finished.isCompleted) _finished.complete();
  }

  Future<Map<String, Object?>> run(StrictScoDetector detector) async {
    Map<Object?, Object?> metrics = {};
    String? failure;
    try {
      await detector.start();
      await _finished.future.timeout(timeout);
      metrics = await detector.diagnostics();
    } on OpenWakeWordException catch (e) {
      failure = e.code;
    } on TimeoutException {
      failure = 'timeout';
    } on Object {
      failure = 'evaluation_error';
    } finally {
      try {
        await detector.stop();
      } on Object {
        failure ??= 'stop_error';
      }
    }
    final full = _windows.map((w) => w['fullWindowMs']! as double).toList();
    final inference = _windows.map((w) => w['inferenceMs']! as double).toList();
    double max(List<double> xs) =>
        xs.isEmpty ? 0 : (xs.reduce((a, b) => a > b ? a : b));
    final p95Full = OpenWakeWordTiming.percentile(full, .95);
    final p95Inference = OpenWakeWordTiming.percentile(inference, .95);
    final routeOk =
        metrics['currentRouteType'] == 'bluetoothSco' &&
        metrics['currentRouteDeviceId'] is int &&
        metrics['routeValidated'] == true;
    final countersOk =
        metrics['queueDepth'] == 0 && metrics['rejectedFrames'] == 0;
    final passed =
        failure == null &&
        _errors.isEmpty &&
        _windows.length == targetWindows &&
        _windows.length >= 100 &&
        routeOk &&
        countersOk &&
        p95Inference < 80;
    return {
      'status': passed ? 'pass' : 'fail',
      'failure': failure,
      'requestedRoute': 'bluetoothSco',
      'routeKind': metrics['currentRouteType'],
      'routeId': metrics['currentRouteDeviceId'],
      'routeValidated': metrics['routeValidated'],
      'targetWindows': targetWindows,
      'completedWindows': _windows.length,
      'captureErrors': _errors.length,
      'errorCodes': _errors,
      'queueDepth': metrics['queueDepth'],
      'rejectedFrames': metrics['rejectedFrames'],
      'nativeSlotWaitingEvents': metrics['nativeSlotWaitingEvents'],
      'windows': _windows,
      'p95FullWindowMs': p95Full,
      'maxFullWindowMs': max(full),
      'p95InferenceMs': p95Inference,
      'maxInferenceMs': max(inference),
    };
  }
}
