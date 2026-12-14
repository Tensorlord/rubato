/// Foreground-only native strict SCO evaluator. Emits metadata, never audio.
library;

import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/voice/openwakeword.dart';
import 'package:rubato/voice/wake_word.dart';

import 'strict_sco_evaluation.dart';

const _acceptance = bool.fromEnvironment('STRICT_SCO_ACCEPTANCE');
const _configAsset = 'tool/fixtures/strict_sco_evaluation.json';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final config = jsonDecode(
    await rootBundle.loadString(_configAsset),
  ) as Map<String, dynamic>;
  if (config['version'] != 1) {
    throw const FormatException('unsupported evaluation config');
  }
  final manifest = jsonDecode(
    await rootBundle.loadString(AppConfig.personalWakeWordConfigAsset),
  ) as Map<String, dynamic>;
  final target =
      config[_acceptance ? 'acceptanceWindows' : 'shortWindows'] as int;
  final evaluation = StrictScoEvaluation(
    targetWindows: target,
    timeout: Duration(seconds: config['timeoutSeconds'] as int),
  );
  final detector = OpenWakeWordDetector(
    modelConfiguration: {
      ...manifest,
      AppConfig.openWakeWordMaxPendingAdmissionsField:
          AppConfig.openWakeWordMaxPendingAdmissions,
    },
    captureMode: WakeWordCaptureMode.native,
    inputRoute: const OpenWakeWordInputRoute.bluetoothSco(),
    onScore: evaluation.score,
    onError: evaluation.error,
  );
  runApp(
    MaterialApp(
      home: _EvaluationScreen(evaluation: evaluation, detector: detector),
    ),
  );
}

class _Detector implements StrictScoDetector {
  _Detector(this.detector);
  final OpenWakeWordDetector detector;
  @override
  Future<void> start() => detector.start((_) {});
  @override
  Future<Map<Object?, Object?>> diagnostics() => detector.diagnostics();
  @override
  Future<void> stop() => detector.stop();
}

class _EvaluationScreen extends StatefulWidget {
  const _EvaluationScreen({required this.evaluation, required this.detector});
  final StrictScoEvaluation evaluation;
  final OpenWakeWordDetector detector;
  @override
  State<_EvaluationScreen> createState() => _EvaluationScreenState();
}

class _EvaluationScreenState extends State<_EvaluationScreen> {
  Map<String, Object?>? result;
  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) async {
      final value = await widget.evaluation.run(_Detector(widget.detector));
      // One record per log line avoids platform log line limits.
      for (final window in value['windows']! as List) {
        debugPrint('[strict-sco-window] ${jsonEncode(window)}');
      }
      final summary = Map<String, Object?>.from(value)..remove('windows');
      debugPrint('[strict-sco-result] ${jsonEncode(summary)}');
      if (mounted) setState(() => result = value);
    });
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text('Strict SCO evaluation')),
    body: SingleChildScrollView(
      child: SelectableText(result == null ? 'Evaluating' : jsonEncode(result)),
    ),
  );
}
