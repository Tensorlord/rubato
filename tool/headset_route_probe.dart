/// Explicit, foreground-only headset route feasibility probe.
/// No commands, PCM, transcripts, addresses, or secrets are retained.
library;

import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

const _configAsset = String.fromEnvironment(
  'HEADSET_ROUTE_PROBE_CONFIG_ASSET',
  defaultValue: 'tool/fixtures/headset_route_probe.json',
);
const _channel = MethodChannel('rubato/openwakeword');

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final config = jsonDecode(await rootBundle.loadString(_configAsset));
  if (config is! Map<String, dynamic> ||
      config['schema'] != 'voice-audio-routing-fixtures-v1') {
    throw const FormatException('invalid headset route probe configuration');
  }
  runApp(_ProbeApp(config: config));
}

class _ProbeApp extends StatelessWidget {
  const _ProbeApp({required this.config});
  final Map<String, dynamic> config;

  @override
  Widget build(BuildContext context) => MaterialApp(
        home: _ProbeScreen(config: config),
      );
}

class _ProbeScreen extends StatefulWidget {
  const _ProbeScreen({required this.config});
  final Map<String, dynamic> config;

  @override
  State<_ProbeScreen> createState() => _ProbeScreenState();
}

class _ProbeScreenState extends State<_ProbeScreen> {
  Object? _result;
  bool _running = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) => _run());
  }

  Future<void> _run() async {
    if (_running) return;
    setState(() => _running = true);
    try {
      final result = await _channel.invokeMethod<Object?>(
        'runRouteProbe',
        widget.config,
      );
      debugPrint('[headset-route-probe] ${jsonEncode(result)}');
      if (mounted) setState(() => _result = result);
    } on Object catch (error) {
      debugPrint('[headset-route-probe] error=${error.runtimeType}');
      if (mounted) setState(() => _result = {'status': 'error'});
    } finally {
      if (mounted) setState(() => _running = false);
    }
  }

  Future<void> _stop() async {
    await _channel.invokeMethod<void>('stopRouteProbe');
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Headset route probe v1')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          children: [
            Text(_running ? 'Running bounded metadata probe' : 'Complete'),
            const SizedBox(height: 16),
            Expanded(
              child: SingleChildScrollView(
                child: SelectableText(
                  _result == null ? 'No result yet' : jsonEncode(_result),
                ),
              ),
            ),
            FilledButton(
              onPressed: _running ? _stop : _run,
              child: Text(_running ? 'Stop probe' : 'Run again'),
            ),
          ],
        ),
      ),
    );
  }
}
