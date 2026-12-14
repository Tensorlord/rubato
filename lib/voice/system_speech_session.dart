import 'dart:async';
import 'dart:convert';

import 'package:flutter/services.dart';

import '../core/config.dart';
import 'stt_engine.dart';

/// Android client closure is distinct from an unobservable hardware release.
class SystemSpeechSession implements CancellableLiveRecognition {
  SystemSpeechSession({MethodChannel? channel})
    : _channel = channel ?? const MethodChannel('rubato/system_speech'),
      _id = ++_nextId {
    scheduleMicrotask(_start);
  }

  static int _nextId = 0;
  final MethodChannel _channel;
  final int _id;
  final _result = Completer<SttResult>();
  final _closed = Completer<bool>();
  final _released = Completer<bool>();
  final _watch = Stopwatch()..start();
  Timer? _timer;
  bool _started = false;
  bool _cancelled = false;
  Future<void>? _cancelWork;

  Future<bool> get clientClosed => _closed.future;
  @override
  Future<SttResult> get result => _result.future;
  @override
  Future<bool> get microphoneReleased => _released.future;

  Future<void> _start() async {
    if (_cancelled) return;
    _started = true;
    _timer = Timer(AppConfig.systemSttMaxListen, () {
      unawaited(cancel().catchError((Object _) {}));
    });
    var clientClosed = false;
    try {
      final text = await _channel.invokeMethod<String>('recognize', {
        'id': _id,
        'pauseMillis': AppConfig.systemSttPauseFor.inMilliseconds,
      });
      clientClosed = true;
      if (!_cancelled && !_result.isCompleted) {
        if (text == null || text.trim().isEmpty) {
          _result.completeError(
            const SttUnavailableException('system stt: no speech recognized'),
          );
        } else {
          _result.complete(
            SttResult(
              text: text.trim(),
              engine: 'system',
              latency: _watch.elapsed,
            ),
          );
        }
      }
    } catch (_) {
      if (!_cancelled && !_result.isCompleted) {
        _result.completeError(
          const SttUnavailableException('system stt: recognition failed'),
        );
      }
    } finally {
      _timer?.cancel();
      if (!_closed.isCompleted) _closed.complete(clientClosed);
      if (!_released.isCompleted) _released.complete(false);
    }
  }

  @override
  Future<void> cancel() => _cancelWork ??= _cancel();

  Future<void> _cancel() async {
    _cancelled = true;
    _timer?.cancel();
    if (!_result.isCompleted) {
      _result.completeError(
        const SttUnavailableException('system stt: cancelled'),
      );
    }
    if (!_started) {
      _closed.complete(true);
      _released.complete(true);
      return;
    }
    var clientClosed = false;
    try {
      await _channel.invokeMethod<void>('cancel', {'id': _id});
      clientClosed = true;
    } finally {
      // The platform call acknowledges client operations, not hardware release.
      if (!_closed.isCompleted) _closed.complete(clientClosed);
      if (!_released.isCompleted) _released.complete(false);
    }
  }
}

/// The supported platform currently has no accepted release evidence. Even a
/// malformed or optimistic manifest cannot enable the handoff accidentally.
Future<bool> systemSpeechHandoffSupported() async {
  try {
    final json = jsonDecode(
      await rootBundle.loadString('assets/config/system_speech.json'),
    );
    if (json is! Map ||
        json['version'] != 1 ||
        json['microphoneReleaseEvidence'] != 'unsupported' ||
        json['automaticHandoffEnabled'] != false) {
      return false;
    }
  } catch (_) {
    return false;
  }
  return false;
}
