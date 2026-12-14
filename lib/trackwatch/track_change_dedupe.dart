import '../core/config.dart';
import 'track_event.dart';

/// Dedupes and debounces track-change events.
///
/// Emit rules:
///  - a new (title, artist, durationMs) signature always emits;
///  - a state change (playing/paused/...) on the same signature emits;
///  - the same (signature, state) again is a duplicate: it is dropped inside
///    the [debounce] window and re-emitted after it (a position heartbeat at
///    the poll cadence);
///  - each terminal event kind ([TrackEvent.nullPlayerRead] or
///    [TrackEvent.sessionGone]) passes once and resets the remembered
///    signature, so a replayed track after a session break is fresh context.
///    The two kinds remain distinct: a confirmed absent active-player read
///    must not hide a subsequent native notification removal.
class TrackChangeDedupe {
  TrackChangeDedupe({
    this.debounce = AppConfig.trackEventDebounce,
    DateTime Function()? now,
  }) : _now = now ?? DateTime.now;

  /// Minimum interval between emissions of the same (signature, state).
  final Duration debounce;

  final DateTime Function() _now;

  String? _lastSignature;
  PlaybackState? _lastState;
  DateTime? _lastEmit;
  _TerminalEventKind? _lastTerminalEvent;

  /// Returns true when [event] should be forwarded to the stream.
  bool accept(TrackEvent event) {
    final now = _now();

    final terminalEvent = _terminalEventKind(event);
    if (terminalEvent != null) {
      final duplicate = _lastTerminalEvent == terminalEvent;
      _lastSignature = null;
      _lastState = null;
      _lastEmit = now;
      _lastTerminalEvent = terminalEvent;
      return !duplicate;
    }
    _lastTerminalEvent = null;

    if (_lastSignature == null) {
      _mark(event, now);
      return true;
    }
    if (event.signature != _lastSignature || event.state != _lastState) {
      _mark(event, now);
      return true;
    }
    if (now.difference(_lastEmit!) >= debounce) {
      _mark(event, now);
      return true;
    }
    return false;
  }

  void _mark(TrackEvent event, DateTime now) {
    _lastSignature = event.signature;
    _lastState = event.state;
    _lastEmit = now;
  }

  _TerminalEventKind? _terminalEventKind(TrackEvent event) {
    if (event.sessionGone) return _TerminalEventKind.sessionGone;
    if (event.nullPlayerRead) return _TerminalEventKind.nullPlayerRead;
    return null;
  }
}

enum _TerminalEventKind { nullPlayerRead, sessionGone }
