/// Process-local monotonic clock shared by capture and wake-word bridges.
abstract final class VoiceClock {
  static final Stopwatch _watch = Stopwatch()..start();

  static int nowUs() => _watch.elapsedMicroseconds;
}
