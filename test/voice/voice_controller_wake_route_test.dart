import 'dart:async';

import 'package:fake_async/fake_async.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/voice/android_pcm_stream.dart';
import 'package:rubato/voice/command_session.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/vad.dart';
import 'package:rubato/voice/voice_agent.dart';
import 'package:rubato/voice/voice_controller.dart';
import 'package:rubato/voice/voice_feedback.dart';
import 'package:rubato/voice/voice_run_result.dart';
import 'package:rubato/voice/voice_session_coordinator.dart';
import 'package:rubato/voice/wake_route_admission.dart';
import 'package:rubato/voice/wake_word.dart';

import '../helpers/agent_test_support.dart';
import '../helpers/captured_debug_print.dart';

class FakeWakeWord implements WakeWordEngine {
  void Function(int)? onWake;
  var starts = 0;
  var stops = 0;
  var disposed = 0;

  @override
  Future<void> start(void Function(int keywordIndex) cb) async {
    onWake = cb;
    starts++;
  }

  @override
  Future<void> stop() async {
    stops++;
  }

  @override
  Future<void> dispose() async {
    disposed++;
  }

  void trigger() => onWake?.call(0);
}

/// Holds native start open so lifecycle transitions can be proven to release
/// a stale arm before the latest eligibility state re-arms it.
class DelayedWakeWord extends FakeWakeWord {
  final started = Completer<void>();
  final releaseStart = Completer<void>();

  @override
  Future<void> start(void Function(int keywordIndex) cb) async {
    onWake = cb;
    starts++;
    if (!started.isCompleted) started.complete();
    await releaseStart.future;
  }
}

class RecoveringWakeWord extends FakeWakeWord {
  final stopEntered = Completer<void>();
  final allowStop = Completer<void>();
  bool failRecovery = false;

  @override
  Future<void> start(void Function(int keywordIndex) cb) async {
    starts++;
    if (failRecovery && starts > 1) throw Exception('capture rejected');
    onWake = cb;
  }

  @override
  Future<void> stop() async {
    stops++;
    if (!stopEntered.isCompleted) stopEntered.complete();
    await allowStop.future;
  }
}

class TypedTerminalWake extends FakeWakeWord
    implements WakeCaptureTerminationSource, WakeCaptureStatusSource {
  TypedTerminalWake({required this.duringStart});
  final bool duringStart;
  int generation = 0;
  void Function(WakeCaptureTermination)? handler;
  void Function(int, WakeRecorderState)? statusHandler;

  @override
  void setCaptureStatusHandler(void Function(int, WakeRecorderState)? value) {
    statusHandler = value;
  }

  @override
  int get nextCaptureGeneration => generation + 1;

  @override
  void setCaptureTerminationHandler(
    void Function(WakeCaptureTermination)? value,
  ) {
    handler = value;
  }

  @override
  Future<void> start(void Function(int) cb) async {
    generation++;
    await super.start(cb);
    if (duringStart && generation == 1) fail(generation);
  }

  void fail(int generation) => handler?.call(
    WakeCaptureTermination(generation, Exception('capture stopped')),
  );
}

class FixtureRecoveryWake extends TypedTerminalWake {
  FixtureRecoveryWake() : super(duringStart: false);
  final enteredStop = Completer<void>();
  final releaseStop = Completer<void>();
  bool failStop = false;
  bool failRearm = false;

  @override
  Future<void> start(void Function(int) cb) async {
    if (failRearm && starts > 0) {
      starts++;
      throw Exception('re-arm rejected');
    }
    await super.start(cb);
  }

  @override
  Future<void> stop() async {
    stops++;
    if (!enteredStop.isCompleted) enteredStop.complete();
    await releaseStop.future;
    if (failStop) throw Exception('teardown failed');
  }
}

enum RouteFixtureState { released, clearing, unavailable }

/// The route lifecycle as the controller sees it at the seam, written
/// independently of the native and Dart implementation: wake starts only from
/// Released, or from Unavailable after the re-arm deadline; a wake or
/// automatic command start never acquires a route unless the route is
/// Released; a tap may.
class RouteSeamModel implements WakeRouteAdmissionSource {
  RouteFixtureState state = RouteFixtureState.released;
  bool deadlinePassed = false;
  int routeRequests = 0;
  final openTriggers = <String>[];
  final finished = <bool>[];
  final _offers = StreamController<WakeRouteOffer>.broadcast(sync: true);
  final _foreignHolder = StreamController<bool>.broadcast(sync: true);

  /// Another app holds the headset communication device (the lifecycle's
  /// foreign holder): wake is never admitted while it does.
  bool foreignHolder = false;

  bool get admitsWake => !foreignHolder && switch (state) {
    RouteFixtureState.released => true,
    RouteFixtureState.clearing => false,
    RouteFixtureState.unavailable => deadlinePassed,
  };

  @override
  Stream<WakeRouteOffer> get offers => _offers.stream;

  @override
  Stream<bool> get foreignHolderChanges => _foreignHolder.stream;

  /// The lifecycle's foreign-holder edge: held (and the wake refused from now
  /// on), or released, which is also the one re-arm offer.
  void setForeignHolder(bool held) {
    foreignHolder = held;
    _foreignHolder.add(held);
    if (!held) offer();
  }

  @override
  Future<void> commandFinished({required bool wakeWanted}) async =>
      finished.add(wakeWanted);

  void offer() => _offers.add(const WakeRouteOffer());

  Future<Stream<Float32List>> openCommand(
    String trigger,
    Stream<Float32List> Function() frames,
  ) async {
    openTriggers.add(trigger);
    if (trigger != 'explicit' && state != RouteFixtureState.released) {
      throw const PcmCaptureUnavailableException(pcmReasonRouteNotReleased);
    }
    routeRequests++;
    return frames();
  }
}

/// A wake engine whose start the route model admits or refuses.
class RouteGatedWake extends FakeWakeWord {
  RouteGatedWake(this.model);
  final RouteSeamModel model;

  @override
  Future<void> start(void Function(int keywordIndex) cb) async {
    starts++;
    if (!model.admitsWake) throw const WakeStartNotAdmittedException();
    onWake = cb;
  }
}

/// A wake engine that reports a capture termination and whose start the route
/// model admits or refuses, as the native wake gate does.
class RouteGatedTerminalWake extends TypedTerminalWake {
  RouteGatedTerminalWake(this.model) : super(duringStart: false);
  final RouteSeamModel model;

  @override
  Future<void> start(void Function(int) cb) async {
    if (!model.admitsWake) {
      starts++;
      throw const WakeStartNotAdmittedException();
    }
    await super.start(cb);
  }
}

/// Fails its start as a plain failure (not a refused admission) while another
/// app holds the headset, or while [failStarts] is set.
class _FailingStartWake extends TypedTerminalWake {
  _FailingStartWake(this.model) : super(duringStart: false);
  final RouteSeamModel model;
  bool failStarts = false;
  var failedStarts = 0;

  @override
  Future<void> start(void Function(int) cb) async {
    if (model.foreignHolder || failStarts) {
      failedStarts++;
      throw Exception('capture rejected while held');
    }
    await super.start(cb);
  }
}

/// Refuses its start after a delay, deciding admission when called.
class _HeldRefusalWake extends FakeWakeWord {
  _HeldRefusalWake(this.model, this.hold);
  final RouteSeamModel model;
  final Future<void> hold;

  @override
  Future<void> start(void Function(int keywordIndex) cb) async {
    starts++;
    final admitted = model.admitsWake;
    await hold;
    if (!admitted) throw const WakeStartNotAdmittedException();
    onWake = cb;
  }
}

/// Frame-fed sink used to prove that controller re-arm follows adapter
/// teardown rather than a lifecycle toggle.
class TerminalWakeSink implements WakeWordFrameSink {
  final startSignals = <Completer<void>>[];
  final stopSignals = <Completer<void>>[];
  void Function(int)? onWake;
  var starts = 0;
  var stops = 0;

  Completer<void> expectNextStart() {
    final signal = Completer<void>();
    startSignals.add(signal);
    return signal;
  }

  Completer<void> expectNextStop() {
    final signal = Completer<void>();
    stopSignals.add(signal);
    return signal;
  }

  @override
  Future<void> start(void Function(int keywordIndex) cb) async {
    onWake = cb;
    starts++;
    if (startSignals.isNotEmpty && !startSignals.first.isCompleted) {
      startSignals.removeAt(0).complete();
    }
  }

  @override
  Future<void> acceptFrame(Float32List frame) async {}

  @override
  Future<void> stop() async {
    stops++;
    if (stopSignals.isNotEmpty && !stopSignals.first.isCompleted) {
      stopSignals.removeAt(0).complete();
    }
  }

  @override
  Future<void> dispose() async {}
}

/// PCM source factory with observable release for controller-level terminal
/// recovery tests. Each stream tracks its own active lifetime.
class TerminalPcmFactory {
  TerminalPcmFactory({this.gateRelease = false});

  final bool gateRelease;
  final controllers = <StreamController<Float32List>>[];
  final cancellationStarts = <Completer<void>>[];
  final releases = <Completer<void>>[];
  final releaseGates = <Completer<void>>[];
  var calls = 0;
  var activeStreams = 0;

  Future<Stream<Float32List>> call() async {
    calls++;
    final cancellationStarted = Completer<void>();
    final released = Completer<void>();
    final releaseGate = Completer<void>();
    var releasedOnce = false;
    final controller = StreamController<Float32List>(
      onCancel: () async {
        if (releasedOnce) return;
        releasedOnce = true;
        cancellationStarted.complete();
        if (gateRelease) await releaseGate.future;
        activeStreams--;
        released.complete();
      },
    );
    controllers.add(controller);
    cancellationStarts.add(cancellationStarted);
    releases.add(released);
    releaseGates.add(releaseGate);
    activeStreams++;
    return controller.stream;
  }

  void releaseLatest() {
    final gate = releaseGates.last;
    if (!gate.isCompleted) gate.complete();
  }
}

class FakeVad implements VadEngine {
  FakeVad(this.verdicts);

  final Iterator<bool> verdicts;
  var observedFrameCount = 0;

  factory FakeVad.script(List<bool> frames) => FakeVad(frames.iterator);

  @override
  bool isSpeech(Float32List frame) {
    observedFrameCount++;
    return verdicts.moveNext() ? verdicts.current : false;
  }

  @override
  void reset() {}

  @override
  void dispose() {}
}

/// Mimics [SherpaVadEngine]: speech for the first [speechFrames] frames after
/// a reset, and a [StateError] on any use after [dispose].
class SingleUseVad implements VadEngine {
  SingleUseVad({required this.speechFrames});

  final int speechFrames;
  var disposed = false;
  var _frames = 0;

  void _requireLive() {
    if (disposed) throw StateError('VAD used after dispose()');
  }

  @override
  bool isSpeech(Float32List frame) {
    _requireLive();
    return _frames++ < speechFrames;
  }

  @override
  void reset() {
    _requireLive();
    _frames = 0;
  }

  @override
  void dispose() => disposed = true;
}

class FakeStt implements SttEngine {
  FakeStt(this.text);

  final String text;
  var calls = 0;

  @override
  Future<SttResult> transcribe(Float32List samples) async {
    calls++;
    return SttResult(text: text, engine: 'fake', latency: Duration.zero);
  }
}

class FailingVad implements VadEngine {
  var disposed = false;

  @override
  bool isSpeech(Float32List frame) => throw Exception('VAD failed');

  @override
  void reset() {}

  @override
  void dispose() => disposed = true;
}

class DelayedLiveStt implements LiveListeningSttEngine {
  final started = Completer<void>();
  final result = Completer<SttResult>();

  @override
  Future<SttResult> transcribe(Float32List samples) {
    started.complete();
    return result.future;
  }
}

class _ConfigurationFailingStt implements LiveListeningSttEngine {
  const _ConfigurationFailingStt(this.issue);

  final SttConfigurationIssue issue;

  @override
  Future<SttResult> transcribe(Float32List samples) {
    throw SttConfigException('test configuration is unavailable', issue: issue);
  }
}

const sttConfigurationFailureFixture = SttConfigurationIssue.groqApiKey;

/// Live-listening fake (system-STT marker): owns the mic, so the
/// controller must skip its record+VAD capture stage.
class FakeLiveStt implements LiveListeningSttEngine {
  FakeLiveStt(this.text);

  final String text;
  var calls = 0;

  @override
  Future<SttResult> transcribe(Float32List samples) async {
    calls++;
    return SttResult(text: text, engine: 'system', latency: Duration.zero);
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUpAll(() {
    registerFallbackValue(Duration.zero);
    registerFallbackValue(CommandValidity());
  });

  const frame = 512; // samples per frame (32 ms @ 16 kHz)

  late FakeVoiceAgent agent;
  late FakeVoiceFeedback feedback;
  late FakeWakeWord wakeWord;
  late FakeStt stt;

  /// Frames + VAD verdicts for one utterance: [speechFrames] speech then
  /// enough silence to cross the 500 ms tail.
  VoiceController controller({
    required int speechFrames,
    String transcript = 'next',
  }) {
    stt = FakeStt(transcript);
    final frames = <Float32List>[
      for (var i = 0; i < speechFrames + 17; i++) Float32List(frame),
    ];
    final verdicts = <bool>[
      for (var i = 0; i < speechFrames; i++) true,
      for (var i = 0; i < 17; i++) false,
    ];
    return VoiceController(
      wakeWord: wakeWord,
      pcmStreamFactory: () async => Stream.fromIterable(frames),
      vadEngineFactory: () async => FakeVad.script(verdicts),
      stt: stt,
      agent: agent,
      feedback: feedback,
      authenticated: true,
      microphoneGranted: true,
      foregroundServiceHealthy: true,
    );
  }

  setUp(() {
    wakeWord = FakeWakeWord();
    agent = FakeVoiceAgent(<AgentRunReport>[agentReport()]);
    feedback = FakeVoiceFeedback();
  });

  test('start() arms the wake word and enters listening', () async {
    final c = controller(speechFrames: 15);
    addTearDown(c.dispose);
    await c.start();
    expect(c.state, VoicePipelineState.listening);
    expect(wakeWord.starts, 1);
  });

  final recoveryScenarios = <String, Object?>{
    'scenarios': [
      {
        'name': 'post-arm termination',
        'duringStart': false,
        'expectedStarts': 2,
        'expectedState': 'listening',
      },
      {
        'name': 'termination during initial arm',
        'duringStart': true,
        'expectedStarts': 2,
        'expectedState': 'listening',
      },
    ],
    'fences': [
      {'name': 'stop', 'expectedStarts': 1, 'expectedState': 'idle'},
      {'name': 'logout', 'expectedStarts': 1, 'expectedState': 'idle'},
      {'name': 'permission', 'expectedStarts': 1, 'expectedState': 'idle'},
      {
        'name': 'service-replacement',
        'expectedStarts': 1,
        'expectedState': 'idle',
      },
      {'name': 'teardown-error', 'expectedStarts': 1, 'expectedState': 'idle'},
    ],
    'unrecoverable': {'expectedStarts': 2, 'expectedState': 'idle'},
  };
  for (final raw in recoveryScenarios['scenarios'] as List<dynamic>) {
    final scenario = raw as Map<String, dynamic>;
    test('typed wake recovery: ${scenario['name']}', () async {
      final engine = TypedTerminalWake(
        duringStart: scenario['duringStart'] as bool,
      );
      final c = VoiceController(
        wakeWord: engine,
        pcmStreamFactory: () async => const Stream<Float32List>.empty(),
        vadEngineFactory: () async => FakeVad.script(const <bool>[]),
        stt: FakeStt(''),
        agent: agent,
        feedback: feedback,
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );
      addTearDown(c.dispose);
      await c.start();
      if (!(scenario['duringStart'] as bool)) engine.fail(1);
      await Future<void>.delayed(Duration.zero);
      expect(engine.starts, scenario['expectedStarts']);
      expect(c.state.name, scenario['expectedState']);
      engine.fail(1); // A late event from the retired generation is ignored.
      await Future<void>.delayed(Duration.zero);
      expect(engine.starts, scenario['expectedStarts']);
      expect(c.state.name, scenario['expectedState']);
    });
  }

  VoiceController recoveryFixtureController(
    FixtureRecoveryWake engine,
    VoiceSessionCoordinator coordinator,
  ) => VoiceController(
    wakeWord: engine,
    coordinator: coordinator,
    pcmStreamFactory: () async => const Stream<Float32List>.empty(),
    vadEngineFactory: () async => FakeVad.script(const <bool>[]),
    stt: FakeStt(''),
    agent: agent,
    feedback: feedback,
    authenticated: true,
    microphoneGranted: true,
    foregroundServiceHealthy: true,
  );

  for (final raw in recoveryScenarios['fences'] as List<dynamic>) {
    final scenario = raw as Map<String, dynamic>;
    test('typed wake recovery fence: ${scenario['name']}', () async {
      final engine = FixtureRecoveryWake();
      final coordinator = VoiceSessionCoordinator()
        ..setAuthenticated(true)
        ..setMicrophoneGranted(true)
        ..serviceStarted(1);
      final c = recoveryFixtureController(engine, coordinator);
      addTearDown(c.dispose);
      await c.start();
      engine.fail(1);
      await engine.enteredStop.future;
      Future<void>? transition;
      switch (scenario['name']) {
        case 'stop':
          transition = c.stop();
        case 'logout':
          transition = c.setAuthenticated(false);
        case 'permission':
          transition = c.setMicrophoneGranted(false);
        case 'service-replacement':
          coordinator.serviceStarted(2);
        case 'teardown-error':
          engine.failStop = true;
        default:
          fail('unknown fixture fence');
      }
      engine.releaseStop.complete();
      if (transition != null) await transition;
      await Future<void>.delayed(Duration.zero);
      expect(engine.starts, scenario['expectedStarts']);
      expect(c.state.name, scenario['expectedState']);
      if (scenario['name'] == 'teardown-error') {
        expect(c.wakeRecoveryUnavailable, isTrue);
        await c.tapToTalk();
        expect(c.lastResult, isA<VoiceRunUnavailable>());
      }
    });
  }

  final routeScenarios = <String, Object?>{
    'scenarios': [
      {
        'name': 'command ends while the route is still Clearing: wake waits and re-arms at Released',
        'steps': [
          {
            'do': 'start',
            'expect': {'starts': 1, 'state': 'listening', 'awaiting': false},
          },
          {
            'do': 'wake',
            'expect': {
              'state': 'feedback',
              'routeRequests': 1,
              'finished': [true],
            },
          },
          {
            'do': 'route',
            'to': 'clearing',
            'expect': {'routeRequests': 1},
          },
          {
            'do': 'cooldown',
            'expect': {
              'starts': 2,
              'state': 'idle',
              'awaiting': true,
              'recoveryUnavailable': false,
            },
          },
          {
            'do': 'route',
            'to': 'released',
            'expect': {
              'starts': 3,
              'state': 'listening',
              'awaiting': false,
              'recoveryUnavailable': false,
            },
          },
        ],
      },
      {
        'name':
            'route is Released before the cooldown ends: one start, no wait',
        'steps': [
          {
            'do': 'start',
            'expect': {'starts': 1, 'state': 'listening'},
          },
          {
            'do': 'wake',
            'expect': {
              'state': 'feedback',
              'finished': [true],
            },
          },
          {
            'do': 'route',
            'to': 'released',
            'expect': {'starts': 1},
          },
          {
            'do': 'cooldown',
            'expect': {'starts': 2, 'state': 'listening', 'awaiting': false},
          },
        ],
      },
      {
        'name': 'release never confirmed: wake stays off until the re-arm deadline, then listens without leaving Unavailable',
        'steps': [
          {
            'do': 'start',
            'expect': {'starts': 1, 'state': 'listening'},
          },
          {
            'do': 'wake',
            'expect': {
              'state': 'feedback',
              'finished': [true],
            },
          },
          {
            'do': 'route',
            'to': 'unavailable',
            'expect': {'starts': 1},
          },
          {
            'do': 'cooldown',
            'expect': {'starts': 2, 'state': 'idle', 'awaiting': true},
          },
          {
            'do': 'offer',
            'expect': {'starts': 3, 'state': 'idle', 'awaiting': true},
          },
          {
            'do': 'deadline',
            'expect': {
              'starts': 4,
              'state': 'listening',
              'awaiting': false,
              'recoveryUnavailable': false,
              'routeState': 'unavailable',
            },
          },
        ],
      },
      {
        'name': 'wake detected while the route is Unavailable ends as an unavailable command and requests no route',
        'steps': [
          {'do': 'route', 'to': 'unavailable', 'expect': <String, Object?>{}},
          {'do': 'deadline', 'expect': <String, Object?>{}},
          {
            'do': 'start',
            'expect': {
              'starts': 1,
              'state': 'listening',
              'routeState': 'unavailable',
            },
          },
          {
            'do': 'wake',
            'expect': {
              'state': 'feedback',
              'result': 'unavailable:routeNotReleased',
              'routeRequests': 0,
              'openTriggers': ['wake'],
              'finished': [true],
              'routeState': 'unavailable',
            },
          },
          {
            'do': 'cooldown',
            'expect': {
              'starts': 2,
              'state': 'listening',
              'awaiting': false,
              'routeRequests': 0,
              'routeState': 'unavailable',
            },
          },
          {
            'do': 'wake',
            'expect': {
              'state': 'feedback',
              'result': 'unavailable:routeNotReleased',
              'routeRequests': 0,
              'openTriggers': ['wake', 'wake'],
              'routeState': 'unavailable',
            },
          },
        ],
      },
      {
        'name': 'a tap while the route is Unavailable (wake still waiting) is an explicit start and may request a route',
        'steps': [
          {'do': 'route', 'to': 'unavailable', 'expect': <String, Object?>{}},
          {
            'do': 'start',
            'expect': {'starts': 1, 'state': 'idle', 'awaiting': true},
          },
          {
            'do': 'tap',
            'expect': {
              'state': 'feedback',
              'routeRequests': 1,
              'openTriggers': ['explicit'],
              'finished': [true],
            },
          },
        ],
      },
      {
        'name': 'Stop while waiting for admission: a later offer cannot re-arm',
        'steps': [
          {
            'do': 'start',
            'expect': {'starts': 1},
          },
          {
            'do': 'wake',
            'expect': {'state': 'feedback'},
          },
          {'do': 'route', 'to': 'clearing', 'expect': <String, Object?>{}},
          {
            'do': 'cooldown',
            'expect': {'starts': 2, 'awaiting': true, 'state': 'idle'},
          },
          {
            'do': 'stop',
            'expect': {'awaiting': false, 'state': 'idle'},
          },
          {
            'do': 'route',
            'to': 'released',
            'expect': {'starts': 2, 'state': 'idle', 'awaiting': false},
          },
        ],
      },
      {
        'name':
            'logout while waiting for admission: a later offer cannot re-arm',
        'steps': [
          {
            'do': 'start',
            'expect': {'starts': 1},
          },
          {
            'do': 'wake',
            'expect': {'state': 'feedback'},
          },
          {'do': 'route', 'to': 'clearing', 'expect': <String, Object?>{}},
          {
            'do': 'cooldown',
            'expect': {'starts': 2, 'awaiting': true},
          },
          {
            'do': 'logout',
            'expect': {'awaiting': false, 'state': 'idle'},
          },
          {
            'do': 'route',
            'to': 'released',
            'expect': {'starts': 2, 'state': 'idle', 'awaiting': false},
          },
        ],
      },
      {
        'name': 'permission loss while waiting for admission: a later offer cannot re-arm',
        'steps': [
          {
            'do': 'start',
            'expect': {'starts': 1},
          },
          {
            'do': 'wake',
            'expect': {'state': 'feedback'},
          },
          {'do': 'route', 'to': 'clearing', 'expect': <String, Object?>{}},
          {
            'do': 'cooldown',
            'expect': {'starts': 2, 'awaiting': true},
          },
          {
            'do': 'permissionLoss',
            'expect': {'awaiting': false, 'state': 'idle'},
          },
          {
            'do': 'route',
            'to': 'released',
            'expect': {'starts': 2, 'state': 'idle', 'awaiting': false},
          },
        ],
      },
      {
        'name': 'wake setting turned off while waiting for admission: a later offer cannot re-arm',
        'steps': [
          {
            'do': 'start',
            'expect': {'starts': 1},
          },
          {
            'do': 'wake',
            'expect': {'state': 'feedback'},
          },
          {'do': 'route', 'to': 'clearing', 'expect': <String, Object?>{}},
          {
            'do': 'cooldown',
            'expect': {'starts': 2, 'awaiting': true},
          },
          {
            'do': 'disableWake',
            'expect': {'awaiting': false, 'state': 'idle'},
          },
          {
            'do': 'route',
            'to': 'released',
            'expect': {'starts': 2, 'state': 'idle', 'awaiting': false},
          },
        ],
      },
    ],
  };

  // Controller and the route seam, for the route-admission scenarios.
  ({VoiceController controller, RouteSeamModel model, RouteGatedWake wake})
  routeComposition({Future<void> Function()? holdOpen}) {
    final model = RouteSeamModel();
    final engine = RouteGatedWake(model);
    final frames = <Float32List>[
      for (var i = 0; i < 32; i++) Float32List(frame),
    ];
    final verdicts = <bool>[
      for (var i = 0; i < 15; i++) true,
      for (var i = 0; i < 17; i++) false,
    ];
    late final VoiceController c;
    c = VoiceController(
      wakeWord: engine,
      pcmStreamFactory: () async {
        if (holdOpen != null) await holdOpen();
        return model.openCommand(
          c.captureStartedByWake ? 'wake' : 'explicit',
          () => Stream.fromIterable(frames),
        );
      },
      vadEngineFactory: () async => FakeVad.script(verdicts),
      stt: FakeStt('next'),
      agent: agent,
      feedback: feedback,
      authenticated: true,
      microphoneGranted: true,
      foregroundServiceHealthy: true,
      wakeRouteAdmission: model,
    );
    return (controller: c, model: model, wake: engine);
  }

  // Real time: a stream cancel in fake time does not settle for the capture
  // loop, so the 500 ms command cooldown is waited out.
  Future<void> settle() => pumpEventQueue(times: 60);
  Future<void> cooldown() async {
    await Future<void>.delayed(
      AppConfig.voiceCommandCooldown + const Duration(milliseconds: 50),
    );
    await settle();
  }

  for (final raw in routeScenarios['scenarios'] as List<dynamic>) {
    final scenario = raw as Map<String, dynamic>;
    test('wake route admission: ${scenario['name']}', () async {
      final composition = routeComposition();
      final c = composition.controller;
      final model = composition.model;
      addTearDown(c.dispose);
      for (final rawStep in scenario['steps'] as List<dynamic>) {
        final step = rawStep as Map<String, dynamic>;
        switch (step['do']) {
          case 'start':
            unawaited(c.start());
          case 'wake':
            composition.wake.trigger();
          case 'tap':
            unawaited(c.tapToTalk());
          case 'cooldown':
            await cooldown();
          case 'route':
            model.state = RouteFixtureState.values.byName(step['to'] as String);
            // Released is the lifecycle's own re-arm offer.
            if (model.state == RouteFixtureState.released) model.offer();
          case 'deadline':
            model.deadlinePassed = true;
            if (model.state == RouteFixtureState.unavailable) model.offer();
          case 'offer':
            model.offer();
          case 'stop':
            unawaited(c.stop());
          case 'logout':
            unawaited(c.setAuthenticated(false));
          case 'permissionLoss':
            unawaited(c.setMicrophoneGranted(false));
          case 'disableWake':
            unawaited(c.setWakeWordEnabled(false));
          default:
            fail('unknown fixture step ${step['do']}');
        }
        await settle();
        final expected = step['expect'] as Map<String, dynamic>;
        final where = '${step['do']} in "${scenario['name']}"';
        for (final entry in expected.entries) {
          switch (entry.key) {
            case 'starts':
              expect(composition.wake.starts, entry.value, reason: where);
            case 'state':
              expect(c.state.name, entry.value, reason: where);
            case 'awaiting':
              expect(c.awaitingWakeRouteAdmission, entry.value, reason: where);
            case 'recoveryUnavailable':
              expect(c.wakeRecoveryUnavailable, entry.value, reason: where);
            case 'routeRequests':
              expect(model.routeRequests, entry.value, reason: where);
            case 'openTriggers':
              expect(model.openTriggers, entry.value, reason: where);
            case 'finished':
              expect(model.finished, entry.value, reason: where);
            case 'routeState':
              expect(model.state.name, entry.value, reason: where);
            case 'result':
              final result = c.lastResult;
              final parts = (entry.value as String).split(':');
              expect(parts.first, 'unavailable', reason: where);
              expect(result, isA<VoiceRunUnavailable>(), reason: where);
              expect(
                (result! as VoiceRunUnavailable).kind.name,
                parts.last,
                reason: where,
              );
            default:
              fail('unknown fixture expectation ${entry.key}');
          }
        }
      }
    });
  }

  group('another app holds the headset while wake listens', () {
    ({VoiceController controller, RouteSeamModel model, RouteGatedTerminalWake wake})
    foreignComposition() {
      final model = RouteSeamModel();
      final engine = RouteGatedTerminalWake(model);
      final c = VoiceController(
        wakeWord: engine,
        wakeRouteAdmission: model,
        pcmStreamFactory: () async => const Stream<Float32List>.empty(),
        vadEngineFactory: () async => FakeVad.script(const <bool>[]),
        stt: FakeStt(''),
        agent: agent,
        feedback: feedback,
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );
      addTearDown(c.dispose);
      return (controller: c, model: model, wake: engine);
    }

    // Both orders occur on a device: the lifecycle's hold edge can reach the
    // controller before or after the wake reader's own end.
    for (final holdFirst in [true, false]) {
      test('wake pauses with its label and re-arms once at the clear edge, '
          'with no Retry (${holdFirst ? 'hold edge first' : 'reader end first'})',
          () async {
        final composition = foreignComposition();
        final c = composition.controller;
        final model = composition.model;
        final engine = composition.wake;
        unawaited(c.start());
        await settle();
        expect(c.state, VoicePipelineState.listening);
        expect(engine.starts, 1);
        expect(c.wakePausedByForeignHolder, isFalse);

        model.foreignHolder = true;
        if (holdFirst) model.setForeignHolder(true);
        engine.fail(1);
        await settle();
        if (!holdFirst) model.setForeignHolder(true);
        await settle();

        expect(c.wakePausedByForeignHolder, isTrue);
        expect(c.wakeRecoveryUnavailable, isFalse);
        expect(c.state, VoicePipelineState.idle);
        expect(c.awaitingWakeRouteAdmission, isTrue);
        expect(c.lastResult, isNot(isA<VoiceRunUnavailable>()));

        // Nothing re-arms while the holder keeps the headset.
        final startsWhilePaused = engine.starts;
        model.offer();
        await settle();
        expect(engine.starts, startsWhilePaused + 1, reason: 'one refused try');
        expect(c.state, VoicePipelineState.idle);
        expect(c.wakePausedByForeignHolder, isTrue);

        model.setForeignHolder(false);
        await settle();
        expect(c.state, VoicePipelineState.listening);
        expect(c.wakePausedByForeignHolder, isFalse);
        expect(c.awaitingWakeRouteAdmission, isFalse);
        expect(c.wakeRecoveryUnavailable, isFalse);
        final startsAfterRearm = engine.starts;

        // One re-arm per clear edge: a repeated offer starts nothing more.
        model.offer();
        await settle();
        expect(engine.starts, startsAfterRearm);
      });
    }

    test('the pause is reported only while wake is wanted and eligible', () async {
      final model = RouteSeamModel();
      final engine = RouteGatedWake(model);
      final c = VoiceController(
        wakeWord: engine,
        wakeRouteAdmission: model,
        pcmStreamFactory: () async => const Stream<Float32List>.empty(),
        vadEngineFactory: () async => FakeVad.script(const <bool>[]),
        stt: FakeStt(''),
        agent: agent,
        feedback: feedback,
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );
      addTearDown(c.dispose);
      var notifications = 0;
      c.addListener(() => notifications++);
      unawaited(c.start());
      await settle();
      await c.setWakeWordEnabled(false);
      await settle();

      // Native sends the edge whether or not wake is on: nothing is paused.
      model.setForeignHolder(true);
      await settle();
      expect(c.wakePausedByForeignHolder, isFalse);

      // Wake is switched on while the other app still holds the headset.
      await c.setWakeWordEnabled(true);
      await settle();
      expect(c.wakePausedByForeignHolder, isTrue);

      // Switching it off again withdraws the label at once, holder or not.
      final before = notifications;
      await c.setWakeWordEnabled(false);
      await settle();
      expect(c.wakePausedByForeignHolder, isFalse);
      expect(notifications, greaterThan(before), reason: 'Home must rebuild');

      // Stop (listening unwanted) withdraws it as well.
      await c.setWakeWordEnabled(true);
      await settle();
      expect(c.wakePausedByForeignHolder, isTrue);
      await c.stop();
      expect(c.wakePausedByForeignHolder, isFalse);
    });

    // The three secondary guards below keep a hold by another app from being
    // counted as a wake failure through the paths that do not report a typed
    // capture termination. Each is pinned on its own: the hold edge is first,
    // so the guard under test is the only thing that spares the failure count.
    test('an error reported by the wake engine while another app holds the '
        'headset is no failure and re-arms at the clear edge', () async {
      final model = RouteSeamModel();
      final engine = RouteGatedWake(model);
      final bridge = WakeWordErrorBridge();
      final c = VoiceController(
        wakeWord: engine,
        wakeWordErrorBridge: bridge,
        wakeRouteAdmission: model,
        pcmStreamFactory: () async => const Stream<Float32List>.empty(),
        vadEngineFactory: () async => FakeVad.script(const <bool>[]),
        stt: FakeStt(''),
        agent: agent,
        feedback: feedback,
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );
      addTearDown(c.dispose);
      unawaited(c.start());
      await settle();
      expect(c.state, VoicePipelineState.listening);

      model.setForeignHolder(true);
      bridge.report(Exception('reader ended'), StackTrace.current);
      await settle();

      expect(c.wakePausedByForeignHolder, isTrue);
      expect(c.state, VoicePipelineState.idle);
      expect(c.awaitingWakeRouteAdmission, isTrue);
      expect(c.wakeRecoveryUnavailable, isFalse);
      expect(c.lastResult, isNull);

      model.setForeignHolder(false);
      await settle();
      expect(c.state, VoicePipelineState.listening);
      expect(c.lastResult, isNull);
    });

    test('a wake start that fails while another app holds the headset is no '
        'failure and re-arms at the clear edge', () async {
      final model = RouteSeamModel();
      final engine = _FailingStartWake(model);
      final c = VoiceController(
        wakeWord: engine,
        wakeRouteAdmission: model,
        pcmStreamFactory: () async => const Stream<Float32List>.empty(),
        vadEngineFactory: () async => FakeVad.script(const <bool>[]),
        stt: FakeStt(''),
        agent: agent,
        feedback: feedback,
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );
      addTearDown(c.dispose);
      unawaited(c.start());
      await settle();
      expect(c.state, VoicePipelineState.listening);

      model.setForeignHolder(true);
      engine.fail(1);
      await settle();
      expect(c.awaitingWakeRouteAdmission, isTrue);

      // The offered retry reaches an engine that cannot open while the other
      // app holds the headset: an ordinary start failure, caused by the hold.
      model.offer();
      await settle();
      expect(engine.failedStarts, 1);
      expect(c.wakeRecoveryUnavailable, isFalse);
      expect(c.lastResult, isNull);
      expect(c.awaitingWakeRouteAdmission, isTrue);

      model.setForeignHolder(false);
      await settle();
      expect(c.state, VoicePipelineState.listening);
      expect(c.wakeRecoveryUnavailable, isFalse);
    });

    test('the hold edge makes an idle controller wait for the clear edge '
        'even after the engine gave up', () async {
      final model = RouteSeamModel();
      final engine = _FailingStartWake(model);
      final c = VoiceController(
        wakeWord: engine,
        wakeRouteAdmission: model,
        pcmStreamFactory: () async => const Stream<Float32List>.empty(),
        vadEngineFactory: () async => FakeVad.script(const <bool>[]),
        stt: FakeStt(''),
        agent: agent,
        feedback: feedback,
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );
      addTearDown(c.dispose);
      unawaited(c.start());
      await settle();
      // A termination whose single re-arm fails too uses up the retry: the
      // engine stays idle and unavailable.
      engine.failStarts = true;
      engine.fail(1);
      await settle();
      engine.failStarts = false;
      expect(c.state, VoicePipelineState.idle);
      expect(c.wakeRecoveryUnavailable, isTrue);
      expect(c.awaitingWakeRouteAdmission, isFalse);
      final starts = engine.starts;

      model.setForeignHolder(true);
      await settle();
      expect(c.awaitingWakeRouteAdmission, isTrue);
      expect(engine.starts, starts, reason: 'nothing starts while held');

      model.setForeignHolder(false);
      await settle();
      expect(c.state, VoicePipelineState.listening);
      expect(c.wakeRecoveryUnavailable, isFalse);
    });
  });

  test('an offer that arrives while the refused start is in flight retries it '
      'at once', () async {
    final model = RouteSeamModel()..state = RouteFixtureState.clearing;
    final hold = Completer<void>();
    final engine = _HeldRefusalWake(model, hold.future);
    final c = VoiceController(
      wakeWord: engine,
      wakeRouteAdmission: model,
      pcmStreamFactory: () async => const Stream<Float32List>.empty(),
      vadEngineFactory: () async => FakeVad.script(const <bool>[]),
      stt: FakeStt(''),
      agent: agent,
      feedback: feedback,
      authenticated: true,
      microphoneGranted: true,
      foregroundServiceHealthy: true,
    );
    addTearDown(c.dispose);
    unawaited(c.start());
    await settle();
    expect(engine.starts, 1);
    // Released and offered after native decided to refuse, before Dart saw it.
    model.state = RouteFixtureState.released;
    model.offer();
    hold.complete();
    await settle();
    expect(engine.starts, 2);
    expect(c.state, VoicePipelineState.listening);
    expect(c.awaitingWakeRouteAdmission, isFalse);
  });

  for (final scenario in <(String, void Function(VoiceController))>[
    (
      'the wake setting turned off',
      (c) => unawaited(c.setWakeWordEnabled(false)),
    ),
    ('Stop', (c) => unawaited(c.stop())),
  ]) {
    test('${scenario.$1} during a command reports no wake intent and '
        'suppresses the re-arm', () async {
      final open = Completer<void>();
      final composition = routeComposition(holdOpen: () => open.future);
      final c = composition.controller;
      addTearDown(c.dispose);
      unawaited(c.start());
      await settle();
      unawaited(c.tapToTalk());
      await settle();
      scenario.$2(c);
      open.complete();
      await settle();
      await cooldown();
      expect(composition.model.finished, [false]);
      expect(composition.wake.starts, 1);
    });
  }

  test(
    'service, detector and native reader states remain independent',
    () async {
      final engine = FixtureRecoveryWake();
      final coordinator = VoiceSessionCoordinator()
        ..setAuthenticated(true)
        ..setMicrophoneGranted(true)
        ..serviceStarted(1);
      final c = recoveryFixtureController(engine, coordinator);
      addTearDown(c.dispose);
      await c.start();
      expect(c.foregroundServiceHealthy, isTrue);
      expect(c.detectorArmed, isTrue);
      expect(c.wakeRecorderState, WakeRecorderState.unknown);
      engine.statusHandler?.call(1, WakeRecorderState.active);
      engine.fail(1);
      await engine.enteredStop.future;
      expect(c.foregroundServiceHealthy, isTrue);
      expect(c.detectorArmed, isFalse);
      expect(c.wakeRecorderState, WakeRecorderState.active);
      engine.statusHandler?.call(1, WakeRecorderState.exited);
      expect(c.wakeRecorderState, WakeRecorderState.exited);
      final revoked = c.setMicrophoneGranted(false);
      engine.releaseStop.complete();
      await revoked;
    },
  );

  for (final recovers in [true, false]) {
    test('a terminated wake capture is reported unavailable only when its '
        'single recovery fails (recovery ${recovers ? 'succeeds' : 'fails'})',
        () async {
      final engine = FixtureRecoveryWake()..failRearm = !recovers;
      final coordinator = VoiceSessionCoordinator()
        ..setAuthenticated(true)
        ..setMicrophoneGranted(true)
        ..serviceStarted(1);
      final c = recoveryFixtureController(engine, coordinator);
      addTearDown(c.dispose);
      await c.start();

      engine.fail(1);
      await engine.enteredStop.future;
      // The recovery is pending: Home must not ask for an app restart yet.
      expect(c.wakeRecoveryUnavailable, isFalse);

      engine.releaseStop.complete();
      await settle();
      expect(c.wakeRecoveryUnavailable, !recovers);
      expect(
        c.state,
        recovers ? VoicePipelineState.listening : VoicePipelineState.idle,
      );
    });
  }

  test(
    'service replacement during initial arm retires that detector',
    () async {
      final engine = DelayedWakeWord();
      final coordinator = VoiceSessionCoordinator()
        ..setAuthenticated(true)
        ..setMicrophoneGranted(true)
        ..serviceStarted(1);
      final c = VoiceController(
        wakeWord: engine,
        coordinator: coordinator,
        pcmStreamFactory: () async => const Stream<Float32List>.empty(),
        vadEngineFactory: () async => FakeVad.script(const <bool>[]),
        stt: FakeStt(''),
        agent: agent,
        feedback: feedback,
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );
      addTearDown(c.dispose);
      final starting = c.start();
      await engine.started.future;
      coordinator.serviceStarted(2);
      engine.releaseStart.complete();
      await starting;
      expect(engine.stops, 1);
      expect(c.state, VoicePipelineState.idle);
      expect(c.detectorArmed, isFalse);
    },
  );

  test('typed wake failure exposes unrecoverable re-arm', () async {
    final scenario = recoveryScenarios['unrecoverable'] as Map<String, dynamic>;
    final engine = FixtureRecoveryWake()..failRearm = true;
    final coordinator = VoiceSessionCoordinator()
      ..setAuthenticated(true)
      ..setMicrophoneGranted(true)
      ..serviceStarted(1);
    final c = recoveryFixtureController(engine, coordinator);
    addTearDown(c.dispose);
    await c.start();
    engine.fail(1);
    await engine.enteredStop.future;
    engine.releaseStop.complete();
    await Future<void>.delayed(Duration.zero);
    expect(engine.starts, scenario['expectedStarts']);
    expect(c.state.name, scenario['expectedState']);
    expect(c.wakeRecoveryUnavailable, isTrue);
  });

  for (final fails in [false, true]) {
    test(
      'personal terminal failure tears down before recovery (failure: $fails)',
      () async {
        final engine = RecoveringWakeWord()..failRecovery = fails;
        final bridge = WakeWordErrorBridge();
        final c = VoiceController(
          wakeWord: engine,
          wakeWordErrorBridge: bridge,
          pcmStreamFactory: () async => const Stream<Float32List>.empty(),
          vadEngineFactory: () async => FakeVad.script(const <bool>[]),
          stt: FakeStt(''),
          agent: agent,
          feedback: feedback,
          authenticated: true,
          microphoneGranted: true,
          foregroundServiceHealthy: true,
        );
        addTearDown(c.dispose);
        await c.start();
        bridge.report(Exception('terminal'), StackTrace.current);
        bridge.report(Exception('duplicate'), StackTrace.current);
        expect(c.state, VoicePipelineState.idle);
        await engine.stopEntered.future;
        expect(engine.starts, 1);
        engine.allowStop.complete();
        await Future<void>.delayed(Duration.zero);
        expect(engine.stops, 1);
        expect(engine.starts, 2);
        expect(
          c.state,
          fails ? VoicePipelineState.idle : VoicePipelineState.listening,
        );
        // A recovered engine drops the failure message; one that could not
        // be re-armed keeps it.
        expect(c.lastResult, fails ? isA<VoiceRunUnavailable>() : isNull);
      },
    );
  }

  test('personal terminal recovery is fenced by permission changes', () async {
    final engine = RecoveringWakeWord();
    final bridge = WakeWordErrorBridge();
    final c = VoiceController(
      wakeWord: engine,
      wakeWordErrorBridge: bridge,
      pcmStreamFactory: () async => const Stream<Float32List>.empty(),
      vadEngineFactory: () async => FakeVad.script(const <bool>[]),
      stt: FakeStt(''),
      agent: agent,
      feedback: feedback,
      authenticated: true,
      microphoneGranted: true,
      foregroundServiceHealthy: true,
    );
    addTearDown(c.dispose);
    await c.start();
    bridge.report(Exception('terminal'), StackTrace.current);
    await engine.stopEntered.future;
    final revoked = c.setMicrophoneGranted(false);
    engine.allowStop.complete();
    await revoked;
    expect(engine.starts, 1);
    expect(c.state, VoicePipelineState.idle);
  });

  test('personal terminal recovery is fenced by service replacement', () async {
    final engine = RecoveringWakeWord();
    final bridge = WakeWordErrorBridge();
    final coordinator = VoiceSessionCoordinator()
      ..setAuthenticated(true)
      ..setMicrophoneGranted(true)
      ..serviceStarted(1);
    final c = VoiceController(
      wakeWord: engine,
      wakeWordErrorBridge: bridge,
      coordinator: coordinator,
      pcmStreamFactory: () async => const Stream<Float32List>.empty(),
      vadEngineFactory: () async => FakeVad.script(const <bool>[]),
      stt: FakeStt(''),
      agent: agent,
      feedback: feedback,
      authenticated: true,
      microphoneGranted: true,
      foregroundServiceHealthy: true,
    );
    addTearDown(c.dispose);
    await c.start();
    bridge.report(Exception('terminal'), StackTrace.current);
    await engine.stopEntered.future;
    coordinator.serviceStarted(2);
    engine.allowStop.complete();
    await Future<void>.delayed(Duration.zero);
    expect(engine.starts, 1);
    expect(c.state, VoicePipelineState.idle);
  });

  test(
    'missing personal wake configuration leaves tap-to-talk available',
    () async {
      const unavailableReason = 'wake word unavailable; tap-to-talk only';
      final c = VoiceController(
        pcmStreamFactory: () async => const Stream<Float32List>.empty(),
        vadEngineFactory: () async => FakeVad.script(const <bool>[]),
        stt: FakeStt('next'),
        agent: agent,
        feedback: feedback,
        wakeWordUnavailableReason: unavailableReason,
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );
      addTearDown(c.dispose);

      await c.start();

      expect(c.state, VoicePipelineState.idle);
      expect(
        c.lastResult,
        isA<VoiceRunUnavailable>().having(
          (result) => result.reason,
          'reason',
          unavailableReason,
        ),
      );
    },
  );

  test(
    'terminal PCM completion automatically re-arms through the controller',
    () async {
      final sink = TerminalWakeSink();
      final pcm = TerminalPcmFactory();
      final adapter = FrameFedWakeWordAdapter(
        sink: sink,
        pcmStreamFactory: pcm.call,
      );
      final c = VoiceController(
        wakeWord: adapter,
        pcmStreamFactory: () async => Stream<Float32List>.empty(),
        vadEngineFactory: () async => FakeVad.script(<bool>[]),
        stt: FakeStt('next'),
        agent: agent,
        feedback: feedback,
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );

      final firstStart = sink.expectNextStart();
      await c.start();
      await firstStart.future;
      expect(c.state, VoicePipelineState.listening);

      final terminalStop = sink.expectNextStop();
      final secondStart = sink.expectNextStart();
      unawaited(pcm.controllers.single.close());
      await terminalStop.future;
      await pcm.releases.single.future;
      await secondStart.future;
      await Future<void>.delayed(Duration.zero);

      expect(c.state, VoicePipelineState.listening);
      expect(sink.starts, 2);
      expect(sink.stops, 1);
      expect(pcm.calls, 2);
      expect(pcm.activeStreams, 1);

      c.dispose();
      await pcm.releases.last.future;
    },
  );

  test(
    'terminal PCM completion concurrent with stop does not re-arm',
    () async {
      final sink = TerminalWakeSink();
      final pcm = TerminalPcmFactory(gateRelease: true);
      final adapter = FrameFedWakeWordAdapter(
        sink: sink,
        pcmStreamFactory: pcm.call,
      );
      final c = VoiceController(
        wakeWord: adapter,
        pcmStreamFactory: () async => Stream<Float32List>.empty(),
        vadEngineFactory: () async => FakeVad.script(<bool>[]),
        stt: FakeStt('next'),
        agent: agent,
        feedback: feedback,
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );

      final firstStart = sink.expectNextStart();
      await c.start();
      await firstStart.future;
      expect(c.state, VoicePipelineState.listening);

      unawaited(pcm.controllers.single.close());
      await pcm.cancellationStarts.single.future;
      final stop = c.stop();
      pcm.releaseLatest();

      await stop;
      await pcm.releases.single.future;

      expect(c.state, VoicePipelineState.idle);
      expect(sink.starts, 1);
      expect(sink.stops, 1);
      expect(pcm.calls, 1);
      expect(pcm.activeStreams, 0);

      c.dispose();
    },
  );

  test('terminal PCM error concurrent with stop does not re-arm', () async {
    final sink = TerminalWakeSink();
    final pcm = TerminalPcmFactory(gateRelease: true);
    final adapter = FrameFedWakeWordAdapter(
      sink: sink,
      pcmStreamFactory: pcm.call,
    );
    final c = VoiceController(
      wakeWord: adapter,
      pcmStreamFactory: () async => Stream<Float32List>.empty(),
      vadEngineFactory: () async => FakeVad.script(<bool>[]),
      stt: FakeStt('next'),
      agent: agent,
      feedback: feedback,
      authenticated: true,
      microphoneGranted: true,
      foregroundServiceHealthy: true,
    );

    final firstStart = sink.expectNextStart();
    await c.start();
    await firstStart.future;
    expect(c.state, VoicePipelineState.listening);

    pcm.controllers.single.addError(StateError('pcm source failed'));
    await pcm.cancellationStarts.single.future;
    final stop = c.stop();
    pcm.releaseLatest();

    await stop;
    await pcm.releases.single.future;

    expect(c.state, VoicePipelineState.idle);
    expect(sink.starts, 1);
    expect(sink.stops, 1);
    expect(pcm.calls, 1);
    expect(pcm.activeStreams, 0);

    c.dispose();
  });

  test(
    'terminal PCM error automatically re-arms without an async error',
    () async {
      final sink = TerminalWakeSink();
      final pcm = TerminalPcmFactory();
      final adapter = FrameFedWakeWordAdapter(
        sink: sink,
        pcmStreamFactory: pcm.call,
      );
      final c = VoiceController(
        wakeWord: adapter,
        pcmStreamFactory: () async => Stream<Float32List>.empty(),
        vadEngineFactory: () async => FakeVad.script(<bool>[]),
        stt: FakeStt('next'),
        agent: agent,
        feedback: feedback,
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );

      final firstStart = sink.expectNextStart();
      await c.start();
      await firstStart.future;
      expect(c.state, VoicePipelineState.listening);

      final terminalStop = sink.expectNextStop();
      final secondStart = sink.expectNextStart();
      pcm.controllers.single.addError(StateError('pcm source failed'));
      await terminalStop.future;
      await pcm.releases.single.future;
      await secondStart.future;
      await Future<void>.delayed(Duration.zero);

      expect(c.state, VoicePipelineState.listening);
      expect(sink.starts, 2);
      expect(sink.stops, 1);
      expect(pcm.calls, 2);
      expect(pcm.activeStreams, 1);

      c.dispose();
      await pcm.releases.last.future;
    },
  );

  test('wake → capture → stt → parse → execute → feedback; "next" reaches '
      'the playback controller and the latency is recorded', () async {
    final c = controller(speechFrames: 15);
    addTearDown(c.dispose);
    await c.start();

    wakeWord.trigger();
    await Future<void>.delayed(Duration.zero); // let the async pass run
    // Wait until feedback (stream + STT are all fakes — fast).
    for (var i = 0; i < 100 && c.state != VoicePipelineState.feedback; i++) {
      await Future<void>.delayed(const Duration(milliseconds: 1));
    }

    expect(c.state, VoicePipelineState.feedback);
    expect(c.lastTranscript, 'next');
    expect(agent.utterances, <String>['next']);
    expect(stt.calls, 1);

    // Latency record complete: per-stage latency is logged.
    expect(c.latencyLog, hasLength(1));
    final record = c.latencyLog.single;
    expect(record.sttEngine, 'fake');
    expect(record.transcript, 'next');
    expect(record.toString(), contains('tail='));
  });

  test('tap-to-talk enters at capture without the wake word', () async {
    final c = controller(speechFrames: 15);
    addTearDown(c.dispose);
    await c.tapToTalk();
    expect(c.state, VoicePipelineState.feedback);
    expect(agent.utterances, <String>['next']);
    expect(wakeWord.starts, 0);
  });

  // The controller owns a VAD for one capture and disposes it afterwards, so
  // every capture needs a live engine: 15 speech frames, then enough silence
  // to cross the 500 ms tail.
  Stream<Float32List> utteranceFrames() =>
      Stream.fromIterable([for (var i = 0; i < 32; i++) Float32List(frame)]);

  VoiceController tapController({
    required Future<VadEngine> Function() vadEngineFactory,
  }) {
    stt = FakeStt('next');
    return VoiceController(
      wakeWord: wakeWord,
      pcmStreamFactory: () async => utteranceFrames(),
      vadEngineFactory: vadEngineFactory,
      stt: stt,
      agent: agent,
      feedback: feedback,
      authenticated: true,
      microphoneGranted: true,
      foregroundServiceHealthy: true,
    );
  }

  test('a factory that creates one VAD per capture serves two captures in a '
      'row', () async {
    final engines = <SingleUseVad>[];
    final c = tapController(
      vadEngineFactory: () async {
        final vad = SingleUseVad(speechFrames: 15);
        engines.add(vad);
        return vad;
      },
    );
    addTearDown(c.dispose);

    await c.tapToTalk();
    await c.tapToTalk();

    expect(stt.calls, 2);
    expect(engines, hasLength(2));
    expect(engines.every((vad) => vad.disposed), isTrue);
  });

  test('a VAD cached across captures ends the second capture visibly '
      'instead of reporting no speech', () async {
    final cached = SingleUseVad(speechFrames: 15);
    final c = tapController(vadEngineFactory: () async => cached);
    addTearDown(c.dispose);

    await c.tapToTalk();
    await c.tapToTalk();

    expect(stt.calls, 1);
    expect(cached.disposed, isTrue);
    // A disposed engine is a programming error: the run ends as unavailable,
    // never as a quiet "no speech", and nothing escapes uncaught.
    expect(c.lastResult, isA<VoiceRunUnavailable>());
  });

  test(
    'tap-to-talk stays in capture while its PCM stream remains open',
    () async {
      final captureEntered = Completer<void>();
      final pcmStreamListening = Completer<void>();
      final pcmInput = StreamController<Float32List>(
        onListen: pcmStreamListening.complete,
        sync: true,
      );
      stt = FakeStt('next');
      final vad = FakeVad.script(const <bool>[false]);
      final c = VoiceController(
        wakeWord: wakeWord,
        pcmStreamFactory: () async => pcmInput.stream,
        vadEngineFactory: () async => vad,
        stt: stt,
        agent: agent,
        feedback: feedback,
      );
      void observeCapture() {
        if (c.state == VoicePipelineState.capture &&
            !captureEntered.isCompleted) {
          captureEntered.complete();
        }
      }

      c.addListener(observeCapture);
      addTearDown(() async {
        c.removeListener(observeCapture);
        await pcmInput.close();
        c.dispose();
      });

      final capturePipeline = c.tapToTalk();
      await captureEntered.future;
      await pcmStreamListening.future;
      pcmInput.add(Float32List(frame));

      expect(c.state, VoicePipelineState.capture);
      expect(c.lastResult, isNull);
      expect(vad.observedFrameCount, greaterThan(0));
      expect(stt.calls, 0);

      await pcmInput.close();
      await capturePipeline;

      expect(c.state, VoicePipelineState.feedback);
      expect(c.lastResult, isA<VoiceRunNoSpeech>());
      expect(stt.calls, 0);
    },
  );

  test('input while executing is ignored', () async {
    final c = controller(speechFrames: 15);
    addTearDown(c.dispose);
    // Not awaited: the second tap lands while the first pass is busy and
    // must be dropped (state machine: ignore new input while executing).
    final first = c.tapToTalk();
    final second = c.tapToTalk();
    await Future.wait(<Future<void>>[first, second]);
    expect(stt.calls, 1);
    expect(agent.utterances, <String>['next']);
  });

  test('Spotify absence does not disarm listening', () async {
    final c = controller(speechFrames: 15);
    addTearDown(c.dispose);
    await c.start();
    expect(c.state, VoicePipelineState.listening);

    await c.setSpotifyActive(false);
    expect(c.state, VoicePipelineState.listening);
    expect(wakeWord.stops, 0);

    await c.setSpotifyActive(true);
    expect(c.state, VoicePipelineState.listening);
    expect(wakeWord.starts, 1);
  });

  test('rapid eligibility changes do not strand wake listening', () async {
    final delayedWake = DelayedWakeWord();
    wakeWord = delayedWake;
    final c = controller(speechFrames: 15);
    addTearDown(c.dispose);

    final initialArm = c.start();
    await delayedWake.started.future;

    // Both changes arrive while native start is still in flight. The stale
    // arm must stop once, then the final eligible state must re-arm.
    final loggedOut = c.setAuthenticated(false);
    final loggedIn = c.setAuthenticated(true);
    delayedWake.releaseStart.complete();
    await Future.wait(<Future<void>>[initialArm, loggedOut, loggedIn]);

    expect(c.state, VoicePipelineState.listening);
    expect(delayedWake.starts, 2);
    expect(delayedWake.stops, 1);
  });

  test(
    'dispose() releases the wake-word engine native resources',
    () async {
      final c = controller(speechFrames: 15);
      await c.start();
      expect(wakeWord.disposed, 0);

      c.dispose();
      expect(
        wakeWord.disposed,
        1,
        reason: 'deleting _wakeWord?.dispose() must fail this test',
      );
    },
  );

  test(
    'wake-word setting off → never listens, tap-to-talk still works',
    () async {
      final c = controller(speechFrames: 15);
      addTearDown(c.dispose);
      await c.setWakeWordEnabled(false);
      await c.start();
      expect(c.state, VoicePipelineState.idle);
      expect(wakeWord.starts, 0);

      await c.tapToTalk();
      expect(agent.utterances, <String>['next']);
    },
  );
  test('too-short burst discards: no STT call, back to listening', () async {
    final c = controller(speechFrames: 3); // 96 ms < 200 ms minimum
    addTearDown(c.dispose);
    await c.start();
    wakeWord.trigger();
    for (var i = 0; i < 100 && c.state != VoicePipelineState.feedback; i++) {
      await Future<void>.delayed(const Duration(milliseconds: 1));
    }
    expect(stt.calls, 0);
    expect(agent.utterances, isEmpty);
    expect(c.lastResult, isA<VoiceRunNoSpeech>());
  });

  group('a stream that ends normally finishes the utterance', () {
    // The native utterance cap of a headset command closes the PCM stream
    // after whole frames; what was spoken goes to STT (CAPTURED means
    // "to STT"). Each frame below is silent audio; only the VAD verdicts
    // matter.
    VoiceController scriptedController(
      List<bool> verdicts, {
      PcmCaptureRoute? route,
    }) {
      stt = FakeStt('next');
      return VoiceController(
        wakeWord: wakeWord,
        pcmStreamFactory: () async => Stream.fromIterable(
          List.generate(verdicts.length, (_) => Float32List(frame)),
        ),
        vadEngineFactory: () async => FakeVad.script(verdicts),
        stt: stt,
        agent: agent,
        feedback: feedback,
        capturedRoute: route == null ? null : () => route,
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );
    }

    List<String> captureEndLines(List<String> lines) =>
        lines.where((l) => l.startsWith('[voice] capture end')).toList();

    // 40 speech frames, then 100 frames alternating speech and silence: the
    // longest silence is one frame, far under the 16 frames of the tail, and
    // the 140 frames (4.5 s) are under the 10 s cap, so only the end of the
    // stream can decide.
    final speechWithoutTail = <bool>[
      for (var i = 0; i < 40; i++) true,
      for (var i = 0; i < 100; i++) i.isEven,
    ];

    test('enough speech goes to STT exactly once', () async {
      final lines = captureDebugPrint();
      final c = scriptedController(speechWithoutTail);
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(stt.calls, 1);
      expect(c.lastTranscript, 'next');
      expect(captureEndLines(lines), <String>[
        '[voice] capture end cause=stream_end route=built_in frames=140 '
            'speech_frames=90 first_speech=0 last_speech=138 '
            'max_silence_run=1 peak_dbfs=-100 rms_dbfs=-100 '
            'ms_cue_to_first_speech=-1',
      ]);
    });

    test('no speech at all is not understood and never reaches STT', () async {
      final lines = captureDebugPrint();
      final c = scriptedController(List<bool>.filled(100, false));
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(stt.calls, 0);
      expect(c.lastResult, isA<VoiceRunNoSpeech>());
      expect(captureEndLines(lines), <String>[
        '[voice] capture end cause=stream_end route=built_in frames=100 '
            'speech_frames=0 first_speech=-1 last_speech=-1 '
            'max_silence_run=0 peak_dbfs=-100 rms_dbfs=-100 '
            'ms_cue_to_first_speech=-1',
      ]);
    });

    test('a headset capture names its route in the line', () async {
      final lines = captureDebugPrint();
      final c = scriptedController(
        List<bool>.filled(40, true),
        route: const PcmCaptureRoute(
          kind: PcmRouteKind.bluetoothSco,
          phoneFallback: false,
          inputVerified: true,
        ),
      );
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(stt.calls, 1);
      expect(captureEndLines(lines), <String>[
        '[voice] capture end cause=stream_end route=sco frames=40 '
            'speech_frames=40 first_speech=0 last_speech=39 '
            'max_silence_run=0 peak_dbfs=-100 rms_dbfs=-100 '
            'ms_cue_to_first_speech=-1',
      ]);
    });

    test('a silent headset capture that the native cap ends is tap-to-talk, '
        'not unavailable', () async {
      final lines = captureDebugPrint();
      final c = scriptedController(
        List<bool>.filled(100, false),
        route: const PcmCaptureRoute(
          kind: PcmRouteKind.bluetoothSco,
          phoneFallback: false,
          inputVerified: true,
        ),
      );
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(stt.calls, 0);
      // The screen shows "Tap and speak a command" for an empty
      // not-understood result without a transcript.
      expect(c.lastResult, isA<VoiceRunNoSpeech>());
      expect(c.lastTranscript, isNull);
      expect(captureEndLines(lines), <String>[
        '[voice] capture end cause=stream_end route=sco frames=100 '
            'speech_frames=0 first_speech=-1 last_speech=-1 '
            'max_silence_run=0 peak_dbfs=-100 rms_dbfs=-100 '
            'ms_cue_to_first_speech=-1',
      ]);
    });

    test('a phone-fallback route is labelled fallback', () async {
      final lines = captureDebugPrint();
      final c = scriptedController(
        List<bool>.filled(40, true),
        route: const PcmCaptureRoute(
          kind: PcmRouteKind.builtIn,
          phoneFallback: true,
          inputVerified: true,
        ),
      );
      addTearDown(c.dispose);

      await c.tapToTalk();

      expect(captureEndLines(lines).single, contains(' route=fallback '));
    });

    test('a command cancelled while capturing logs one line with '
        'cause=cancelled', () async {
      final lines = captureDebugPrint();
      final pcmListening = Completer<void>();
      final pcmInput = StreamController<Float32List>(
        onListen: pcmListening.complete,
      );
      stt = FakeStt('next');
      final c = VoiceController(
        wakeWord: wakeWord,
        pcmStreamFactory: () async => pcmInput.stream,
        vadEngineFactory: () async => FakeVad.script(const <bool>[false]),
        stt: stt,
        agent: agent,
        feedback: feedback,
      );
      addTearDown(() async {
        await pcmInput.close();
        c.dispose();
      });

      final capture = c.tapToTalk();
      await pcmListening.future;
      pcmInput.add(Float32List(frame));
      // Let the frame reach the pipeline before the command is cancelled.
      await Future<void>.delayed(Duration.zero);
      await c.stop();
      await capture;

      expect(stt.calls, 0);
      expect(captureEndLines(lines), <String>[
        '[voice] capture end cause=cancelled route=built_in frames=1 '
            'speech_frames=0 first_speech=-1 last_speech=-1 '
            'max_silence_run=0 peak_dbfs=-100 rms_dbfs=-100 '
            'ms_cue_to_first_speech=-1',
      ]);
    });

    test('a ready cue during the capture times the first speech frame from '
        'the cue', () async {
      final lines = captureDebugPrint();
      final pcmListening = Completer<void>();
      final pcmInput = StreamController<Float32List>(
        onListen: pcmListening.complete,
      );
      stt = FakeStt('next');
      final c = VoiceController(
        wakeWord: wakeWord,
        pcmStreamFactory: () async => pcmInput.stream,
        // Frames 0-3 are silence, frames 4-11 speech (8 frames, 256 ms).
        vadEngineFactory: () async =>
            FakeVad.script(<bool>[for (var i = 0; i < 12; i++) i >= 4]),
        stt: stt,
        agent: agent,
        feedback: feedback,
      );
      addTearDown(c.dispose);

      final capture = c.tapToTalk();
      await pcmListening.future;
      // The cue arrives after 2 frames: the first speech frame (index 4) is
      // 2 frames = 64 ms after it.
      for (var i = 0; i < 12; i++) {
        if (i == 2) c.markCommandReady();
        pcmInput.add(Float32List(frame));
        await pumpEventQueue();
      }
      await pcmInput.close();
      await capture;

      expect(stt.calls, 1);
      expect(captureEndLines(lines), <String>[
        '[voice] capture end cause=stream_end route=built_in frames=12 '
            'speech_frames=8 first_speech=4 last_speech=11 '
            'max_silence_run=0 peak_dbfs=-100 rms_dbfs=-100 '
            'ms_cue_to_first_speech=64',
      ]);
    });
  });

  test('pipeline error surfaces as feedback, never throws', () async {
    stt = FakeStt('next');
    final c = VoiceController(
      wakeWord: wakeWord,
      pcmStreamFactory: () async =>
          Stream.fromIterable(<Float32List>[Float32List(frame)]),
      vadEngineFactory: () async => throw Exception('vad missing'),
      stt: stt,
      agent: agent,
      feedback: feedback,
    );
    addTearDown(c.dispose);
    await c.tapToTalk();
    expect(c.state, VoicePipelineState.feedback);
    expect(c.lastResult, isA<VoiceRunUnavailable>());
  });

  test('VAD initialization failure does not open the microphone', () async {
    var opens = 0;
    final c = VoiceController(
      pcmStreamFactory: () async {
        opens++;
        return const Stream<Float32List>.empty();
      },
      vadEngineFactory: () async => throw Exception('VAD unavailable'),
      stt: FakeStt('next'),
      agent: agent,
      feedback: feedback,
    );
    addTearDown(c.dispose);
    await c.tapToTalk();
    expect(opens, 0);
    expect(c.lastResult, isA<VoiceRunUnavailable>());
  });

  test('VAD failure releases the PCM subscription and VAD', () async {
    final vad = FailingVad();
    var released = false;
    final listening = Completer<void>();
    late StreamController<Float32List> pcm;
    pcm = StreamController<Float32List>(
      onListen: listening.complete,
      onCancel: () {
        released = true;
      },
    );
    final c = VoiceController(
      pcmStreamFactory: () async => pcm.stream,
      vadEngineFactory: () async => vad,
      stt: FakeStt('next'),
      agent: agent,
      feedback: feedback,
    );
    addTearDown(c.dispose);
    final capture = c.tapToTalk();
    await listening.future;
    pcm.add(Float32List(frame));
    await capture;
    expect(released, isTrue);
    expect(vad.disposed, isTrue);
    expect(c.lastResult, isA<VoiceRunUnavailable>());
  });

  test('asset-bundle miss (FlutterError — an Error, not an Exception) '
      'surfaces as feedback, never an uncaught Error (missing VAD/STT '
      'assets on a fresh checkout)', () async {
    stt = FakeStt('next');
    final c = VoiceController(
      wakeWord: wakeWord,
      pcmStreamFactory: () async =>
          Stream.fromIterable(<Float32List>[Float32List(frame)]),
      vadEngineFactory: () async =>
          throw FlutterError('Unable to load asset: silero_vad.onnx'),
      stt: stt,
      agent: agent,
      feedback: feedback,
    );
    addTearDown(c.dispose);
    // Awaits cleanly: an uncaught Error would fail this future instead.
    await c.tapToTalk();
    expect(c.state, VoicePipelineState.feedback);
    expect(c.lastResult, isA<VoiceRunUnavailable>());
    expect(agent.utterances, isEmpty);
  });

  test('STT configuration failure is typed, actionable, and re-arms wake', () {
    fakeAsync((async) {
      final frames = <Float32List>[
        for (var i = 0; i < 32; i++) Float32List(frame),
      ];
      final verdicts = <bool>[
        for (var i = 0; i < 15; i++) true,
        for (var i = 0; i < 17; i++) false,
      ];
      final c = VoiceController(
        wakeWord: wakeWord,
        pcmStreamFactory: () async => Stream.fromIterable(frames),
        vadEngineFactory: () async => FakeVad.script(verdicts),
        stt: const _ConfigurationFailingStt(sttConfigurationFailureFixture),
        agent: agent,
        feedback: feedback,
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );
      addTearDown(c.dispose);

      unawaited(c.start());
      async.flushMicrotasks();
      expect(c.state, VoicePipelineState.listening);

      wakeWord.trigger();
      for (var i = 0; i < 10 && c.state != VoicePipelineState.feedback; i++) {
        async.flushMicrotasks();
        async.elapse(Duration.zero);
      }

      expect(c.state, VoicePipelineState.feedback);
      final result = c.lastResult;
      expect(result, isA<VoiceRunSetupRequired>());
      expect(
        (result! as VoiceRunSetupRequired).issue,
        sttConfigurationFailureFixture,
      );

      async.elapse(AppConfig.voiceCommandCooldown);
      async.flushMicrotasks();
      expect(c.state, VoicePipelineState.listening);
      expect(wakeWord.starts, 2);
    });
  });

  test('a cooldown or eligibility event after Stop cannot re-arm wake', () {
    fakeAsync((async) {
      final frames = <Float32List>[
        for (var i = 0; i < 32; i++) Float32List(frame),
      ];
      final verdicts = <bool>[
        for (var i = 0; i < 15; i++) true,
        for (var i = 0; i < 17; i++) false,
      ];
      final coordinator = VoiceSessionCoordinator()
        ..setAuthenticated(true)
        ..setMicrophoneGranted(true)
        ..setWakeAvailable(true)
        ..setWakeIntentReady(true)
        ..setWakeEnabled(true)
        ..setVisible(true);
      final c = VoiceController(
        wakeWord: wakeWord,
        coordinator: coordinator,
        pcmStreamFactory: () async => Stream.fromIterable(frames),
        vadEngineFactory: () async => FakeVad.script(verdicts),
        stt: const _ConfigurationFailingStt(sttConfigurationFailureFixture),
        agent: agent,
        feedback: feedback,
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );
      addTearDown(c.dispose);
      unawaited(c.start());
      async.flushMicrotasks();
      wakeWord.trigger();
      for (var i = 0; i < 10 && c.state != VoicePipelineState.feedback; i++) {
        async.flushMicrotasks();
        async.elapse(Duration.zero);
      }
      expect(c.state, VoicePipelineState.feedback);
      expect(wakeWord.starts, 1);

      // The notification Stop arrives while the cooldown timer is pending.
      unawaited(c.stop());
      async.flushMicrotasks();
      async.elapse(AppConfig.voiceCommandCooldown);
      unawaited(c.setForegroundServiceHealthy(false));
      unawaited(c.setForegroundServiceHealthy(true));
      unawaited(c.setWakeWordEnabled(false));
      unawaited(c.setWakeWordEnabled(true));
      async.flushMicrotasks();

      expect(coordinator.stopped, isTrue);
      expect(coordinator.serviceDemand, isFalse);
      expect(c.state, VoicePipelineState.idle);
      expect(wakeWord.starts, 1);
    });
  });

  test('setSttEngine (Settings selector) swaps the engine for the next '
      'capture', () async {
    final first = FakeStt('next');
    final second = FakeStt('pauza');
    final frames = <Float32List>[
      for (var i = 0; i < 32; i++) Float32List(frame),
    ];
    final verdicts = <bool>[
      for (var i = 0; i < 15; i++) true,
      for (var i = 0; i < 17; i++) false,
    ];
    final c = VoiceController(
      wakeWord: wakeWord,
      pcmStreamFactory: () async => Stream.fromIterable(frames),
      vadEngineFactory: () async => FakeVad.script(verdicts),
      stt: first,
      agent: agent,
      feedback: feedback,
    );
    addTearDown(c.dispose);

    c.setSttEngine(second);
    await c.tapToTalk();

    expect(first.calls, 0);
    expect(second.calls, 1);
    expect(c.lastTranscript, 'pauza');
    expect(agent.utterances, <String>['pauza']);
  });

  test('live-listening engine (system STT) skips record+VAD and flows '
      'through the same parse/execute path', () async {
    final live = FakeLiveStt('next');
    final c = VoiceController(
      wakeWord: wakeWord,
      // Both capture-stage seams throw if touched — proves the bypass.
      pcmStreamFactory: () async => throw StateError('record touched'),
      vadEngineFactory: () async => throw StateError('vad touched'),
      stt: live,
      agent: agent,
      feedback: feedback,
    );
    addTearDown(c.dispose);

    await c.tapToTalk();

    expect(c.state, VoicePipelineState.feedback);
    expect(c.lastTranscript, 'next');
    expect(live.calls, 1);
    expect(agent.utterances, <String>['next']);
    // Latency log carries the engine tag for the A/B report.
    expect(c.latencyLog.single.sttEngine, 'system');
  });
}
