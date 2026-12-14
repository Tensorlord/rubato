// Composed scenarios for routed command capture: the real controller,
// coordinator, supervisor, PCM transport client and command executor over a
// fake native side that follows the headset command
// PCM transport protocol.
// The native route lifecycle itself is covered by its own Kotlin tests; here
// native answers are scripted, and every expectation (who settles, what the
// user is told, what reaches dispatch) is written independently of the code.
import 'dart:async';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/core/permissions_hub.dart';
import 'package:rubato/voice/android_pcm_stream.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/vad.dart';
import 'package:rubato/voice/voice_controller.dart';
import 'package:rubato/voice/voice_service_supervisor.dart';
import 'package:rubato/voice/voice_session_coordinator.dart';
import 'package:rubato/voice/wake_route_admission.dart';
import 'package:rubato/voice/wake_word.dart';
import 'package:rubato/voice/voice_agent.dart';
import 'package:rubato/voice/voice_feedback.dart';
import 'package:rubato/voice/voice_run_result.dart';

import '../helpers/agent_test_support.dart';
import '../helpers/captured_debug_print.dart';
import '../helpers/fake_native_transport.dart';
import '../helpers/fake_voice_service.dart';

class _Stt implements SttEngine {
  var calls = 0;
  @override
  Future<SttResult> transcribe(Float32List samples) async {
    calls++;
    return const SttResult(
      text: 'next',
      engine: 'fixture',
      latency: Duration.zero,
    );
  }
}

/// Speech for the first [speechFrames] frames of a capture, silence after.
class _Vad implements VadEngine {
  static const speechFrames = 15;
  var frames = 0;
  @override
  bool isSpeech(Float32List frame) => frames++ < speechFrames;
  @override
  void reset() => frames = 0;
  @override
  void dispose() {}
}

class _Wake implements WakeWordEngine {
  void Function(int)? onWake;
  var starts = 0;
  var stops = 0;
  bool failStop = false;
  @override
  Future<void> start(void Function(int) onWake) async {
    starts++;
    this.onWake = onWake;
  }

  @override
  Future<void> stop() async {
    stops++;
    if (failStop) throw Exception('wake stop failed');
  }

  @override
  Future<void> dispose() async {}
}

class _LiveRecognition implements CancellableLiveRecognition {
  final response = Completer<SttResult>();
  final release = Completer<bool>();
  @override
  Future<SttResult> get result => response.future;
  @override
  Future<bool> get microphoneReleased => release.future;
  @override
  Future<void> cancel() async {
    if (!release.isCompleted) release.complete(true);
  }
}

class _LiveEngine implements CancellableLiveSttEngine {
  final recognition = _LiveRecognition();
  var starts = 0;
  @override
  CancellableLiveRecognition startRecognition() {
    starts++;
    return recognition;
  }

  @override
  Future<SttResult> transcribe(Float32List samples) =>
      throw StateError('a live recognizer owns its microphone');
}

const _engineGeneration = 1;
const _firstServiceIdentity = 1;

class _Rig {
  _Rig({bool routingInUse = true, SttEngine? stt, bool withWake = false})
    : native = FakeNativeTransport()..routingInUse = routingInUse {
    native.install();
    transport = AndroidPcmTransport();
    channel.initialSnapshot = {
      'engineGeneration': _engineGeneration,
      'serviceIdentity': _firstServiceIdentity,
      'running': true,
      'stoppedByUser': false,
    };
    coordinator
      ..setAuthenticated(true)
      ..setMicrophoneGranted(true)
      // Continuous wake is wanted so the microphone service runs and a
      // capture binds to it; tests turn it off where demand must end.
      ..setWakeEnabled(true)
      ..setWakeAvailable(true)
      ..setWakeIntentReady(true)
      ..setVisible(true);
    supervisor = VoiceServiceSupervisor(
      coordinator: coordinator,
      channel: channel,
      permissionHub: FakePermissionHub(micState: PermissionState.granted),
    );
    factory = AndroidPcmStreamFactory(
      transport: transport,
      fallback: () async {
        recordFactoryCalls++;
        return recordStream;
      },
      triggerProvider: () => controller.captureStartedByWake
          ? PcmStartTrigger.wake
          : PcmStartTrigger.explicit,
      captureGeneration: () => controller.captureGeneration,
      onReadyCue: () => controller.markCommandReady(),
      onRouteNotHeld: (generation) =>
          coordinator.routeSettled(generation, released: true, acquired: false),
    );
    controller = VoiceController(
      wakeWord: withWake ? wake : null,
      coordinator: coordinator,
      pcmStreamFactory: factory.call,
      capturedRoute: () => factory.lastRoute,
      commandRouteRequired: () => transport.commandRoutingInUse,
      phoneFallbackCaptures: transport.fallbackCaptures,
      wakeRouteAdmission: AndroidWakeRouteAdmission(
        serviceChannel: channel,
        transport: transport,
        engineGeneration: () => _engineGeneration,
      ),
      onLeaseChanged: () => unawaited(supervisor.leaseChanged()),
      vadEngineFactory: () async => _Vad(),
      stt: stt ?? this.stt,
      agent: agent,
      feedback: FakeVoiceFeedback(),
      authenticated: true,
      microphoneGranted: true,
      foregroundServiceHealthy: true,
      wakeWordEnabled: withWake,
    );
  }

  final FakeNativeTransport native;
  final channel = FakeVoiceServiceChannel();
  final coordinator = VoiceSessionCoordinator();
  final agent = FakeVoiceAgent(
    List<AgentRunReport>.generate(8, (_) => agentReport()),
  );
  final stt = _Stt();
  final wake = _Wake();
  final recordStream = const Stream<Float32List>.empty();
  var recordFactoryCalls = 0;
  late final AndroidPcmTransport transport;
  late final VoiceServiceSupervisor supervisor;
  late final AndroidPcmStreamFactory factory;
  late final VoiceController controller;

  Future<void> start() async {
    await transport.queryCommandRouting();
    await supervisor.start();
  }

  /// A tap that opens a capture native holds until [releaseOpen].
  Future<void> tapHeld() async {
    native.holdOpen = Completer<void>();
    unawaited(controller.tapToTalk());
    await pumpEventQueue();
  }

  void releaseOpen() {
    native.holdOpen!.complete();
    native.holdOpen = null;
  }

  Map<Object?, Object?> get lastOpen => native.opens.last;

  /// The lease generation that tags the capture opened last.
  int get lastTag => lastOpen['captureGeneration']! as int;

  Future<void> sendBatches(
    int generation, {
    int count = 13,
    String route = 'bluetooth_sco',
  }) async {
    for (var i = 0; i < count; i++) {
      native.batch(generation, first: 200 + i);
      await pumpEventQueue();
    }
  }

  /// Native's answer for the start tagged [tag]. [acquired] false is a start
  /// that held no route (dropped, refused or never acquired).
  void settle(int tag, {required bool released, bool acquired = true}) =>
      channel.emitRouteSettled(
        captureGeneration: tag,
        released: released,
        acquired: acquired,
        engineGeneration: _engineGeneration,
      );

  Future<void> dispose() async {
    controller.dispose();
    supervisor.dispose();
    await transport.dispose();
    native.uninstall();
  }
}

Map<String, Object?> _fallbackOffer(int generation) => {
  'type': 'captureOpened',
  'schemaVersion': 1,
  'status': 'started',
  'purpose': 'command',
  'generation': generation,
  'route': 'built_in',
  'phoneFallback': true,
  'inputVerified': true,
  'batchSamples': FakeNativeTransport.batchSamples,
  'maxOutstandingCredits': 8,
};

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late _Rig rig;
  var rigLive = false;
  Future<_Rig> build({
    bool routingInUse = true,
    SttEngine? stt,
    bool withWake = false,
  }) async {
    rig = _Rig(routingInUse: routingInUse, stt: stt, withWake: withWake);
    rigLive = true;
    await rig.start();
    return rig;
  }

  tearDown(() async {
    if (!rigLive) return;
    rigLive = false;
    await rig.dispose();
  });

  group('a tap on a routed capture', () {
    test('tags the start with its lease, reports connecting, verified and '
        'ready only as frames arrive, dispatches and keeps the lease until '
        'the route settles', () async {
      await build();
      await rig.tapHeld();

      expect(rig.lastOpen['trigger'], 'explicit');
      expect(rig.lastTag, rig.coordinator.activeLease!.generation);
      expect(rig.controller.captureFeedback, VoiceCaptureFeedback.connecting);

      rig.releaseOpen();
      await pumpEventQueue();
      // An opened recorder alone is not readiness: no frame was consumed yet.
      expect(rig.controller.captureFeedback, VoiceCaptureFeedback.connecting);

      rig.native.batch(1);
      await pumpEventQueue();
      expect(
        rig.controller.captureFeedback,
        VoiceCaptureFeedback.headsetVerified,
      );

      rig.native.send({
        'type': 'ready',
        'schemaVersion': 1,
        'purpose': 'command',
        'generation': 1,
      });
      await pumpEventQueue();
      expect(rig.controller.captureFeedback, VoiceCaptureFeedback.headsetReady);

      await rig.controller.setWakeWordEnabled(false);
      await rig.sendBatches(1);
      await pumpEventQueue();
      expect(rig.agent.utterances, <String>['next']);
      expect(rig.stt.calls, 1);
      expect(rig.native.cancels, [1]);
      expect(rig.native.finished, [false]);
      expect(rig.controller.captureFeedback, VoiceCaptureFeedback.none);

      // The microphone is released, the route is not: the lease stays.
      expect(rig.coordinator.activeLease, isNotNull);
      expect(rig.coordinator.serviceDemand, isTrue);
      rig.settle(rig.lastTag, released: true);
      await pumpEventQueue();
      expect(rig.coordinator.activeLease, isNull);
      expect(rig.coordinator.serviceDemand, isFalse);
      expect(rig.recordFactoryCalls, 0);
    });

    test('a native end by the utterance cap sends the speech heard so far '
        'to STT', () async {
      await build();
      await rig.tapHeld();
      rig.releaseOpen();
      await pumpEventQueue();
      // 8 batches of 1,280 samples are 20 frames: 15 speech frames (480 ms,
      // over the 200 ms minimum) and only 5 silence frames, far from the
      // 500 ms tail, so the VAD rules alone never end this capture.
      await rig.sendBatches(1, count: 8);
      expect(rig.stt.calls, 0);

      rig.native.end(1);
      await pumpEventQueue();

      expect(rig.stt.calls, 1);
      expect(rig.agent.utterances, <String>['next']);
    });

    test('an unverified recorder input is never labelled headset', () async {
      await build();
      rig.native.openReply = {
        'status': 'started',
        'schemaVersion': 1,
        'purpose': 'command',
        'generation': 1,
        'route': 'bluetooth_sco',
        'phoneFallback': false,
        'inputVerified': false,
        'batchSamples': FakeNativeTransport.batchSamples,
        'maxOutstandingCredits': 8,
      };
      unawaited(rig.controller.tapToTalk());
      await pumpEventQueue();
      rig.native.batch(1);
      await pumpEventQueue();
      expect(rig.controller.captureFeedback, VoiceCaptureFeedback.none);
    });

    test('with no headset pair native answers built_in_path: the ordinary '
        'recorder serves it and the lease still waits for the lifecycle '
        'answer that the start holds no route', () async {
      await build();
      rig.native.openReply = {'status': 'built_in_path'};
      final done = rig.controller.tapToTalk();
      await pumpEventQueue();
      expect(rig.recordFactoryCalls, 1);
      await done;
      expect(rig.coordinator.activeLease, isNotNull);
      rig.settle(rig.lastTag, released: true);
      await pumpEventQueue();
      expect(rig.coordinator.activeLease, isNull);
    });

    test('with routing off the ordinary recorder serves it and no lease waits '
        'for a settlement', () async {
      await build(routingInUse: false);
      rig.native.openReply = {'status': 'not_in_use', 'reason': 'rollout'};
      final done = rig.controller.tapToTalk();
      await done;
      expect(rig.native.routingQueries, hasLength(1));
      expect(rig.recordFactoryCalls, 1);
      expect(rig.coordinator.activeLease, isNull);
      expect(rig.controller.captureFeedback, VoiceCaptureFeedback.none);
    });

    test(
      'a routed lease whose open native never routed is settled locally',
      () async {
        await build();
        rig.native.openReply = {
          'status': 'not_in_use',
          'reason': 'no_listener',
        };
        await rig.controller.tapToTalk();
        expect(rig.recordFactoryCalls, 1);
        expect(rig.coordinator.activeLease, isNull);
      },
    );

    test('a platform-managed live recognizer holds no route', () async {
      final live = _LiveEngine();
      await build(stt: live);
      final done = rig.controller.tapToTalk();
      await pumpEventQueue();
      expect(live.starts, 1);
      expect(rig.native.opens, isEmpty);
      live.recognition.response.complete(
        const SttResult(text: 'next', engine: 'system', latency: Duration.zero),
      );
      live.recognition.release.complete(true);
      await done;
      expect(rig.coordinator.activeLease, isNull);
    });
  });

  test('a command cancelled before native saw its start leaves no route to '
      'wait for', () async {
    await build();
    unawaited(rig.controller.tapToTalk());
    final stopped = rig.controller.stop();
    await stopped;
    await pumpEventQueue();
    expect(rig.native.opens, isEmpty);
    expect(rig.coordinator.activeLease, isNull);
    expect(rig.coordinator.serviceDemand, isFalse);
  });

  group('a wake-triggered command', () {
    test('stops wake first, opens a wake-trigger start and ends its busy span '
        'with the wake intent', () async {
      await build(withWake: true);
      await rig.controller.start();
      expect(rig.wake.starts, 1);
      rig.wake.onWake!(0);
      await pumpEventQueue();
      expect(rig.wake.stops, 1);
      expect(rig.lastOpen['trigger'], 'wake');
      expect(rig.lastTag, rig.coordinator.activeLease!.generation);
      await rig.sendBatches(1);
      await pumpEventQueue();
      expect(rig.agent.utterances, <String>['next']);
      expect(rig.native.finished, [true]);
    });

    test('a command refused because the route is not Released is a retry, '
        'not a wake failure', () async {
      await build(withWake: true);
      await rig.controller.start();
      rig.native.openReply = {
        'status': 'unavailable',
        'reason': 'route_not_released',
      };
      rig.wake.onWake!(0);
      await pumpEventQueue();
      expect(
        rig.controller.lastResult,
        isA<VoiceRunUnavailable>().having(
          (result) => result.kind,
          'kind',
          VoiceRunUnavailableKind.routeNotReleased,
        ),
      );
      expect(rig.controller.wakeRecoveryUnavailable, isFalse);
      expect(rig.agent.utterances, isEmpty);
      // A refusal before any recorder leaves the microphone available; the
      // start never acquired the route.
      rig.settle(rig.lastTag, released: true, acquired: false);
      await pumpEventQueue();
      expect(rig.coordinator.activeLease, isNull);
    });
  });

  group('a tap after the command finished while its route still releases', () {
    test('is the queued start: accepted under its own tag, held natively, '
        'and a tap during the first command stays ignored', () async {
      await build();
      await rig.tapHeld();
      rig.releaseOpen();
      await pumpEventQueue();
      final firstTag = rig.lastTag;
      // A tap while the first command is still capturing is ignored.
      await rig.controller.tapToTalk();
      expect(rig.native.opens, hasLength(1));

      await rig.sendBatches(1);
      await pumpEventQueue();
      expect(rig.agent.utterances, <String>['next']);
      // The first command finished; its route has not settled yet.
      expect(rig.coordinator.activeLease!.generation, firstTag);

      await rig.tapHeld();
      expect(rig.native.opens, hasLength(2));
      final secondTag = rig.lastTag;
      expect(secondTag, isNot(firstTag));
      expect(rig.controller.captureFeedback, VoiceCaptureFeedback.connecting);

      // The release edge of the first route lets the queued start run.
      rig.settle(firstTag, released: true);
      await pumpEventQueue();
      expect(rig.coordinator.activeLease!.generation, secondTag);
      rig.releaseOpen();
      await pumpEventQueue();
      await rig.sendBatches(2);
      await pumpEventQueue();
      expect(rig.stt.calls, 2);
      rig.settle(secondTag, released: true);
      await pumpEventQueue();
      expect(rig.coordinator.activeLease, isNull);
    });

    test('expiry of the release deadline ends the queued start as retry and '
        'reports the unavailable cleanup', () async {
      await build();
      await rig.tapHeld();
      rig.releaseOpen();
      await pumpEventQueue();
      await rig.sendBatches(1);
      await pumpEventQueue();
      final firstTag = rig.lastTag;

      rig.native.openReply = {
        'status': 'unavailable',
        'reason': 'release_unconfirmed',
      };
      await rig.controller.tapToTalk();
      await pumpEventQueue();
      expect(
        rig.controller.lastResult,
        isA<VoiceRunUnavailable>().having(
          (result) => result.kind,
          'kind',
          VoiceRunUnavailableKind.routeNotReleased,
        ),
      );
      rig.settle(firstTag, released: false);
      rig.settle(rig.lastTag, released: true, acquired: false);
      await pumpEventQueue();
      expect(rig.supervisor.routeCleanupUnavailable, isTrue);
      // The explicit retry is accepted and a later release clears the notice.
      rig.native.openReply = null;
      await rig.tapHeld();
      rig.releaseOpen();
      await pumpEventQueue();
      await rig.sendBatches(2);
      await pumpEventQueue();
      rig.settle(rig.lastTag, released: true);
      await pumpEventQueue();
      expect(rig.supervisor.routeCleanupUnavailable, isFalse);
    });
  });

  group('a late release edge after a later tap was admitted', () {
    // The first command's route passes its release deadline while a later
    // tap is queued natively behind it. The queued start ends not-acquired
    // (nothing ran); the first route's late release edge is what ends the
    // unavailable cleanup notice (an Unavailable route becomes Released on
    // the late release edge).
    Future<int> firstCommandThenQueuedTap() async {
      await build();
      await rig.tapHeld();
      rig.releaseOpen();
      await pumpEventQueue();
      await rig.sendBatches(1);
      await pumpEventQueue();
      final firstTag = rig.lastTag;
      rig.native.openReply = {
        'status': 'unavailable',
        'reason': 'release_unconfirmed',
      };
      await rig.tapHeld();
      rig.settle(firstTag, released: false);
      rig.releaseOpen();
      await pumpEventQueue();
      rig.settle(rig.lastTag, released: true, acquired: false);
      await pumpEventQueue();
      expect(rig.supervisor.routeCleanupUnavailable, isTrue);
      return firstTag;
    }

    test('ends the unavailable cleanup after a confirmed release', () async {
      final firstTag = await firstCommandThenQueuedTap();
      rig.settle(firstTag, released: true);
      await pumpEventQueue();
      expect(rig.supervisor.routeCleanupUnavailable, isFalse);
    });

    test('ends the unavailable cleanup after an unconfirmed release whose '
        'retry tap native queued', () async {
      await build();
      rig.native.released = false;
      await rig.tapHeld();
      rig.releaseOpen();
      await pumpEventQueue();
      await rig.sendBatches(1);
      await pumpEventQueue();
      final firstTag = rig.lastTag;
      rig.native.released = true;
      rig.native.openReply = {
        'status': 'unavailable',
        'reason': 'release_unconfirmed',
      };
      await rig.tapHeld();
      rig.settle(firstTag, released: false);
      rig.releaseOpen();
      await pumpEventQueue();
      rig.settle(rig.lastTag, released: true, acquired: false);
      await pumpEventQueue();
      expect(rig.supervisor.routeCleanupUnavailable, isTrue);

      rig.settle(firstTag, released: true);
      await pumpEventQueue();
      expect(rig.supervisor.routeCleanupUnavailable, isFalse);
    });

    test('a later capture served without a headset route does not end the '
        'notice, and the late edge still does', () async {
      final firstTag = await firstCommandThenQueuedTap();
      rig.native.openReply = {'status': 'built_in_path'};
      await rig.controller.tapToTalk();
      await pumpEventQueue();
      rig.settle(rig.lastTag, released: true, acquired: false);
      await pumpEventQueue();
      expect(rig.supervisor.routeCleanupUnavailable, isTrue);

      rig.settle(firstTag, released: true);
      await pumpEventQueue();
      expect(rig.supervisor.routeCleanupUnavailable, isFalse);
    });
  });

  group('a late release edge of the capture that passed its deadline', () {
    // An Unavailable route becomes Released on the late release edge. The two
    // paths below involve no later tap queued behind the first capture.
    Future<void> waitCooldown() async {
      await Future<void>.delayed(
        AppConfig.voiceCommandCooldown + const Duration(milliseconds: 50),
      );
      await pumpEventQueue(times: 60);
    }

    test('ends the unavailable cleanup when the microphone was released in '
        'time and only the route edge was late', () async {
      await build();
      await rig.tapHeld();
      rig.releaseOpen();
      await pumpEventQueue();
      await rig.sendBatches(1);
      await pumpEventQueue();
      final tag = rig.lastTag;

      rig.settle(tag, released: false);
      await pumpEventQueue();
      expect(rig.supervisor.routeCleanupUnavailable, isTrue);

      rig.settle(tag, released: true);
      await pumpEventQueue();
      expect(rig.supervisor.routeCleanupUnavailable, isFalse);
    });

    test('ends the unavailable cleanup after a later tap was admitted and '
        'native confirmed the microphone free at its start', () async {
      await build(withWake: true);
      await rig.controller.start();
      rig.native.released = false;
      await rig.tapHeld();
      rig.releaseOpen();
      await pumpEventQueue();
      await rig.sendBatches(1);
      await pumpEventQueue();
      final firstTag = rig.lastTag;
      rig.settle(firstTag, released: false);
      await pumpEventQueue();
      rig.native.released = true;
      expect(rig.supervisor.routeCleanupUnavailable, isTrue);

      // Native admits the tap past its owner gate and serves it without a
      // headset route: the first capture's microphone is confirmed free and
      // that capture is no longer tracked, yet its edge is still to come.
      await waitCooldown();
      rig.native.openReply = {'status': 'built_in_path'};
      await rig.controller.tapToTalk();
      await pumpEventQueue();
      rig.settle(rig.lastTag, released: true, acquired: false);
      await pumpEventQueue();
      await waitCooldown();
      expect(rig.supervisor.routeCleanupUnavailable, isTrue);

      rig.settle(firstTag, released: true);
      await pumpEventQueue();
      expect(rig.supervisor.routeCleanupUnavailable, isFalse);
    });
  });

  group('a capture whose microphone release native did not confirm', () {
    // Native answers `cancel` with released:false when the reader has not
    // exited within its release wait. The utterance already captured is not
    // lost; only the next microphone owner waits for the route to settle.
    Future<int> captureUnconfirmed() async {
      await build();
      rig.native.released = false;
      await rig.tapHeld();
      rig.releaseOpen();
      await pumpEventQueue();
      await rig.sendBatches(1);
      await pumpEventQueue();
      rig.native.released = true;
      rig.native.readerRunning = true;
      return rig.lastTag;
    }

    test('still sends the captured utterance to STT and the agent', () async {
      await captureUnconfirmed();
      expect(rig.stt.calls, 1);
      expect(rig.agent.utterances, <String>['next']);
      expect(rig.native.cancels, [1]);
    });

    test('blocks a tap until its route settles as released, then an explicit '
        'tap starts a fresh acquisition', () async {
      final firstTag = await captureUnconfirmed();

      // The tap reaches native, whose gate refuses it while the reader runs.
      await rig.controller.tapToTalk();
      await pumpEventQueue();
      expect(rig.native.opens, hasLength(2));
      expect(rig.stt.calls, 1, reason: 'no second owner');
      expect(
        rig.controller.lastResult,
        isA<VoiceRunUnavailable>().having(
          (result) => result.kind,
          'kind',
          VoiceRunUnavailableKind.routeNotReleased,
        ),
      );

      // Native answers the refused start with its not-acquired settlement.
      rig.settle(rig.lastTag, released: true, acquired: false);
      rig.native.readerRunning = false;
      rig.settle(firstTag, released: true);
      await pumpEventQueue();
      expect(rig.coordinator.activeLease, isNull);

      await rig.tapHeld();
      expect(rig.native.opens, hasLength(3));
      rig.releaseOpen();
      await pumpEventQueue();
      await rig.sendBatches(2);
      await pumpEventQueue();
      expect(rig.stt.calls, 2);
      expect(rig.recordFactoryCalls, 0);
    });

    test('a route that settled before the report confirms it at once',
        () async {
      await build();
      rig.native.released = false;
      await rig.tapHeld();
      rig.releaseOpen();
      await pumpEventQueue();
      final tag = rig.lastTag;
      rig.settle(tag, released: true);
      await pumpEventQueue();
      await rig.sendBatches(1);
      await pumpEventQueue();
      expect(rig.agent.utterances, <String>['next']);
      expect(rig.coordinator.activeLease, isNull);

      rig.native.released = true;
      await rig.tapHeld();
      expect(rig.native.opens, hasLength(2));
    });

    test('a release deadline that expired first is ended by the late '
        'release edge of the same capture', () async {
      final firstTag = await captureUnconfirmed();
      rig.settle(firstTag, released: false);
      await pumpEventQueue();
      expect(rig.supervisor.routeCleanupUnavailable, isTrue);

      await rig.controller.tapToTalk();
      await pumpEventQueue();
      expect(rig.stt.calls, 1, reason: 'the reader may run');

      rig.native.readerRunning = false;
      rig.settle(firstTag, released: true);
      await pumpEventQueue();
      expect(rig.supervisor.routeCleanupUnavailable, isFalse);
      await rig.tapHeld();
      expect(rig.native.opens, hasLength(3));
    });
  });

  group('wake listening after an unconfirmed release is confirmed', () {
    Future<void> waitCooldown() async {
      await Future<void>.delayed(
        AppConfig.voiceCommandCooldown + const Duration(milliseconds: 50),
      );
      await pumpEventQueue(times: 60);
    }

    test('re-arms at the confirming settlement, not before, with no tap in '
        'between', () async {
      await build(withWake: true);
      await rig.controller.start();
      expect(rig.wake.starts, 1);
      rig.native.released = false;
      await rig.tapHeld();
      rig.releaseOpen();
      await pumpEventQueue();
      await rig.sendBatches(1);
      await pumpEventQueue();
      final tag = rig.lastTag;
      expect(rig.agent.utterances, <String>['next']);

      // The cooldown ends while the release is unconfirmed: wake stays off.
      await waitCooldown();
      expect(rig.wake.starts, 1);
      expect(rig.controller.state, VoicePipelineState.idle);

      rig.native.released = true;
      rig.settle(tag, released: true);
      await pumpEventQueue(times: 60);

      expect(rig.wake.starts, 2);
      expect(rig.controller.state, VoicePipelineState.listening);
    });
  });

  group('an unconfirmed release whose capture no settlement will end', () {
    // Native sends no released settlement for these captures when their
    // reader finally exits. An explicit tap goes to native, whose idle gate
    // admits it only once the reader is released (microphone_owner until
    // then); the admission itself ends the wait, and wake re-arms.
    Future<void> waitCooldown() async {
      await Future<void>.delayed(
        AppConfig.voiceCommandCooldown + const Duration(milliseconds: 50),
      );
      await pumpEventQueue(times: 60);
    }

    Future<void> tapRefusedByNativeOwner() async {
      final opens = rig.native.opens.length;
      rig.native.readerRunning = true;
      await rig.controller.tapToTalk();
      await pumpEventQueue();
      expect(rig.native.opens, hasLength(opens + 1), reason: 'native decides');
      rig.settle(rig.lastTag, released: true, acquired: false);
      await pumpEventQueue();
      expect(rig.stt.calls, 1, reason: 'no capture ran');
    }

    Future<void> tapRunsAfterReaderExit(int firstStarts) async {
      final opens = rig.native.opens.length;
      await rig.tapHeld();
      expect(rig.native.opens, hasLength(opens + 1));
      rig.releaseOpen();
      await pumpEventQueue();
      await rig.sendBatches(rig.native.nextGeneration - 1);
      await pumpEventQueue();
      expect(rig.stt.calls, 2);
      expect(rig.agent.utterances, <String>['next', 'next']);
      rig.settle(rig.lastTag, released: true);
      await pumpEventQueue();
      await waitCooldown();
      expect(rig.wake.starts, greaterThan(firstStarts), reason: 'wake re-arms');
    }

    test('a labelled phone capture: a later tap opens a capture and wake '
        're-arms', () async {
      await build(withWake: true);
      await rig.controller.start();
      await rig.tapHeld();
      rig.releaseOpen();
      await pumpEventQueue();
      rig.native.batch(1);
      await pumpEventQueue();
      rig.native.send({
        'type': 'discontinuity',
        'schemaVersion': 1,
        'purpose': 'command',
        'generation': 1,
        'reason': 'route_lost',
      });
      await pumpEventQueue();
      rig.settle(rig.lastTag, released: true);
      await pumpEventQueue();
      rig.native.released = false;
      rig.native.send(_fallbackOffer(2));
      await pumpEventQueue();
      await rig.sendBatches(2);
      await pumpEventQueue();
      expect(rig.agent.utterances, <String>['next']);
      expect(rig.native.cancels, [1, 2]);
      expect(rig.native.released, isFalse);
      final startsBefore = rig.wake.starts;

      await tapRefusedByNativeOwner();
      expect(
        rig.controller.lastResult,
        isA<VoiceRunUnavailable>().having(
          (result) => result.kind,
          'kind',
          VoiceRunUnavailableKind.routeNotReleased,
        ),
      );

      // The reader exits; native reports a wake offer and nothing else.
      rig.native.released = true;
      rig.native.readerRunning = false;
      rig.native.nextGeneration = 3;
      rig.channel.emitWakeRearmAllowed(engineGeneration: _engineGeneration);
      await pumpEventQueue();
      await tapRunsAfterReaderExit(startsBefore);
    });

    test('a routed capture whose release deadline passed and whose reader '
        'exits with no release edge: a later tap opens a capture and wake '
        're-arms', () async {
      await build(withWake: true);
      await rig.controller.start();
      rig.native.released = false;
      await rig.tapHeld();
      rig.releaseOpen();
      await pumpEventQueue();
      await rig.sendBatches(1);
      await pumpEventQueue();
      expect(rig.agent.utterances, <String>['next']);
      rig.settle(rig.lastTag, released: false);
      await pumpEventQueue();
      expect(rig.supervisor.routeCleanupUnavailable, isTrue);
      final startsBefore = rig.wake.starts;

      await tapRefusedByNativeOwner();

      rig.native.released = true;
      rig.native.readerRunning = false;
      rig.channel.emitWakeRearmAllowed(engineGeneration: _engineGeneration);
      await pumpEventQueue();
      await tapRunsAfterReaderExit(startsBefore);
    });
  });

  test('the unavailable reason that is logged is a closed token, whatever '
      'native sent', () async {
    final lines = captureDebugPrint();
    await build();
    rig.native.openReply = {
      'status': 'unavailable',
      'reason': 'Not A Token: details 42',
    };
    await rig.controller.tapToTalk();
    await pumpEventQueue();

    expect(
      lines,
      contains('[voice] command capture unavailable: unrecognized'),
    );
    expect(lines.where((line) => line.contains('details')), isEmpty);
  });

  test('a recognizer the platform runs itself is not admitted as a retry '
      'while a release is unconfirmed', () async {
    await build();
    rig.native.released = false;
    await rig.tapHeld();
    rig.releaseOpen();
    await pumpEventQueue();
    await rig.sendBatches(1);
    await pumpEventQueue();
    rig.native.released = true;
    expect(rig.native.opens, hasLength(1));

    // A live recognizer opens the microphone with no native owner gate.
    final live = _LiveEngine();
    rig.controller.setSttEngine(live);
    await rig.controller.tapToTalk();
    await pumpEventQueue();

    expect(live.starts, 0);
    expect(
      rig.controller.lastResult,
      isA<VoiceRunUnavailable>().having(
        (result) => result.kind,
        'kind',
        VoiceRunUnavailableKind.microphoneCleanupIncomplete,
      ),
    );

    // The same tap with an engine that records through native is a retry.
    rig.controller.setSttEngine(rig.stt);
    await rig.tapHeld();
    expect(rig.native.opens, hasLength(2));
  });

  group('an unconfirmed release together with a permanent cleanup failure', () {
    test('a tap is not forwarded to native: only the permanent latch decides',
        () async {
      await build(withWake: true);
      await rig.controller.start();
      rig.native.released = false;
      await rig.tapHeld();
      rig.releaseOpen();
      await pumpEventQueue();
      await rig.sendBatches(1);
      await pumpEventQueue();
      expect(rig.native.opens, hasLength(1));
      rig.native.released = true;

      // The wake engine cannot confirm its own release: the process-wide
      // latch is set, and no settlement or admission may lift it.
      rig.wake.failStop = true;
      try {
        await rig.controller.stop();
      } on Exception {
        // The failure is reported to the caller and latched.
      }
      // The engine stops fine from now on: nothing but the latch refuses.
      rig.wake.failStop = false;
      await rig.controller.tapToTalk(visibleUserTap: true);
      await pumpEventQueue();

      expect(rig.native.opens, hasLength(1), reason: 'native saw no start');
      expect(
        rig.controller.lastResult,
        isA<VoiceRunUnavailable>().having(
          (result) => result.kind,
          'kind',
          VoiceRunUnavailableKind.microphoneCleanupIncomplete,
        ),
      );
    });
  });

  group('a tap refused by native while an unconfirmed release stands', () {
    Future<void> waitCooldown() async {
      await Future<void>.delayed(
        AppConfig.voiceCommandCooldown + const Duration(milliseconds: 50),
      );
      await pumpEventQueue(times: 60);
    }

    test('keeps the block: no wake start after the refusal, its cooldown or '
        'a wake offer, and the retry text stays', () async {
      await build(withWake: true);
      await rig.controller.start();
      rig.native.released = false;
      await rig.tapHeld();
      rig.releaseOpen();
      await pumpEventQueue();
      await rig.sendBatches(1);
      await pumpEventQueue();
      rig.settle(rig.lastTag, released: false);
      await pumpEventQueue();
      final starts = rig.wake.starts;

      rig.native.readerRunning = true;
      await rig.controller.tapToTalk();
      await pumpEventQueue();
      rig.settle(rig.lastTag, released: true, acquired: false);
      await pumpEventQueue();
      await waitCooldown();
      rig.channel.emitWakeRearmAllowed(engineGeneration: _engineGeneration);
      await pumpEventQueue();
      await waitCooldown();

      expect(rig.wake.starts, starts, reason: 'the reader may still run');
      expect(
        rig.controller.lastResult,
        isA<VoiceRunUnavailable>().having(
          (result) => result.kind,
          'kind',
          VoiceRunUnavailableKind.routeNotReleased,
        ),
      );
    });
  });

  group('interruptions of a routed command', () {
    test('a call discards the command, reports the suspension and replays '
        'nothing', () async {
      await build();
      await rig.tapHeld();
      rig.releaseOpen();
      await pumpEventQueue();
      rig.native.batch(1);
      await pumpEventQueue();
      rig.native.send({
        'type': 'end',
        'schemaVersion': 1,
        'purpose': 'command',
        'generation': 1,
        'reason': 'cancelled',
        'unavailableReason': 'audio_mode',
      });
      await pumpEventQueue();
      expect(
        rig.controller.lastResult,
        isA<VoiceRunUnavailable>().having(
          (result) => result.kind,
          'kind',
          VoiceRunUnavailableKind.callSuspended,
        ),
      );
      expect(rig.controller.captureFeedback, VoiceCaptureFeedback.none);
      // The call holds the route: unavailable until a late release.
      rig.settle(rig.lastTag, released: false);
      await pumpEventQueue();
      expect(rig.supervisor.routeCleanupUnavailable, isTrue);
      expect(rig.agent.utterances, isEmpty);
      expect(rig.stt.calls, 0);
    });

    test(
      'a lost headset link discards the utterance; the labelled phone '
      'capture that follows runs as its own command under its own lease',
      () async {
        await build();
        await rig.tapHeld();
        rig.releaseOpen();
        await pumpEventQueue();
        rig.native.batch(1);
        await pumpEventQueue();
        rig.native.send({
          'type': 'discontinuity',
          'schemaVersion': 1,
          'purpose': 'command',
          'generation': 1,
          'reason': 'route_lost',
        });
        await pumpEventQueue();
        expect(
          rig.controller.lastResult,
          isA<VoiceRunUnavailable>().having(
            (result) => result.kind,
            'kind',
            VoiceRunUnavailableKind.headsetUnavailable,
          ),
        );
        expect(rig.agent.utterances, isEmpty);
        final headsetTag = rig.lastTag;
        // The route reached Released; only then does native offer the fallback.
        rig.settle(headsetTag, released: true);
        await pumpEventQueue();
        expect(rig.coordinator.activeLease, isNull);

        rig.native.send(_fallbackOffer(2));
        await pumpEventQueue();
        final fallbackLease = rig.coordinator.activeLease!;
        expect(fallbackLease.generation, isNot(headsetTag));
        expect(rig.native.opens, hasLength(1), reason: 'no second open');
        rig.native.batch(2, first: 100);
        await pumpEventQueue();
        expect(
          rig.controller.captureFeedback,
          VoiceCaptureFeedback.phoneVerified,
        );
        await rig.sendBatches(2);
        await pumpEventQueue();
        expect(rig.agent.utterances, <String>['next']);
        expect(rig.recordFactoryCalls, 0);
        // The fallback holds no route, so its lease ends with its microphone.
        expect(rig.coordinator.activeLease, isNull);
        expect(rig.native.finished, [false, false]);
      },
    );

    test('Stop while connecting releases the capture as soon as native '
        'answers, dispatches nothing and keeps the service until the route '
        'settles', () async {
      await build();
      await rig.tapHeld();
      final tag = rig.lastTag;
      final stopped = rig.controller.stop();
      expect(rig.coordinator.stopped, isTrue);
      expect(rig.coordinator.activeLease!.cancelled, isTrue);
      rig.releaseOpen();
      await stopped;
      await pumpEventQueue();
      expect(rig.native.cancels, [1]);
      expect(rig.agent.utterances, isEmpty);
      expect(rig.stt.calls, 0);
      expect(rig.coordinator.serviceDemand, isTrue);
      expect(rig.channel.stopCalls, 0);
      rig.settle(tag, released: true);
      await pumpEventQueue();
      expect(rig.coordinator.activeLease, isNull);
      expect(rig.coordinator.serviceDemand, isFalse);
      expect(rig.channel.stopCalls, 1);
    });

    test('Stop during capture cancels natively and a settlement from the '
        'clearing deadline ends the lease', () async {
      await build();
      await rig.tapHeld();
      rig.releaseOpen();
      await pumpEventQueue();
      rig.native.batch(1);
      await pumpEventQueue();
      final tag = rig.lastTag;
      await rig.controller.stop();
      await pumpEventQueue();
      expect(rig.native.cancels, [1]);
      expect(rig.coordinator.activeLease, isNotNull);
      rig.settle(tag, released: false);
      await pumpEventQueue();
      expect(rig.coordinator.activeLease, isNull);
      expect(rig.supervisor.routeCleanupUnavailable, isTrue);
      expect(rig.agent.utterances, isEmpty);
    });
  });

  group('wake arming is independent of track events', () {
    // The personal model's native capture and an ordinary frame-fed provider
    // are exercised separately: neither may be armed or disarmed by playback
    // or session state.
    for (final provider in <String>['personal', 'ordinary']) {
      test('$provider provider stays armed with no Spotify session', () async {
        final _Wake engine = provider == 'personal' ? _PersonalWake() : _Wake();
        final controller = VoiceController(
          wakeWord: engine,
          pcmStreamFactory: () async => const Stream<Float32List>.empty(),
          vadEngineFactory: () async => _Vad(),
          stt: _Stt(),
          agent: FakeVoiceAgent(),
          feedback: FakeVoiceFeedback(),
          authenticated: true,
          microphoneGranted: true,
          foregroundServiceHealthy: true,
        );
        addTearDown(controller.dispose);
        await controller.start();
        // ignore: deprecated_member_use_from_same_package
        await controller.setSpotifyActive(false);
        expect(controller.state, VoicePipelineState.listening);
        expect(engine.starts, 1);
      });
    }
  });
}

/// The personal runtime's capture-owning shape: native capture generations
/// and a status handler on top of the wake engine contract.
class _PersonalWake extends _Wake
    implements WakeCaptureTerminationSource, WakeCaptureStatusSource {
  var _generation = 0;
  @override
  int get nextCaptureGeneration => ++_generation;
  @override
  void setCaptureTerminationHandler(
    void Function(WakeCaptureTermination)? handler,
  ) {}
  @override
  void setCaptureStatusHandler(
    void Function(int generation, WakeRecorderState state)? handler,
  ) {}
}
