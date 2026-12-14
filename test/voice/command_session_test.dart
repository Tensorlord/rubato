import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/command_session.dart';
import 'package:rubato/voice/groq_stt_engine.dart';
import 'package:rubato/voice/stt.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/vad.dart';
import 'package:rubato/voice/voice_agent.dart';
import 'package:rubato/voice/voice_controller.dart';
import 'package:rubato/voice/voice_feedback.dart';
import 'package:rubato/voice/voice_session_coordinator.dart';
import 'package:rubato/voice/voice_service_supervisor.dart';
import 'package:rubato/core/permissions_hub.dart';

import '../helpers/fake_dio_adapter.dart';
import '../helpers/agent_test_support.dart';
import '../helpers/fake_voice_service.dart';
import '../helpers/speech_recognition_test_support.dart';

/// An agent that answers every utterance it is handed; the tests read what
/// reached it and with which run ticket.
FakeVoiceAgent newAgent() => FakeVoiceAgent(
  List<AgentRunReport>.generate(8, (_) => agentReport()),
);

class CountingStt implements SttEngine {
  int calls = 0;
  @override
  Future<SttResult> transcribe(Float32List samples) async {
    calls++;
    return const SttResult(
      text: 'next',
      engine: 'test',
      latency: Duration.zero,
    );
  }
}

class LiveStt extends CountingStt implements LiveListeningSttEngine {}

class LiveRecognition implements CancellableLiveRecognition {
  final response = Completer<SttResult>();
  final release = Completer<bool>();
  final cancelled = Completer<void>();
  @override
  Future<SttResult> get result => response.future;
  @override
  Future<bool> get microphoneReleased => release.future;
  @override
  Future<void> cancel() async => cancelled.complete();
}

class LiveSessionEngine implements CancellableLiveSttEngine {
  final recognition = LiveRecognition();
  final started = Completer<void>();
  var starts = 0;
  @override
  CancellableLiveRecognition startRecognition() {
    starts++;
    started.complete();
    return recognition;
  }

  @override
  Future<SttResult> transcribe(Float32List samples) =>
      throw StateError('use session');
}

class DelayedStt implements SttEngine {
  final started = Completer<void>();
  final answer = Completer<SttResult>();
  var calls = 0;
  @override
  Future<SttResult> transcribe(Float32List samples) {
    calls++;
    started.complete();
    return answer.future;
  }
}

class SpeechVad implements VadEngine {
  var frames = 0;
  @override
  bool isSpeech(Float32List frame) => frames++ < 15;
  @override
  void reset() => frames = 0;
  @override
  void dispose() {}
}

class EmptyVad implements VadEngine {
  @override
  void dispose() {}
  @override
  bool isSpeech(Float32List frame) => false;
  @override
  void reset() {}
}

class FailingVad extends EmptyVad {
  @override
  bool isSpeech(Float32List frame) => throw Exception('fixture VAD failure');
}

/// Controller, coordinator and supervisor over a fake native service whose
/// first identity is 1 on engine 1. Not the app's composition (no run guard,
/// capture release or binding): these tests drive the capture lease directly.
class ComposedVoiceRig {
  ComposedVoiceRig({bool routed = true}) {
    coordinator
      ..setAuthenticated(true)
      ..setMicrophoneGranted(true)
      ..setWakeEnabled(true)
      ..setWakeAvailable(true)
      ..setWakeIntentReady(true)
      ..setVisible(true);
    channel.initialSnapshot = {
      'engineGeneration': 1,
      'serviceIdentity': 1,
      'running': true,
      'stoppedByUser': false,
    };
    supervisor = VoiceServiceSupervisor(
      coordinator: coordinator,
      channel: channel,
      permissionHub: FakePermissionHub(micState: PermissionState.granted),
    );
    controller = VoiceController(
      coordinator: coordinator,
      commandRouteRequired: () => routed,
      onLeaseChanged: () => unawaited(supervisor.leaseChanged()),
      pcmStreamFactory: () async {
        captureRequested.complete();
        return capture.stream;
      },
      vadEngineFactory: () async => EmptyVad(),
      stt: CountingStt(),
      agent: agent,
      feedback: FakeVoiceFeedback(),
    );
  }

  final coordinator = VoiceSessionCoordinator();
  final channel = FakeVoiceServiceChannel();
  final capture = StreamController<Float32List>();
  final captureRequested = Completer<void>();
  final agent = newAgent();
  late final VoiceServiceSupervisor supervisor;
  late final VoiceController controller;
  Future<void>? command;

  Future<void> begin() async {
    await supervisor.start();
    command = controller.tapToTalk();
    await captureRequested.future;
  }

  /// The capture ends and its subscription is cancelled: the microphone is
  /// released, with no utterance to recognize.
  Future<void> releaseMicrophone() async {
    await capture.close();
    await command;
    await Future<void>.delayed(Duration.zero);
  }

  Future<void> settle() => supervisor.sync();

  void dispose() {
    controller.dispose();
    supervisor.dispose();
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('wakeDisabledDuringCommand holds the live controller lease', () async {
    final cases =
        jsonDecode(
              File('test/voice/fixtures/voice_session_cases.json')
                  .readAsStringSync(),
            )['cases']
            as Map<String, dynamic>;
    final steps = cases['wakeDisabledDuringCommand'] as List<dynamic>;
    final coordinator = VoiceSessionCoordinator()
      ..setAuthenticated(true)
      ..setMicrophoneGranted(true)
      ..setWakeEnabled(true)
      ..setWakeAvailable(true)
      ..setWakeIntentReady(true)
      ..setVisible(true)
      ..serviceStarted(1);
    final engine = LiveSessionEngine();
    final agent = newAgent();
    final controller = VoiceController(
      coordinator: coordinator,
      pcmStreamFactory: () async => const Stream.empty(),
      vadEngineFactory: () async => EmptyVad(),
      stt: engine,
      agent: agent,
      feedback: FakeVoiceFeedback(),
    );
    addTearDown(controller.dispose);
    final command = controller.tapToTalk();
    await engine.started.future;
    await controller.setWakeWordEnabled(false);
    final wakeOff = steps[2] as Map<String, dynamic>;
    expect(coordinator.serviceDemand, wakeOff['demand']);
    expect(coordinator.activeLease?.cancelled, wakeOff['cancelled']);
    engine.recognition.response.complete(
      const SttResult(text: 'next', engine: 'test', latency: Duration.zero),
    );
    engine.recognition.release.complete(true);
    await command;
    expect(agent.utterances, <String>['next']);
    await Future<void>.delayed(Duration.zero);
    expect(coordinator.activeLease, isNull);
    expect(coordinator.serviceDemand, isFalse);
  });

  test('wakeDisabledDuringCommand defers the actual service stop', () async {
    final coordinator = VoiceSessionCoordinator()
      ..setAuthenticated(true)
      ..setMicrophoneGranted(true)
      ..setWakeEnabled(true)
      ..setWakeAvailable(true)
      ..setWakeIntentReady(true)
      ..setVisible(true);
    final channel = FakeVoiceServiceChannel()
      ..initialSnapshot = {
        'engineGeneration': 1,
        'serviceIdentity': 1,
        'running': true,
        'stoppedByUser': false,
      };
    final supervisor = VoiceServiceSupervisor(
      coordinator: coordinator,
      channel: channel,
      permissionHub: FakePermissionHub(micState: PermissionState.granted),
    );
    final engine = LiveSessionEngine();
    final agent = newAgent();
    final controller = VoiceController(
      coordinator: coordinator,
      onLeaseChanged: () => unawaited(supervisor.leaseChanged()),
      pcmStreamFactory: () async => const Stream.empty(),
      vadEngineFactory: () async => EmptyVad(),
      stt: engine,
      agent: agent,
      feedback: FakeVoiceFeedback(),
    );
    addTearDown(() {
      controller.dispose();
      supervisor.dispose();
    });
    await supervisor.start();
    final command = controller.tapToTalk();
    await engine.started.future;
    await controller.setWakeWordEnabled(false);
    await supervisor.sync();
    expect(channel.stopCalls, 0);
    engine.recognition.response.complete(
      const SttResult(text: 'next', engine: 'test', latency: Duration.zero),
    );
    engine.recognition.release.complete(true);
    await command;
    await supervisor.sync();
    expect(channel.stopCalls, 1);
    expect(agent.utterances, <String>['next']);
  });

  test('stopOrLogoutWhileSuspended cancels the live controller', () async {
    final cases =
        jsonDecode(
              File('test/voice/fixtures/voice_session_cases.json')
                  .readAsStringSync(),
            )['cases']
            as Map<String, dynamic>;
    final steps = cases['stopOrLogoutWhileSuspended'] as List<dynamic>;
    final coordinator = VoiceSessionCoordinator()
      ..setAuthenticated(true)
      ..setMicrophoneGranted(true)
      ..setWakeEnabled(true)
      ..setWakeAvailable(true)
      ..setWakeIntentReady(true)
      ..setVisible(true)
      ..serviceStarted(1);
    final engine = LiveSessionEngine();
    final agent = newAgent();
    final controller = VoiceController(
      coordinator: coordinator,
      authenticated: true,
      microphoneGranted: true,
      foregroundServiceHealthy: true,
      pcmStreamFactory: () async => const Stream.empty(),
      vadEngineFactory: () async => EmptyVad(),
      stt: engine,
      agent: agent,
      feedback: FakeVoiceFeedback(),
    );
    addTearDown(controller.dispose);
    final command = controller.tapToTalk();
    await engine.started.future;
    controller.setActivityVisible(false);
    final lease = coordinator.activeLease!;
    expect(lease.cancelled, (steps[2] as Map)['cancelled']);
    await controller.setAuthenticated(false);
    expect(lease.cancelled, (steps[3] as Map)['cancelled']);
    await engine.recognition.cancelled.future;
    engine.recognition.release.complete(true);
    await command;
  });

  test(
    'unexpected service loss cancels its command after microphone release',
    () async {
      final coordinator = VoiceSessionCoordinator()
        ..setAuthenticated(true)
        ..setMicrophoneGranted(true)
        ..setWakeEnabled(true)
        ..setWakeAvailable(true)
        ..setWakeIntentReady(true)
        ..setVisible(true);
      final channel = FakeVoiceServiceChannel()
        ..initialSnapshot = {
          'engineGeneration': 1,
          'serviceIdentity': 1,
          'running': true,
          'stoppedByUser': false,
        };
      final stt = DelayedStt();
      final agent = newAgent();
      late VoiceController controller;
      final supervisor = VoiceServiceSupervisor(
        coordinator: coordinator,
        channel: channel,
        permissionHub: FakePermissionHub(micState: PermissionState.granted),
        onServiceLost: (identity) =>
            controller.invalidateServiceSession(identity),
      );
      controller = VoiceController(
        coordinator: coordinator,
        onLeaseChanged: () => unawaited(supervisor.leaseChanged()),
        pcmStreamFactory: () async =>
            Stream.fromIterable(List.generate(32, (_) => Float32List(512))),
        vadEngineFactory: () async => SpeechVad(),
        stt: stt,
        agent: agent,
        feedback: FakeVoiceFeedback(),
      );
      addTearDown(() {
        controller.dispose();
        supervisor.dispose();
      });
      await supervisor.start();
      final command = controller.tapToTalk();
      await stt.started.future;
      expect(coordinator.activeLease, isNull);
      channel.emitServiceStopped(
        userInitiated: false,
        serviceIdentity: 1,
        engineGeneration: 1,
      );
      await command;
      stt.answer.complete(
        const SttResult(text: 'next', engine: 'test', latency: Duration.zero),
      );
      await Future<void>.delayed(Duration.zero);
      expect(agent.utterances, isEmpty);
    },
  );

  test(
    'foregroundServiceUnavailable cancels activity-only capture on hide',
    () async {
      final cases =
          jsonDecode(
                File('test/voice/fixtures/voice_session_cases.json')
                    .readAsStringSync(),
              )['cases']
              as Map<String, dynamic>;
      final steps = cases['foregroundServiceUnavailable'] as List<dynamic>;
      final coordinator = VoiceSessionCoordinator()
        ..setAuthenticated(true)
        ..setMicrophoneGranted(true)
        ..setVisible(true);
      final engine = LiveSessionEngine();
      final agent = newAgent();
      final controller = VoiceController(
        coordinator: coordinator,
        pcmStreamFactory: () async => const Stream.empty(),
        vadEngineFactory: () async => EmptyVad(),
        stt: engine,
        agent: agent,
        feedback: FakeVoiceFeedback(),
      );
      addTearDown(controller.dispose);
      final command = controller.tapToTalk();
      await engine.started.future;
      final lease = coordinator.activeLease!;
      expect(lease.serviceBound, (steps[1] as Map)['serviceBound']);
      controller.setActivityVisible(false);
      expect(lease.cancelled, (steps[2] as Map)['cancelled']);
      await engine.recognition.cancelled.future;
      engine.recognition.release.complete(true);
      await command;
    },
  );

  group('routed capture lease on the composed controller and supervisor', () {
    final fixtureCases =
        jsonDecode(
              File(
                'test/voice/fixtures/voice_session_cases.json',
              ).readAsStringSync(),
            )['cases']
            as Map<String, dynamic>;

    for (final name in const [
      'wakeDisabledDuringCommand',
      'routeSettlesBeforeMicrophoneRelease',
      'nativeStopWithActivityAlive',
    ]) {
      test(
        '$name keeps the service until the microphone and route settle',
        () async {
          final rig = ComposedVoiceRig();
          addTearDown(rig.dispose);
          for (final raw in fixtureCases[name] as List<dynamic>) {
            final step = raw as Map<String, dynamic>;
            switch (step['action']) {
              case 'ready':
                break;
              case 'beginRoute':
                await rig.begin();
              case 'wakeOff':
                await rig.controller.setWakeWordEnabled(false);
              case 'stop':
                rig.channel.emitServiceStopped(
                  userInitiated: true,
                  serviceIdentity: 1,
                  engineGeneration: 1,
                );
              case 'visible':
                rig.controller.setActivityVisible(true);
              case 'microphoneReleased':
                await rig.releaseMicrophone();
              case 'routeReleased':
                rig.channel.emitRouteSettled(
                  captureGeneration: rig.coordinator.activeLease!.generation,
                  released: true,
                  engineGeneration: 1,
                );
              default:
                fail('Unknown fixture action: ${step['action']}');
            }
            await rig.settle();
            final reason = '$name: ${step['action']}';
            if (step.containsKey('demand')) {
              expect(
                rig.coordinator.serviceDemand,
                step['demand'],
                reason: reason,
              );
              // The planned native stop is sent exactly when nothing demands
              // the service.
              expect(
                rig.channel.stopCalls,
                step['demand'] == true ? 0 : 1,
                reason: reason,
              );
            }
            if (step.containsKey('lease')) {
              expect(
                rig.coordinator.activeLease != null,
                step['lease'],
                reason: reason,
              );
            }
            if (step.containsKey('stopped')) {
              expect(rig.coordinator.stopped, step['stopped'], reason: reason);
            }
          }
        },
      );
    }

    test('the release deadline ends the lease while the route is unavailable', () async {
      final rig = ComposedVoiceRig();
      addTearDown(rig.dispose);
      await rig.begin();
      await rig.controller.setWakeWordEnabled(false);
      await rig.releaseMicrophone();
      await rig.settle();
      expect(rig.channel.stopCalls, 0);
      rig.channel.emitRouteSettled(
        captureGeneration: rig.coordinator.activeLease!.generation,
        released: false,
        engineGeneration: 1,
      );
      await rig.settle();
      expect(rig.coordinator.activeLease, isNull);
      expect(rig.channel.stopCalls, 1);
    });

    test('a settlement of another capture or engine changes nothing', () async {
      final rig = ComposedVoiceRig();
      addTearDown(rig.dispose);
      await rig.begin();
      final generation = rig.coordinator.activeLease!.generation;
      await rig.controller.setWakeWordEnabled(false);
      await rig.releaseMicrophone();
      rig.channel.emitRouteSettled(
        captureGeneration: generation + 1,
        released: true,
        engineGeneration: 1,
      );
      rig.channel.emitRouteSettled(
        captureGeneration: generation,
        released: true,
        engineGeneration: 2,
      );
      await rig.settle();
      expect(rig.coordinator.activeLease, isNotNull);
      expect(rig.channel.stopCalls, 0);
      rig.channel.emitRouteSettled(
        captureGeneration: generation,
        released: true,
        engineGeneration: 1,
      );
      await rig.settle();
      expect(rig.coordinator.activeLease, isNull);
      expect(rig.channel.stopCalls, 1);
    });

    test('a settlement that arrives after disposal still releases the service', () async {
      final rig = ComposedVoiceRig();
      await rig.begin();
      final generation = rig.coordinator.activeLease!.generation;
      await rig.controller.setWakeWordEnabled(false);
      await rig.releaseMicrophone();
      rig.controller.dispose();
      rig.supervisor.dispose();
      await Future<void>.delayed(Duration.zero);
      expect(rig.channel.stopCalls, 0);

      rig.channel.emitRouteSettled(
        captureGeneration: generation,
        released: true,
        engineGeneration: 1,
      );
      await Future<void>.delayed(Duration.zero);

      expect(rig.coordinator.activeLease, isNull);
      expect(rig.channel.stopCalls, 1);
    });

    test('a capture that holds no route ends with its microphone', () async {
      final rig = ComposedVoiceRig(routed: false);
      addTearDown(rig.dispose);
      await rig.begin();
      await rig.controller.setWakeWordEnabled(false);
      await rig.releaseMicrophone();
      await rig.settle();
      expect(rig.coordinator.activeLease, isNull);
      expect(rig.channel.stopCalls, 1);
    });
  });

  test(
    'separateCompletion retains the resource barrier after cancellation',
    () async {
      final session = CommandSession(
        generation: 1,
        stt: CountingStt(),
      );
      final resource = Completer<void>();
      session.validity.trackResource(resource.future);
      session.cancel();
      expect(await session.result, CommandOutcome.cancelled);
      session.completeMicrophoneTeardown(released: false);
      expect(await session.microphoneTeardown, false);
      var settled = false;
      final cleanup = session.completeResourceTeardown().then(
        (_) => settled = true,
      );
      await Future<void>.delayed(Duration.zero);
      expect(settled, isFalse);
      resource.complete();
      await cleanup;
      await session.resourceTeardown;
    },
  );

  test('cancelAtDispatchAdmission prevents execution', () async {
    final agent = newAgent();
    final controller = VoiceController(
      pcmStreamFactory: () async =>
          Stream.fromIterable(List.generate(32, (_) => Float32List(512))),
      vadEngineFactory: () async => SpeechVad(),
      stt: CountingStt(),
      agent: agent,
      feedback: FakeVoiceFeedback(),
    );
    addTearDown(controller.dispose);
    controller.addListener(() {
      if (controller.state == VoicePipelineState.agent) {
        unawaited(controller.stop());
      }
    });
    await controller.tapToTalk();
    await Future<void>.delayed(Duration.zero);
    expect(agent.utterances, isEmpty);
  });

  test('releaseUnconfirmed blocks another microphone owner', () async {
    final engine = LiveSessionEngine();
    final controller = VoiceController(
      pcmStreamFactory: () async => const Stream.empty(),
      vadEngineFactory: () async => EmptyVad(),
      stt: engine,
      agent: newAgent(),
      feedback: FakeVoiceFeedback(),
    );
    addTearDown(controller.dispose);
    final result = controller.tapToTalk();
    await engine.started.future;
    final stop = controller.stop();
    await result;
    await engine.recognition.cancelled.future;
    engine.recognition.release.complete(false);
    await stop;
    await controller.tapToTalk();
    expect(engine.starts, 1);
  });

  test('cancelDuringCaptureOpen releases the eventual stream', () async {
    final started = Completer<void>();
    final opening = Completer<Stream<Float32List>>();
    var releases = 0;
    final source = StreamController<Float32List>(onCancel: () => releases++);
    final controller = VoiceController(
      pcmStreamFactory: () {
        started.complete();
        return opening.future;
      },
      vadEngineFactory: () async => EmptyVad(),
      stt: CountingStt(),
      agent: newAgent(),
      feedback: FakeVoiceFeedback(),
    );
    addTearDown(controller.dispose);
    final result = controller.tapToTalk();
    await started.future;
    final stop = controller.stop();
    await result;
    opening.complete(source.stream);
    await stop;
    expect(releases, 1);
  });

  test('vadFailure releases the capture stream', () async {
    var releases = 0;
    late StreamController<Float32List> source;
    source = StreamController<Float32List>(
      onListen: () => source.add(Float32List(512)),
      onCancel: () => releases++,
    );
    final controller = VoiceController(
      pcmStreamFactory: () async => source.stream,
      vadEngineFactory: () async => FailingVad(),
      stt: CountingStt(),
      agent: newAgent(),
      feedback: FakeVoiceFeedback(),
    );
    addTearDown(controller.dispose);
    await controller.tapToTalk();
    expect(releases, 1);
  });

  test(
    'lateCallbacks are discarded while live recognition tears down',
    () async {
      final engine = LiveSessionEngine();
      final agent = newAgent();
      final controller = VoiceController(
        pcmStreamFactory: () async => const Stream.empty(),
        vadEngineFactory: () async => EmptyVad(),
        stt: engine,
        agent: agent,
        feedback: FakeVoiceFeedback(),
      );
      addTearDown(controller.dispose);
      final result = controller.tapToTalk();
      await engine.started.future;
      var stopped = false;
      final stop = controller.stop().then((_) => stopped = true);
      await result;
      await engine.recognition.cancelled.future;
      expect(stopped, isFalse);
      engine.recognition.response.complete(
        const SttResult(text: 'next', engine: 'test', latency: Duration.zero),
      );
      engine.recognition.release.complete(true);
      await stop;
      await Future<void>.delayed(Duration.zero);
      expect(agent.utterances, hasLength(0));
      expect(agent.utterances, isEmpty);
    },
  );

  test(
    'providerChangedDuringRecognition retains its fallback',
    () async {
      final primary = DelayedStt();
      final oldFallback = CountingStt();
      final newEngine = CountingStt();
      final agent = newAgent();
      final controller = VoiceController(
        pcmStreamFactory: () async =>
            Stream.fromIterable(List.generate(32, (_) => Float32List(512))),
        vadEngineFactory: () async => SpeechVad(),
        stt: SttFallbackChain(<SttChainMember>[
          SttChainMember(id: 'first', engine: primary),
          SttChainMember(id: 'second', engine: oldFallback),
        ]),
        agent: agent,
        feedback: FakeVoiceFeedback(),
      );
      addTearDown(controller.dispose);
      final first = controller.tapToTalk();
      await primary.started.future;
      controller.setSttEngine(newEngine);
      primary.answer.completeError(
        const SttUnavailableException('fixture failure'),
      );
      await first;
      expect(oldFallback.calls, 1);
      expect(agent.utterances, hasLength(1));
      expect(newEngine.calls, 0);
      await controller.tapToTalk();
      expect(newEngine.calls, 1);
      expect(agent.utterances, hasLength(2));
    },
  );

  test(
    'cancelDuringInference keeps the engine fenced until it finishes',
    () async {
      final engine = DelayedStt();
      final agent = newAgent();
      final controller = VoiceController(
        pcmStreamFactory: () async =>
            Stream.fromIterable(List.generate(32, (_) => Float32List(512))),
        vadEngineFactory: () async => SpeechVad(),
        stt: engine,
        agent: agent,
        feedback: FakeVoiceFeedback(),
      );
      addTearDown(controller.dispose);
      final first = controller.tapToTalk();
      await engine.started.future;
      await controller.stop();
      await first;
      await controller.tapToTalk();
      expect(engine.calls, 1);
      engine.answer.complete(
        const SttResult(text: 'next', engine: 'test', latency: Duration.zero),
      );
      await Future<void>.delayed(Duration.zero);
      expect(agent.utterances, hasLength(0));
      expect(agent.utterances, isEmpty);
    },
  );

  test(
    'cancelDuringLazyLoad prevents inference after the loader returns',
    () async {
      final loader = Completer<SttEngine>();
      final engine = CountingStt();
      final validity = CommandValidity();
      final operation = LazySttEngine(() => loader.future)
          .transcribeCancellable(Float32List(0), validity);
      validity.cancel();
      loader.complete(engine);
      await expectLater(operation, throwsA(isA<CommandCancelled>()));
      expect(engine.calls, 0);
    },
  );

  test('cancelDuringRetry prevents another STT request', () async {
    final retryStarted = Completer<void>();
    final delay = Completer<void>();
    final adapter = FakeDioAdapter(
      (_) async => FakeDioAdapter.empty(429),
    );
    final dio = Dio(BaseOptions(baseUrl: 'http://fake'))
      ..httpClientAdapter = adapter;
    final engine = GroqSttEngine(
      settings: groqSettingsFor(),
      dio: dio,
      apiKey: 'fixture',
      backoffLadder: const <Duration>[Duration(seconds: 1)],
      retryAfterCap: Duration.zero,
      delay: (_) {
        retryStarted.complete();
        return delay.future;
      },
    );
    final validity = CommandValidity();
    final operation = engine.transcribeCancellable(Float32List(0), validity);
    await retryStarted.future;
    validity.cancel();
    await expectLater(operation, throwsA(isA<CommandCancelled>()));
    delay.complete();
    expect(adapter.calls, 1);
  });

  test('cancelNetworkRequest reaches the STT Dio request', () async {
    final started = Completer<void>();
    final cancelled = Completer<void>();
    final adapter = FakeDioAdapter((options) async {
      started.complete();
      await options.cancelToken!.whenCancel;
      cancelled.complete();
      return FakeDioAdapter.empty(200);
    });
    final dio = Dio(BaseOptions(baseUrl: 'http://fake'))
      ..httpClientAdapter = adapter;
    final validity = CommandValidity();
    final operation = GroqSttEngine(
      settings: groqSettingsFor(),
      dio: dio,
      apiKey: 'fixture',
      backoffLadder: const <Duration>[],
      retryAfterCap: Duration.zero,
    ).transcribeCancellable(Float32List(0), validity);
    await started.future;
    validity.cancel();
    await expectLater(operation, throwsA(isA<CommandCancelled>()));
    await cancelled.future;
    expect(adapter.calls, 1);
  });

  test('cancelDuringAgentRun closes the run ticket and suppresses a late '
      'result', () async {
    final gate = Completer<void>();
    final started = Completer<void>();
    final agent = newAgent()
      ..whileRunning = () {
        started.complete();
        return gate.future;
      };
    final controller = VoiceController(
      pcmStreamFactory: () async => const Stream.empty(),
      vadEngineFactory: () async => EmptyVad(),
      stt: LiveStt(),
      agent: agent,
      feedback: FakeVoiceFeedback(),
    );
    addTearDown(controller.dispose);
    final result = controller.tapToTalk();
    await started.future;
    expect(controller.lastTranscript, 'next');
    final ticket = agent.tickets.single;
    expect(ticket.isCurrent, isTrue);
    await controller.stop();
    await result;
    // The single dispatch fence of the run is closed by the cancellation: the
    // tools of the agent loop consult this ticket before every mutation.
    expect(ticket.isCurrent, isFalse);
    gate.complete();
    await Future<void>.delayed(Duration.zero);
    expect(controller.lastTranscript, isNull);
    expect(controller.lastResult, isNull);
  });

  test(
    'cancelDuringCapture settles result before microphone release',
    () async {
      final opened = Completer<void>();
      final release = Completer<void>();
      var releases = 0;
      final stream = StreamController<Float32List>(
        onListen: opened.complete,
        onCancel: () async {
          await release.future;
          releases++;
        },
      );
      final controller = VoiceController(
        pcmStreamFactory: () async => stream.stream,
        vadEngineFactory: () async => EmptyVad(),
        stt: CountingStt(),
        agent: newAgent(),
        feedback: FakeVoiceFeedback(),
      );
      addTearDown(controller.dispose);
      final result = controller.tapToTalk();
      await opened.future;
      var stopped = false;
      final stop = controller.stop().then((_) => stopped = true);
      await result;
      expect(stopped, isFalse);
      release.complete();
      await stop;
      expect(releases, 1);
    },
  );
}
