// Run generation in the voice controller:
// a retired run cannot reach STT or the agent, releases capture, and neither
// its cooldown nor a track-session continuation can re-arm the microphone. A
// mutation already sent is completed or unknown, never cancelled.
import 'dart:async';
import 'dart:typed_data';

import 'package:fake_async/fake_async.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/agent_runner.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/vad.dart';
import 'package:rubato/voice/voice_agent.dart';
import 'package:rubato/voice/voice_controller.dart';
import 'package:rubato/voice/voice_feedback.dart';
import 'package:rubato/voice/voice_run_result.dart';
import 'package:rubato/voice/voice_run_guard.dart';
import 'package:rubato/voice/voice_service_channel.dart';
import 'package:rubato/voice/wake_word.dart';

import '../helpers/agent_test_support.dart';

class _Wake implements WakeWordEngine, WakeWordTerminalNotifier {
  void Function()? terminal;
  var starts = 0;
  var stops = 0;

  /// When true, `start` fails like a native capture that cannot open.
  var failStart = false;

  @override
  Future<void> start(void Function(int keywordIndex) onWake) async {
    starts++;
    if (failStart) throw Exception('capture unavailable');
  }

  @override
  Future<void> stop() async => stops++;

  @override
  Future<void> dispose() async {}

  @override
  void setTerminalHandler(void Function() handler) => terminal = handler;
}

/// One capture source whose frames the test feeds (or never feeds) and whose
/// release can be held open.
class _Pcm {
  _Pcm({this.holdRelease = false});

  final bool holdRelease;
  final releaseGate = Completer<void>();
  StreamController<Float32List>? source;
  var opened = 0;
  var released = 0;

  Future<Stream<Float32List>> open() async {
    opened++;
    final controller = StreamController<Float32List>(
      onCancel: () async {
        if (holdRelease) await releaseGate.future;
        released++;
      },
    );
    source = controller;
    return controller.stream;
  }

  /// Feeds [speech] speech frames, then enough silence to end the utterance.
  void feedUtterance({int speech = 15}) {
    for (var i = 0; i < speech + 17; i++) {
      source!.add(Float32List(512));
    }
  }
}

class _Vad implements VadEngine {
  static const _speechFrames = 15;
  var seen = 0;

  @override
  bool isSpeech(Float32List frame) => seen++ < _speechFrames;

  @override
  void reset() => seen = 0;

  @override
  void dispose() {}
}

class _GatedStt implements SttEngine {
  final gate = Completer<void>();
  var calls = 0;

  @override
  Future<SttResult> transcribe(Float32List samples) async {
    calls++;
    await gate.future;
    return const SttResult(
      text: 'next',
      engine: 'fake',
      latency: Duration.zero,
    );
  }
}

Future<void> _settle() => Future<void>.delayed(const Duration(milliseconds: 5));

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late _Wake wake;
  late _Pcm pcm;
  late VoiceRunGuard guard;
  late SttEngine stt;
  late FakeVoiceAgent agent;
  late Completer<void> agentGate;
  late FakeVoiceFeedback feedback;

  /// An agent that answers with [reports] once the test opens [agentGate].
  void newAgent([List<AgentRunReport>? reports]) {
    agentGate = Completer<void>();
    agent = FakeVoiceAgent(reports ?? <AgentRunReport>[agentReport()])
      ..whileRunning = () => agentGate.future;
  }

  /// A report of a run whose only tool call already left the device.
  AgentRunReport sentMutationReport(ToolStatus status) => agentReport(
    outcomes: <OutcomeRecord>[
      OutcomeRecord(
        outcome: ToolOutcome(status),
        step: 1,
        callId: 'c1',
        tool: 'skip_to_next',
      ),
    ],
  );

  VoiceController build({
    bool authenticated = true,
    bool microphoneGranted = true,
    bool foregroundServiceHealthy = true,
  }) {
    final c = VoiceController(
      wakeWord: wake,
      pcmStreamFactory: pcm.open,
      vadEngineFactory: () async => _Vad(),
      stt: stt,
      agent: agent,
      feedback: feedback,
      runGuard: guard,
      authenticated: authenticated,
      microphoneGranted: microphoneGranted,
      foregroundServiceHealthy: foregroundServiceHealthy,
    );
    addTearDown(c.dispose);
    return c;
  }

  setUp(() {
    wake = _Wake();
    feedback = FakeVoiceFeedback();
    pcm = _Pcm();
    guard = VoiceRunGuard();
    stt = _GatedStt();
    newAgent();
  });

  group('retired during capture', () {
    for (final reason in VoiceRunRetirement.values) {
      test(
        '${reason.name} releases the open capture and never reaches STT',
        () async {
          final c = build();
          await c.start();

          final run = c.tapToTalk();
          await _settle();
          expect(pcm.opened, 1);

          guard.retire(reason);
          await run;

          expect(pcm.released, 1);
          expect((stt as _GatedStt).calls, 0);
          expect(c.state, VoicePipelineState.idle);
          expect(agent.utterances, isEmpty);
          expect(feedback.duckCount, 1);
          expect(feedback.restoreCount, 1);
          expect(feedback.playbackDucked, isFalse);
        },
      );
    }

    test('the capture is released before releaseCapture completes', () async {
      pcm = _Pcm(holdRelease: true);
      final c = build();
      final run = c.tapToTalk();
      await _settle();

      var released = false;
      final releasing = c.releaseCapture().then((_) => released = true);
      await _settle();
      expect(released, isFalse);

      pcm.releaseGate.complete();
      await releasing;
      await run;
      expect(pcm.released, 1);
    });

    test('a retirement while the capture source is still opening releases '
        'the stream once it arrives', () async {
      final opening = Completer<void>();
      final c = VoiceController(
        wakeWord: wake,
        pcmStreamFactory: () async {
          await opening.future;
          return pcm.open();
        },
        vadEngineFactory: () async => _Vad(),
        stt: stt,
        agent: agent,
        feedback: FakeVoiceFeedback(),
        runGuard: guard,
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );
      addTearDown(c.dispose);

      final run = c.tapToTalk();
      await _settle();
      guard.retire(VoiceRunRetirement.stop);
      opening.complete();
      await run;
      // A cancelled command completes at the cancellation; the stream that
      // arrives afterwards is released by the capture teardown.
      await _settle();

      expect(pcm.opened, 1);
      expect(pcm.released, 1);
      expect((stt as _GatedStt).calls, 0);
    });
  });

  group('retired at each later await', () {
    test('during STT: the transcript never reaches the agent', () async {
      final c = build();
      final run = c.tapToTalk();
      await _settle();
      pcm.feedUtterance();
      await _settle();
      expect((stt as _GatedStt).calls, 1);

      guard.retire(VoiceRunRetirement.permissionLoss);
      (stt as _GatedStt).gate.complete();
      await run;

      expect(agent.utterances, isEmpty);
      expect(c.state, VoicePipelineState.idle);
    });

    test(
      'during the agent run: the late report is dropped and shown nowhere',
      () async {
        final c = build();
        final run = c.tapToTalk();
        await _settle();
        pcm.feedUtterance();
        await _settle();
        (stt as _GatedStt).gate.complete();
        await _settle();
        expect(agent.utterances, hasLength(1));

        guard.retire(VoiceRunRetirement.serviceReplacement);
        agentGate.complete();
        await run;

        expect(c.lastResult, isNull);
        expect(c.state, VoicePipelineState.idle);
      },
    );

    test(
      'a current run still shows its report (counterpart of the rejections)',
      () async {
        final c = build();
        final run = c.tapToTalk();
        await _settle();
        pcm.feedUtterance();
        await _settle();
        (stt as _GatedStt).gate.complete();
        await _settle();
        agentGate.complete();
        await run;

        expect(agent.utterances, hasLength(1));
        expect(c.lastResult, isA<VoiceRunAgentEnded>());
      },
    );
  });

  group('mutation already sent', () {
    test('a Stop while it is in flight reports the result, not a '
        'cancellation, and leaves the controller non-listening', () async {
      newAgent(<AgentRunReport>[sentMutationReport(ToolStatus.verified)]);
      final c = build();
      await c.start();
      final run = c.tapToTalk();
      await _settle();
      pcm.feedUtterance();
      await _settle();
      (stt as _GatedStt).gate.complete();
      await _settle();
      expect(agent.utterances, hasLength(1)); // the request left

      guard.retire(VoiceRunRetirement.stop);
      agentGate.complete();
      await run;
      // The run's own result follows the cancellation: the sent mutation is
      // still reported when the agent run returns.
      await _settle();

      final result = c.lastResult! as VoiceRunAgentEnded;
      expect(
        result.report.result.outcomes.single.outcome.status,
        ToolStatus.verified,
      );
      expect(c.state, VoicePipelineState.idle);
    });

    test('a send whose result is unknown is reported as unknown, never '
        'replayed', () async {
      newAgent(<AgentRunReport>[sentMutationReport(ToolStatus.unknown)]);
      final c = build();
      final run = c.tapToTalk();
      await _settle();
      pcm.feedUtterance();
      await _settle();
      (stt as _GatedStt).gate.complete();
      await _settle();

      guard.retire(VoiceRunRetirement.stop);
      agentGate.complete();
      await run;
      // The run's own result follows the cancellation: the sent mutation is
      // still reported when the agent run returns.
      await _settle();

      final result = c.lastResult! as VoiceRunAgentEnded;
      expect(
        result.report.result.outcomes.single.outcome.status,
        ToolStatus.unknown,
      );
      expect(agent.utterances, hasLength(1));
    });
  });

  group('retired generation cannot re-arm listening', () {
    // A finished run leaves a cooldown timer that holds its ticket.
    // Completers must be created inside the fake-async zone to make progress
    // there, so every fakeAsync body starts from fresh fakes.
    void freshFakes() {
      pcm = _Pcm();
      guard = VoiceRunGuard();
      stt = _GatedStt();
      newAgent();
    }

    Future<void> finishRun(VoiceController c, FakeAsync async) async {
      void step() => async.elapse(const Duration(milliseconds: 1));
      unawaited(c.tapToTalk());
      step();
      pcm.feedUtterance();
      step();
      (stt as _GatedStt).gate.complete();
      step();
      agentGate.complete();
      step();
    }

    test('the cooldown re-arms after a normal run (counterpart)', () {
      fakeAsync((async) {
        freshFakes();
        final c = build();
        unawaited(c.start());
        async.flushMicrotasks();
        expect(wake.starts, 1);

        unawaited(finishRun(c, async));
        async.flushMicrotasks();
        async.elapse(AppConfig.voiceCommandCooldown);
        async.flushMicrotasks();

        expect(wake.starts, 2);
      });
    });

    for (final reason in VoiceRunRetirement.values) {
      test('a stale cooldown after ${reason.name} does not re-arm', () {
        fakeAsync((async) {
          freshFakes();
          final c = build();
          unawaited(c.start());
          async.flushMicrotasks();
          unawaited(finishRun(c, async));
          async.flushMicrotasks();
          expect(c.state, VoicePipelineState.feedback);

          guard.retire(reason);
          async.elapse(AppConfig.voiceCommandCooldown * 3);
          async.flushMicrotasks();

          expect(wake.starts, 1);
          expect(c.state, VoicePipelineState.idle);
        });
      });
    }

    test('after a visible restart the old run\'s cooldown still adds no '
        'second arm', () {
      fakeAsync((async) {
        freshFakes();
        final c = build();
        unawaited(c.start());
        async.flushMicrotasks();
        unawaited(finishRun(c, async));
        async.flushMicrotasks();

        guard.retire(VoiceRunRetirement.stop);
        unawaited(c.setListeningWanted(true)); // the visible user enable
        async.flushMicrotasks();
        expect(wake.starts, 2);

        async.elapse(AppConfig.voiceCommandCooldown * 3);
        async.flushMicrotasks();
        expect(wake.starts, 2);
      });
    });

    // The wake engine cannot open, so the controller is wanted and eligible
    // but idle: exactly the state a late continuation could re-arm from.
    Future<VoiceController> idleWantedController() async {
      wake.failStart = true;
      final c = build();
      await c.setListeningWanted(true);
      expect(c.state, VoicePipelineState.idle);
      return c;
    }

    test('a track-session continuation of a retired run is rejected', () async {
      final c = await idleWantedController();
      final run = guard.begin();
      guard.retire(VoiceRunRetirement.serviceReplacement);
      await c.setListeningWanted(true); // visible restart, still idle
      await _settle(); // the restart's own single retry has run
      wake.failStart = false;
      final before = wake.starts;

      final accepted = await c.requestRearm(run);

      expect(accepted, isFalse);
      expect(wake.starts, before);
      expect(c.state, VoicePipelineState.idle);
    });

    test('a track-session continuation of the current run re-arms an idle '
        'controller', () async {
      final c = await idleWantedController();
      final run = guard.begin();
      wake.failStart = false;
      final before = wake.starts;

      final accepted = await c.requestRearm(run);

      expect(accepted, isTrue);
      expect(wake.starts, before + 1);
      expect(c.state, VoicePipelineState.listening);
    });

    test(
      'sessionGone-style playback signals never disarm the microphone',
      () async {
        final c = build();
        await c.start();

        // ignore: deprecated_member_use_from_same_package
        await c.setSpotifyActive(false);

        expect(c.state, VoicePipelineState.listening);
      },
    );
  });

  group('a retired run that ends after a visible restart', () {
    // Stop, then a visible enable while the stopped run's await is still
    // pending: the controller is busy, so the enable arms nothing until the
    // run returns.
    Future<({VoiceController controller, Future<void> run})>
    stoppedRunInFlight() async {
      final c = build();
      await c.start();
      expect(wake.starts, 1);
      final run = c.tapToTalk();
      await _settle();
      pcm.feedUtterance();
      await _settle();
      (stt as _GatedStt).gate.complete();
      await _settle();
      expect(agent.utterances, hasLength(1));

      guard.retire(VoiceRunRetirement.stop);
      await _settle();
      return (controller: c, run: run);
    }

    test('arms the wake engine when listening is wanted and every gate is '
        'open', () async {
      final (:controller, :run) = await stoppedRunInFlight();

      await controller.setListeningWanted(true);
      expect(wake.starts, 1, reason: 'the run still holds the controller busy');

      agentGate.complete();
      await run;
      await _settle();

      expect(wake.starts, 2);
      expect(controller.state, VoicePipelineState.listening);
    });

    test('arms nothing when listening is not wanted', () async {
      final (:controller, :run) = await stoppedRunInFlight();

      agentGate.complete();
      await run;
      await _settle();

      expect(wake.starts, 1);
      expect(controller.state, VoicePipelineState.idle);
    });

    test(
      'arms nothing when a gate closed while the run was in flight',
      () async {
        final (:controller, :run) = await stoppedRunInFlight();

        await controller.setListeningWanted(true);
        await controller.setMicrophoneGranted(false);
        agentGate.complete();
        await run;
        await _settle();

        expect(wake.starts, 1);
        expect(controller.state, VoicePipelineState.idle);
      },
    );

    test('arms the engine once and not again after the cooldown', () {
      fakeAsync((async) {
        pcm = _Pcm();
        guard = VoiceRunGuard();
        stt = _GatedStt();
        newAgent();
        final c = build();
        unawaited(c.start());
        async.flushMicrotasks();
        unawaited(c.tapToTalk());
        async.elapse(const Duration(milliseconds: 1));
        pcm.feedUtterance();
        async.elapse(const Duration(milliseconds: 1));
        (stt as _GatedStt).gate.complete();
        async.elapse(const Duration(milliseconds: 1));

        guard.retire(VoiceRunRetirement.stop);
        async.flushMicrotasks();
        unawaited(c.setListeningWanted(true));
        async.flushMicrotasks();
        agentGate.complete();
        async.flushMicrotasks();
        async.elapse(AppConfig.voiceCommandCooldown * 3);
        async.flushMicrotasks();

        expect(wake.starts, 2);
        expect(c.state, VoicePipelineState.listening);
      });
    });
  });

  group('retained engine after retirement', () {
    for (final reason in VoiceRunRetirement.values) {
      test('${reason.name} stops the wake engine and a late terminal callback '
          'does not re-arm it', () async {
        final c = build();
        await c.start();
        expect(wake.starts, 1);

        guard.retire(reason);
        await _settle();
        expect(wake.stops, greaterThanOrEqualTo(1));
        expect(c.state, VoicePipelineState.idle);

        wake.terminal!(); // retained engine reports a terminal capture end
        await _settle();
        await c.setForegroundServiceHealthy(false);
        await c.setForegroundServiceHealthy(true);

        expect(wake.starts, 1);
        expect(c.state, VoicePipelineState.idle);
      });
    }

    test('only a visible enable arms the engine again', () async {
      final c = build();
      await c.start();
      guard.retire(VoiceRunRetirement.stop);
      await _settle();

      await c.setListeningWanted(true);

      expect(wake.starts, 2);
      expect(c.state, VoicePipelineState.listening);
    });

    test(
      'Spotify availability changes do not influence the retired state',
      () async {
        final c = build();
        await c.start();
        guard.retire(VoiceRunRetirement.stop);
        await _settle();

        // ignore: deprecated_member_use_from_same_package
        await c.setSpotifyActive(true);

        expect(wake.starts, 1);
      },
    );
  });

  group('mirroring the supervisor wish', () {
    test('releasing the wish does not itself retire a run (the supervisor '
        'retires on a real Stop)', () async {
      final c = build();
      await c.start();
      final run = guard.begin();

      await c.setListeningWanted(false);

      expect(run.isCurrent, isTrue);
      expect(c.state, VoicePipelineState.idle);
      expect(wake.stops, greaterThanOrEqualTo(1));
    });

    test('stop() on the controller retires the run it was handling', () async {
      final c = build();
      await c.start();
      final run = guard.begin();

      await c.stop();

      expect(run.isCurrent, isFalse);
      expect(c.state, VoicePipelineState.idle);
    });
  });

  group('notification phase', () {
    test('maps pipeline states to the privacy-safe phases', () async {
      final c = build();
      expect(c.listeningPhase, VoiceListeningPhase.stopped);
      await c.start();
      expect(c.listeningPhase, VoiceListeningPhase.armed);

      final run = c.tapToTalk();
      await _settle();
      expect(c.state, VoicePipelineState.capture);
      expect(c.listeningPhase, VoiceListeningPhase.processing);

      guard.retire(VoiceRunRetirement.stop);
      await run;
      expect(c.listeningPhase, VoiceListeningPhase.stopped);
    });
  });
}
