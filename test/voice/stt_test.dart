import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/command_session.dart';
import 'package:rubato/voice/stt.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/wav_pcm16.dart';

import '../helpers/captured_debug_print.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('encodeWavPcm16', () {
    test('produces a valid PCM16 WAV header + payload', () {
      final samples = Float32List.fromList(<double>[0.0, 0.5, -0.5, 1.0]);
      final wav = encodeWavPcm16(samples);
      final data = ByteData.sublistView(wav);

      expect(String.fromCharCodes(wav.sublist(0, 4)), 'RIFF');
      expect(String.fromCharCodes(wav.sublist(8, 12)), 'WAVE');
      expect(String.fromCharCodes(wav.sublist(36, 40)), 'data');
      expect(data.getUint32(4, Endian.little), 36 + samples.length * 2);
      expect(data.getUint16(22, Endian.little), 1); // mono
      expect(data.getUint32(24, Endian.little), 16000); // sample rate
      expect(data.getUint16(34, Endian.little), 16); // bits
      expect(data.getInt16(44, Endian.little), 0);
      expect(data.getInt16(46, Endian.little), (0.5 * 32767).round());
      expect(data.getInt16(48, Endian.little), (-0.5 * 32767).round());
      expect(data.getInt16(50, Endian.little), 32767);
    });

    test('clamps out-of-range samples', () {
      final wav = encodeWavPcm16(Float32List.fromList(<double>[2.0, -2.0]));
      final data = ByteData.sublistView(wav);
      expect(data.getInt16(44, Endian.little), 32767);
      expect(data.getInt16(46, Endian.little), -32767);
    });
  });

  group('SttFallbackChain', () {
    final samples = Float32List(1600);
    SttChainMember member(String id, SttEngine engine) =>
        SttChainMember(id: id, engine: engine);

    test('the first member answers: the others are not asked', () async {
      final second = _FakeEngine(text: 'from second');
      final chain = SttFallbackChain(<SttChainMember>[
        member('first', _FakeEngine(text: 'from first')),
        member('second', second),
      ]);

      expect((await chain.transcribe(samples)).text, 'from first');
      expect(second.calls, 0);
    });

    test('a failed member hands the same samples to the next', () async {
      final second = _FakeEngine(text: 'from second', engine: 'second');
      final chain = SttFallbackChain(<SttChainMember>[
        member(
          'first',
          _FakeEngine(error: const SttRateLimitedException('429')),
        ),
        member('second', second),
      ]);

      final result = await chain.transcribe(samples);

      expect(result.text, 'from second');
      expect(result.engine, 'second');
      expect(second.seen.single, same(samples));
    });

    test('a failed member is logged by exception type only, even when its '
        'message quotes recognized text', () async {
      final lines = captureDebugPrint();
      final chain = SttFallbackChain(<SttChainMember>[
        member(
          'first',
          _FakeEngine(
            error: const SttUnavailableException('groq error: włącz Sanah'),
          ),
        ),
        member('second', _FakeEngine(text: 'ok')),
      ]);

      expect((await chain.transcribe(samples)).text, 'ok');
      expect(lines, <String>[
        '[voice] STT first failed (SttUnavailableException) — trying second',
      ]);
    });

    test(
      'an empty transcript is an answer: nothing heard, no next member',
      () async {
        final second = _FakeEngine(text: 'from second');
        final chain = SttFallbackChain(<SttChainMember>[
          member('first', _FakeEngine(text: '')),
          member('second', second),
        ]);

        expect((await chain.transcribe(samples)).text, isEmpty);
        expect(second.calls, 0);
      },
    );

    test('every member failing ends with the chain failure naming engines and '
        'exception types only', () async {
      final chain = SttFallbackChain(<SttChainMember>[
        member(
          'first',
          _FakeEngine(error: const SttUnavailableException('włącz Sanah')),
        ),
        member(
          'second',
          _FakeEngine(error: const SttRateLimitedException('429')),
        ),
      ]);

      await expectLater(
        chain.transcribe(samples),
        throwsA(
          isA<SttChainFailedException>().having(
            (e) => e.message,
            'message',
            'first: SttUnavailableException; second: SttRateLimitedException',
          ),
        ),
      );
    });

    test(
      'a configuration problem ends the chain at once with its issue',
      () async {
        final second = _FakeEngine(text: 'from second');
        final chain = SttFallbackChain(<SttChainMember>[
          member(
            'first',
            _FakeEngine(
              error: const SttConfigException(
                'no key',
                issue: SttConfigurationIssue.elevenLabsApiKey,
              ),
            ),
          ),
          member('second', second),
        ]);

        await expectLater(
          chain.transcribe(samples),
          throwsA(
            isA<SttConfigException>().having(
              (e) => e.issue,
              'issue',
              SttConfigurationIssue.elevenLabsApiKey,
            ),
          ),
        );
        expect(second.calls, 0);
      },
    );

    test(
      'a cancelled command stops the chain before the next member',
      () async {
        final validity = CommandValidity();
        final second = _FakeEngine(text: 'from second');
        final chain = SttFallbackChain(<SttChainMember>[
          member('first', _CancellingEngine(validity)),
          member('second', second),
        ]);

        await expectLater(
          chain.transcribeCancellable(samples, validity),
          throwsA(isA<CommandCancelled>()),
        );
        expect(second.calls, 0);
      },
    );

    test('a chain without members is a programming error', () {
      expect(
        () => SttFallbackChain(const <SttChainMember>[]),
        throwsArgumentError,
      );
    });
  });

  group('SherpaCtcSttEngine (manual offline option)', () {
    test('missing model assets convert to SttConfigException — the '
        'rootBundle FlutterError (an Error) never escapes the '
        'SttFallbackChain/VoiceController Exception guards '
        '(fresh checkout: the 98 MB model is git-ignored)', () async {
      await expectLater(
        SherpaCtcSttEngine.load(
          modelAssetDir: 'assets/models/definitely-not-bundled',
        ),
        throwsA(isA<SttConfigException>()),
      );
    });
  });

  group('LazySttEngine', () {
    test('loads the inner engine only on first use', () async {
      var loads = 0;
      final engine = LazySttEngine(() async {
        loads++;
        return _FakeEngine(text: 'lazy');
      });
      expect(loads, 0);
      await engine.transcribe(Float32List(10));
      await engine.transcribe(Float32List(10));
      expect(loads, 1);
    });

    test('a failed load is not cached — the next transcribe retries the '
        'loader (no restart needed after the model appears)', () async {
      var loads = 0;
      final engine = LazySttEngine(() async {
        loads++;
        if (loads == 1) {
          throw const SttConfigException('offline CTC model missing');
        }
        return _FakeEngine(text: 'lazy');
      });
      await expectLater(
        engine.transcribe(Float32List(10)),
        throwsA(isA<SttConfigException>()),
      );
      expect((await engine.transcribe(Float32List(10))).text, 'lazy');
      expect(loads, 2);
    });

    test('a transcribe failure of the LOADED engine does not drop the '
        'cached engine (only load failures reset)', () async {
      var loads = 0;
      final engine = LazySttEngine(() async {
        loads++;
        return _FakeEngine(error: const SttUnavailableException('boom'));
      });
      await expectLater(
        engine.transcribe(Float32List(10)),
        throwsA(isA<SttUnavailableException>()),
      );
      await expectLater(
        engine.transcribe(Float32List(10)),
        throwsA(isA<SttUnavailableException>()),
      );
      expect(loads, 1);
    });
  });
}

class _FakeEngine implements SttEngine {
  _FakeEngine({this.text = '', this.engine = 'fake', this.error});

  final String text;
  final String engine;
  final SttException? error;
  final List<Float32List> seen = <Float32List>[];

  int get calls => seen.length;

  @override
  Future<SttResult> transcribe(Float32List samples) async {
    seen.add(samples);
    final e = error;
    if (e != null) throw e;
    return SttResult(text: text, engine: engine, latency: Duration.zero);
  }
}

/// Cancels the command while it is "recognising" and then fails, as a request
/// that was cancelled mid-flight does.
class _CancellingEngine implements SttEngine {
  _CancellingEngine(this._validity);

  final CommandValidity _validity;

  @override
  Future<SttResult> transcribe(Float32List samples) async {
    _validity.cancel();
    throw const SttUnavailableException('cancelled');
  }
}
