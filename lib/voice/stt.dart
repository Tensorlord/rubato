import 'package:flutter/foundation.dart';
import 'package:path/path.dart' as p;
import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa;

import '../core/config.dart';
import 'asset_extract.dart';
import 'command_session.dart';
import 'stt_engine.dart';

/// Factory seam around sherpa-onnx's static recognizer constructor so the
/// CTC path is unit-testable without native libraries.
typedef OfflineRecognizerFactory = sherpa.OfflineRecognizer Function(
  sherpa.OfflineRecognizerConfig config,
);

/// sherpa-onnx multilingual NeMo FastConformer CTC (~98 MB int8) — the
/// offline/privacy mode. The model is read from the asset directory
/// [AppConfig.offlineCtcModelAssetDir], a declared asset folder that is empty
/// until the user copies the model files in (assets/models/README.md §3).
class SherpaCtcSttEngine implements SttEngine {
  SherpaCtcSttEngine._(this._recognizer);

  sherpa.OfflineRecognizer? _recognizer;

  /// Loads the model from the asset bundle. [modelAssetDir] and [recognizerFactory] are
  /// injectable for tests; production uses the config constants. Missing
  /// assets (fresh checkout — the model is git-ignored) and load failures
  /// convert to [SttConfigException]: rootBundle.load throws FlutterError,
  /// an Error that Exception-guards (SttFallbackChain, VoiceController)
  /// would NOT catch — same wrap as the Whisper engine.
  static Future<SherpaCtcSttEngine> load({
    String modelAssetDir = AppConfig.offlineCtcModelAssetDir,
    OfflineRecognizerFactory? recognizerFactory,
  }) async {
    try {
      final dir = await AssetExtractor.extractDir(modelAssetDir, const <String>[
        'model.int8.onnx',
        'tokens.txt',
      ]);
      final config = sherpa.OfflineRecognizerConfig(
        model: sherpa.OfflineModelConfig(
          nemoCtc: sherpa.OfflineNemoEncDecCtcModelConfig(
            model: p.join(dir, 'model.int8.onnx'),
          ),
          tokens: p.join(dir, 'tokens.txt'),
          numThreads: AppConfig.offlineCtcNumThreads,
          provider: AppConfig.sherpaOnnxProvider,
          debug: false,
        ),
      );
      final factory =
          recognizerFactory ?? ((config) => sherpa.OfflineRecognizer(config));
      return SherpaCtcSttEngine._(factory(config));
    } on SttException {
      rethrow;
    } on FlutterError catch (e) {
      throw SttConfigException(
        'offline CTC model missing: ${e.message}',
        issue: SttConfigurationIssue.offlineCtcModel,
      );
    } on Exception catch (e) {
      throw SttConfigException(
        'offline CTC load failed: $e',
        issue: SttConfigurationIssue.offlineCtcModel,
      );
    }
  }

  @override
  Future<SttResult> transcribe(Float32List samples) async {
    final recognizer = _recognizer;
    if (recognizer == null) {
      throw const SttConfigException(
        'offline CTC recognizer not loaded',
        issue: SttConfigurationIssue.offlineCtcModel,
      );
    }
    final stopwatch = Stopwatch()..start();
    try {
      final stream = recognizer.createStream();
      try {
        stream.acceptWaveform(
          samples: samples,
          sampleRate: AppConfig.voiceSampleRate,
        );
        recognizer.decode(stream);
        final text = recognizer.getResult(stream).text.trim();
        return SttResult(text: text, engine: 'ctc', latency: stopwatch.elapsed);
      } finally {
        stream.free();
      }
    } on SttException {
      rethrow;
    } on Exception catch (e) {
      throw SttUnavailableException('offline ctc error: $e');
    }
  }

  /// Releases native resources.
  void dispose() {
    _recognizer?.free();
    _recognizer = null;
  }
}

/// One member of an [SttFallbackChain]: the provider id for the log and the
/// engine that answers for it.
class SttChainMember {
  const SttChainMember({required this.id, required this.engine});

  final String id;
  final SttEngine engine;
}

/// The cloud engines tried in order for one utterance. Each member gets the same samples. A member that fails with
/// [SttUnavailableException] (network error, timeout, 5xx, 401/403, a response
/// without text) or [SttRateLimitedException] (429 after the ladder) hands the
/// utterance to the next one; the last failure ends the chain with
/// [SttChainFailedException]. A recognised but empty transcript is an answer,
/// not a failure, so it is returned without trying the next member. An
/// [SttConfigException] is a build problem, not a provider failure: it ends the
/// chain at once with its setup guidance.
///
/// There is no offline member: every engine is a bounded cloud request, so the
/// chain cannot hang and never starts a local model.
class SttFallbackChain implements CancellableSttEngine {
  SttFallbackChain(List<SttChainMember> members)
    : members = List<SttChainMember>.unmodifiable(members) {
    if (members.isEmpty) {
      throw ArgumentError.value(members, 'members', 'must not be empty');
    }
  }

  final List<SttChainMember> members;

  @override
  Future<SttResult> transcribe(Float32List samples) =>
      transcribeCancellable(samples, CommandValidity());

  @override
  Future<SttResult> transcribeCancellable(
    Float32List samples,
    CommandValidity validity,
  ) async {
    final failures = <String>[];
    for (var i = 0; i < members.length; i++) {
      final member = members[i];
      try {
        return await transcribeWithValidity(member.engine, samples, validity);
      } on SttConfigException {
        rethrow;
      } on SttException catch (e) {
        validity.check();
        failures.add('${member.id}: ${e.runtimeType}');
        // The type only: the message of an engine error can quote the
        // recognised text.
        debugPrint(
          '[voice] STT ${member.id} failed (${e.runtimeType})'
          '${i + 1 < members.length ? ' — trying ${members[i + 1].id}' : ''}',
        );
      }
    }
    throw SttChainFailedException(failures.join('; '));
  }
}

/// Defers engine construction until the first transcription — the 98 MB
/// offline CTC model only loads when actually needed (explicit offline mode).
class LazySttEngine implements CancellableSttEngine {
  LazySttEngine(this._loader);

  final Future<SttEngine> Function() _loader;
  Future<SttEngine>? _loading;

  @override
  Future<SttResult> transcribe(Float32List samples) =>
      transcribeCancellable(samples, CommandValidity());

  @override
  Future<SttResult> transcribeCancellable(
    Float32List samples,
    CommandValidity validity,
  ) async {
    validity.check();
    final SttEngine engine;
    try {
      engine = await (_loading ??= _loader());
    } catch (_) {
      // A failed load is NOT cached: the next transcribe retries the loader
      // instead of serving the dead future forever (e.g. model assets
      // dropped in later, or a Settings backend swap away and back).
      _loading = null;
      rethrow;
    }
    return transcribeWithValidity(engine, samples, validity);
  }
}
