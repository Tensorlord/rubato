import 'dart:async';

import 'package:dio/dio.dart';
import 'package:flutter/foundation.dart';
import 'package:path/path.dart' as p;
import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa;
import 'package:speech_to_text/speech_to_text.dart' as stt;

import '../core/config.dart';
import 'asset_extract.dart';
import 'elevenlabs_stt_engine.dart';
import 'groq_stt_engine.dart';
import 'speech_recognition_config.dart';
import 'speech_vocabulary.dart';
import 'stt.dart';
import 'stt_engine.dart';
import 'system_speech_session.dart';

/// User-selectable STT backends. Persisted by `AppSettingsController` under
/// `sttBackendChoice` and honored by `VoiceController.setSttEngine`.
///
///  - [elevenLabs] — cloud; falls back to Groq, then ends with the typed
///    recognition failure. Offered only in a build with its key.
///  - [groq] — cloud; ends with the typed recognition failure when its request
///    fails. No backend falls back to an offline engine automatically.
///  - [ctc] — offline/privacy mode only (never touches the network).
///  - [whisperBaseInt8] — offline Whisper base int8, the accuracy
///    alternative; requires the optional model files
///    ([AppConfig.whisperBaseModelAssetDir], assets/models/README.md §3).
///  - [system] — Android SpeechRecognizer via speech_to_text; the engine
///    owns the mic ([LiveListeningSttEngine]).
///
/// Which backend applies when the user has chosen none is configuration
/// (`default_backend` in speech_recognition.json), resolved by
/// `SttBackendChoices`.
enum SttBackend {
  elevenLabs(
    'elevenlabs',
    providerId: elevenLabsProviderId,
    apiKeyDefine: 'ELEVENLABS_API_KEY',
  ),
  groq('groq', providerId: groqProviderId, apiKeyDefine: 'GROQ_API_KEY'),
  ctc('ctc'),
  whisperBaseInt8('whisperBaseInt8'),
  system('system');

  const SttBackend(this.storedName, {this.providerId, this.apiKeyDefine});

  /// Stable persisted value (stored as a plain string in the settings blob).
  final String storedName;

  /// The provider section of speech_recognition.json this backend sends to;
  /// null for the offline and system backends.
  final String? providerId;

  /// The `--dart-define` name of the provider's key; null without a provider.
  final String? apiKeyDefine;

  /// Whether the backend is a cloud request (needs a key in the build).
  bool get isCloud => providerId != null;

  /// The cloud backend of [providerId], or null.
  static SttBackend? forProvider(String providerId) {
    for (final backend in values) {
      if (backend.providerId == providerId) return backend;
    }
    return null;
  }

  /// Tolerant decode: unknown/legacy values resolve to null so the caller
  /// keeps the default (same posture as the other settings fields).
  static SttBackend? byStoredName(String? name) {
    for (final backend in values) {
      if (backend.storedName == name) return backend;
    }
    return null;
  }
}

/// sherpa-onnx Whisper base int8 — the optional accuracy alternative.
/// Whisper base is documented as weak for Polish (31–45% WER); it is offered
/// for comparison in the A/B harness, not as a recommended default.
class SherpaWhisperSttEngine implements SttEngine {
  SherpaWhisperSttEngine._(this._recognizer);

  sherpa.OfflineRecognizer? _recognizer;

  /// Loads the model from [modelAssetDir]; [recognizerFactory] is
  /// injectable so tests never touch native libraries. Missing asset files
  /// (the model is opt-in; its declared folder is empty until the user copies
  /// the files in) and load failures are converted to
  /// [SttConfigException] — the pipeline turns that into feedback, never a
  /// hang or a crash (rootBundle.load throws FlutterError, an Error the
  /// controller's Exception guard would not catch otherwise).
  static Future<SherpaWhisperSttEngine> load({
    String modelAssetDir = AppConfig.whisperBaseModelAssetDir,
    OfflineRecognizerFactory? recognizerFactory,
  }) async {
    try {
      final dir = await AssetExtractor.extractDir(modelAssetDir, const <String>[
        AppConfig.whisperBaseEncoderFile,
        AppConfig.whisperBaseDecoderFile,
        AppConfig.whisperBaseTokensFile,
      ]);
      final config = sherpa.OfflineRecognizerConfig(
        model: sherpa.OfflineModelConfig(
          whisper: sherpa.OfflineWhisperModelConfig(
            encoder: p.join(dir, AppConfig.whisperBaseEncoderFile),
            decoder: p.join(dir, AppConfig.whisperBaseDecoderFile),
          ),
          tokens: p.join(dir, AppConfig.whisperBaseTokensFile),
          numThreads: AppConfig.offlineCtcNumThreads,
          provider: AppConfig.sherpaOnnxProvider,
          debug: false,
        ),
      );
      final factory =
          recognizerFactory ?? ((config) => sherpa.OfflineRecognizer(config));
      return SherpaWhisperSttEngine._(factory(config));
    } on SttException {
      rethrow;
    } on FlutterError catch (e) {
      throw SttConfigException(
        'whisper base model missing: ${e.message}',
        issue: SttConfigurationIssue.whisperBaseModel,
      );
    } on Exception catch (e) {
      throw SttConfigException(
        'whisper base load failed: $e',
        issue: SttConfigurationIssue.whisperBaseModel,
      );
    }
  }

  @override
  Future<SttResult> transcribe(Float32List samples) async {
    final recognizer = _recognizer;
    if (recognizer == null) {
      throw const SttConfigException(
        'whisper base recognizer not loaded',
        issue: SttConfigurationIssue.whisperBaseModel,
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
        return SttResult(
          text: text,
          engine: 'whisper-base',
          latency: stopwatch.elapsed,
        );
      } finally {
        stream.free();
      }
    } on SttException {
      rethrow;
    } on Exception catch (e) {
      throw SttUnavailableException('whisper base error: $e');
    }
  }

  /// Releases native resources.
  void dispose() {
    _recognizer?.free();
    _recognizer = null;
  }
}

/// Seam over the platform speech recognizer so [SystemSttEngine] is
/// unit-testable without the speech_to_text platform channel.
abstract interface class SystemSpeechRecognizer {
  /// Prepares the recognizer; false = unavailable on this device.
  Future<bool> initialize();

  /// One listen session: the platform owns the mic and endpoints the
  /// utterance. Returns the final recognized text, or null when nothing
  /// was recognized / the session errored / timed out. [onReady] is called
  /// when the platform recognizer reports that it is listening.
  Future<String?> listenOnce({void Function()? onReady});
}

/// Android SpeechRecognizer via package:speech_to_text (the system-STT
/// backend). Never hangs: [AppConfig.systemSttMaxListen] caps the session
/// and [AppConfig.systemSttPauseFor] endpoints on silence.
class SpeechToTextSystemRecognizer implements SystemSpeechRecognizer {
  SpeechToTextSystemRecognizer({stt.SpeechToText? speech})
    : _speech = speech ?? stt.SpeechToText();

  final stt.SpeechToText _speech;

  /// The ready callback of the listen session in progress. The plugin takes
  /// its status listener once, at the first `initialize`, so the listener
  /// forwards to whichever session is current.
  void Function()? _onReady;

  @override
  Future<bool> initialize() async {
    try {
      return await _speech.initialize(onStatus: _onStatus);
    } on Exception {
      return false;
    }
  }

  void _onStatus(String status) {
    if (status != stt.SpeechToText.listeningStatus) return;
    final ready = _onReady;
    _onReady = null;
    ready?.call();
  }

  @override
  Future<String?> listenOnce({void Function()? onReady}) async {
    _onReady = onReady;
    final completer = Completer<String?>();
    var lastWords = '';
    Timer? cap;
    void finish(String? text) {
      if (completer.isCompleted) return;
      cap?.cancel();
      _onReady = null;
      completer.complete(text);
    }

    try {
      await _speech.listen(
        onResult: (result) {
          lastWords = result.recognizedWords;
          if (result.finalResult) finish(lastWords);
        },
        listenOptions: stt.SpeechListenOptions(
          partialResults: true,
          cancelOnError: true,
          pauseFor: AppConfig.systemSttPauseFor,
          listenFor: AppConfig.systemSttMaxListen,
        ),
      );
    } on Exception {
      finish(null);
    }
    // Never-hang guard on top of listenFor: if the plugin neither errors nor finalizes, stop and take
    // whatever partial text we have.
    cap = Timer(AppConfig.systemSttMaxListen, () async {
      try {
        await _speech.stop();
      } on Exception {
        // best effort
      }
      finish(lastWords.isEmpty ? null : lastWords);
    });
    return completer.future;
  }
}

/// System-STT backend: the platform recognizer captures and endpoints
/// the utterance itself, so this engine is a [LiveListeningSttEngine] —
/// the voice controller skips its record+VAD stage and hands over the mic.
/// The transcript then flows through the same agent run as every other
/// engine.
class SystemSttEngine
    implements
        CancellableLiveSttEngine,
        LiveSttHandoffCapability,
        ListeningSignalSttEngine {
  SystemSttEngine({SystemSpeechRecognizer? recognizer})
    : _recognizer = recognizer ?? SpeechToTextSystemRecognizer();

  final SystemSpeechRecognizer _recognizer;

  bool get _isAndroid =>
      !kIsWeb && defaultTargetPlatform == TargetPlatform.android;

  bool get _useAndroidSession =>
      _isAndroid && _recognizer is SpeechToTextSystemRecognizer;

  @override
  Future<bool> get automaticHandoffSupported =>
      _isAndroid ? systemSpeechHandoffSupported() : Future.value(true);

  @override
  CancellableLiveRecognition startRecognition() => _useAndroidSession
      ? SystemSpeechSession()
      : _PluginSystemRecognition(_listen(null));

  /// Reports no language: the plugin's result type has none.
  @override
  Future<SttResult> transcribe(Float32List samples) async {
    if (_useAndroidSession) return startRecognition().result;
    return _listen(null);
  }

  @override
  Future<SttResult> transcribeLive({required void Function() onListening}) =>
      _listen(onListening);

  Future<SttResult> _listen(void Function()? onListening) async {
    if (!await _recognizer.initialize()) {
      throw const SttConfigException(
        'system speech recognizer unavailable on this device',
        issue: SttConfigurationIssue.systemRecognizer,
      );
    }
    final stopwatch = Stopwatch()..start();
    var signalled = false;
    final text = await _recognizer.listenOnce(
      onReady: onListening == null
          ? null
          : () {
              if (signalled) return;
              signalled = true;
              onListening();
            },
    );
    if (text == null || text.trim().isEmpty) {
      throw const SttUnavailableException('system stt: no speech recognized');
    }
    return SttResult(
      text: text.trim(),
      engine: 'system',
      latency: stopwatch.elapsed,
    );
  }
}

class _PluginSystemRecognition implements CancellableLiveRecognition {
  _PluginSystemRecognition(Future<SttResult> work) : result = work {
    work.then(
      (_) {
        if (!_release.isCompleted) _release.complete(true);
      },
      onError: (Object _, StackTrace _) {
        if (!_release.isCompleted) _release.complete(false);
      },
    );
  }

  final Completer<bool> _release = Completer<bool>();
  @override
  final Future<SttResult> result;
  @override
  Future<bool> get microphoneReleased => _release.future;
  @override
  Future<void> cancel() async {
    if (!_release.isCompleted) _release.complete(false);
  }
}

/// The cloud API keys of this build by provider id (empty when the build was
/// made without the define). Keys only come from `--dart-define`.
Map<String, String> buildCloudApiKeys() => <String, String>{
  groqProviderId: AppConfig.groqApiKey,
  elevenLabsProviderId: AppConfig.elevenLabsApiKey,
};

/// The setup issue of a cloud provider whose key is absent.
SttConfigurationIssue _missingKeyIssue(String providerId) =>
    providerId == elevenLabsProviderId
    ? SttConfigurationIssue.elevenLabsApiKey
    : SttConfigurationIssue.groqApiKey;

/// Builds the pipeline STT engine for a persisted backend selection.
/// Injectable seams keep this unit-testable without native
/// libraries or API keys.
///
/// A cloud backend is a [SttFallbackChain]: the selected provider first, then
/// the providers of `fallback_order` (without the selected one) that have a key
/// in [apiKeys]; the chain ends with the typed failure and never reaches an
/// offline engine. Order and members come from [config]. A selected provider
/// without a key gives an engine that reports the setup issue before the
/// microphone opens. The offline and system backends are used as-is.
///
/// Each cloud engine is built from its section of [config] (model, endpoint,
/// languages, vocabulary limit, timeout) and reads its terms from
/// [vocabulary]. [groq] and [elevenLabs] replace the production engines;
/// [httpClients] gives a provider's engine another HTTP client; [delay] is the
/// sleep of the 429 backoff.
SttEngine buildSttEngine(
  SttBackend backend, {
  required SpeechRecognitionConfig config,
  required Map<String, String> apiKeys,
  SpeechVocabulary vocabulary = const EmptySpeechVocabulary(),
  GroqSttEngine? groq,
  ElevenLabsSttEngine? elevenLabs,
  Map<String, Dio> httpClients = const <String, Dio>{},
  Future<void> Function(Duration)? delay,
  SttEngine? ctc,
  SttEngine? whisperBase,
  SttEngine? system,
  void Function(Duration wait)? onRateLimited,
}) {
  final selected = backend.providerId;
  if (selected != null) {
    bool hasKey(String id) => (apiKeys[id] ?? '').isNotEmpty;
    if (!config.providers.containsKey(selected)) {
      return const UnconfiguredSttEngine(
        SttConfigException(
          'speech_recognition.json has no section for the selected provider',
          issue: SttConfigurationIssue.speechRecognitionConfig,
        ),
      );
    }
    if (!hasKey(selected)) {
      return UnconfiguredSttEngine(
        SttConfigException(
          'no API key for $selected',
          issue: _missingKeyIssue(selected),
        ),
      );
    }
    SttEngine engineOf(String id) => switch (id) {
      groqProviderId =>
        groq ??
            GroqSttEngine(
              settings: config.groq,
              apiKey: apiKeys[id]!,
              backoffLadder: AppConfig.rateLimitBackoffLadder,
              retryAfterCap: AppConfig.rateLimitRetryAfterCap,
              vocabulary: vocabulary,
              dio: httpClients[id],
              delay: delay,
              onRateLimited: onRateLimited,
            ),
      _ =>
        elevenLabs ??
            ElevenLabsSttEngine(
              settings: config.elevenLabs!,
              apiKey: apiKeys[id]!,
              backoffLadder: AppConfig.rateLimitBackoffLadder,
              retryAfterCap: AppConfig.rateLimitRetryAfterCap,
              vocabulary: vocabulary,
              dio: httpClients[id],
              delay: delay,
              onRateLimited: onRateLimited,
            ),
    };
    final order = <String>[
      selected,
      for (final id in config.fallbackOrder)
        if (id != selected && hasKey(id)) id,
    ];
    return SttFallbackChain(<SttChainMember>[
      for (final id in order) SttChainMember(id: id, engine: engineOf(id)),
    ]);
  }
  switch (backend) {
    case SttBackend.ctc:
      return ctc ?? LazySttEngine(SherpaCtcSttEngine.load);
    case SttBackend.whisperBaseInt8:
      return whisperBase ?? LazySttEngine(SherpaWhisperSttEngine.load);
    case SttBackend.system:
      return system ?? SystemSttEngine();
    case SttBackend.groq:
    case SttBackend.elevenLabs:
      throw StateError('cloud backends are built above');
  }
}
