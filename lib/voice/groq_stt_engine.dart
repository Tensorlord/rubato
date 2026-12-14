import 'dart:convert';
import 'dart:typed_data';

import 'package:dio/dio.dart';

import 'command_session.dart';
import 'speech_recognition_config.dart';
import 'speech_vocabulary.dart';
import 'stt_engine.dart';
import 'stt_rate_limit_retry.dart';
import 'utterance_language.dart';
import 'wav_pcm16.dart';

/// The prompt of a Whisper request holds at most 224 tokens (Groq transcription
/// API); a longer prompt is rejected or cut from the front.
const int groqPromptTokenBudget = 224;

/// Separator of the terms in the prompt.
const String _promptSeparator = ', ';

/// Temperature of the request: 0, so the same audio gives the same text
/// (as repeatable as the provider allows).
const String _temperature = '0';

/// The only response format of the transcription endpoint that reports the
/// detected language (recorded responses: `json` and `text` carry
/// none; `verbose_json` has the top-level member `language` holding the full
/// English name, for example `Polish`). See
/// test/voice/fixtures/groq_transcription_responses.json.
const String _responseFormat = 'verbose_json';

/// Builds the vocabulary prompt: [terms] in the given order, joined with
/// commas, at most [limit] of them and never more than
/// [groqPromptTokenBudget] tokens. A term that does not fit is skipped and the
/// next one is tried. Returns null when no term is left (no prompt is sent).
///
/// The tokenizer of the model is not available here, so the cost of a term is
/// its UTF-8 byte length: the byte-level BPE of Whisper needs at most one token
/// per byte, so the estimate is an upper bound and the prompt cannot exceed the
/// budget. Real prompts use fewer tokens than this bound.
String? buildGroqPrompt(Iterable<String> terms, {required int limit}) {
  final used = <String>[];
  final separatorCost = utf8.encode(_promptSeparator).length;
  var cost = 0;
  for (final raw in terms) {
    if (used.length >= limit) break;
    final term = raw.trim();
    if (term.isEmpty) continue;
    final added = utf8.encode(term).length + (used.isEmpty ? 0 : separatorCost);
    if (cost + added > groqPromptTokenBudget) continue;
    used.add(term);
    cost += added;
  }
  return used.isEmpty ? null : used.join(_promptSeparator);
}

/// Groq Whisper transcription.
/// OpenAI-compatible multipart upload; model, endpoint, language, vocabulary
/// limit and timeout come from [settings]. 429 → Retry-After-aware wait, then
/// the backoff ladder, then [SttRateLimitedException]. No Flutter import: the
/// host bake-off runner uses this engine.
class GroqSttEngine implements CancellableSttEngine {
  GroqSttEngine({
    required this.settings,

    /// The key from `--dart-define=GROQ_API_KEY` (the app) or the environment
    /// (the host runner); never from configuration.
    required this._apiKey,

    /// Waits before each retry after a 429; the first retry waits for
    /// Retry-After when it is not above [retryAfterCap].
    required List<Duration> backoffLadder,
    required this._retryAfterCap,
    this._vocabulary = const EmptySpeechVocabulary(),
    Dio? dio,
    this._delay,
    this.onRateLimited,
  }) : _backoffLadder = List<Duration>.unmodifiable(backoffLadder),
       _dio =
           dio ??
           Dio(
             BaseOptions(
               connectTimeout: settings.requestTimeout,
               sendTimeout: settings.requestTimeout,
               receiveTimeout: settings.requestTimeout,
             ),
           );

  final GroqSttSettings settings;
  final Dio _dio;
  final String _apiKey;
  final List<Duration> _backoffLadder;
  final Duration _retryAfterCap;
  final SpeechVocabulary _vocabulary;

  /// Injectable sleep so tests control the backoff clock (fake_async).
  final Future<void> Function(Duration)? _delay;

  /// Observer hook for the "rate limited — retrying" surface.
  final void Function(Duration wait)? onRateLimited;

  @override
  Future<SttResult> transcribe(Float32List samples) =>
      transcribeCancellable(samples, CommandValidity());

  @override
  Future<SttResult> transcribeCancellable(
    Float32List samples,
    CommandValidity validity,
  ) async {
    validity.check();
    if (_apiKey.isEmpty) {
      throw const SttConfigException(
        'GROQ_API_KEY not set — pass --dart-define=GROQ_API_KEY=...',
        issue: SttConfigurationIssue.groqApiKey,
      );
    }
    final wav = encodeWavPcm16(samples);
    final prompt = buildGroqPrompt(
      _vocabulary.currentTerms(),
      limit: settings.vocabularyLimit,
    );
    final stopwatch = Stopwatch()..start();

    final Response<dynamic> response;
    try {
      response = await retryOnRateLimit(
        provider: 'groq',
        attempt: () => boundRequestTime(
          settings.requestTimeout,
          () => _post(wav, prompt, validity),
        ),
        ladder: _backoffLadder,
        retryAfterCap: _retryAfterCap,
        delay: _delay,
        validity: validity,
        onRateLimited: onRateLimited,
      );
    } on DioException catch (e) {
      throw SttUnavailableException('groq error: ${e.message}');
    }
    validity.check();
    final transcription = _readTranscription(response);
    return SttResult(
      text: transcription.text,
      engine: 'groq',
      latency: stopwatch.elapsed,
      language: transcription.language,
    );
  }

  Future<Response<dynamic>> _post(
    Uint8List wav,
    String? prompt,
    CommandValidity validity,
  ) {
    final language = settings.language;
    final form = FormData.fromMap(<String, dynamic>{
      'file': MultipartFile.fromBytes(wav, filename: 'utterance.wav'),
      'model': settings.model,
      'response_format': _responseFormat,
      'temperature': _temperature,
      'language': ?language,
      'prompt': ?prompt,
    });
    return _dio.postUri(
      settings.endpoint,
      data: form,
      cancelToken: validity.requestToken,
      options: Options(headers: {'Authorization': 'Bearer $_apiKey'}),
    );
  }

  /// Reads the recognised text and, when the member is present, the language
  /// looked up in the fixed table. A response without text fails; a response
  /// without a language, or with one outside the table, gives no language.
  static ({String text, UtteranceLanguage? language}) _readTranscription(
    Response<dynamic> response,
  ) {
    var data = response.data;
    if (data is String) {
      try {
        data = jsonDecode(data);
      } on FormatException {
        // fall through
      }
    }
    if (data is Map<String, dynamic> && data['text'] is String) {
      final reported = data['language'];
      return (
        text: (data['text'] as String).trim(),
        language: reported is String
            ? UtteranceLanguage.fromReport(reported)
            : null,
      );
    }
    throw const SttUnavailableException('groq response without "text"');
  }
}
