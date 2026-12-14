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

/// Temperature of the request: 0, so the same audio gives the same text
/// (as repeatable as the provider allows).
const String _temperature = '0';

/// Audio-event tags such as `(laughter)` are switched off: they would distort
/// WER and add text the agent should not see.
const String _tagAudioEvents = 'false';

/// Raw 16-bit little-endian PCM at 16 kHz, mono: the upload format with the
/// lowest latency (ElevenLabs speech-to-text API); the body carries no WAV
/// header.
const String _fileFormat = 'pcm_s16le_16';

// Limits ElevenLabs enforces on one keyterm (measured against the API): a
// violating term fails the whole request
// with HTTP 400 and nothing is transcribed.
const int _keytermMaxCharacters = 50;
const int _keytermMaxWords = 5;

/// The provider counts the spaces of a term ("at most 4 spaces"), so a term
/// with five or more spaces is rejected even when it holds five words.
const int _keytermMaxSpaces = 4;

/// Characters the provider rejects inside a keyterm (closed grammar of the
/// provider's validation, not a classification of the term's meaning).
const String _keytermForbiddenCharacters = r'<>{}[]\';

final RegExp _whitespace = RegExp(r'\s+');

/// Whether ElevenLabs accepts [term] as a keyterm: not empty, at most 50
/// characters and 5 words, none of `<>{}[]\`.
bool isValidElevenLabsKeyterm(String term) {
  if (term.trim().isEmpty) return false;
  if (term.runes.length > _keytermMaxCharacters) return false;
  if (term.trim().split(_whitespace).length > _keytermMaxWords) return false;
  if (' '.allMatches(term).length > _keytermMaxSpaces) return false;
  return !term.runes.any(
    (r) => _keytermForbiddenCharacters.contains(String.fromCharCode(r)),
  );
}

/// The keyterms of one request: the first [limit] terms of [terms], in order,
/// that ElevenLabs accepts. A term it would reject is left out, not altered;
/// the next one takes its place. Terms are sent
/// as given, so a term with surrounding spaces counts them.
List<String> buildElevenLabsKeyterms(
  Iterable<String> terms, {
  required int limit,
}) {
  final used = <String>[];
  for (final term in terms) {
    if (used.length >= limit) break;
    if (isValidElevenLabsKeyterm(term)) used.add(term);
  }
  return used;
}

/// ElevenLabs speech-to-text. Multipart upload of
/// raw PCM16 with the model, the optional language hints and the vocabulary as
/// keyterms; model, endpoint, languages, vocabulary limit and timeout come from
/// [settings]. 429 → Retry-After-aware wait, then the backoff ladder, then
/// [SttRateLimitedException]. Every other failure is an
/// [SttUnavailableException]; no message carries the key, a header or a term.
/// No Flutter import: the host bake-off runner uses this engine.
class ElevenLabsSttEngine implements CancellableSttEngine {
  ElevenLabsSttEngine({
    required this.settings,

    /// The key from `--dart-define=ELEVENLABS_API_KEY` (the app) or the
    /// environment (the host runner); never from configuration.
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

  final ElevenLabsSttSettings settings;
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
        'ELEVENLABS_API_KEY not set — pass --dart-define=ELEVENLABS_API_KEY=...',
        issue: SttConfigurationIssue.elevenLabsApiKey,
      );
    }
    final pcm = encodeRawPcm16(samples);
    final keyterms = buildElevenLabsKeyterms(
      _vocabulary.currentTerms(),
      limit: settings.vocabularyLimit,
    );
    final stopwatch = Stopwatch()..start();

    final Response<dynamic> response;
    try {
      response = await retryOnRateLimit(
        provider: 'elevenlabs',
        attempt: () => boundRequestTime(
          settings.requestTimeout,
          () => _post(pcm, keyterms, validity),
        ),
        ladder: _backoffLadder,
        retryAfterCap: _retryAfterCap,
        delay: _delay,
        validity: validity,
        onRateLimited: onRateLimited,
      );
    } on DioException catch (e) {
      // The status or the failure kind only: the exception's own message can
      // name the request.
      final status = e.response?.statusCode;
      throw SttUnavailableException(
        status == null
            ? 'elevenlabs error: ${e.type.name}'
            : 'elevenlabs error: HTTP $status',
      );
    }
    validity.check();
    final transcription = _readTranscription(response);
    return SttResult(
      text: transcription.text,
      engine: 'elevenlabs',
      latency: stopwatch.elapsed,
      language: transcription.language,
    );
  }

  Future<Response<dynamic>> _post(
    Uint8List pcm,
    List<String> keyterms,
    CommandValidity validity,
  ) {
    final languageCode = settings.languageCode;
    final form = FormData()
      ..files.add(
        MapEntry(
          'file',
          MultipartFile.fromBytes(pcm, filename: 'utterance.pcm'),
        ),
      )
      ..fields.addAll(<MapEntry<String, String>>[
        MapEntry('model_id', settings.model),
        const MapEntry('file_format', _fileFormat),
        const MapEntry('temperature', _temperature),
        const MapEntry('tag_audio_events', _tagAudioEvents),
        if (languageCode != null) MapEntry('language_code', languageCode),
        // Only together with a primary code: alone, the request fails (500).
        if (languageCode != null)
          for (final code in settings.secondaryLanguageCodes)
            MapEntry('secondary_language_codes', code),
        // One form field per term; a JSON-array string is rejected.
        for (final term in keyterms) MapEntry('keyterms', term),
      ]);
    return _dio.postUri(
      settings.endpoint,
      data: form,
      cancelToken: validity.requestToken,
      options: Options(headers: {'xi-api-key': _apiKey}),
    );
  }

  /// Reads the recognised text and the language looked up in the fixed table
  /// (ElevenLabs reports ISO-639-3 codes such as `eng`). A response without
  /// text fails; a response without a language, or with one outside the
  /// table, gives no language.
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
      final reported = data['language_code'];
      return (
        text: (data['text'] as String).trim(),
        language: reported is String
            ? UtteranceLanguage.fromReport(reported)
            : null,
      );
    }
    throw const SttUnavailableException('elevenlabs response without "text"');
  }
}
