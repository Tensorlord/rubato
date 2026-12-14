import 'dart:convert';
import 'dart:typed_data';

// The validated speech recognition configuration, loaded from the versioned
// JSON asset. No value of a configured field
// has a default in code: a missing, mistyped or out-of-range value, an unknown
// backend id, an empty fallback order or a missing section is rejected before
// the voice pipeline starts. No Flutter import: the host bake-off runner
// validates its candidate files with this loader.

/// Asset path of the configuration file.
const String speechRecognitionAsset = 'assets/config/speech_recognition.json';

/// The `version` the loader accepts.
const int _supportedVersion = 1;

/// Provider id of Groq, the provider every configuration must describe: it is
/// the last stop of every fallback chain.
const String groqProviderId = 'groq';

/// Provider id of ElevenLabs; its section is optional.
const String elevenLabsProviderId = 'elevenlabs';

// Bounds of the values the owner may tune. They are algorithmic invariants of
// the pipeline, not settings.
const int _minVocabularyLimit = 1;
const int _maxVocabularyLimit = 1000;
const double _maxRequestTimeoutSeconds = 60;
const int _minRefreshHours = 1;
const int _maxRefreshHours = 24 * 30;

/// Whisper language codes are two or three lower-case letters (closed grammar).
final RegExp _languageCode = RegExp(r'^[a-z]{2,3}$');

/// A fault in the speech recognition configuration, found before the voice
/// pipeline starts. The message names the file and the key only.
class SpeechRecognitionConfigException implements Exception {
  const SpeechRecognitionConfigException(this.message);

  final String message;

  @override
  String toString() => 'SpeechRecognitionConfigException($message)';
}

/// The values every cloud provider section carries.
sealed class CloudSttSettings {
  const CloudSttSettings({
    required this.endpoint,
    required this.model,
    required this.vocabularyLimit,
    required this.requestTimeout,
  });

  /// The full URL of the transcription request.
  final Uri endpoint;
  final String model;

  /// The most terms of the vocabulary the provider receives.
  final int vocabularyLimit;

  /// Upper bound of one request; never block on a provider.
  final Duration requestTimeout;
}

/// `providers.groq`.
final class GroqSttSettings extends CloudSttSettings {
  const GroqSttSettings({
    required super.endpoint,
    required super.model,
    required super.vocabularyLimit,
    required super.requestTimeout,
    required this.language,
  });

  /// The single language sent with the request; null leaves the detection to
  /// the model.
  final String? language;
}

/// `providers.elevenlabs`.
final class ElevenLabsSttSettings extends CloudSttSettings {
  const ElevenLabsSttSettings({
    required super.endpoint,
    required super.model,
    required super.vocabularyLimit,
    required super.requestTimeout,
    required this.languageCode,
    required this.secondaryLanguageCodes,
  });

  /// The primary language hint; null leaves the detection to the model.
  final String? languageCode;

  /// Further languages the utterance may contain. Never sent without
  /// [languageCode]: ElevenLabs answers such a request with HTTP 500.
  final List<String> secondaryLanguageCodes;
}

/// The validated contents of `speech_recognition.json`.
class SpeechRecognitionConfig {
  const SpeechRecognitionConfig({
    required this.defaultBackend,
    required this.fallbackOrder,
    required this.vocabularyRefreshInterval,
    required this.providers,
  });

  /// The provider selected when the user has not chosen one.
  final String defaultBackend;

  /// The providers tried, in this order, after the selected one failed (the
  /// selected provider is skipped). Never empty.
  final List<String> fallbackOrder;

  /// How often the vocabulary is rebuilt from the library.
  final Duration vocabularyRefreshInterval;

  /// One section per provider, keyed by provider id.
  final Map<String, CloudSttSettings> providers;

  /// The Groq section; [groqProviderId] is required by the loader.
  GroqSttSettings get groq => providers[groqProviderId]! as GroqSttSettings;

  /// The ElevenLabs section; null when the file has none.
  ElevenLabsSttSettings? get elevenLabs =>
      providers[elevenLabsProviderId] as ElevenLabsSttSettings?;

  /// Reads and parses the asset. Throws [SpeechRecognitionConfigException]
  /// when it cannot be read or is invalid.
  static Future<SpeechRecognitionConfig> load(
    Future<Uint8List> Function(String asset) loadBytes,
  ) async {
    final Uint8List bytes;
    try {
      bytes = await loadBytes(speechRecognitionAsset);
    } on Object {
      throw const SpeechRecognitionConfigException(
        'speech_recognition.json: cannot be read',
      );
    }
    final String text;
    try {
      text = utf8.decode(bytes);
    } on FormatException {
      throw const SpeechRecognitionConfigException(
        'speech_recognition.json: not valid UTF-8',
      );
    }
    return SpeechRecognitionConfig.parse(text);
  }

  /// Parses and validates the configuration text.
  factory SpeechRecognitionConfig.parse(String text) {
    const file = 'speech_recognition.json';
    final Object? decoded;
    try {
      decoded = jsonDecode(text);
    } on FormatException {
      throw const SpeechRecognitionConfigException('$file: not valid JSON');
    }
    final root = _object(decoded, file);
    _exactKeys(root, const <String>{
      'version',
      'default_backend',
      'fallback_order',
      'vocabulary_refresh_interval_h',
      'providers',
    }, file);
    if (root['version'] != _supportedVersion) {
      throw const SpeechRecognitionConfigException(
        '$file: unsupported version',
      );
    }

    final sections = _object(root['providers'], 'providers');
    final providers = <String, CloudSttSettings>{};
    for (final entry in sections.entries) {
      final parse = _sectionParsers[entry.key];
      if (parse == null) {
        throw SpeechRecognitionConfigException(
          'providers.${entry.key}: unknown backend id',
        );
      }
      providers[entry.key] = parse(entry.value, 'providers.${entry.key}');
    }
    if (!providers.containsKey(groqProviderId)) {
      throw const SpeechRecognitionConfigException(
        'providers.$groqProviderId: missing',
      );
    }

    final defaultBackend = _backendId(
      root['default_backend'],
      'default_backend',
      providers,
    );
    final order = root['fallback_order'];
    if (order is! List<Object?> || order.isEmpty) {
      throw const SpeechRecognitionConfigException(
        'fallback_order: must be a non-empty list',
      );
    }
    final fallbackOrder = <String>[
      for (var i = 0; i < order.length; i++)
        _backendId(order[i], 'fallback_order[$i]', providers),
    ];
    if (fallbackOrder.toSet().length != fallbackOrder.length) {
      throw const SpeechRecognitionConfigException(
        'fallback_order: repeated backend id',
      );
    }

    return SpeechRecognitionConfig(
      defaultBackend: defaultBackend,
      fallbackOrder: List<String>.unmodifiable(fallbackOrder),
      vocabularyRefreshInterval: Duration(
        hours: _integer(
          root['vocabulary_refresh_interval_h'],
          'vocabulary_refresh_interval_h',
          _minRefreshHours,
          _maxRefreshHours,
        ),
      ),
      providers: Map<String, CloudSttSettings>.unmodifiable(providers),
    );
  }
}

/// The section parser of each provider id the loader knows. A provider engine
/// adds its entry together with its section.
final Map<String, CloudSttSettings Function(Object?, String)> _sectionParsers =
    <String, CloudSttSettings Function(Object?, String)>{
      groqProviderId: _parseGroq,
      elevenLabsProviderId: _parseElevenLabs,
    };

GroqSttSettings _parseGroq(Object? json, String where) {
  final section = _object(json, where);
  _exactKeys(section, const <String>{
    'endpoint',
    'model',
    'language',
    'vocabulary_limit',
    'request_timeout_s',
  }, where);
  final language = section['language'];
  if (language != null &&
      (language is! String || !_languageCode.hasMatch(language))) {
    throw SpeechRecognitionConfigException(
      '$where.language: must be null or a language code such as pl',
    );
  }
  return GroqSttSettings(
    endpoint: _url(section['endpoint'], '$where.endpoint'),
    model: _string(section['model'], '$where.model'),
    language: language as String?,
    vocabularyLimit: _integer(
      section['vocabulary_limit'],
      '$where.vocabulary_limit',
      _minVocabularyLimit,
      _maxVocabularyLimit,
    ),
    requestTimeout: _timeout(
      section['request_timeout_s'],
      '$where.request_timeout_s',
    ),
  );
}

ElevenLabsSttSettings _parseElevenLabs(Object? json, String where) {
  final section = _object(json, where);
  _exactKeys(section, const <String>{
    'endpoint',
    'model',
    'language_code',
    'secondary_language_codes',
    'vocabulary_limit',
    'request_timeout_s',
  }, where);
  final languageCode = section['language_code'];
  if (languageCode != null &&
      (languageCode is! String || !_languageCode.hasMatch(languageCode))) {
    throw SpeechRecognitionConfigException(
      '$where.language_code: must be null or a language code such as pl',
    );
  }
  final secondary = section['secondary_language_codes'];
  if (secondary is! List<Object?> ||
      secondary.any((c) => c is! String || !_languageCode.hasMatch(c))) {
    throw SpeechRecognitionConfigException(
      '$where.secondary_language_codes: must be a list of language codes',
    );
  }
  if (secondary.isNotEmpty && languageCode == null) {
    throw SpeechRecognitionConfigException(
      '$where.secondary_language_codes: needs language_code',
    );
  }
  return ElevenLabsSttSettings(
    endpoint: _url(section['endpoint'], '$where.endpoint'),
    model: _string(section['model'], '$where.model'),
    languageCode: languageCode as String?,
    secondaryLanguageCodes: List<String>.unmodifiable(secondary.cast<String>()),
    vocabularyLimit: _integer(
      section['vocabulary_limit'],
      '$where.vocabulary_limit',
      _minVocabularyLimit,
      _maxVocabularyLimit,
    ),
    requestTimeout: _timeout(
      section['request_timeout_s'],
      '$where.request_timeout_s',
    ),
  );
}

String _backendId(
  Object? json,
  String where,
  Map<String, CloudSttSettings> providers,
) {
  final id = _string(json, where);
  if (!_sectionParsers.containsKey(id)) {
    throw SpeechRecognitionConfigException('$where: unknown backend id');
  }
  if (!providers.containsKey(id)) {
    throw SpeechRecognitionConfigException(
      '$where: has no section in providers',
    );
  }
  return id;
}

Map<String, Object?> _object(Object? json, String where) {
  if (json is! Map<String, Object?>) {
    throw SpeechRecognitionConfigException('$where: must be an object');
  }
  return json;
}

void _exactKeys(Map<String, Object?> json, Set<String> keys, String where) {
  for (final key in keys) {
    if (!json.containsKey(key)) {
      throw SpeechRecognitionConfigException('$where: missing $key');
    }
  }
  for (final key in json.keys) {
    if (!keys.contains(key)) {
      throw SpeechRecognitionConfigException('$where: unknown key $key');
    }
  }
}

String _string(Object? json, String where) {
  if (json is! String || json.trim().isEmpty) {
    throw SpeechRecognitionConfigException(
      '$where: must be a non-empty string',
    );
  }
  return json;
}

Uri _url(Object? json, String where) {
  final uri = Uri.tryParse(_string(json, where));
  if (uri == null ||
      uri.host.isEmpty ||
      (uri.scheme != 'https' && uri.scheme != 'http')) {
    throw SpeechRecognitionConfigException('$where: not an http(s) URL');
  }
  return uri;
}

int _integer(Object? json, String where, int min, int max) {
  if (json is! int || json < min || json > max) {
    throw SpeechRecognitionConfigException(
      '$where: must be an integer from $min to $max',
    );
  }
  return json;
}

Duration _timeout(Object? json, String where) {
  if (json is! num || json <= 0 || json > _maxRequestTimeoutSeconds) {
    throw SpeechRecognitionConfigException(
      '$where: must be a number of seconds above 0 and at most '
      '$_maxRequestTimeoutSeconds',
    );
  }
  return Duration(
    microseconds: (json * Duration.microsecondsPerSecond).round(),
  );
}
