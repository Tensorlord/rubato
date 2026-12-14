import 'speech_recognition_config.dart';
import 'stt_backends.dart';

/// Which STT backends this build offers and which one applies. The default and the order of the cloud providers come from
/// the validated configuration; the keys come from the build. A cloud backend
/// without a key in the build, or without a section in the configuration, is
/// not offered.
class SttBackendChoices {
  SttBackendChoices({
    required this.config,
    required Set<String> providersWithKey,
  }) : _providersWithKey = Set<String>.unmodifiable(providersWithKey);

  /// The choices of a build whose [apiKeys] hold the keys by provider id; an
  /// empty value means the define was not passed.
  factory SttBackendChoices.fromKeys({
    required SpeechRecognitionConfig config,
    required Map<String, String> apiKeys,
  }) => SttBackendChoices(
    config: config,
    providersWithKey: <String>{
      for (final entry in apiKeys.entries)
        if (entry.value.isNotEmpty) entry.key,
    },
  );

  final SpeechRecognitionConfig config;
  final Set<String> _providersWithKey;

  /// Whether the Settings list offers [backend]: the offline and system
  /// backends always, a cloud backend when its key is in the build and the
  /// configuration describes it.
  bool isOffered(SttBackend backend) {
    final providerId = backend.providerId;
    if (providerId == null) return true;
    return config.providers.containsKey(providerId) &&
        _providersWithKey.contains(providerId);
  }

  /// Cloud backends the configuration describes but the build has no key for:
  /// Settings shows each with the reason it is not offered.
  List<SttBackend> get withheldForMissingKey => <SttBackend>[
    for (final backend in SttBackend.values)
      if (backend.isCloud &&
          config.providers.containsKey(backend.providerId) &&
          !_providersWithKey.contains(backend.providerId))
        backend,
  ];

  /// The backend that applies when the user has chosen none: the configured
  /// default, or, when the build has no key for it, the first of the fallback
  /// order that does. When the build has no cloud key at all, the configured
  /// default stays and its engine reports the missing key.
  SttBackend get defaultBackend {
    for (final id in <String>[config.defaultBackend, ...config.fallbackOrder]) {
      final backend = SttBackend.forProvider(id);
      if (backend != null && isOffered(backend)) return backend;
    }
    return SttBackend.forProvider(config.defaultBackend)!;
  }

  /// The backend that applies for [chosen] (null when the user chose none): the
  /// choice when it is offered, otherwise [defaultBackend]. A choice whose key
  /// the build lost also lands on the default.
  SttBackend resolve(SttBackend? chosen) =>
      chosen != null && isOffered(chosen) ? chosen : defaultBackend;
}
