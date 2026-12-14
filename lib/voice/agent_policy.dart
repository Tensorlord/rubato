import 'dart:convert';
import 'dart:typed_data';

import 'agent_prompts.dart';
import 'agent_protocol.dart';
import 'model_provider.dart';

/// The validated policy of the agent loop, loaded from the versioned JSON
/// asset. No value has a default in code: a missing, mistyped
/// or out-of-range value, a `default_provider` without a section and an
/// invalid section of any provider are rejected before the voice pipeline
/// starts.

/// Asset path of the policy file.
const String agentPolicyAsset = 'assets/config/voice_agent.json';

/// The `version` the loader accepts.
const int _supportedVersion = 1;

// Bounds of the values the owner may tune. They are algorithmic invariants of
// the loop, not settings.
const int _maxRoundLimit = 8;
const int _maxAskUserLimit = 4;
const int _maxRetriesLimit = 2;
const int _minRunTokens = 1000;
const int _maxRunTokens = 200000;
const int _maxOutputTokens = 16384;
const double _maxTemperature = 2;
const double _maxSeconds = 120;
const double _maxNoSpeechSeconds = 30;
const double _maxAnswerSeconds = 60;
const double _maxSpeechGuardSeconds = 5;
const int _minAnswerChars = 20;
const int _maxAnswerChars = 2000;

/// Output cap and reasoning effort for one kind of request.
class RequestBudget {
  const RequestBudget({
    required this.reasoningEffort,
    required this.maxOutputTokens,
  });

  final String reasoningEffort;
  final int maxOutputTokens;
}

/// One `providers.<id>` section.
class ProviderPolicy {
  const ProviderPolicy({
    required this.id,
    required this.baseUrl,
    required this.model,
    required this.requestTimeout,
    required this.runDeadline,
    required this.temperature,
    required this.toolRound,
    required this.finalReply,
  });

  final String id;
  final Uri baseUrl;
  final String model;
  final Duration requestTimeout;
  final Duration runDeadline;

  /// Null means the parameter is not sent.
  final double? temperature;
  final RequestBudget toolRound;
  final RequestBudget finalReply;
}

/// The `dialogue` section: the limits of a spoken clarification.
class DialoguePolicy {
  const DialoguePolicy({
    required this.noSpeechTimeout,
    required this.maxAnswer,
    required this.maxAnswerChars,
    required this.speechGuardInterval,
  });

  /// How long the microphone stays open for the first speech of the answer.
  final Duration noSpeechTimeout;

  /// The longest recorded answer; the capture ends there.
  final Duration maxAnswer;

  /// The longest answer text handed to the agent; a longer one is cut.
  final int maxAnswerChars;

  /// Pause between the end (or cancellation) of the spoken question and the
  /// microphone opening, so the app never captures its own speech.
  final Duration speechGuardInterval;
}

/// The shared values and every provider section.
class AgentPolicy {
  const AgentPolicy({
    required this.defaultProvider,
    required this.roundLimit,
    required this.askUserLimit,
    required this.maxRunTokens,
    required this.maxRetries,
    required this.prompt,
    required this.resultFormat,
    required this.dialogue,
    required this.providers,
  });

  final String defaultProvider;
  final int roundLimit;
  final int askUserLimit;
  final int maxRunTokens;
  final int maxRetries;
  final PromptSelection prompt;
  final ResultFormat resultFormat;
  final DialoguePolicy dialogue;
  final Map<String, ProviderPolicy> providers;

  /// The ids of the provider sections, for the settings code that validates
  /// the stored preference.
  List<String> get providerIds => List<String>.unmodifiable(providers.keys);

  /// Parses and validates the policy text against the descriptors of the
  /// adapters that exist. Every section in the file must have a descriptor and
  /// is validated, whichever provider is selected later.
  factory AgentPolicy.parse(
    String text,
    Iterable<ProviderDescriptor> descriptors,
  ) {
    final Object? decoded;
    try {
      decoded = jsonDecode(text);
    } on FormatException {
      throw const AgentAssetsException('voice_agent.json: not valid JSON');
    }
    final root = _object(decoded, 'voice_agent.json');
    _exactKeys(root, const <String>{
      'version',
      'default_provider',
      'round_limit',
      'ask_user_limit',
      'max_run_tokens',
      'retry',
      'prompt',
      'dialogue',
      'providers',
    }, 'voice_agent.json');
    if (root['version'] != _supportedVersion) {
      throw const AgentAssetsException('voice_agent.json: unsupported version');
    }
    final retry = _object(root['retry'], 'retry');
    _exactKeys(retry, const <String>{'max_retries'}, 'retry');
    final promptJson = _object(root['prompt'], 'prompt');
    _exactKeys(promptJson, const <String>{
      'components',
      'result_format',
    }, 'prompt');
    final resultFormatName = _string(promptJson['result_format'], 'prompt.result_format');
    final resultFormat = ResultFormat.values
        .where((f) => f.name == resultFormatName)
        .firstOrNull;
    if (resultFormat == null) {
      throw const AgentAssetsException(
        'prompt.result_format: must be json or line',
      );
    }

    final byId = <String, ProviderDescriptor>{
      for (final descriptor in descriptors) descriptor.id: descriptor,
    };
    final sections = _object(root['providers'], 'providers');
    if (sections.isEmpty) {
      throw const AgentAssetsException('providers: no provider section');
    }
    final providers = <String, ProviderPolicy>{};
    for (final entry in sections.entries) {
      final descriptor = byId[entry.key];
      if (descriptor == null) {
        throw AgentAssetsException(
          'providers.${entry.key}: no adapter accepts this section',
        );
      }
      providers[entry.key] = _parseProvider(entry.value, descriptor);
    }
    final defaultProvider = _string(
      root['default_provider'],
      'default_provider',
    );
    if (!providers.containsKey(defaultProvider)) {
      throw const AgentAssetsException(
        'default_provider: has no section in providers',
      );
    }

    return AgentPolicy(
      defaultProvider: defaultProvider,
      roundLimit: _integer(root['round_limit'], 'round_limit', 1, _maxRoundLimit),
      askUserLimit: _integer(
        root['ask_user_limit'],
        'ask_user_limit',
        0,
        _maxAskUserLimit,
      ),
      maxRunTokens: _integer(
        root['max_run_tokens'],
        'max_run_tokens',
        _minRunTokens,
        _maxRunTokens,
      ),
      maxRetries: _integer(
        retry['max_retries'],
        'retry.max_retries',
        0,
        _maxRetriesLimit,
      ),
      prompt: PromptSelection.parse(promptJson['components']),
      resultFormat: resultFormat,
      dialogue: _parseDialogue(root['dialogue']),
      providers: Map<String, ProviderPolicy>.unmodifiable(providers),
    );
  }
}

DialoguePolicy _parseDialogue(Object? json) {
  const where = 'dialogue';
  final section = _object(json, where);
  _exactKeys(section, const <String>{
    'no_speech_timeout_s',
    'max_answer_s',
    'max_answer_chars',
    'speech_guard_interval_s',
  }, where);
  return DialoguePolicy(
    noSpeechTimeout: _durationBetween(
      section['no_speech_timeout_s'],
      '$where.no_speech_timeout_s',
      1,
      _maxNoSpeechSeconds,
    ),
    maxAnswer: _durationBetween(
      section['max_answer_s'],
      '$where.max_answer_s',
      1,
      _maxAnswerSeconds,
    ),
    maxAnswerChars: _integer(
      section['max_answer_chars'],
      '$where.max_answer_chars',
      _minAnswerChars,
      _maxAnswerChars,
    ),
    speechGuardInterval: _durationBetween(
      section['speech_guard_interval_s'],
      '$where.speech_guard_interval_s',
      0,
      _maxSpeechGuardSeconds,
    ),
  );
}

ProviderPolicy _parseProvider(Object? json, ProviderDescriptor descriptor) {
  final where = 'providers.${descriptor.id}';
  final section = _object(json, where);
  _exactKeys(section, const <String>{
    'base_url',
    'model',
    'request_timeout_s',
    'run_deadline_s',
    'temperature',
    'tool_round',
    'final_reply',
  }, where);

  final baseUrl = Uri.tryParse(_string(section['base_url'], '$where.base_url'));
  if (baseUrl == null ||
      baseUrl.host.isEmpty ||
      (baseUrl.scheme != 'https' && baseUrl.scheme != 'http')) {
    throw AgentAssetsException('$where.base_url: not an http(s) URL');
  }

  final Object? temperatureJson = section['temperature'];
  double? temperature;
  if (temperatureJson != null) {
    if (descriptor.temperatureMustBeNull) {
      throw AgentAssetsException(
        '$where.temperature: this provider rejects a temperature',
      );
    }
    temperature = _number(
      temperatureJson,
      '$where.temperature',
      0,
      _maxTemperature,
    );
  }

  return ProviderPolicy(
    id: descriptor.id,
    baseUrl: baseUrl,
    model: _string(section['model'], '$where.model'),
    requestTimeout: _seconds(section['request_timeout_s'], '$where.request_timeout_s'),
    runDeadline: _seconds(section['run_deadline_s'], '$where.run_deadline_s'),
    temperature: temperature,
    toolRound: _parseBudget(section['tool_round'], '$where.tool_round', descriptor),
    finalReply: _parseBudget(
      section['final_reply'],
      '$where.final_reply',
      descriptor,
    ),
  );
}

RequestBudget _parseBudget(
  Object? json,
  String where,
  ProviderDescriptor descriptor,
) {
  final section = _object(json, where);
  _exactKeys(section, const <String>{
    'reasoning_effort',
    'max_output_tokens',
  }, where);
  final effort = _string(section['reasoning_effort'], '$where.reasoning_effort');
  if (!descriptor.acceptedEfforts.contains(effort)) {
    throw AgentAssetsException(
      '$where.reasoning_effort: the provider does not accept this effort',
    );
  }
  return RequestBudget(
    reasoningEffort: effort,
    maxOutputTokens: _integer(
      section['max_output_tokens'],
      '$where.max_output_tokens',
      descriptor.minOutputTokens,
      _maxOutputTokens,
    ),
  );
}

Map<String, Object?> _object(Object? json, String where) {
  if (json is! Map<String, Object?>) {
    throw AgentAssetsException('$where: must be an object');
  }
  return json;
}

void _exactKeys(Map<String, Object?> json, Set<String> keys, String where) {
  for (final key in keys) {
    if (!json.containsKey(key)) {
      throw AgentAssetsException('$where: missing $key');
    }
  }
  for (final key in json.keys) {
    if (!keys.contains(key)) {
      throw AgentAssetsException('$where: unknown key $key');
    }
  }
}

String _string(Object? json, String where) {
  if (json is! String || json.trim().isEmpty) {
    throw AgentAssetsException('$where: must be a non-empty string');
  }
  return json;
}

int _integer(Object? json, String where, int min, int max) {
  if (json is! int || json < min || json > max) {
    throw AgentAssetsException('$where: must be an integer from $min to $max');
  }
  return json;
}

double _number(Object? json, String where, double min, double max) {
  if (json is! num || json < min || json > max) {
    throw AgentAssetsException('$where: must be a number from $min to $max');
  }
  return json.toDouble();
}

Duration _durationBetween(Object? json, String where, double min, double max) {
  final seconds = _number(json, where, min, max);
  return Duration(microseconds: (seconds * Duration.microsecondsPerSecond).round());
}

Duration _seconds(Object? json, String where) {
  if (json is! num || json <= 0 || json > _maxSeconds) {
    throw AgentAssetsException(
      '$where: must be a number of seconds above 0 and at most $_maxSeconds',
    );
  }
  return Duration(microseconds: (json * Duration.microsecondsPerSecond).round());
}

/// Everything the voice pipeline needs from the assets, validated together.
class AgentAssets {
  const AgentAssets({
    required this.policy,
    required this.prompts,
    required this.toolDescriptions,
  });

  final AgentPolicy policy;
  final AgentPrompts prompts;
  final ToolDescriptions toolDescriptions;

  /// Loads the policy, both prompt manuals with their templates and the tool
  /// descriptions. Throws [AgentAssetsException] on the first fault.
  static Future<AgentAssets> load(
    AssetBytesLoader loadBytes,
    Iterable<ProviderDescriptor> descriptors,
    List<ToolSchema> toolSchemas,
  ) async {
    final Uint8List policyBytes;
    try {
      policyBytes = await loadBytes(agentPolicyAsset);
    } on Object {
      throw const AgentAssetsException('voice_agent.json: cannot be read');
    }
    final String policyText;
    try {
      policyText = utf8.decode(policyBytes);
    } on FormatException {
      throw const AgentAssetsException('voice_agent.json: not valid UTF-8');
    }
    final policy = AgentPolicy.parse(policyText, descriptors);
    final prompts = await AgentPrompts.load(policy.prompt, loadBytes);
    final descriptions = await ToolDescriptions.load(loadBytes, toolSchemas);
    return AgentAssets(
      policy: policy,
      prompts: prompts,
      toolDescriptions: descriptions,
    );
  }
}
