import 'dart:convert';

import 'package:flutter/services.dart';

import 'agent_protocol.dart';
import 'utterance_language.dart';

export 'utterance_language.dart';

/// The prompt texts of the agent. The texts
/// are files under [promptAssetDirectory]; `voice_agent.json` selects the
/// manual components of each case. Both manuals and every template are read and
/// validated before the voice pipeline starts.

/// Reads the bytes of one bundled asset. Tests supply their own.
typedef AssetBytesLoader = Future<Uint8List> Function(String asset);

/// The asset loader of the app: reads the bytes from the bundled assets.
Future<Uint8List> bundledAssetBytes(String asset) async {
  final data = await rootBundle.load(asset);
  return data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
}

/// A fault in the configuration or the prompt assets, found before the voice
/// pipeline starts.
class AgentAssetsException implements Exception {
  const AgentAssetsException(this.message);

  final String message;

  @override
  String toString() => 'AgentAssetsException($message)';
}

/// Directory of the prompt texts and of the tool descriptions.
const String promptAssetDirectory = 'assets/prompts/voice_agent/';

const String _hostContextTemplate = 'host_context.txt';
const String _requestTemplate = 'request.txt';
const String _requestWithoutLanguageTemplate = 'request_unknown_language.txt';

const String _toolResultsComponent = 'tool_results.txt';
const List<String> _replyPhaseComponents = <String>[
  'reply_phase.txt',
  'reply_phase_language_given.txt',
];
const List<String> _languageGivenComponents = <String>[
  'examples_language_given.txt',
  'reply_phase_language_given.txt',
];
const List<String> _sharedComponents = <String>[
  'run_phases.txt',
  _toolResultsComponent,
  'decisions.txt',
];
const List<String> _languageUnknownComponents = <String>[
  ..._sharedComponents,
  'examples.txt',
  'reply_phase.txt',
];
const List<String> _languageKnownComponents = <String>[
  ..._languageUnknownComponents,
  ..._languageGivenComponents,
];

/// Placeholders each template must hold, and nothing else.
const Map<String, Set<String>> _templatePlaceholders = <String, Set<String>>{
  _hostContextTemplate: <String>{'now_playing', 'device', 'library_hints'},
  _requestTemplate: <String>{'utterance', 'language'},
  _requestWithoutLanguageTemplate: <String>{'utterance'},
};

/// Which manual a run uses. Decided once per run, only by whether the host
/// knows the language of the utterance.
enum PromptCase {
  languageKnown('language_known'),
  languageUnknown('language_unknown');

  const PromptCase(this.configurationKey);

  final String configurationKey;
}

/// The ordered manual files of both cases (`prompt.components`).
class PromptSelection {
  const PromptSelection._(this.components);

  final Map<PromptCase, List<String>> components;

  /// Validates the shape and the names; the files are read by
  /// [AgentPrompts.load]. Rejects an absent or extra case, a list that is not
  /// strings, a repeated file, an unknown component, a language-given file in
  /// the unknown case and a list without `tool_results.txt` or without
  /// exactly one reply-phase file.
  factory PromptSelection.parse(Object? json) {
    if (json is! Map<String, Object?> ||
        json.length != PromptCase.values.length ||
        !PromptCase.values.every((c) => json.containsKey(c.configurationKey))) {
      throw const AgentAssetsException(
        'prompt.components must hold exactly language_known and '
        'language_unknown',
      );
    }
    final parsed = <PromptCase, List<String>>{};
    for (final promptCase in PromptCase.values) {
      final key = promptCase.configurationKey;
      final names = json[key];
      if (names is! List<Object?> || !names.every((n) => n is String)) {
        throw AgentAssetsException('prompt.components.$key: not a file list');
      }
      final list = names.cast<String>();
      if (list.toSet().length != list.length) {
        throw AgentAssetsException('prompt.components.$key: repeated file');
      }
      final allowed = promptCase == PromptCase.languageKnown
          ? _languageKnownComponents
          : _languageUnknownComponents;
      for (final name in list) {
        if (!allowed.contains(name)) {
          throw AgentAssetsException(
            'prompt.components.$key: component $name is not allowed',
          );
        }
      }
      if (!list.contains(_toolResultsComponent)) {
        throw AgentAssetsException(
          'prompt.components.$key: $_toolResultsComponent is required',
        );
      }
      if (list.where(_replyPhaseComponents.contains).length != 1) {
        throw AgentAssetsException(
          'prompt.components.$key: exactly one reply-phase file is required',
        );
      }
      parsed[promptCase] = List<String>.unmodifiable(list);
    }
    return PromptSelection._(Map<PromptCase, List<String>>.unmodifiable(parsed));
  }
}

/// Spotify context the host puts in the host-data message. Untrusted text.
class HostContext {
  const HostContext({
    required this.nowPlaying,
    required this.device,
    required this.libraryHints,
  });

  final String nowPlaying;
  final String device;
  final String libraryHints;
}

/// The three texts of a run that depend on the prompt case, fixed for every
/// request of the run, the final one included.
class RunPrompt {
  const RunPrompt({
    required this.promptCase,
    required this.systemText,
    required this.hostData,
    required this.requestText,
  });

  final PromptCase promptCase;
  final String systemText;
  final String hostData;
  final String requestText;
}

/// Replaces `{name}` placeholders in one pass: a value is never scanned again,
/// so text inside a value cannot become a placeholder.
String _render(String template, Map<String, String> values) {
  final out = StringBuffer();
  var i = 0;
  while (i < template.length) {
    final open = template.indexOf('{', i);
    if (open < 0) break;
    final close = template.indexOf('}', open + 1);
    if (close < 0) break;
    final name = template.substring(open + 1, close);
    final value = values[name];
    if (value == null) {
      out.write(template.substring(i, open + 1));
      i = open + 1;
      continue;
    }
    out
      ..write(template.substring(i, open))
      ..write(value);
    i = close + 1;
  }
  out.write(template.substring(i));
  return out.toString();
}

/// The `{name}` placeholders of a template, found by scanning for a brace pair
/// that holds only word characters.
Set<String> _placeholders(String template) {
  final found = <String>{};
  var i = 0;
  while (true) {
    final open = template.indexOf('{', i);
    if (open < 0) return found;
    final close = template.indexOf('}', open + 1);
    if (close < 0) return found;
    final name = template.substring(open + 1, close);
    if (name.isNotEmpty && name.codeUnits.every(_isWordUnit)) found.add(name);
    i = open + 1;
  }
}

bool _isWordUnit(int unit) =>
    (unit >= 0x30 && unit <= 0x39) ||
    (unit >= 0x41 && unit <= 0x5A) ||
    (unit >= 0x61 && unit <= 0x7A) ||
    unit == 0x5F;

/// Decodes one asset as strict UTF-8 and applies the checks that every prompt
/// text must pass: non-empty and free of control-token text.
String _readText(Uint8List bytes, String name) {
  final String text;
  try {
    text = utf8.decode(bytes);
  } on FormatException {
    throw AgentAssetsException('$name: not valid UTF-8');
  }
  final normalised = text.replaceAll('\r\n', '\n').trim();
  if (normalised.isEmpty) throw AgentAssetsException('$name: empty');
  if (containsControlTokenText(normalised)) {
    throw AgentAssetsException('$name: control-token text');
  }
  return normalised;
}

/// Loaded and validated prompt texts of both manuals, with the request
/// builder that picks the manual and the request template of a run.
class AgentPrompts {
  AgentPrompts._(this._manuals, this._hostContext, this._request,
      this._requestWithoutLanguage);

  final Map<PromptCase, String> _manuals;
  final String _hostContext;
  final String _request;
  final String _requestWithoutLanguage;

  /// Reads every file that either component list or a template references,
  /// each once, and rejects a missing, empty or non-UTF-8 file, control-token
  /// text and a template whose placeholders differ from its known set.
  static Future<AgentPrompts> load(
    PromptSelection selection,
    AssetBytesLoader loadBytes,
  ) async {
    final names = <String>{
      for (final list in selection.components.values) ...list,
      ..._templatePlaceholders.keys,
    }.toList()
      ..sort();
    final texts = <String, String>{};
    for (final name in names) {
      final Uint8List bytes;
      try {
        bytes = await loadBytes('$promptAssetDirectory$name');
      } on Object {
        throw AgentAssetsException('$name: cannot be read');
      }
      texts[name] = _readText(bytes, name);
    }
    for (final entry in _templatePlaceholders.entries) {
      if (!_setEquals(_placeholders(texts[entry.key]!), entry.value)) {
        throw AgentAssetsException(
          '${entry.key}: placeholders differ from the known set',
        );
      }
    }
    return AgentPrompts._(
      <PromptCase, String>{
        for (final entry in selection.components.entries)
          entry.key: entry.value.map((n) => texts[n]!).join('\n\n'),
      },
      texts[_hostContextTemplate]!,
      texts[_requestTemplate]!,
      texts[_requestWithoutLanguageTemplate]!,
    );
  }

  /// Builds the texts of one run. With a [language] the run uses the short
  /// manual and the request template that carries the language field; without
  /// one, the longer manual and the template without the field. The short
  /// manual is never paired with the template without the field.
  RunPrompt begin({
    required String utterance,
    required HostContext context,
    UtteranceLanguage? language,
  }) {
    final promptCase = language == null
        ? PromptCase.languageUnknown
        : PromptCase.languageKnown;
    return RunPrompt(
      promptCase: promptCase,
      systemText: _manuals[promptCase]!,
      hostData: _render(_hostContext, <String, String>{
        'now_playing': context.nowPlaying,
        'device': context.device,
        'library_hints': context.libraryHints,
      }),
      requestText: language == null
          ? _render(_requestWithoutLanguage, <String, String>{
              'utterance': utterance,
            })
          : _render(_request, <String, String>{
              'utterance': utterance,
              'language': language.name,
            }),
    );
  }
}

bool _setEquals(Set<String> a, Set<String> b) =>
    a.length == b.length && a.containsAll(b);

const String _toolDescriptionsFile = 'tool_descriptions.json';
const int _toolDescriptionsVersion = 1;

/// The model-facing text of one tool and of its parameters.
class ToolDescription {
  const ToolDescription(this.description, this.parameters);

  final String description;
  final Map<String, String> parameters;
}

/// `tool_descriptions.json`: the descriptions of every tool and parameter.
/// The schemas stay code; the loader rejects a file whose tool or
/// parameter names differ from the schemas it is checked against.
class ToolDescriptions {
  const ToolDescriptions(this.byTool);

  final Map<String, ToolDescription> byTool;

  static Future<ToolDescriptions> load(
    AssetBytesLoader loadBytes,
    List<ToolSchema> schemas,
  ) async {
    final Uint8List bytes;
    try {
      bytes = await loadBytes('$promptAssetDirectory$_toolDescriptionsFile');
    } on Object {
      throw const AgentAssetsException('$_toolDescriptionsFile: cannot be read');
    }
    final String text;
    try {
      text = utf8.decode(bytes);
    } on FormatException {
      throw const AgentAssetsException(
        '$_toolDescriptionsFile: not valid UTF-8',
      );
    }
    return parse(text, schemas);
  }

  static ToolDescriptions parse(String text, List<ToolSchema> schemas) {
    const where = _toolDescriptionsFile;
    final Object? decoded;
    try {
      decoded = jsonDecode(text);
    } on FormatException {
      throw const AgentAssetsException('$where: not valid JSON');
    }
    if (decoded is! Map<String, Object?> ||
        decoded.length != 2 ||
        decoded['version'] != _toolDescriptionsVersion ||
        decoded['tools'] is! Map<String, Object?>) {
      throw const AgentAssetsException(
        '$where: must hold version $_toolDescriptionsVersion and tools',
      );
    }
    final tools = decoded['tools']! as Map<String, Object?>;
    final expected = <String>{for (final s in schemas) s.name};
    if (!_setEquals(tools.keys.toSet(), expected)) {
      throw const AgentAssetsException('$where: tool names differ from the registry');
    }
    final byTool = <String, ToolDescription>{};
    for (final schema in schemas) {
      final entry = tools[schema.name];
      if (entry is! Map<String, Object?> ||
          entry.length != 2 ||
          entry['parameters'] is! Map<String, Object?>) {
        throw AgentAssetsException(
          '$where: ${schema.name} must hold description and parameters',
        );
      }
      final parameters = entry['parameters']! as Map<String, Object?>;
      if (!_setEquals(
        parameters.keys.toSet(),
        <String>{for (final p in schema.parameters) p.name},
      )) {
        throw AgentAssetsException(
          '$where: ${schema.name} parameter names differ from the registry',
        );
      }
      byTool[schema.name] = ToolDescription(
        _describe(entry['description'], '${schema.name}.description'),
        <String, String>{
          for (final p in parameters.entries)
            p.key: _describe(p.value, '${schema.name}.${p.key}'),
        },
      );
    }
    return ToolDescriptions(Map<String, ToolDescription>.unmodifiable(byTool));
  }

  static String _describe(Object? value, String where) {
    if (value is! String || value.trim().isEmpty) {
      throw AgentAssetsException('$_toolDescriptionsFile: $where is empty');
    }
    if (containsControlTokenText(value)) {
      throw AgentAssetsException(
        '$_toolDescriptionsFile: $where holds control-token text',
      );
    }
    return value;
  }
}
