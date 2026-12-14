import 'dart:convert';

/// Shapes and checks of the agent loop that do not depend on a model provider:
/// tool schemas and definitions, typed tool outcomes, the fault vocabulary,
/// call and reply validation and the model-facing rendering of a result.

// ---- faults ---------------------------------------------------------------

/// Typed class of every response that carries no usable single declared call
/// (tool round) or no usable reply text (final request), and of every failure
/// of the request itself. The class, never the model text, is logged and shown.
enum FaultClass {
  // Model faults: one same-request retry, then the run ends visibly.
  proseWithoutCall(retryable: true),
  textWithoutCall(retryable: true),
  multipleCalls(retryable: true),
  schemaInvalid(retryable: true),
  duplicateCallId(retryable: true),
  toolCallInFinal(retryable: true),
  invalidReply(retryable: true),
  emptyResponse(retryable: true),
  truncated(retryable: true),
  // Forms of the chat-completions adapter that map onto the model faults.
  leakedChannelName(retryable: true),
  undeclaredName(retryable: true),
  argsJsonInvalid(retryable: true),
  outputParseFailed(retryable: true),
  // Transport faults: one same-request retry.
  serverError(retryable: true),
  networkError(retryable: true),
  // Never retried, never waited for.
  rateLimited(retryable: false),
  auth(retryable: false),
  badRequest(retryable: false),

  /// The provider in effect has no key in the build or its configuration is
  /// unusable: the run ends before the first request.
  configuration(retryable: false);

  const FaultClass({required this.retryable});

  final bool retryable;
}

/// Variants of [FaultClass.rateLimited]. Only the variant and the advised
/// wait are kept; the provider's message (it can carry an organisation ID) is
/// never stored.
enum RateLimitVariant { rpm, tpm, rpd, tpd, slowDown, billing, unspecified }

// ---- tool schemas and definitions ----------------------------------------

/// One string parameter of a tool. Every declared parameter is required, which
/// is what strict tool schemas ask for.
class ToolParameter {
  const ToolParameter(
    this.name, {
    this.minLength,
    this.maxLength,
    this.allowedValues,
  });

  final String name;
  final int? minLength;
  final int? maxLength;
  final List<String>? allowedValues;

  bool accepts(Object? value) {
    if (value is! String) return false;
    final length = value.runes.length;
    if (minLength != null && length < minLength!) return false;
    if (maxLength != null && length > maxLength!) return false;
    final allowed = allowedValues;
    if (allowed != null && !allowed.contains(value)) return false;
    return true;
  }

  Map<String, Object?> jsonSchema(String description) => <String, Object?>{
        'type': 'string',
        if (minLength != null) 'minLength': minLength,
        if (maxLength != null) 'maxLength': maxLength,
        if (allowedValues != null) 'enum': allowedValues,
        'description': description,
      };
}

/// The code-owned schema of one tool: its name, parameters and whether it
/// changes playback or the blacklist.
class ToolSchema {
  const ToolSchema(
    this.name, {
    this.parameters = const <ToolParameter>[],
    this.mutating = false,
  });

  final String name;
  final List<ToolParameter> parameters;

  /// True for the tools whose dispatch changes playback or the blacklist.
  final bool mutating;

  /// True when [arguments] is an object with exactly the declared parameters
  /// and every value within its bounds. No extra property is accepted.
  bool accepts(Object? arguments) {
    if (arguments is! Map) return false;
    if (arguments.length != parameters.length) return false;
    for (final parameter in parameters) {
      if (!arguments.containsKey(parameter.name)) return false;
      if (!parameter.accepts(arguments[parameter.name])) return false;
    }
    return true;
  }

  /// Arguments in schema order, compact JSON.
  String canonicalArguments(Map<String, Object?> arguments) => jsonEncode(
        <String, Object?>{
          for (final parameter in parameters)
            if (arguments.containsKey(parameter.name))
              parameter.name: arguments[parameter.name],
        },
      );
}

/// A tool as it is declared to the model: the code schema plus the
/// model-facing descriptions that come from the prompt assets.
class ToolDefinition {
  ToolDefinition({
    required this.schema,
    required this.description,
    required Map<String, String> parameterDescriptions,
  }) : parameterDescriptions = Map<String, String>.unmodifiable(
          parameterDescriptions,
        );

  final ToolSchema schema;
  final String description;
  final Map<String, String> parameterDescriptions;

  String get name => schema.name;

  /// Provider-neutral JSON Schema of the arguments. A tool without
  /// parameters has no `required` member.
  Map<String, Object?> get argumentsJsonSchema => <String, Object?>{
        'type': 'object',
        'properties': <String, Object?>{
          for (final parameter in schema.parameters)
            parameter.name: parameter.jsonSchema(
              parameterDescriptions[parameter.name]!,
            ),
        },
        'additionalProperties': false,
        if (schema.parameters.isNotEmpty)
          'required': <String>[
            for (final parameter in schema.parameters) parameter.name,
          ],
      };
}

/// One tool call as a provider returned it, after the adapter parsed the
/// arguments into an object.
class ModelToolCall {
  const ModelToolCall({
    required this.id,
    required this.name,
    required this.arguments,
  });

  final String id;
  final String name;
  final Map<String, Object?> arguments;
}

const String _channelTokenText = '<|channel|>';

/// The fault for a call whose [name] is not declared: a name that carries a
/// control-token suffix is told apart from any other undeclared name. Names
/// are never remapped.
FaultClass faultForUndeclaredName(String name) =>
    name.contains(_channelTokenText)
        ? FaultClass.leakedChannelName
        : FaultClass.undeclaredName;

/// Checks one call against the declared tools. Null means the call is usable:
/// a declared name, exactly and arguments that satisfy the schema.
FaultClass? checkToolCall(
  ModelToolCall call,
  Map<String, ToolDefinition> declared,
) {
  final definition = declared[call.name];
  if (definition == null) return faultForUndeclaredName(call.name);
  if (!definition.schema.accepts(call.arguments)) {
    return FaultClass.schemaInvalid;
  }
  return null;
}

// ---- reply text -----------------------------------------------------------

/// True when [text] contains text of the form `<|...|>` (a model control
/// token). Scanned, not pattern-matched: the grammar is a fixed pair of
/// delimiters.
bool containsControlTokenText(String text) {
  var from = 0;
  while (true) {
    final open = text.indexOf('<|', from);
    if (open < 0) return false;
    if (text.indexOf('|>', open + 2) >= 0) return true;
    from = open + 2;
  }
}

const List<String> _toolNamePrefixes = <String>[
  'functions.',
  'functions/',
  'function.',
  'function/',
  'tools.',
  'tools/',
  'tool.',
  'tool/',
  'assistant.',
  'assistant/',
];

/// True when the trimmed final text is acceptable human text: not empty, no
/// control-token text, not JSON and not a tool name (with or without a
/// namespace prefix).
bool isUsableReplyText(String text, Iterable<String> toolNames) {
  final trimmed = text.trim();
  if (trimmed.isEmpty) return false;
  if (containsControlTokenText(trimmed)) return false;
  try {
    final decoded = jsonDecode(trimmed);
    if (decoded is! String) return false;
  } on FormatException {
    // Not JSON: plain text.
  }
  var bare = trimmed.toLowerCase();
  for (final prefix in _toolNamePrefixes) {
    if (bare.startsWith(prefix)) {
      bare = bare.substring(prefix.length);
      break;
    }
  }
  return !toolNames.contains(bare);
}

// ---- outcomes -------------------------------------------------------------

/// Model-facing status vocabulary: the typed outcomes of the tool
/// capabilities are mapped onto these.
enum ToolStatus {
  verified('verified'),
  unknown('unknown'),
  unavailable('unavailable'),
  failed('failed'),
  started('started'),
  ambiguous('ambiguous'),
  notFound('not_found'),
  added('added'),
  updatedToVoicePolicy('updated_to_voice_policy'),
  alreadyConfigured('already_configured'),
  answered('answered'),
  noAnswer('no_answer'),
  answerUnavailable('answer_unavailable'),
  questionNotDelivered('question_not_delivered'),
  clarificationLimitReached('clarification_limit_reached'),

  /// Made by the host: the call was not dispatched because the round limit or
  /// the run deadline was reached.
  limitReached('limit_reached'),

  /// Made by the host: a mutating call after a mutation ended `unknown`.
  notExecuted('not_executed'),
  finished('finished');

  const ToolStatus(this.wireName);

  final String wireName;

  /// Statuses that mean the command was carried out (the reply may claim it).
  bool get isDone =>
      this == verified ||
      this == started ||
      this == added ||
      this == updatedToVoicePolicy ||
      this == alreadyConfigured;
}

/// The typed result of one dispatched (or host-answered) tool call.
class ToolOutcome {
  const ToolOutcome(this.status, {this.detail});

  const ToolOutcome.unavailable() : this(ToolStatus.unavailable);

  final ToolStatus status;

  /// Verified metadata only; untrusted text (an answer, candidate names) is
  /// data inside it.
  final Map<String, Object?>? detail;
}

/// Why the host stopped dispatching; shown to the model on the newest result.
enum LimitKind {
  rounds('round limit reached; remaining commands were not executed'),
  deadline('time limit reached; remaining commands were not executed');

  const LimitKind(this.note);

  final String note;
}

/// How a tool result is rendered for the model (`prompt.result_format`).
enum ResultFormat { json, line }

/// Uniform model-facing rendering of one outcome: tool, status, detail,
/// step and rounds left (compact JSON in a fixed key order, or one line).
String renderToolResult({
  required String tool,
  required ToolOutcome outcome,
  required int step,
  required int roundsLeft,
  required ResultFormat format,
  LimitKind? limit,
}) {
  final detail = outcome.detail;
  final hasDetail = detail != null && detail.isNotEmpty;
  switch (format) {
    case ResultFormat.json:
      return jsonEncode(<String, Object?>{
        'tool': tool,
        'status': outcome.status.wireName,
        if (hasDetail) 'detail': detail,
        'step': step,
        'rounds_left': roundsLeft,
        if (limit != null) 'note': limit.note,
      });
    case ResultFormat.line:
      return <String>[
        '$tool: ${outcome.status.wireName}',
        if (hasDetail) jsonEncode(detail),
        'step $step, rounds_left $roundsLeft',
        if (limit != null) limit.note,
      ].join('; ');
  }
}

/// One tool call and its rendered result as a request carries them: the
/// history of a run is these pairs, in order, rebuilt from typed run state for
/// every request.
class ToolExchange {
  const ToolExchange({required this.call, required this.resultText});

  final ModelToolCall call;

  /// The outcome rendered by [renderToolResult].
  final String resultText;
}
