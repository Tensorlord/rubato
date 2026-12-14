import 'dart:async';
import 'dart:convert';

import 'package:dio/dio.dart';

import '../core/config.dart';
import 'agent_policy.dart';
import 'agent_protocol.dart';
import 'model_provider.dart';

/// The Groq adapter of the model provider port, on the chat-completions
/// transport (OpenAI-compatible `/chat/completions`). Every wire shape of this
/// provider and its fault forms live in this file; the loop sees only the port.

/// Path of the chat-completions endpoint below the configured base URL.
const String _chatCompletionsPath = '/chat/completions';

class GroqModelProvider implements ModelProvider {
  GroqModelProvider({
    required this._policy,
    required this._apiKey,
    Dio? dio,
  }) : _dio = dio ?? Dio(BaseOptions(baseUrl: _policy.baseUrl.toString())) {
    if (_policy.id != providerIdValue) {
      throw ArgumentError('not the Groq section');
    }
  }

  static const String providerIdValue = 'groq';

  /// What the loader needs to validate the `providers.groq` section: efforts
  /// `low|medium|high`, a temperature allowed, and a key defined by the build.
  static final ProviderDescriptor descriptor = ProviderDescriptor(
    id: providerIdValue,
    acceptedEfforts: const <String>{'low', 'medium', 'high'},
    temperatureMustBeNull: false,
    minOutputTokens: 256,
    keyPresentInBuild: () => AppConfig.groqApiKeyConfigured,
  );

  final ProviderPolicy _policy;
  final String _apiKey;
  final Dio _dio;

  @override
  String get providerId => providerIdValue;

  @override
  bool get keyPresent => _apiKey.isNotEmpty;

  @override
  Future<ModelResult> complete(ModelRequest request) async {
    final cancel = CancelToken();
    final Response<String> response;
    try {
      response = await _dio
          .post<String>(
            _chatCompletionsPath,
            data: buildBody(request),
            cancelToken: cancel,
            options: Options(
              headers: <String, String>{'Authorization': 'Bearer $_apiKey'},
              responseType: ResponseType.plain,
              validateStatus: (_) => true,
              sendTimeout: request.timeout,
              receiveTimeout: request.timeout,
            ),
          )
          .timeout(
            request.timeout,
            onTimeout: () {
              cancel.cancel();
              throw TimeoutException('request timed out');
            },
          );
    } on DioException {
      return const FaultResult(ProviderFault(FaultClass.networkError));
    } on TimeoutException {
      return const FaultResult(ProviderFault(FaultClass.networkError));
    }
    return parseResponse(
      status: response.statusCode ?? -1,
      body: response.data,
      retryAfterHeader: response.headers.value('retry-after'),
      requestId: response.headers.value('x-request-id'),
      request: request,
    );
  }

  // ---- request ------------------------------------------------------------

  /// The wire body of [request]. The temperature is present only when the
  /// configuration has one; the final request carries no tools and no tool
  /// choice.
  Map<String, Object?> buildBody(ModelRequest request) {
    final toolRound = request.toolChoice == ToolChoice.required;
    return <String, Object?>{
      'model': _policy.model,
      if (_policy.temperature != null) 'temperature': _policy.temperature,
      'reasoning_effort': request.reasoningEffort,
      'max_completion_tokens': request.maxOutputTokens,
      'messages': <Map<String, Object?>>[
        <String, Object?>{'role': 'system', 'content': request.systemText},
        <String, Object?>{'role': 'user', 'content': request.hostData},
        <String, Object?>{'role': 'user', 'content': request.requestText},
        for (final exchange in request.exchanges) ...<Map<String, Object?>>[
          <String, Object?>{
            'role': 'assistant',
            'content': null,
            'tool_calls': <Object?>[
              <String, Object?>{
                'id': exchange.call.id,
                'type': 'function',
                'function': <String, Object?>{
                  'name': exchange.call.name,
                  'arguments': _argumentsText(request, exchange.call),
                },
              },
            ],
          },
          <String, Object?>{
            'role': 'tool',
            'tool_call_id': exchange.call.id,
            'content': exchange.resultText,
          },
        ],
      ],
      if (toolRound) ...<String, Object?>{
        'tool_choice': 'required',
        'parallel_tool_calls': false,
        'tools': <Object?>[
          for (final tool in request.tools)
            <String, Object?>{
              'type': 'function',
              'function': <String, Object?>{
                'name': tool.name,
                'description': tool.description,
                'strict': true,
                'parameters': tool.argumentsJsonSchema,
              },
            },
        ],
      },
    };
  }

  static String _argumentsText(ModelRequest request, ModelToolCall call) {
    for (final tool in request.tools) {
      if (tool.name == call.name) {
        return tool.schema.canonicalArguments(call.arguments);
      }
    }
    return jsonEncode(call.arguments);
  }

  // ---- response -----------------------------------------------------------

  /// Classifies one HTTP response into a usable result or one typed fault.
  /// Exposed so the fixture tests can run recorded bodies through it.
  ModelResult parseResponse({
    required int status,
    required String? body,
    required ModelRequest request,
    String? retryAfterHeader,
    String? requestId,
  }) {
    if (status < 200 || status >= 300) {
      return FaultResult(
        _httpFault(status, _decode(body), retryAfterHeader),
        providerRequestId: requestId,
      );
    }
    final json = _decode(body);
    final usage = _usage(json);
    final choices = json is Map ? json['choices'] : null;
    final choice = choices is List && choices.isNotEmpty ? choices.first : null;
    final choiceMap = choice is Map ? choice : const <Object?, Object?>{};
    final message = choiceMap['message'];
    if (message is! Map) {
      return FaultResult(
        const ProviderFault(FaultClass.emptyResponse),
        usage: usage,
        providerRequestId: requestId,
      );
    }
    final truncated = choiceMap['finish_reason'] == 'length';
    final content = message['content'];
    final toolCalls = message['tool_calls'];
    final calls = toolCalls is List ? toolCalls : const <Object?>[];

    FaultResult fault(FaultClass kind) => FaultResult(
          ProviderFault(kind),
          usage: usage,
          providerRequestId: requestId,
        );

    if (request.toolChoice == ToolChoice.none) {
      if (calls.isNotEmpty) return fault(FaultClass.toolCallInFinal);
      final text = content is String ? content : '';
      if (text.trim().isEmpty) {
        return fault(truncated ? FaultClass.truncated : FaultClass.emptyResponse);
      }
      if (!isUsableReplyText(text, request.tools.map((t) => t.name))) {
        return fault(FaultClass.invalidReply);
      }
      return ReplyResult(
        text.trim(),
        usage: usage,
        providerRequestId: requestId,
      );
    }

    if (calls.isEmpty) {
      if (truncated) return fault(FaultClass.truncated);
      if (content is String && content.trim().isNotEmpty) {
        return fault(FaultClass.textWithoutCall);
      }
      return fault(FaultClass.emptyResponse);
    }
    if (calls.length > 1) return fault(FaultClass.multipleCalls);
    if (truncated) return fault(FaultClass.truncated);

    final call = calls.first;
    final callMap = call is Map ? call : const <Object?, Object?>{};
    final function = callMap['function'];
    if (function is! Map ||
        function['name'] is! String ||
        callMap['id'] is! String) {
      return fault(FaultClass.emptyResponse);
    }
    final name = function['name'] as String;
    final declared = <String, ToolDefinition>{
      for (final tool in request.tools) tool.name: tool,
    };
    if (!declared.containsKey(name)) return fault(faultForUndeclaredName(name));
    final argumentsText = function['arguments'];
    final Object? arguments;
    try {
      arguments = jsonDecode(
        argumentsText is String && argumentsText.isNotEmpty
            ? argumentsText
            : '{}',
      );
    } on FormatException {
      return fault(FaultClass.argsJsonInvalid);
    }
    if (arguments is! Map<String, Object?>) {
      return fault(FaultClass.schemaInvalid);
    }
    final parsed = ModelToolCall(
      id: callMap['id'] as String,
      name: name,
      arguments: arguments,
    );
    final schemaFault = checkToolCall(parsed, declared);
    if (schemaFault != null) return fault(schemaFault);
    return ToolCallResult(parsed, usage: usage, providerRequestId: requestId);
  }

  static Object? _decode(String? body) {
    if (body == null || body.isEmpty) return null;
    try {
      return jsonDecode(body);
    } on FormatException {
      return null;
    }
  }

  static ModelUsage? _usage(Object? json) {
    final usage = json is Map ? json['usage'] : null;
    if (usage is! Map) return null;
    int count(Object? value) => value is int ? value : 0;
    final completion = usage['completion_tokens_details'];
    final prompt = usage['prompt_tokens_details'];
    return ModelUsage(
      inputTokens: count(usage['prompt_tokens']),
      outputTokens: count(usage['completion_tokens']),
      reasoningTokens: count(completion is Map ? completion['reasoning_tokens'] : null),
      cachedTokens: count(prompt is Map ? prompt['cached_tokens'] : null),
    );
  }

  /// Maps a non-2xx response to a fault class. Only classes and flags are
  /// kept: the provider's message is read for its form and then dropped.
  static ProviderFault _httpFault(
    int status,
    Object? body,
    String? retryAfterHeader,
  ) {
    final error = body is Map && body['error'] is Map
        ? body['error'] as Map
        : const <Object?, Object?>{};
    final code = error['code'];
    final message = error['message'] is String ? error['message'] as String : '';

    if (status == 429) {
      final seconds = int.tryParse(retryAfterHeader ?? '');
      return ProviderFault(
        FaultClass.rateLimited,
        httpStatus: status,
        rateLimit: _rateLimitVariant(message),
        retryAfter: seconds == null ? null : Duration(seconds: seconds),
      );
    }
    if (status == 401 || status == 403) {
      return ProviderFault(FaultClass.auth, httpStatus: status);
    }
    if (status >= 500) {
      return ProviderFault(FaultClass.serverError, httpStatus: status);
    }
    if (status == 400) {
      FaultClass? kind;
      if (code == 'output_parse_failed' || message.startsWith('Parsing failed')) {
        kind = FaultClass.outputParseFailed;
      } else if (message.startsWith(
        'Tool choice is required, but model did not call a tool',
      )) {
        kind = FaultClass.proseWithoutCall;
      } else if (message.startsWith('Tool choice is none')) {
        kind = FaultClass.toolCallInFinal;
      } else if (message.contains('Failed to parse tool call arguments as JSON')) {
        kind = FaultClass.argsJsonInvalid;
      } else {
        final undeclared = _undeclaredToolName(message);
        if (undeclared != null) {
          kind = faultForUndeclaredName(undeclared);
        } else if (message.contains('did not match schema')) {
          kind = FaultClass.schemaInvalid;
        }
      }
      if (kind != null) return ProviderFault(kind, httpStatus: status);
    }
    return ProviderFault(FaultClass.badRequest, httpStatus: status);
  }

  static const String _undeclaredNamePrefix = "attempted to call tool '";
  static const String _undeclaredNameSuffix = "' which was not in request.tools";

  static String? _undeclaredToolName(String message) {
    final start = message.indexOf(_undeclaredNamePrefix);
    if (start < 0) return null;
    final nameStart = start + _undeclaredNamePrefix.length;
    final end = message.indexOf(_undeclaredNameSuffix, nameStart);
    if (end < 0) return null;
    return message.substring(nameStart, end);
  }

  static RateLimitVariant _rateLimitVariant(String message) {
    if (message.contains('(TPD)')) return RateLimitVariant.tpd;
    if (message.contains('(RPD)')) return RateLimitVariant.rpd;
    if (message.contains('(TPM)')) return RateLimitVariant.tpm;
    if (message.contains('(RPM)')) return RateLimitVariant.rpm;
    final lower = message.toLowerCase();
    if (lower.contains('per day')) return RateLimitVariant.tpd;
    if (lower.contains('per minute')) return RateLimitVariant.tpm;
    return RateLimitVariant.unspecified;
  }
}
