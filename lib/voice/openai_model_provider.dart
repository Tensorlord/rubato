import 'dart:async';
import 'dart:convert';

import 'package:dio/dio.dart';

import '../core/config.dart';
import 'agent_policy.dart';
import 'agent_protocol.dart';
import 'model_provider.dart';

/// The OpenAI adapter of the model provider port, on the Responses transport
/// (`POST /v1/responses`; Chat Completions rejects function tools with
/// reasoning on). Every wire shape of this provider and its fault forms live
/// in this file; the loop sees only the port. The adapter logs nothing and
/// keeps no provider text: a response becomes a typed result or a fault class.

/// Path of the Responses endpoint below the configured base URL.
const String _responsesPath = '/responses';

/// Header that carries the provider's request ID.
const String _requestIdHeader = 'x-request-id';

/// `error.code` values of an HTTP 429 that mean the account needs attention
/// (credit, spend or usage limit), not that the request rate was too high.
const Set<String> _billingCodes = <String>{
  'insufficient_quota',
  'credit_balance_exhausted',
  'organization_spend_limit_exceeded',
  'project_spend_limit_exceeded',
  'organization_usage_limit_exceeded',
};

/// What the loader needs to validate the `providers.openai` section.
abstract final class OpenAiProviderDescriptor {
  static const String providerId = 'openai';

  /// Efforts `none|low|medium|high|max`, no temperature (the model with
  /// reasoning on accepts only its default), an output cap of at least 16.
  static final ProviderDescriptor value = ProviderDescriptor(
    id: providerId,
    acceptedEfforts: const <String>{'none', 'low', 'medium', 'high', 'max'},
    temperatureMustBeNull: true,
    minOutputTokens: 16,
    keyPresentInBuild: () => AppConfig.openaiApiKeyConfigured,
  );
}

class OpenAiModelProvider implements ModelProvider {
  /// Throws [ArgumentError] for a section that is not `providers.openai` or
  /// that holds a temperature: the model rejects one, and this adapter has no
  /// code path that sends it.
  OpenAiModelProvider({
    required this._policy,
    required this._apiKey,
    Dio? dio,
  }) : _dio = dio ?? Dio(BaseOptions(baseUrl: _policy.baseUrl.toString())) {
    if (_policy.id != OpenAiProviderDescriptor.providerId) {
      throw ArgumentError('not the OpenAI section');
    }
    if (_policy.temperature != null) {
      throw ArgumentError('the OpenAI section accepts no temperature');
    }
  }

  final ProviderPolicy _policy;
  final String _apiKey;
  final Dio _dio;

  @override
  String get providerId => OpenAiProviderDescriptor.providerId;

  @override
  bool get keyPresent => _apiKey.isNotEmpty;

  @override
  Future<ModelResult> complete(ModelRequest request) async {
    final cancel = CancelToken();
    final Response<String> response;
    try {
      response = await _dio
          .post<String>(
            _responsesPath,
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
      requestId: response.headers.value(_requestIdHeader),
      request: request,
    );
  }

  // ---- request ------------------------------------------------------------

  /// The wire body of [request]. The tool list is in every request; the final
  /// request differs only in `tool_choice`. No temperature is ever sent and no
  /// reasoning item is passed back: the history is rebuilt from typed state.
  Map<String, Object?> buildBody(ModelRequest request) {
    return <String, Object?>{
      'model': _policy.model,
      'store': false,
      'reasoning': <String, Object?>{'effort': request.reasoningEffort},
      'max_output_tokens': request.maxOutputTokens,
      'input': <Map<String, Object?>>[
        <String, Object?>{'role': 'system', 'content': request.systemText},
        <String, Object?>{'role': 'user', 'content': request.hostData},
        <String, Object?>{'role': 'user', 'content': request.requestText},
        for (final exchange in request.exchanges) ...<Map<String, Object?>>[
          <String, Object?>{
            'type': 'function_call',
            'call_id': exchange.call.id,
            'name': exchange.call.name,
            'arguments': _argumentsText(request, exchange.call),
          },
          <String, Object?>{
            'type': 'function_call_output',
            'call_id': exchange.call.id,
            'output': exchange.resultText,
          },
        ],
      ],
      'tools': <Object?>[
        for (final tool in request.tools)
          <String, Object?>{
            'type': 'function',
            'name': tool.name,
            'description': tool.description,
            'strict': true,
            'parameters': tool.argumentsJsonSchema,
          },
      ],
      'tool_choice':
          request.toolChoice == ToolChoice.required ? 'required' : 'none',
      'parallel_tool_calls': false,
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

    FaultResult fault(FaultClass kind) => FaultResult(
          ProviderFault(kind),
          usage: usage,
          providerRequestId: requestId,
        );

    final output = json is Map ? json['output'] : null;
    if (json is! Map || output is! List) return fault(FaultClass.emptyResponse);

    final details = json['incomplete_details'];
    final truncated = json['status'] == 'incomplete' &&
        details is Map &&
        details['reason'] == 'max_output_tokens';
    // Any other status that is not completed carries no usable output.
    if (!truncated && json['status'] != 'completed') {
      return fault(FaultClass.emptyResponse);
    }

    final calls = <Map<Object?, Object?>>[
      for (final item in output)
        if (item is Map && item['type'] == 'function_call') item,
    ];
    final text = _messageText(output);

    if (request.toolChoice == ToolChoice.none) {
      if (calls.isNotEmpty) return fault(FaultClass.toolCallInFinal);
      // A reply that was cut is not spoken.
      if (truncated) return fault(FaultClass.truncated);
      if (text.trim().isEmpty) return fault(FaultClass.emptyResponse);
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
      if (text.trim().isNotEmpty) return fault(FaultClass.textWithoutCall);
      return fault(FaultClass.emptyResponse);
    }
    if (calls.length > 1) return fault(FaultClass.multipleCalls);
    // A cut call carries arguments that cannot be trusted.
    if (truncated) return fault(FaultClass.truncated);

    final call = calls.first;
    final name = call['name'];
    final callId = call['call_id'];
    if (name is! String || callId is! String) {
      return fault(FaultClass.emptyResponse);
    }
    final declared = <String, ToolDefinition>{
      for (final tool in request.tools) tool.name: tool,
    };
    if (!declared.containsKey(name)) return fault(faultForUndeclaredName(name));
    final argumentsText = call['arguments'];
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
    final parsed = ModelToolCall(id: callId, name: name, arguments: arguments);
    final schemaFault = checkToolCall(parsed, declared);
    if (schemaFault != null) return fault(schemaFault);
    return ToolCallResult(parsed, usage: usage, providerRequestId: requestId);
  }

  /// The concatenated `output_text` parts of the `message` items. Reasoning
  /// items and refusal parts carry no reply text.
  static String _messageText(List<Object?> output) {
    final buffer = StringBuffer();
    for (final item in output) {
      if (item is! Map || item['type'] != 'message') continue;
      final content = item['content'];
      if (content is! List) continue;
      for (final part in content) {
        if (part is Map && part['type'] == 'output_text') {
          final text = part['text'];
          if (text is String) buffer.write(text);
        }
      }
    }
    return buffer.toString();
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
    final input = usage['input_tokens_details'];
    final output = usage['output_tokens_details'];
    return ModelUsage(
      inputTokens: count(usage['input_tokens']),
      outputTokens: count(usage['output_tokens']),
      reasoningTokens: count(output is Map ? output['reasoning_tokens'] : null),
      cachedTokens: count(input is Map ? input['cached_tokens'] : null),
      cacheWriteTokens:
          count(input is Map ? input['cache_write_tokens'] : null),
    );
  }

  /// Maps a non-2xx response to a fault class. Only classes and flags are
  /// kept: the error message (a 429 message names the organisation) is never
  /// read, stored or logged; `type` and `code` are provider enums.
  static ProviderFault _httpFault(
    int status,
    Object? body,
    String? retryAfterHeader,
  ) {
    if (status == 429) {
      final error = body is Map && body['error'] is Map
          ? body['error'] as Map
          : const <Object?, Object?>{};
      final seconds = int.tryParse(retryAfterHeader ?? '');
      return ProviderFault(
        FaultClass.rateLimited,
        httpStatus: status,
        rateLimit: _rateLimitVariant(error['type'], error['code']),
        retryAfter: seconds == null ? null : Duration(seconds: seconds),
      );
    }
    if (status == 401 || status == 403) {
      return ProviderFault(FaultClass.auth, httpStatus: status);
    }
    if (status >= 500) {
      return ProviderFault(FaultClass.serverError, httpStatus: status);
    }
    return ProviderFault(FaultClass.badRequest, httpStatus: status);
  }

  static RateLimitVariant _rateLimitVariant(Object? type, Object? code) {
    if (_billingCodes.contains(code) || type == 'insufficient_quota') {
      return RateLimitVariant.billing;
    }
    if (code == 'slow_down') return RateLimitVariant.slowDown;
    return switch (type) {
      'tokens' => RateLimitVariant.tpm,
      'requests' => RateLimitVariant.rpm,
      _ => RateLimitVariant.unspecified,
    };
  }
}
