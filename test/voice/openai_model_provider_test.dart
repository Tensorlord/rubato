// OpenAI adapter of the model provider port. Fault fixtures are the recorded and
// documented provider bodies in fixtures/openai_provider_faults.json, each with
// the class and retry flag written by hand from the provider's documented behaviour. Complete
// runs go through the agent loop against a local server that speaks the
// Responses shape; no test calls the live API.
import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/voice/agent_policy.dart';
import 'package:rubato/voice/agent_prompts.dart';
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/agent_runner.dart';
import 'package:rubato/voice/model_provider.dart';
import 'package:rubato/voice/openai_model_provider.dart';
import 'package:rubato/voice/voice_run_guard.dart';
import 'package:rubato/voice/voice_tool_registry.dart';

import '../helpers/agent_test_support.dart';
import '../helpers/fake_dio_adapter.dart';

const String secretKey = 'test-key-not-a-secret-0123456789';

FaultClass faultClassNamed(String snake) {
  final words = snake.split('_');
  final camel = words.first +
      words.skip(1).map((w) => w[0].toUpperCase() + w.substring(1)).join();
  return FaultClass.values.byName(camel);
}

ResponseBody respond(
  int status,
  Object? body, {
  Map<String, String> headers = const {},
}) =>
    ResponseBody.fromString(
      body is String ? body : jsonEncode(body),
      status,
      headers: {
        'content-type': ['application/json'],
        for (final h in headers.entries) h.key: [h.value],
      },
    );

ProviderPolicy openAiPolicy([
  void Function(Map<String, Object?> section)? change,
]) {
  final json = copyJson(validPolicyJson());
  final sections = json['providers']! as Map<String, Object?>;
  change?.call(sections['openai']! as Map<String, Object?>);
  return AgentPolicy.parse(jsonEncode(json), providerDescriptors)
      .providers['openai']!;
}

// ---- Responses bodies (shape from the recorded fixtures) --------------------

Map<String, Object?> functionCallItem(
  String callId,
  String name, [
  Object? arguments = const <String, Object?>{},
]) =>
    {
      'type': 'function_call',
      'status': 'completed',
      'call_id': callId,
      'name': name,
      'arguments': arguments is String ? arguments : jsonEncode(arguments),
    };

Map<String, Object?> messageItem(String text) => {
      'type': 'message',
      'status': 'completed',
      'role': 'assistant',
      'content': [
        {'type': 'output_text', 'text': text, 'annotations': []},
      ],
    };

const Map<String, Object?> reasoningItem = {'type': 'reasoning', 'summary': []};

Map<String, Object?> responseBody(
  List<Map<String, Object?>> output, {
  String status = 'completed',
  String? incompleteReason,
  Map<String, Object?>? usage = const {
    'input_tokens': 1400,
    'input_tokens_details': {'cache_write_tokens': 128, 'cached_tokens': 512},
    'output_tokens': 90,
    'output_tokens_details': {'reasoning_tokens': 60},
    'total_tokens': 1490,
  },
}) =>
    {
      'object': 'response',
      'status': status,
      'incomplete_details':
          incompleteReason == null ? null : {'reason': incompleteReason},
      'output': output,
      'usage': ?usage,
    };

Map<String, Object?> callResponse(
  String callId,
  String name, [
  Object? arguments = const <String, Object?>{},
]) =>
    responseBody([
      reasoningItem,
      functionCallItem(callId, name, arguments),
    ]);

Map<String, Object?> replyResponse(String text) =>
    responseBody([messageItem(text)]);

// ---- A local server speaking the Responses shape ----------------------------

class ScriptedReply {
  const ScriptedReply(this.status, this.body, [this.headers = const {}]);

  final int status;
  final Object? body;
  final Map<String, String> headers;
}

class FakeResponsesServer {
  FakeResponsesServer._(this._server);

  final HttpServer _server;
  final List<ScriptedReply> script = <ScriptedReply>[];
  final List<Map<String, Object?>> bodies = <Map<String, Object?>>[];
  final List<HttpHeaders> headers = <HttpHeaders>[];
  final List<String> paths = <String>[];

  static Future<FakeResponsesServer> start() async {
    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    final fake = FakeResponsesServer._(server);
    server.listen(fake._handle);
    return fake;
  }

  String get baseUrl => 'http://127.0.0.1:${_server.port}/v1';

  Future<void> _handle(HttpRequest request) async {
    final text = await utf8.decoder.bind(request).join();
    paths.add(request.uri.path);
    headers.add(request.headers);
    bodies.add(jsonDecode(text) as Map<String, Object?>);
    final reply = script.isEmpty
        ? const ScriptedReply(500, {'error': {}})
        : script.removeAt(0);
    request.response
      ..statusCode = reply.status
      ..headers.contentType = ContentType.json;
    reply.headers.forEach(request.response.headers.set);
    request.response.write(jsonEncode(reply.body));
    await request.response.close();
  }

  Future<void> close() => _server.close(force: true);
}

class RecordingCapability implements ToolCapability {
  RecordingCapability(this.outcome);

  final ToolOutcome outcome;
  final List<Map<String, Object?>> invocations = <Map<String, Object?>>[];

  @override
  Future<ToolOutcome> invoke(
    Map<String, Object?> arguments,
    VoiceRunTicket run,
  ) async {
    invocations.add(arguments);
    return outcome;
  }
}

void main() {
  late FakeDioAdapter adapter;
  late OpenAiModelProvider provider;
  late ProviderPolicy policy;

  OpenAiModelProvider build(ProviderPolicy p, {String key = secretKey}) =>
      OpenAiModelProvider(
        policy: p,
        apiKey: key,
        dio: Dio(BaseOptions(baseUrl: p.baseUrl.toString()))
          ..httpClientAdapter = adapter,
      );

  Future<ModelResult> toolRound() async => provider.complete(
        await sampleRequest(toolChoice: ToolChoice.required),
      );

  Future<ModelResult> finalReply() async => provider.complete(
        await sampleRequest(toolChoice: ToolChoice.none),
      );

  setUp(() {
    adapter = FakeDioAdapter((_) async => respond(500, {}));
    policy = openAiPolicy();
    provider = build(policy);
  });

  final fixtureFile = File('test/voice/fixtures/openai_provider_faults.json');
  final fixtures = (jsonDecode(fixtureFile.readAsStringSync())
      as Map<String, Object?>)['fixtures']! as List<Object?>;

  group('every fault fixture maps to its class and retry flag', () {
    for (final raw in fixtures) {
      final fixture = raw! as Map<String, Object?>;
      test('${fixture['id']}', () async {
        final headers = (fixture['headers']! as Map<String, Object?>).map(
          (k, v) => MapEntry(k, v! as String),
        );
        adapter.handler = (_) async =>
            respond(fixture['status']! as int, fixture['body'], headers: headers);
        final request = await sampleRequest(
          toolChoice: fixture['request_kind'] == 'final'
              ? ToolChoice.none
              : ToolChoice.required,
        );

        final result = await provider.complete(request);

        expect(result, isA<FaultResult>());
        final fault = (result as FaultResult).fault;
        expect(fault.kind, faultClassNamed(fixture['expected_class']! as String));
        expect(fault.retryable, fixture['retryable']);
        expect(fault.httpStatus, anyOf(isNull, fixture['status']));
      });
    }

    test('the six authored entries are marked documented, not observed', () {
      final documented = <String>{
        for (final raw in fixtures)
          if ((raw! as Map)['source'] == 'documented') (raw as Map)['id']! as String,
      };
      expect(documented, {
        'rate_limited_slow_down_429',
        'billing_credit_balance_exhausted_429',
        'billing_spend_limit_429',
        'auth_region_403',
        'server_error_500',
        'server_overloaded_503',
      });
      for (final raw in fixtures) {
        final fixture = raw! as Map<String, Object?>;
        expect(
          fixture['source'],
          anyOf('recorded', 'documented'),
          reason: fixture['id'].toString(),
        );
        if (fixture['source'] == 'documented') {
          expect(fixture['note'], startsWith('NOT OBSERVED'));
        }
      }
    });

    test('the fixture file holds no key and no organisation ID', () {
      final text = fixtureFile.readAsStringSync();
      // The provider masks the key it echoes: after `sk-` the text goes on
      // with asterisks, never with the key.
      var from = 0;
      while (true) {
        final at = text.indexOf('sk-', from);
        if (at < 0) break;
        final following = text.substring(at + 3, at + 3 + 40);
        expect(following, contains('*'), reason: 'unmasked key at $at');
        from = at + 3;
      }
      expect(text, isNot(contains('org-')));
      expect(text, isNot(contains('org_')));
      expect(text, contains('organization [id removed]'));
    });
  });

  group('rate limits', () {
    Future<ProviderFault> limited(
      Object? error, {
      Map<String, String> headers = const {},
    }) async {
      adapter.handler =
          (_) async => respond(429, {'error': error}, headers: headers);
      return ((await toolRound()) as FaultResult).fault;
    }

    test('the observed tokens-per-minute 429 gives the variant and the wait',
        () async {
      final body = (fixtures
              .map((f) => f! as Map<String, Object?>)
              .firstWhere((f) => f['id'] == 'rate_limited_observed_429'))['body']
          as Map<String, Object?>;
      adapter.handler =
          (_) async => respond(429, body, headers: {'retry-after': '17'});

      final fault = ((await toolRound()) as FaultResult).fault;

      expect(fault.kind, FaultClass.rateLimited);
      expect(fault.rateLimit, RateLimitVariant.tpm);
      expect(fault.retryAfter, const Duration(seconds: 17));
      expect(fault.retryable, isFalse);
    });

    test('the fault and the result keep no part of the 429 message', () async {
      const organisation = 'org_ABC123SECRET';
      final fault = await limited(
        {
          'message': 'Rate limit reached in organization $organisation on '
              'requests per min (RPM): Limit 5000.',
          'type': 'requests',
          'code': 'rate_limit_exceeded',
        },
        headers: {'retry-after': '3'},
      );

      expect(fault.rateLimit, RateLimitVariant.rpm);
      expect(fault.toString(), isNot(contains(organisation)));
      expect(fault.toString(), isNot(contains('Rate limit reached')));
    });

    final variants = <String, ({Map<String, Object?> error, RateLimitVariant want})>{
      'type requests': (
        error: {'type': 'requests', 'code': 'rate_limit_exceeded'},
        want: RateLimitVariant.rpm,
      ),
      'type tokens': (
        error: {'type': 'tokens', 'code': 'rate_limit_exceeded'},
        want: RateLimitVariant.tpm,
      ),
      'code slow_down': (
        error: {'type': 'rate_limit_error', 'code': 'slow_down'},
        want: RateLimitVariant.slowDown,
      ),
      'code credit_balance_exhausted': (
        error: {'type': 'insufficient_quota', 'code': 'credit_balance_exhausted'},
        want: RateLimitVariant.billing,
      ),
      'code organization_spend_limit_exceeded': (
        error: {
          'type': 'insufficient_quota',
          'code': 'organization_spend_limit_exceeded',
        },
        want: RateLimitVariant.billing,
      ),
      'code project_spend_limit_exceeded': (
        error: {'code': 'project_spend_limit_exceeded'},
        want: RateLimitVariant.billing,
      ),
      'code organization_usage_limit_exceeded': (
        error: {'code': 'organization_usage_limit_exceeded'},
        want: RateLimitVariant.billing,
      ),
      'code insufficient_quota': (
        error: {'type': 'insufficient_quota', 'code': 'insufficient_quota'},
        want: RateLimitVariant.billing,
      ),
      'an unknown type and code': (
        error: {'type': 'something', 'code': 'else'},
        want: RateLimitVariant.unspecified,
      ),
      'no error object': (error: <String, Object?>{}, want: RateLimitVariant.unspecified),
    };
    for (final entry in variants.entries) {
      test('${entry.key} is ${entry.value.want.name}', () async {
        expect((await limited(entry.value.error)).rateLimit, entry.value.want);
      });
    }

    test('a missing or non-numeric retry-after gives no wait', () async {
      expect((await limited({'type': 'tokens'})).retryAfter, isNull);
      expect(
        (await limited({'type': 'tokens'}, headers: {'retry-after': 'soon'}))
            .retryAfter,
        isNull,
      );
    });

    test('a 429 whose body is not JSON is still a rate limit', () async {
      adapter.handler = (_) async => respond(429, '<html>busy</html>');

      final fault = ((await toolRound()) as FaultResult).fault;

      expect(fault.kind, FaultClass.rateLimited);
      expect(fault.rateLimit, RateLimitVariant.unspecified);
    });
  });

  group('other statuses', () {
    final byStatus = <int, FaultClass>{
      400: FaultClass.badRequest,
      404: FaultClass.badRequest,
      408: FaultClass.badRequest,
      422: FaultClass.badRequest,
      401: FaultClass.auth,
      403: FaultClass.auth,
      500: FaultClass.serverError,
      502: FaultClass.serverError,
      503: FaultClass.serverError,
      504: FaultClass.serverError,
    };
    for (final entry in byStatus.entries) {
      test('${entry.key} with a body that is not JSON is ${entry.value.name}',
          () async {
        adapter.handler = (_) async => respond(entry.key, 'gateway page');

        final fault = ((await toolRound()) as FaultResult).fault;

        expect(fault.kind, entry.value);
        expect(fault.httpStatus, entry.key);
      });
    }

    test('the request ID of an error response is kept', () async {
      adapter.handler = (_) async =>
          respond(500, {}, headers: {'x-request-id': 'req_err'});

      expect((await toolRound()).providerRequestId, 'req_err');
    });
  });

  group('a usable response', () {
    test('a tool round yields exactly one typed call', () async {
      adapter.handler = (_) async => respond(
            200,
            callResponse('call_9', 'request_song', {'query': 'Sanah', 'kind': 'artist'}),
            headers: {'x-request-id': 'req_abc'},
          );

      final result = await toolRound();

      final call = (result as ToolCallResult).call;
      expect(call.id, 'call_9');
      expect(call.name, 'request_song');
      expect(call.arguments, {'query': 'Sanah', 'kind': 'artist'});
      expect(result.providerRequestId, 'req_abc');
    });

    test('usage carries input, output, reasoning, cached and cache-write tokens',
        () async {
      adapter.handler =
          (_) async => respond(200, callResponse('c', 'pause_playback'));

      final usage = (await toolRound()).usage!;

      expect(usage.inputTokens, 1400);
      expect(usage.outputTokens, 90);
      expect(usage.reasoningTokens, 60);
      expect(usage.cachedTokens, 512);
      expect(usage.cacheWriteTokens, 128);
      expect(usage.totalTokens, 1490);
    });

    test('the final request yields trimmed non-empty text', () async {
      adapter.handler =
          (_) async => respond(200, replyResponse('  Playing Abba.\n'));

      final result = await finalReply();

      expect((result as ReplyResult).text, 'Playing Abba.');
    });

    test('reply text in several parts of several messages is joined', () async {
      adapter.handler = (_) async => respond(
            200,
            responseBody([
              reasoningItem,
              {
                'type': 'message',
                'role': 'assistant',
                'content': [
                  {'type': 'output_text', 'text': 'Playing '},
                  {'type': 'output_text', 'text': 'Abba.'},
                ],
              },
            ]),
          );

      expect(((await finalReply()) as ReplyResult).text, 'Playing Abba.');
    });

    test('a call with no parameters and empty arguments is a call', () async {
      adapter.handler =
          (_) async => respond(200, callResponse('c1', 'pause_playback', ''));

      final result = await toolRound();

      expect((result as ToolCallResult).call.arguments, isEmpty);
    });
  });

  group('a response that is not usable is a typed fault, never a call', () {
    Future<FaultResult> faultFor(
      Object? body, {
      ToolChoice toolChoice = ToolChoice.required,
      int status = 200,
    }) async {
      adapter.handler = (_) async => respond(status, body);
      final result = await provider.complete(
        await sampleRequest(toolChoice: toolChoice),
      );
      expect(result, isA<FaultResult>());
      return result as FaultResult;
    }

    test('no call and no text is an empty response', () async {
      final result = await faultFor(responseBody([reasoningItem]));

      expect(result.fault.kind, FaultClass.emptyResponse);
      expect(result.usage!.totalTokens, 1490);
    });

    test('an empty output list is an empty response', () async {
      expect((await faultFor(responseBody([]))).fault.kind,
          FaultClass.emptyResponse);
    });

    test('text without a call is text without a call', () async {
      final result = await faultFor(responseBody([messageItem('Sure, pausing.')]));

      expect(result.fault.kind, FaultClass.textWithoutCall);
    });

    test('two calls are multiple calls and neither is returned', () async {
      final result = await faultFor(responseBody([
        functionCallItem('c1', 'pause_playback'),
        functionCallItem('c2', 'skip_to_next'),
      ]));

      expect(result.fault.kind, FaultClass.multipleCalls);
    });

    test('a name that is not declared is an undeclared name', () async {
      final result = await faultFor(callResponse('c1', 'play_everything'));

      expect(result.fault.kind, FaultClass.undeclaredName);
    });

    test('a name with a control-token suffix is told apart', () async {
      final result =
          await faultFor(callResponse('c1', 'pause_playback<|channel|>commentary'));

      expect(result.fault.kind, FaultClass.leakedChannelName);
    });

    test('arguments that are not JSON are invalid JSON', () async {
      final result = await faultFor(callResponse('c1', 'ask_user', '{"question":'));

      expect(result.fault.kind, FaultClass.argsJsonInvalid);
    });

    test('arguments that are not an object fail the schema', () async {
      final result = await faultFor(callResponse('c1', 'ask_user', '"which?"'));

      expect(result.fault.kind, FaultClass.schemaInvalid);
    });

    final badArguments = <String, Map<String, Object?>>{
      'an extra property': {'question': 'Which?', 'extra': 'x'},
      'a missing property': {},
      'a value of the wrong type': {'question': 7},
      'an empty value below the minimum length': {'question': ''},
    };
    for (final entry in badArguments.entries) {
      test('arguments with ${entry.key} fail the schema', () async {
        final result = await faultFor(callResponse('c1', 'ask_user', entry.value));

        expect(result.fault.kind, FaultClass.schemaInvalid);
      });
    }

    test('a value outside the allowed set fails the schema', () async {
      final result = await faultFor(
        callResponse('c1', 'request_song', {'query': 'Q', 'kind': 'podcast'}),
      );

      expect(result.fault.kind, FaultClass.schemaInvalid);
    });

    test('a call without a name or call ID is an empty response', () async {
      final result = await faultFor(responseBody([
        {'type': 'function_call', 'arguments': '{}'},
      ]));

      expect(result.fault.kind, FaultClass.emptyResponse);
    });

    test('a body that is not a response object is an empty response', () async {
      expect((await faultFor('<html>gateway</html>')).fault.kind,
          FaultClass.emptyResponse);
      expect((await faultFor(<String, Object?>{'id': 'x'})).fault.kind,
          FaultClass.emptyResponse);
    });

    test('an incomplete response cut at the output cap is truncated, even with a call',
        () async {
      final noCall = await faultFor(responseBody(
        [reasoningItem],
        status: 'incomplete',
        incompleteReason: 'max_output_tokens',
      ));
      final cutCall = await faultFor(responseBody(
        [functionCallItem('c1', 'ask_user', '{"question":"Whi')],
        status: 'incomplete',
        incompleteReason: 'max_output_tokens',
      ));

      expect(noCall.fault.kind, FaultClass.truncated);
      expect(cutCall.fault.kind, FaultClass.truncated);
    });

    test('a response that is incomplete for another reason or failed is empty',
        () async {
      final filtered = await faultFor(responseBody(
        [reasoningItem],
        status: 'incomplete',
        incompleteReason: 'content_filter',
      ));
      final failed = await faultFor(responseBody([], status: 'failed'));

      expect(filtered.fault.kind, FaultClass.emptyResponse);
      expect(failed.fault.kind, FaultClass.emptyResponse);
    });

    test('a call in the final request is a tool call in the final request',
        () async {
      final result = await faultFor(
        callResponse('c1', 'pause_playback'),
        toolChoice: ToolChoice.none,
      );

      expect(result.fault.kind, FaultClass.toolCallInFinal);
    });

    test('an empty final text is an empty response', () async {
      final result = await faultFor(replyResponse(''), toolChoice: ToolChoice.none);

      expect(result.fault.kind, FaultClass.emptyResponse);
    });

    test('a final reply that is a refusal part has no text', () async {
      final result = await faultFor(
        responseBody([
          {
            'type': 'message',
            'role': 'assistant',
            'content': [
              {'type': 'refusal', 'refusal': 'I cannot help.'},
            ],
          },
        ]),
        toolChoice: ToolChoice.none,
      );

      expect(result.fault.kind, FaultClass.emptyResponse);
    });

    test('a final reply that is JSON, a tool name or a control token is invalid',
        () async {
      for (final text in ['{"ok":true}', 'pause_playback', 'tools.skip_to_next', '<|end|>']) {
        final result = await faultFor(replyResponse(text), toolChoice: ToolChoice.none);

        expect(result.fault.kind, FaultClass.invalidReply, reason: text);
      }
    });

    test('a final reply cut at the output cap is truncated, not spoken', () async {
      final result = await faultFor(
        responseBody(
          [messageItem('Playing the first')],
          status: 'incomplete',
          incompleteReason: 'max_output_tokens',
        ),
        toolChoice: ToolChoice.none,
      );

      expect(result.fault.kind, FaultClass.truncated);
    });
  });

  group('transport failures never throw into the loop', () {
    test('a connection failure is a network error', () async {
      adapter.handler = (_) async => throw DioException.connectionError(
            requestOptions: RequestOptions(),
            reason: 'unreachable',
          );

      final fault = ((await toolRound()) as FaultResult).fault;

      expect(fault.kind, FaultClass.networkError);
      expect(fault.retryable, isTrue);
    });

    test('the effective request timeout ends a request that does not answer',
        () async {
      final never = Completer<ResponseBody>();
      adapter.handler = (_) => never.future;

      final result = await provider.complete(
        await sampleRequest(
          toolChoice: ToolChoice.required,
          timeout: const Duration(milliseconds: 30),
        ),
      );

      expect((result as FaultResult).fault.kind, FaultClass.networkError);
    });
  });

  group('the request', () {
    Map<String, Object?> bodyOf(RequestOptions options) =>
        options.data as Map<String, Object?>;

    test('a tool round requires one non-parallel strict call, stored nowhere',
        () async {
      await toolRound();

      final body = bodyOf(adapter.requests.single);
      expect(body['tool_choice'], 'required');
      expect(body['parallel_tool_calls'], false);
      expect(body['store'], false);
      expect(body['reasoning'], {'effort': 'medium'});
      expect(body['max_output_tokens'], 1024);
      expect(body['model'], 'test-model-b');
    });

    test('no temperature is sent, in a tool round or in the final request',
        () async {
      await toolRound();
      await finalReply();

      for (final request in adapter.requests) {
        expect(bodyOf(request).containsKey('temperature'), isFalse);
      }
    });

    test('names no parameter of the chat-completions shape', () async {
      await toolRound();

      final body = bodyOf(adapter.requests.single);
      for (final name in [
        'messages',
        'max_completion_tokens',
        'max_tokens',
        'reasoning_effort',
        'seed',
      ]) {
        expect(body.containsKey(name), isFalse, reason: name);
      }
    });

    test('tools are flat, strict and complete', () async {
      final request = await sampleRequest(toolChoice: ToolChoice.required);

      await provider.complete(request);

      final tools = bodyOf(adapter.requests.single)['tools']! as List<Object?>;
      expect(tools, hasLength(request.tools.length));
      for (var i = 0; i < tools.length; i++) {
        final tool = tools[i]! as Map<String, Object?>;
        final source = request.tools[i];
        expect(tool.keys.toSet(), {
          'type',
          'name',
          'description',
          'strict',
          'parameters',
        });
        expect(tool['type'], 'function');
        expect(tool['name'], source.name);
        expect(tool['description'], source.description);
        expect(tool['strict'], true);
        expect(tool['parameters'], source.argumentsJsonSchema);
      }
    });

    test('the final request keeps the same tool list and says tool choice none',
        () async {
      await toolRound();
      await finalReply();

      final round = bodyOf(adapter.requests[0]);
      final last = bodyOf(adapter.requests[1]);
      expect(last['tool_choice'], 'none');
      expect(last['tools'], round['tools']);
      expect(last['parallel_tool_calls'], false);
      expect(last['store'], false);
      expect(last['input'], round['input']);
    });

    test('the effort and cap are those of the request', () async {
      final request = await sampleRequest(toolChoice: ToolChoice.none);
      final changed = ModelRequest(
        systemText: request.systemText,
        hostData: request.hostData,
        requestText: request.requestText,
        exchanges: request.exchanges,
        tools: request.tools,
        toolChoice: request.toolChoice,
        reasoningEffort: 'none',
        maxOutputTokens: 512,
        timeout: request.timeout,
      );

      await provider.complete(changed);

      final body = bodyOf(adapter.requests.single);
      expect(body['reasoning'], {'effort': 'none'});
      expect(body['max_output_tokens'], 512);
    });

    test('the input is system, host data, request, then call and output items',
        () async {
      final exchanges = [
        ToolExchange(
          call: toolCall('c1', 'request_song', {'kind': 'artist', 'query': 'Q'}),
          resultText: 'RESULT-TEXT',
        ),
        ToolExchange(
          call: toolCall('c2', 'pause_playback'),
          resultText: 'RESULT-TWO',
        ),
      ];

      await provider.complete(
        await sampleRequest(toolChoice: ToolChoice.required, exchanges: exchanges),
      );

      final input = bodyOf(adapter.requests.single)['input']! as List<Object?>;
      expect(input, hasLength(7));
      expect(input[0], {'role': 'system', 'content': 'system text'});
      expect(input[1], {'role': 'user', 'content': 'host data'});
      expect(input[2], {'role': 'user', 'content': 'request text'});
      expect(input[3], {
        'type': 'function_call',
        'call_id': 'c1',
        'name': 'request_song',
        'arguments': '{"query":"Q","kind":"artist"}',
      });
      expect(input[4], {
        'type': 'function_call_output',
        'call_id': 'c1',
        'output': 'RESULT-TEXT',
      });
      expect((input[5]! as Map)['call_id'], 'c2');
      expect((input[6]! as Map)['output'], 'RESULT-TWO');
      for (final item in input) {
        expect((item! as Map)['type'], isNot('reasoning'));
      }
    });

    test('the key travels in the authorization header only', () async {
      await toolRound();

      final request = adapter.requests.single;
      expect(request.headers['Authorization'], 'Bearer $secretKey');
      expect(jsonEncode(request.data), isNot(contains(secretKey)));
    });

    test('the request goes to the Responses endpoint of the configured base URL',
        () async {
      await toolRound();

      expect(
        adapter.requests.single.uri.toString(),
        'https://openai.example.test/v1/responses',
      );
    });
  });

  group('the adapter reports', () {
    test('its provider id and that a key is present', () {
      expect(provider.providerId, 'openai');
      expect(provider.keyPresent, isTrue);
    });

    test('that the key is absent when the build has none', () {
      expect(build(policy, key: '').keyPresent, isFalse);
    });

    test('the key presence of the build through its descriptor', () {
      // The tests run without the define: the build has no key.
      expect(OpenAiProviderDescriptor.value.id, 'openai');
      expect(
        OpenAiProviderDescriptor.value.keyPresentInBuild(),
        AppConfig.openaiApiKeyConfigured,
      );
      expect(AppConfig.openaiApiKeyConfigured, AppConfig.openaiApiKey.isNotEmpty);
    });

    test('and refuses a section that is not its own', () {
      final other = buildPolicy().providers['groq']!;
      expect(() => build(other), throwsArgumentError);
    });

    test('and refuses a section that holds a temperature', () {
      final warm = ProviderPolicy(
        id: policy.id,
        baseUrl: policy.baseUrl,
        model: policy.model,
        requestTimeout: policy.requestTimeout,
        runDeadline: policy.runDeadline,
        temperature: 0.5,
        toolRound: policy.toolRound,
        finalReply: policy.finalReply,
      );
      expect(() => build(warm), throwsArgumentError);
    });
  });

  group('its configuration section is validated', () {
    void expectRejected(void Function(Map<String, Object?> openai) change) {
      expect(
        () => buildPolicy((json) {
          change((json['providers']! as Map)['openai'] as Map<String, Object?>);
        }),
        throwsA(isA<Object>()),
      );
    }

    test('every effort of none, low, medium, high and max is accepted', () {
      for (final effort in ['none', 'low', 'medium', 'high', 'max']) {
        expect(
          () => buildPolicy((json) {
            final openai = (json['providers']! as Map)['openai'] as Map;
            (openai['tool_round']! as Map)['reasoning_effort'] = effort;
          }),
          returnsNormally,
          reason: effort,
        );
      }
    });

    test('an effort outside the set is rejected', () {
      expectRejected((s) => (s['tool_round']! as Map)['reasoning_effort'] = 'minimal');
      expectRejected((s) => (s['final_reply']! as Map)['reasoning_effort'] = 'xhigh');
    });

    test('a temperature is rejected', () {
      expectRejected((s) => s['temperature'] = 0);
    });

    test('an output cap below 16 is rejected and 16 is accepted', () {
      expectRejected((s) => (s['tool_round']! as Map)['max_output_tokens'] = 15);
      expect(
        () => buildPolicy((json) {
          final openai = (json['providers']! as Map)['openai'] as Map;
          (openai['tool_round']! as Map)['max_output_tokens'] = 16;
        }),
        returnsNormally,
      );
    });

    test('the shipped section is accepted by the loader', () async {
      final assets = await loadShippedAssets();

      final shipped = assets.policy.providers['openai']!;
      expect(shipped.model, 'gpt-6-luna');
      expect(shipped.temperature, isNull);
    });
  });

  group('complete runs through the agent loop on a local Responses server', () {
    late FakeResponsesServer server;
    late AgentPolicy agentPolicy;
    late AgentAssets assets;
    late FakeDialoguePort dialogue;
    late Map<String, RecordingCapability> capabilities;
    late VoiceToolRegistry registry;
    late VoiceRunGuard guard;
    late AgentPrompts prompts;

    setUp(() async {
      server = await FakeResponsesServer.start();
      assets = await loadShippedAssets();
      agentPolicy = buildPolicy((json) {
        final openai = (json['providers']! as Map)['openai'] as Map;
        openai['base_url'] = server.baseUrl;
        json['default_provider'] = 'openai';
      });
      dialogue = FakeDialoguePort();
      capabilities = {
        'pause_playback': RecordingCapability(const ToolOutcome(ToolStatus.verified)),
        'resume_playback': RecordingCapability(const ToolOutcome(ToolStatus.verified)),
        'skip_to_next': RecordingCapability(const ToolOutcome(ToolStatus.verified)),
        'request_song': RecordingCapability(const ToolOutcome(ToolStatus.started)),
        'blacklist_current_track':
            RecordingCapability(const ToolOutcome(ToolStatus.added)),
      };
      registry = VoiceToolRegistry(
        descriptions: assets.toolDescriptions,
        capabilities: capabilities,
        dialogue: dialogue,
      );
      guard = VoiceRunGuard();
      prompts = await AgentPrompts.load(agentPolicy.prompt, diskAssetLoader);
    });

    tearDown(() => server.close());

    Future<AgentRunResult> run({String key = secretKey}) {
      final section = agentPolicy.providers['openai']!;
      final runner = AgentRunner(
        policy: agentPolicy,
        provider: section,
        port: OpenAiModelProvider(policy: section, apiKey: key),
        registry: registry,
        prompts: prompts,
        guard: guard,
      );
      return runner.run(
        utterance: 'zatrzymaj',
        context: const HostContext(
          nowPlaying: 'nothing',
          device: 'Phone',
          libraryHints: 'none',
        ),
        ticket: guard.begin(),
      );
    }

    void scriptJson(Iterable<Map<String, Object?>> bodies) {
      server.script.addAll(bodies.map((b) => ScriptedReply(200, b)));
    }

    test('one tool, finish, then a reply', () async {
      scriptJson([
        callResponse('c1', 'pause_playback'),
        callResponse('c2', 'finish', {'reason': 'completed'}),
        replyResponse('Paused.'),
      ]);

      final result = await run();

      expect(result.end, AgentRunEnd.replied);
      expect(result.replyText, 'Paused.');
      expect(result.rounds, 2);
      expect(result.requests, 3);
      expect(capabilities['pause_playback']!.invocations, hasLength(1));
      expect(server.paths, everyElement('/v1/responses'));
      expect(
        server.bodies.map((b) => b['tool_choice']),
        ['required', 'required', 'none'],
      );
      for (final body in server.bodies) {
        expect(body['store'], false);
        expect(body['parallel_tool_calls'], false);
        expect(body.containsKey('temperature'), isFalse);
        expect(body['tools'], isNotEmpty);
      }
      expect(server.bodies.last['reasoning'], {'effort': 'none'});
      expect(server.bodies.first['reasoning'], {'effort': 'medium'});
      expect(
        server.headers.first.value('authorization'),
        'Bearer $secretKey',
      );
    });

    test('three mutations are dispatched once each, in order', () async {
      scriptJson([
        callResponse('c1', 'request_song', {'query': 'Queen', 'kind': 'artist'}),
        callResponse('c2', 'skip_to_next'),
        callResponse('c3', 'blacklist_current_track'),
        callResponse('c4', 'finish', {'reason': 'completed'}),
        replyResponse('Done.'),
      ]);

      final result = await run();

      expect(result.end, AgentRunEnd.replied);
      expect(result.outcomes.map((o) => o.outcome.status), [
        ToolStatus.started,
        ToolStatus.verified,
        ToolStatus.added,
        ToolStatus.finished,
      ]);
      expect(capabilities['request_song']!.invocations, [
        {'query': 'Queen', 'kind': 'artist'},
      ]);
      expect(capabilities['skip_to_next']!.invocations, hasLength(1));
      expect(capabilities['blacklist_current_track']!.invocations, hasLength(1));
      // The history grows by one call and one output per round, in order.
      final lengths = server.bodies.map((b) => (b['input']! as List).length);
      expect(lengths, [3, 5, 7, 9, 11]);
      final lastInput = server.bodies.last['input']! as List;
      expect(
        lastInput.skip(3).map((i) => (i! as Map)['call_id']),
        ['c1', 'c1', 'c2', 'c2', 'c3', 'c3', 'c4', 'c4'],
      );
    });

    test('an ask_user round speaks the question and passes the answer back',
        () async {
      dialogue.enqueue(const Answered('Kult'));
      scriptJson([
        callResponse('c1', 'ask_user', {'question': 'Kult, zespol czy album?'}),
        callResponse('c2', 'request_song', {'query': 'Kult', 'kind': 'artist'}),
        callResponse('c3', 'finish', {'reason': 'completed'}),
        replyResponse('Playing Kult.'),
      ]);

      final result = await run();

      expect(result.end, AgentRunEnd.replied);
      expect(dialogue.questions, ['Kult, zespol czy album?']);
      expect(capabilities['request_song']!.invocations, hasLength(1));
      final secondInput = server.bodies[1]['input']! as List;
      final output = (secondInput.last! as Map)['output']! as String;
      expect(output, contains('answered'));
      expect(output, contains('Kult'));
    });

    test('a retryable model fault is repeated once with the same request',
        () async {
      scriptJson([
        responseBody([reasoningItem]),
        callResponse('c1', 'finish', {'reason': 'no_action'}),
        replyResponse('Nothing to do.'),
      ]);

      final result = await run();

      expect(result.end, AgentRunEnd.replied);
      expect(result.retries, 1);
      expect(server.bodies[0], server.bodies[1]);
    });

    test('a 429 ends the run at once, with no second request', () async {
      server.script.add(const ScriptedReply(
        429,
        {
          'error': {
            'message': 'Rate limit reached in organization org_SECRET.',
            'type': 'tokens',
            'code': 'rate_limit_exceeded',
          },
        },
        {'retry-after': '17'},
      ));

      final result = await run();

      expect(result.end, AgentRunEnd.providerFailed);
      expect(result.fault!.rateLimit, RateLimitVariant.tpm);
      expect(server.bodies, hasLength(1));
      expect(result.toString(), isNot(contains('org_SECRET')));
    });

    test('an empty key ends the run with a configuration fault before any request',
        () async {
      final result = await run(key: '');

      expect(result.end, AgentRunEnd.configurationFault);
      expect(result.fault!.kind, FaultClass.configuration);
      expect(server.bodies, isEmpty);
    });
  });
}
