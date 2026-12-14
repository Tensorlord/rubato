// Groq adapter of the model provider port. Fault fixtures are the
// recorded and authored provider bodies in fixtures/groq_provider_faults.json,
// each with the class and retry flag written by hand from the provider's documented behaviour.
import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/agent_policy.dart';
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/groq_model_provider.dart';
import 'package:rubato/voice/model_provider.dart';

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

ProviderPolicy policyOf(Map<String, Object?> Function(Map<String, Object?>) f) {
  final json = copyJson(validPolicyJson());
  final sections = json['providers']! as Map<String, Object?>;
  sections['groq'] = f(sections['groq']! as Map<String, Object?>);
  return AgentPolicy.parse(jsonEncode(json), providerDescriptors)
      .providers['groq']!;
}

void main() {
  late FakeDioAdapter adapter;
  late GroqModelProvider provider;
  late ProviderPolicy policy;

  GroqModelProvider build(ProviderPolicy p, {String key = secretKey}) =>
      GroqModelProvider(
        policy: p,
        apiKey: key,
        dio: Dio(BaseOptions(baseUrl: p.baseUrl.toString()))
          ..httpClientAdapter = adapter,
      );

  setUp(() {
    adapter = FakeDioAdapter((_) async => respond(500, {}));
    policy = policyOf((s) => s);
    provider = build(policy);
  });

  group('every fault fixture maps to its class and retry flag', () {
    final fixtures = (jsonDecode(
      File('test/voice/fixtures/groq_provider_faults.json').readAsStringSync(),
    ) as Map<String, Object?>)['fixtures']! as List<Object?>;

    for (final raw in fixtures) {
      final fixture = raw! as Map<String, Object?>;
      test('${fixture['id']}', () async {
        final status = fixture['status']! as int;
        adapter.handler = (_) async {
          if (status == -1) {
            throw DioException.connectionError(
              requestOptions: RequestOptions(),
              reason: 'reset',
            );
          }
          return respond(status, fixture['body']);
        };
        final request = await sampleRequest(
          toolChoice: fixture['request_kind'] == 'final'
              ? ToolChoice.none
              : ToolChoice.required,
        );

        final result = await provider.complete(request);

        final expected = fixture['expected_class'] as String?;
        if (expected == null) {
          expect(result, isNot(isA<FaultResult>()));
          return;
        }
        expect(result, isA<FaultResult>());
        final fault = (result as FaultResult).fault;
        expect(fault.kind, faultClassNamed(expected));
        expect(fault.retryable, fixture['retryable']);
      });
    }

    test('the fixture set covers recorded and authored bodies', () {
      final sources = fixtures
          .map((f) => (f! as Map<String, Object?>)['source'])
          .toSet();
      expect(sources, {'recorded', 'authored'});
    });
  });

  group('a usable response', () {
    test('a tool round yields exactly one typed call', () async {
      adapter.handler = (_) async => respond(200, {
            'choices': [
              {
                'message': {
                  'role': 'assistant',
                  'content': null,
                  'tool_calls': [
                    {
                      'id': 'call_9',
                      'type': 'function',
                      'function': {
                        'name': 'request_song',
                        'arguments': '{"query":"Sanah","kind":"artist"}',
                      },
                    },
                  ],
                },
                'finish_reason': 'tool_calls',
              },
            ],
            'usage': {
              'prompt_tokens': 1400,
              'completion_tokens': 90,
              'completion_tokens_details': {'reasoning_tokens': 60},
              'prompt_tokens_details': {'cached_tokens': 512},
            },
          }, headers: {'x-request-id': 'req_abc'});

      final result = await provider.complete(
        await sampleRequest(toolChoice: ToolChoice.required),
      );

      final call = (result as ToolCallResult).call;
      expect(call.id, 'call_9');
      expect(call.name, 'request_song');
      expect(call.arguments, {'query': 'Sanah', 'kind': 'artist'});
      expect(result.usage!.inputTokens, 1400);
      expect(result.usage!.outputTokens, 90);
      expect(result.usage!.reasoningTokens, 60);
      expect(result.usage!.cachedTokens, 512);
      expect(result.usage!.totalTokens, 1490);
      expect(result.providerRequestId, 'req_abc');
    });

    test('the final request yields trimmed non-empty text', () async {
      adapter.handler = (_) async => respond(200, {
            'choices': [
              {
                'message': {'role': 'assistant', 'content': '  Playing Abba.\n'},
                'finish_reason': 'stop',
              },
            ],
          });

      final result = await provider.complete(
        await sampleRequest(toolChoice: ToolChoice.none),
      );

      expect((result as ReplyResult).text, 'Playing Abba.');
    });

    test('a fault of a 200 response still reports its usage', () async {
      adapter.handler = (_) async => respond(200, {
            'choices': [
              {
                'message': {'role': 'assistant', 'content': ''},
                'finish_reason': 'stop',
              },
            ],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 11},
          });

      final result = await provider.complete(
        await sampleRequest(toolChoice: ToolChoice.required),
      );

      expect((result as FaultResult).fault.kind, FaultClass.emptyResponse);
      expect(result.usage!.totalTokens, 21);
    });

    test('a body that is not the expected shape is an empty response',
        () async {
      adapter.handler = (_) async => respond(200, '<html>gateway</html>');

      final result = await provider.complete(
        await sampleRequest(toolChoice: ToolChoice.required),
      );

      expect((result as FaultResult).fault.kind, FaultClass.emptyResponse);
    });
  });

  group('rate limits', () {
    Future<ProviderFault> limited(String message, {String? retryAfter}) async {
      adapter.handler = (_) async => respond(
            429,
            {
              'error': {
                'message': message,
                'type': 'tokens',
                'code': 'rate_limit_exceeded',
              },
            },
            headers: {'retry-after': ?retryAfter},
          );
      final result = await provider.complete(
        await sampleRequest(toolChoice: ToolChoice.required),
      );
      return (result as FaultResult).fault;
    }

    test('name the variant and the advised wait, nothing else', () async {
      final fault = await limited(
        'Rate limit reached for model `m` in organization `org_SECRET` on '
        'tokens per minute (TPM): Limit 8000. Please try again in 4.5s.',
        retryAfter: '5',
      );

      expect(fault.kind, FaultClass.rateLimited);
      expect(fault.rateLimit, RateLimitVariant.tpm);
      expect(fault.retryAfter, const Duration(seconds: 5));
      expect(fault.retryable, isFalse);
      expect(fault.toString(), isNot(contains('org_SECRET')));
    });

    final variants = <String, RateLimitVariant>{
      'on requests per minute (RPM): Limit 30': RateLimitVariant.rpm,
      'on tokens per minute (TPM): Limit 8000': RateLimitVariant.tpm,
      'on requests per day (RPD): Limit 1000': RateLimitVariant.rpd,
      'on tokens per day (TPD): Limit 200000': RateLimitVariant.tpd,
      'something else entirely': RateLimitVariant.unspecified,
    };
    for (final entry in variants.entries) {
      test('${entry.key} is ${entry.value.name}', () async {
        expect((await limited(entry.key)).rateLimit, entry.value);
      });
    }

    test('a missing or non-numeric retry-after gives no wait', () async {
      expect((await limited('(TPM)')).retryAfter, isNull);
      expect((await limited('(TPM)', retryAfter: 'soon')).retryAfter, isNull);
    });
  });

  group('transport failures never throw into the loop', () {
    test('a connection failure is a network error', () async {
      adapter.handler = (_) async => throw DioException.connectionError(
            requestOptions: RequestOptions(),
            reason: 'unreachable',
          );

      final result = await provider.complete(
        await sampleRequest(toolChoice: ToolChoice.required),
      );

      expect((result as FaultResult).fault.kind, FaultClass.networkError);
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

    test('a tool round requires one non-parallel strict tool call', () async {
      await provider.complete(
        await sampleRequest(toolChoice: ToolChoice.required),
      );

      final body = bodyOf(adapter.requests.single);
      expect(body['tool_choice'], 'required');
      expect(body['parallel_tool_calls'], false);
      expect(body['reasoning_effort'], 'medium');
      expect(body['max_completion_tokens'], 1024);
      expect(body['model'], 'test-model-a');
      final tools = body['tools']! as List<Object?>;
      expect(tools, hasLength(7));
      final first = (tools.first! as Map<String, Object?>)['function']
          as Map<String, Object?>;
      expect(first['strict'], true);
      expect(first['description'], isNotEmpty);
    });

    test('the final request has no tools and no tool choice', () async {
      await provider.complete(
        await sampleRequest(toolChoice: ToolChoice.none),
      );

      final body = bodyOf(adapter.requests.single);
      expect(body.containsKey('tools'), isFalse);
      expect(body.containsKey('tool_choice'), isFalse);
      expect(body.containsKey('parallel_tool_calls'), isFalse);
    });

    test('the final request adds no message beyond the run history', () async {
      final exchanges = [
        ToolExchange(
          call: toolCall('c1', 'pause_playback'),
          resultText: '{"tool":"pause_playback","status":"verified"}',
        ),
      ];

      await provider.complete(
        await sampleRequest(toolChoice: ToolChoice.none, exchanges: exchanges),
      );
      await provider.complete(
        await sampleRequest(
          toolChoice: ToolChoice.required,
          exchanges: exchanges,
        ),
      );

      final messages = <List<Object?>>[
        for (final r in adapter.requests)
          bodyOf(r)['messages']! as List<Object?>,
      ];
      expect(messages[0], messages[1]);
      expect(messages[0], hasLength(5));
    });

    test('the history is system, host data, request, then call and result',
        () async {
      final exchanges = [
        ToolExchange(
          call: toolCall('c1', 'request_song', {'kind': 'artist', 'query': 'Q'}),
          resultText: 'RESULT-TEXT',
        ),
      ];

      await provider.complete(
        await sampleRequest(
          toolChoice: ToolChoice.required,
          exchanges: exchanges,
        ),
      );

      final messages = bodyOf(adapter.requests.single)['messages']!
          as List<Object?>;
      expect(messages.map((m) => (m! as Map)['role']), [
        'system',
        'user',
        'user',
        'assistant',
        'tool',
      ]);
      final assistant = messages[3]! as Map<String, Object?>;
      final call = (assistant['tool_calls']! as List).single as Map;
      expect(call['id'], 'c1');
      expect(
        (call['function'] as Map)['arguments'],
        '{"query":"Q","kind":"artist"}',
      );
      final tool = messages[4]! as Map<String, Object?>;
      expect(tool['tool_call_id'], 'c1');
      expect(tool['content'], 'RESULT-TEXT');
    });

    test('the temperature is sent when configured', () async {
      await provider.complete(
        await sampleRequest(toolChoice: ToolChoice.required),
      );

      expect(bodyOf(adapter.requests.single)['temperature'], 0);
    });

    test('the temperature is absent when the configuration holds null',
        () async {
      provider = build(policyOf((s) => {...s, 'temperature': null}));

      await provider.complete(
        await sampleRequest(toolChoice: ToolChoice.required),
      );
      await provider.complete(
        await sampleRequest(toolChoice: ToolChoice.none),
      );

      for (final request in adapter.requests) {
        expect(bodyOf(request).containsKey('temperature'), isFalse);
      }
    });

    test('the key travels in the authorization header only', () async {
      await provider.complete(
        await sampleRequest(toolChoice: ToolChoice.required),
      );

      final request = adapter.requests.single;
      expect(request.headers['Authorization'], 'Bearer $secretKey');
      expect(jsonEncode(request.data), isNot(contains(secretKey)));
    });

    test('the request goes to the configured base URL', () async {
      await provider.complete(
        await sampleRequest(toolChoice: ToolChoice.required),
      );

      expect(
        adapter.requests.single.uri.toString(),
        'https://groq.example.test/v1/chat/completions',
      );
    });
  });

  group('the adapter reports', () {
    test('its provider id and that a key is present', () {
      expect(provider.providerId, 'groq');
      expect(provider.keyPresent, isTrue);
    });

    test('that the key is absent when the build has none', () {
      expect(build(policy, key: '').keyPresent, isFalse);
    });

    test('and refuses a section that is not its own', () {
      final other = buildPolicy().providers['openai']!;
      expect(() => build(other), throwsArgumentError);
    });

    test('the loader rules it states: efforts and an allowed temperature', () {
      expect(
        GroqModelProvider.descriptor.acceptedEfforts,
        {'low', 'medium', 'high'},
      );
      expect(GroqModelProvider.descriptor.temperatureMustBeNull, isFalse);
    });
  });
}
