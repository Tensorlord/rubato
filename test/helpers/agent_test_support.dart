import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:rubato/voice/agent_policy.dart';
import 'package:rubato/voice/agent_prompts.dart';
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/agent_runner.dart';
import 'package:rubato/voice/groq_model_provider.dart';
import 'package:rubato/voice/model_provider.dart';
import 'package:rubato/voice/openai_model_provider.dart';
import 'package:rubato/voice/voice_agent.dart';
import 'package:rubato/voice/voice_run_guard.dart';
import 'package:rubato/voice/voice_tool_registry.dart';

/// Reads a bundled asset from the repository working tree, as the asset bundle
/// would deliver it (tests run with the project root as working directory).
Future<Uint8List> diskAssetLoader(String asset) => File(asset).readAsBytes();

/// An asset loader over an in-memory map; a path that is absent fails like a
/// missing bundled asset.
AssetBytesLoader memoryAssetLoader(Map<String, List<int>> files) =>
    (asset) async {
      final bytes = files[asset];
      if (bytes == null) throw StateError('no such asset: $asset');
      return Uint8List.fromList(bytes);
    };

final List<ProviderDescriptor> providerDescriptors = <ProviderDescriptor>[
  GroqModelProvider.descriptor,
  OpenAiProviderDescriptor.value,
];

/// Every asset file of the shipped configuration and prompt texts, by path.
Future<Map<String, List<int>>> shippedAssetFiles() async {
  final files = <String, List<int>>{
    agentPolicyAsset: await File(agentPolicyAsset).readAsBytes(),
  };
  await for (final entity in Directory(promptAssetDirectory).list()) {
    if (entity is File) {
      final name = entity.path.replaceAll('\\', '/').split('/').last;
      files['$promptAssetDirectory$name'] = await entity.readAsBytes();
    }
  }
  return files;
}

Future<AgentAssets> loadShippedAssets() => AgentAssets.load(
      diskAssetLoader,
      providerDescriptors,
      VoiceToolRegistry.schemas,
    );

/// A valid policy document; negative cases change one thing in a copy.
Map<String, Object?> validPolicyJson() => <String, Object?>{
      'version': 1,
      'default_provider': 'groq',
      'round_limit': 4,
      'ask_user_limit': 2,
      'max_run_tokens': 16000,
      'retry': <String, Object?>{'max_retries': 1},
      'prompt': <String, Object?>{
        'components': <String, Object?>{
          'language_known': <String>[
            'run_phases.txt',
            'tool_results.txt',
            'decisions.txt',
            'examples_language_given.txt',
            'reply_phase_language_given.txt',
          ],
          'language_unknown': <String>[
            'run_phases.txt',
            'tool_results.txt',
            'decisions.txt',
            'examples.txt',
            'reply_phase.txt',
          ],
        },
        'result_format': 'json',
      },
      'dialogue': <String, Object?>{
        'no_speech_timeout_s': 5,
        'max_answer_s': 8,
        'max_answer_chars': 200,
        'speech_guard_interval_s': 0.5,
      },
      'providers': <String, Object?>{
        'groq': <String, Object?>{
          'base_url': 'https://groq.example.test/v1',
          'model': 'test-model-a',
          'request_timeout_s': 8,
          'run_deadline_s': 30,
          'temperature': 0,
          'tool_round': <String, Object?>{
            'reasoning_effort': 'medium',
            'max_output_tokens': 1024,
          },
          'final_reply': <String, Object?>{
            'reasoning_effort': 'low',
            'max_output_tokens': 512,
          },
        },
        'openai': <String, Object?>{
          'base_url': 'https://openai.example.test/v1',
          'model': 'test-model-b',
          'request_timeout_s': 8,
          'run_deadline_s': 30,
          'temperature': null,
          'tool_round': <String, Object?>{
            'reasoning_effort': 'medium',
            'max_output_tokens': 1024,
          },
          'final_reply': <String, Object?>{
            'reasoning_effort': 'none',
            'max_output_tokens': 512,
          },
        },
      },
    };

/// A deep copy of [json] that a case can change freely.
Map<String, Object?> copyJson(Map<String, Object?> json) =>
    jsonDecode(jsonEncode(json)) as Map<String, Object?>;

/// A parsed policy built from [validPolicyJson] with an optional change.
AgentPolicy buildPolicy([void Function(Map<String, Object?> json)? change]) {
  final json = copyJson(validPolicyJson());
  change?.call(json);
  return AgentPolicy.parse(jsonEncode(json), providerDescriptors);
}

ModelToolCall toolCall(
  String id,
  String name, [
  Map<String, Object?> arguments = const <String, Object?>{},
]) =>
    ModelToolCall(id: id, name: name, arguments: arguments);

ToolCallResult callResult(
  String id,
  String name, [
  Map<String, Object?> arguments = const <String, Object?>{},
  ModelUsage? usage,
]) =>
    ToolCallResult(toolCall(id, name, arguments), usage: usage);

FaultResult faultResult(FaultClass kind, {ModelUsage? usage}) =>
    FaultResult(ProviderFault(kind), usage: usage);

const ModelUsage unitUsage = ModelUsage(inputTokens: 100, outputTokens: 20);

/// A request over the shipped tool definitions.
Future<ModelRequest> sampleRequest({
  required ToolChoice toolChoice,
  List<ToolExchange> exchanges = const <ToolExchange>[],
  Duration timeout = const Duration(seconds: 8),
}) async {
  final assets = await loadShippedAssets();
  final registry = VoiceToolRegistry.stubbed(
    descriptions: assets.toolDescriptions,
    dialogue: FakeDialoguePort(),
  );
  return ModelRequest(
    systemText: 'system text',
    hostData: 'host data',
    requestText: 'request text',
    exchanges: exchanges,
    tools: registry.definitions,
    toolChoice: toolChoice,
    reasoningEffort: 'medium',
    maxOutputTokens: 1024,
    timeout: timeout,
  );
}

/// The report of a finished agent run for the controller tests.
AgentRunReport agentReport({
  String providerId = 'openai',
  AgentRunEnd end = AgentRunEnd.replied,
  String? reply = 'Done.',
  List<OutcomeRecord> outcomes = const <OutcomeRecord>[],
  ProviderFault? fault,
}) => AgentRunReport(
  providerId: providerId,
  result: AgentRunResult(
    end: end,
    outcomes: outcomes,
    rounds: outcomes.length,
    requests: 1,
    retries: 0,
    tokensUsed: 0,
    replyText: reply,
    fault: fault,
  ),
);

/// A ticket of a run that nothing retires, for a test that calls a capability
/// or the registry directly.
VoiceRunTicket liveRun() => VoiceRunGuard().begin();
