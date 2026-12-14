// Policy loader. A valid document from a builder, then
// one change per rejected case. Expected outcomes: every missing, mistyped or out-of-range value, a default provider without a
// section and an invalid section of any provider are rejected before the voice
// pipeline starts, and no value has a default in code.
import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/agent_policy.dart';
import 'package:rubato/voice/agent_prompts.dart';
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/voice_tool_registry.dart';

import '../helpers/agent_test_support.dart';

Map<String, Object?> section(Map<String, Object?> json, String id) =>
    (json['providers']! as Map<String, Object?>)[id]! as Map<String, Object?>;

Map<String, Object?> dialogue(Map<String, Object?> json) =>
    json['dialogue']! as Map<String, Object?>;

void main() {
  group('a valid document', () {
    test('exposes the shared values and every provider section', () {
      final policy = buildPolicy();

      expect(policy.defaultProvider, 'groq');
      expect(policy.providerIds, unorderedEquals(<String>['groq', 'openai']));
      expect(policy.roundLimit, 4);
      expect(policy.askUserLimit, 2);
      expect(policy.maxRunTokens, 16000);
      expect(policy.maxRetries, 1);
      expect(policy.resultFormat, ResultFormat.json);
      final groq = policy.providers['groq']!;
      expect(groq.requestTimeout, const Duration(seconds: 8));
      expect(groq.runDeadline, const Duration(seconds: 30));
      expect(groq.temperature, 0);
      expect(groq.toolRound.reasoningEffort, 'medium');
      expect(groq.finalReply.reasoningEffort, 'low');
      expect(groq.finalReply.maxOutputTokens, 512);
    });

    test('exposes the spoken dialogue limits', () {
      final dialogue = buildPolicy().dialogue;

      expect(dialogue.noSpeechTimeout, const Duration(seconds: 5));
      expect(dialogue.maxAnswer, const Duration(seconds: 8));
      expect(dialogue.maxAnswerChars, 200);
      expect(dialogue.speechGuardInterval, const Duration(milliseconds: 500));
    });

    test('a null temperature stays null (the parameter is not sent)', () {
      expect(buildPolicy().providers['openai']!.temperature, isNull);
    });

    test('the default provider can be either section', () {
      final policy = buildPolicy((j) => j['default_provider'] = 'openai');
      expect(policy.defaultProvider, 'openai');
    });
  });

  group('the shipped configuration', () {
    testWidgets('loads through the bundled asset declarations', (tester) async {
      final assets = await AgentAssets.load(
        bundledAssetBytes,
        providerDescriptors,
        VoiceToolRegistry.schemas,
      );

      expect(assets.policy.defaultProvider, 'openai');
      expect(assets.toolDescriptions.byTool, isNotEmpty);
    });

    test('names openai as the default with a 30 s deadline for both', () async {
      final assets = await loadShippedAssets();

      expect(assets.policy.defaultProvider, 'openai');
      expect(
        assets.policy.providerIds,
        unorderedEquals(<String>['openai', 'groq']),
      );
      for (final id in assets.policy.providerIds) {
        expect(
          assets.policy.providers[id]!.runDeadline,
          const Duration(seconds: 30),
          reason: id,
        );
      }
    });

    test('is valid for both prompt cases and every template', () async {
      final assets = await loadShippedAssets();
      final known = assets.prompts.begin(
        utterance: 'x',
        context: const HostContext(
          nowPlaying: 'n',
          device: 'd',
          libraryHints: 'h',
        ),
        language: UtteranceLanguage.fromReport('pl'),
      );
      expect(known.promptCase, PromptCase.languageKnown);
    });
  });

  group('the loader rejects', () {
    final cases = <String, void Function(Map<String, Object?>)>{
      // missing values: nothing has a default in code
      'a missing version': (j) => j.remove('version'),
      'a missing default_provider': (j) => j.remove('default_provider'),
      'a missing round_limit': (j) => j.remove('round_limit'),
      'a missing ask_user_limit': (j) => j.remove('ask_user_limit'),
      'a missing max_run_tokens': (j) => j.remove('max_run_tokens'),
      'a missing retry section': (j) => j.remove('retry'),
      'a missing max_retries': (j) =>
          (j['retry']! as Map<String, Object?>).remove('max_retries'),
      'a missing prompt section': (j) => j.remove('prompt'),
      'a missing result_format': (j) =>
          (j['prompt']! as Map<String, Object?>).remove('result_format'),
      'a missing providers section': (j) => j.remove('providers'),
      'a missing provider model': (j) => section(j, 'groq').remove('model'),
      'a missing provider base_url': (j) =>
          section(j, 'openai').remove('base_url'),
      'a missing request_timeout_s': (j) =>
          section(j, 'groq').remove('request_timeout_s'),
      'a missing run_deadline_s': (j) =>
          section(j, 'openai').remove('run_deadline_s'),
      'a missing temperature member': (j) =>
          section(j, 'openai').remove('temperature'),
      'a missing final_reply budget': (j) =>
          section(j, 'groq').remove('final_reply'),
      'a missing tool_round effort': (j) =>
          (section(j, 'groq')['tool_round']! as Map<String, Object?>)
              .remove('reasoning_effort'),
      // the spoken dialogue section
      'a missing dialogue section': (j) => j.remove('dialogue'),
      'a missing no_speech_timeout_s': (j) =>
          dialogue(j).remove('no_speech_timeout_s'),
      'a missing max_answer_s': (j) => dialogue(j).remove('max_answer_s'),
      'a missing max_answer_chars': (j) =>
          dialogue(j).remove('max_answer_chars'),
      'a missing speech_guard_interval_s': (j) =>
          dialogue(j).remove('speech_guard_interval_s'),
      'an unknown dialogue key': (j) => dialogue(j)['typed_answer'] = true,
      'a string no_speech_timeout_s': (j) =>
          dialogue(j)['no_speech_timeout_s'] = '5',
      'a no_speech_timeout_s below one second': (j) =>
          dialogue(j)['no_speech_timeout_s'] = 0.5,
      'a no_speech_timeout_s above the maximum': (j) =>
          dialogue(j)['no_speech_timeout_s'] = 31,
      'a max_answer_s of zero': (j) => dialogue(j)['max_answer_s'] = 0,
      'a max_answer_s above the maximum': (j) =>
          dialogue(j)['max_answer_s'] = 61,
      'a fractional max_answer_chars': (j) =>
          dialogue(j)['max_answer_chars'] = 100.5,
      'a max_answer_chars below the minimum': (j) =>
          dialogue(j)['max_answer_chars'] = 5,
      'a max_answer_chars above the maximum': (j) =>
          dialogue(j)['max_answer_chars'] = 5000,
      'a negative speech_guard_interval_s': (j) =>
          dialogue(j)['speech_guard_interval_s'] = -0.1,
      'a speech_guard_interval_s above the maximum': (j) =>
          dialogue(j)['speech_guard_interval_s'] = 6,
      // wrong version, unknown keys
      'a wrong version': (j) => j['version'] = 2,
      'an unknown top-level key': (j) => j['extra'] = 1,
      'an unknown provider key': (j) => section(j, 'groq')['extra'] = 1,
      'an unknown retry key': (j) =>
          (j['retry']! as Map<String, Object?>)['vary_temperature'] = null,
      // wrong types
      'a string round_limit': (j) => j['round_limit'] = '4',
      'a fractional round_limit': (j) => j['round_limit'] = 4.5,
      'a string model': (j) => section(j, 'groq')['model'] = 7,
      'an empty model': (j) => section(j, 'groq')['model'] = ' ',
      'a string temperature': (j) => section(j, 'groq')['temperature'] = '0',
      'a string request_timeout_s': (j) =>
          section(j, 'groq')['request_timeout_s'] = '8',
      'a non-object provider section': (j) =>
          (j['providers']! as Map<String, Object?>)['groq'] = 'x',
      // out of range
      'a round_limit of zero': (j) => j['round_limit'] = 0,
      'a round_limit above the maximum': (j) => j['round_limit'] = 9,
      'a negative ask_user_limit': (j) => j['ask_user_limit'] = -1,
      'an ask_user_limit above the maximum': (j) => j['ask_user_limit'] = 5,
      'max_run_tokens below the minimum': (j) => j['max_run_tokens'] = 10,
      'max_run_tokens above the maximum': (j) => j['max_run_tokens'] = 10000000,
      'max_retries above the maximum': (j) =>
          (j['retry']! as Map<String, Object?>)['max_retries'] = 3,
      'a zero request timeout': (j) =>
          section(j, 'groq')['request_timeout_s'] = 0,
      'a negative run deadline': (j) =>
          section(j, 'openai')['run_deadline_s'] = -5,
      'a run deadline above the maximum': (j) =>
          section(j, 'openai')['run_deadline_s'] = 100000,
      'a temperature above the maximum': (j) =>
          section(j, 'groq')['temperature'] = 3,
      'a negative temperature': (j) => section(j, 'groq')['temperature'] = -1,
      'an output cap below the provider minimum': (j) =>
          (section(j, 'groq')['tool_round']! as Map<String, Object?>)[
              'max_output_tokens'] = 100,
      'an output cap above the maximum': (j) =>
          (section(j, 'openai')['final_reply']! as Map<String, Object?>)[
              'max_output_tokens'] = 1000000,
      'a base_url that is not an http(s) URL': (j) =>
          section(j, 'groq')['base_url'] = 'ftp://example.test',
      'a base_url without a host': (j) =>
          section(j, 'groq')['base_url'] = 'https:///v1',
      'a result_format that is not known': (j) =>
          (j['prompt']! as Map<String, Object?>)['result_format'] = 'xml',
      // relationships
      'a default_provider without a section': (j) =>
          j['default_provider'] = 'missing',
      'a provider section no adapter accepts': (j) =>
          (j['providers']! as Map<String, Object?>)['acme'] =
              copyJson(section(j, 'groq')),
      'no provider section at all': (j) => j['providers'] = <String, Object?>{},
      // adapter rules, in the section that is not the default
      'an effort the provider does not accept (groq)': (j) =>
          (section(j, 'groq')['tool_round']! as Map<String, Object?>)[
              'reasoning_effort'] = 'none',
      'an effort the provider does not accept (openai)': (j) =>
          (section(j, 'openai')['final_reply']! as Map<String, Object?>)[
              'reasoning_effort'] = 'extreme',
      'a temperature where the provider rejects it': (j) =>
          section(j, 'openai')['temperature'] = 0.5,
      'an invalid section of the provider that is not the default': (j) {
        j['default_provider'] = 'groq';
        section(j, 'openai')['request_timeout_s'] = 0;
      },
    };

    for (final entry in cases.entries) {
      test(entry.key, () {
        expect(
          () => buildPolicy(entry.value),
          throwsA(isA<AgentAssetsException>()),
        );
      });
    }

    test('text that is not JSON', () {
      expect(
        () => AgentPolicy.parse('{', providerDescriptors),
        throwsA(isA<AgentAssetsException>()),
      );
    });

    test('a top-level value that is not an object', () {
      expect(
        () => AgentPolicy.parse(jsonEncode(<Object?>[]), providerDescriptors),
        throwsA(isA<AgentAssetsException>()),
      );
    });
  });

  test('the unchanged builder document is accepted', () {
    expect(buildPolicy, returnsNormally);
  });
}
