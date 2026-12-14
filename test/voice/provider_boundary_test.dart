// Architecture rule: the loop, the registry, the
// protocol, the policy and the prompt loader know no provider name and no wire
// shape; both live in the adapters and in the configuration asset only.
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

void main() {
  const providerNeutralFiles = <String>[
    'agent_policy.dart',
    'agent_prompts.dart',
    'agent_protocol.dart',
    'agent_runner.dart',
    'model_provider.dart',
    'voice_tool_registry.dart',
  ];
  const forbidden = <String>[
    'groq',
    'openai',
    'gpt-',
    '/chat/completions',
    '/responses',
    'tool_calls',
    'function_call',
    'max_completion_tokens',
    'x-request-id',
  ];

  for (final file in providerNeutralFiles) {
    test('$file names no provider and no wire shape', () {
      final source = File('lib/voice/$file').readAsStringSync().toLowerCase();
      for (final term in forbidden) {
        expect(source, isNot(contains(term)), reason: '$file contains $term');
      }
    });
  }
}
