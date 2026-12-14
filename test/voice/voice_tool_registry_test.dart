// Tool registry: the
// definitions it declares carry the descriptions it was given, stubs answer
// typed unavailable, and the ask_user and finish contracts hold against a fake
// dialogue port.
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/agent_prompts.dart';
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/voice_tool_registry.dart';

import '../helpers/agent_test_support.dart';

class _ThrowingDialogue implements DialoguePort {
  @override
  Future<DialogueAnswer> ask(String question) => throw StateError('speech');
}

void main() {
  late ToolDescriptions descriptions;

  setUp(() async => descriptions = (await loadShippedAssets()).toolDescriptions);

  VoiceToolRegistry stubbed([DialoguePort? dialogue]) =>
      VoiceToolRegistry.stubbed(
        descriptions: descriptions,
        dialogue: dialogue ?? FakeDialoguePort(),
      );

  group('the declared tools', () {
    test('carry the descriptions of the supplied set', () {
      final supplied = ToolDescriptions({
        for (final schema in VoiceToolRegistry.schemas)
          schema.name: ToolDescription('desc of ${schema.name}', {
            for (final p in schema.parameters)
              p.name: 'param ${schema.name}.${p.name}',
          }),
      });

      final registry = VoiceToolRegistry.stubbed(
        descriptions: supplied,
        dialogue: FakeDialoguePort(),
      );

      for (final definition in registry.definitions) {
        expect(definition.description, 'desc of ${definition.name}');
      }
      final song = registry.declared['request_song']!.argumentsJsonSchema;
      final properties = song['properties']! as Map<String, Object?>;
      expect(
        (properties['query']! as Map<String, Object?>)['description'],
        'param request_song.query',
      );
    });

    test('render a JSON schema with exactly the declared bounds', () {
      final registry = stubbed();

      expect(registry.declared['request_song']!.argumentsJsonSchema, {
        'type': 'object',
        'properties': {
          'query': {
            'type': 'string',
            'minLength': 1,
            'maxLength': 120,
            'description':
                descriptions.byTool['request_song']!.parameters['query'],
          },
          'kind': {
            'type': 'string',
            'enum': ['track', 'artist', 'album', 'playlist'],
            'description':
                descriptions.byTool['request_song']!.parameters['kind'],
          },
        },
        'additionalProperties': false,
        'required': ['query', 'kind'],
      });
    });

    test('a tool without parameters has no required member', () {
      final schema = stubbed().declared['pause_playback']!.argumentsJsonSchema;

      expect(schema.containsKey('required'), isFalse);
      expect(schema['properties'], isEmpty);
    });

    test('are the seven documented tools', () {
      expect(
        stubbed().definitions.map((d) => d.name),
        unorderedEquals(<String>[
          'pause_playback',
          'resume_playback',
          'skip_to_next',
          'request_song',
          'blacklist_current_track',
          'ask_user',
          'finish',
        ]),
      );
    });

    test('are refused when the descriptions do not cover the schemas', () {
      expect(
        () => VoiceToolRegistry.stubbed(
          descriptions: const ToolDescriptions({}),
          dialogue: FakeDialoguePort(),
        ),
        throwsArgumentError,
      );
    });

    test('are refused when a mutating tool has no capability', () {
      expect(
        () => VoiceToolRegistry(
          descriptions: descriptions,
          capabilities: const {},
          dialogue: FakeDialoguePort(),
        ),
        throwsArgumentError,
      );
    });
  });

  group('dispatch', () {
    test('a stubbed mutating tool answers typed unavailable', () async {
      final registry = stubbed();
      for (final name in <String>[
        'pause_playback',
        'resume_playback',
        'skip_to_next',
        'blacklist_current_track',
      ]) {
        final outcome = await registry.dispatch(toolCall('c', name), liveRun());
        expect(outcome.status, ToolStatus.unavailable, reason: name);
      }
      final song = await registry.dispatch(
        toolCall('c', 'request_song', {'query': 'Abba', 'kind': 'artist'}),
        liveRun(),
      );
      expect(song.status, ToolStatus.unavailable);
    });

    test('finish ends with the finished status', () async {
      final outcome = await stubbed().dispatch(
        toolCall('c', 'finish', {'reason': 'no_action'}),
        liveRun(),
      );
      expect(outcome.status, ToolStatus.finished);
    });

    test('ask_user speaks the question and returns the answer as data',
        () async {
      final dialogue = FakeDialoguePort([const Answered('the band')]);

      final outcome = await stubbed(dialogue).dispatch(
        toolCall('c', 'ask_user', {'question': 'Abba, the band or the album?'}),
        liveRun(),
      );

      expect(dialogue.questions, ['Abba, the band or the album?']);
      expect(outcome.status, ToolStatus.answered);
      expect(outcome.detail, {'text': 'the band'});
    });

    final typed = <String, (DialogueAnswer, ToolStatus)>{
      'no answer': (const NoAnswer(), ToolStatus.noAnswer),
      'an unavailable answer path': (
        const AnswerUnavailable(),
        ToolStatus.answerUnavailable,
      ),
      'a question that was not delivered': (
        const QuestionNotDelivered(),
        ToolStatus.questionNotDelivered,
      ),
    };
    for (final entry in typed.entries) {
      test('ask_user maps ${entry.key} to its typed status', () async {
        final outcome = await stubbed(FakeDialoguePort([entry.value.$1]))
            .dispatch(toolCall('c', 'ask_user', {'question': 'q'}), liveRun());
        expect(outcome.status, entry.value.$2);
        expect(outcome.detail, isNull);
      });
    }

    test('ask_user with a failing dialogue is answer_unavailable', () async {
      final outcome = await stubbed(_ThrowingDialogue())
          .dispatch(toolCall('c', 'ask_user', {'question': 'q'}), liveRun());
      expect(outcome.status, ToolStatus.answerUnavailable);
    });

    test('a call of an undeclared tool is a programming error', () {
      expect(
        () => stubbed().dispatch(toolCall('c', 'play_everything'), liveRun()),
        throwsStateError,
      );
    });
  });
}
