import 'agent_prompts.dart';
import 'agent_protocol.dart';
import 'voice_run_guard.dart';

/// The fixed registry of the tools the agent may call. It
/// owns the code schemas, carries the model-facing descriptions it was given
/// as data, and dispatches a call that the protocol already validated. It is
/// not a parser and not a shell.

/// A capability behind one mutating tool (playback, blacklist, song request).
/// The composition wires the real ones; [UnavailableToolCapability] stands in
/// where a test needs a tool that does nothing.
abstract interface class ToolCapability {
  /// Carries out the call for the run of [run]. The capability consults the
  /// ticket after each await and immediately before each request that changes
  /// something. When the run was retired before
  /// anything was sent it throws [VoiceRunRetired]; any other exception means
  /// the result is not known.
  Future<ToolOutcome> invoke(
    Map<String, Object?> arguments,
    VoiceRunTicket run,
  );
}

/// Stub capability: nothing is available.
class UnavailableToolCapability implements ToolCapability {
  const UnavailableToolCapability();

  @override
  Future<ToolOutcome> invoke(
    Map<String, Object?> arguments,
    VoiceRunTicket run,
  ) async =>
      const ToolOutcome.unavailable();
}

/// How a spoken question ended.
sealed class DialogueAnswer {
  const DialogueAnswer();
}

/// The user answered; [text] is untrusted speech-to-text.
final class Answered extends DialogueAnswer {
  const Answered(this.text);

  final String text;
}

final class NoAnswer extends DialogueAnswer {
  const NoAnswer();
}

final class AnswerUnavailable extends DialogueAnswer {
  const AnswerUnavailable();
}

final class QuestionNotDelivered extends DialogueAnswer {
  const QuestionNotDelivered();
}

/// Port of the spoken clarification dialogue (implemented over speech and
/// capture). The run deadline clock is stopped by the runner for the whole
/// call: the question being spoken and the answer being captured.
abstract interface class DialoguePort {
  Future<DialogueAnswer> ask(String question);
}

/// Dialogue fake for the host tests: answers from a script and records the
/// questions.
class FakeDialoguePort implements DialoguePort {
  FakeDialoguePort([Iterable<DialogueAnswer> answers = const <DialogueAnswer>[]])
      : _answers = List<DialogueAnswer>.of(answers);

  final List<DialogueAnswer> _answers;
  final List<String> questions = <String>[];

  void enqueue(DialogueAnswer answer) => _answers.add(answer);

  /// Runs while the question is being asked (a test advances a fake clock
  /// here to simulate a long question and answer).
  Future<void> Function()? whileAsking;

  @override
  Future<DialogueAnswer> ask(String question) async {
    questions.add(question);
    await whileAsking?.call();
    if (_answers.isEmpty) return const NoAnswer();
    return _answers.removeAt(0);
  }
}

const String finishToolName = 'finish';
const String askUserToolName = 'ask_user';

class VoiceToolRegistry {
  /// Wires the capability of every mutating tool, the dialogue and the
  /// descriptions. Throws [ArgumentError] when a mutating tool has no
  /// capability or the descriptions do not cover the schemas.
  VoiceToolRegistry({
    required ToolDescriptions descriptions,
    required Map<String, ToolCapability> capabilities,
    required this._dialogue,
  })  : _capabilities = Map<String, ToolCapability>.unmodifiable(capabilities),
        definitions = List<ToolDefinition>.unmodifiable(<ToolDefinition>[
          for (final schema in schemas)
            _definition(schema, descriptions),
        ]) {
    for (final schema in schemas.where((s) => s.mutating)) {
      if (!_capabilities.containsKey(schema.name)) {
        throw ArgumentError('no capability for ${schema.name}');
      }
    }
    declared = Map<String, ToolDefinition>.unmodifiable(<String, ToolDefinition>{
      for (final definition in definitions) definition.name: definition,
    });
  }

  /// A registry whose mutating tools answer `unavailable`.
  VoiceToolRegistry.stubbed({
    required ToolDescriptions descriptions,
    required DialoguePort dialogue,
  }) : this(
          descriptions: descriptions,
          capabilities: <String, ToolCapability>{
            for (final schema in schemas.where((s) => s.mutating))
              schema.name: const UnavailableToolCapability(),
          },
          dialogue: dialogue,
        );

  /// The code-owned schemas. The names are the contract with
  /// `tool_descriptions.json`.
  static const List<ToolSchema> schemas = <ToolSchema>[
    ToolSchema('pause_playback', mutating: true),
    ToolSchema('resume_playback', mutating: true),
    ToolSchema('skip_to_next', mutating: true),
    ToolSchema(
      'request_song',
      mutating: true,
      parameters: <ToolParameter>[
        ToolParameter('query', minLength: 1, maxLength: 120),
        ToolParameter(
          'kind',
          allowedValues: <String>['track', 'artist', 'album', 'playlist'],
        ),
      ],
    ),
    ToolSchema('blacklist_current_track', mutating: true),
    ToolSchema(
      askUserToolName,
      parameters: <ToolParameter>[
        ToolParameter('question', minLength: 1, maxLength: 200),
      ],
    ),
    ToolSchema(
      finishToolName,
      parameters: <ToolParameter>[
        ToolParameter(
          'reason',
          allowedValues: <String>['completed', 'no_action'],
        ),
      ],
    ),
  ];

  final Map<String, ToolCapability> _capabilities;
  final DialoguePort _dialogue;

  /// The tools as every request declares them, with the given descriptions.
  final List<ToolDefinition> definitions;

  /// The same tools by name.
  late final Map<String, ToolDefinition> declared;

  static ToolDefinition _definition(
    ToolSchema schema,
    ToolDescriptions descriptions,
  ) {
    final description = descriptions.byTool[schema.name];
    if (description == null) {
      throw ArgumentError('no description for ${schema.name}');
    }
    return ToolDefinition(
      schema: schema,
      description: description.description,
      parameterDescriptions: description.parameters,
    );
  }

  bool isMutating(String name) => declared[name]?.schema.mutating ?? false;

  /// Dispatches a call that passed [checkToolCall] for the run of [run]. A
  /// mutating tool's exception propagates (the caller records the result as
  /// unknown); a failed dialogue is an `answer_unavailable` outcome.
  Future<ToolOutcome> dispatch(ModelToolCall call, VoiceRunTicket run) async {
    switch (call.name) {
      case finishToolName:
        return const ToolOutcome(ToolStatus.finished);
      case askUserToolName:
        return _ask(call.arguments['question']! as String);
      default:
        final capability = _capabilities[call.name];
        if (capability == null) {
          throw StateError('call of an undeclared tool reached the registry');
        }
        return capability.invoke(call.arguments, run);
    }
  }

  Future<ToolOutcome> _ask(String question) async {
    final DialogueAnswer answer;
    try {
      answer = await _dialogue.ask(question);
    } on Object {
      return const ToolOutcome(ToolStatus.answerUnavailable);
    }
    return switch (answer) {
      Answered(:final text) => ToolOutcome(
          ToolStatus.answered,
          detail: <String, Object?>{'text': text},
        ),
      NoAnswer() => const ToolOutcome(ToolStatus.noAnswer),
      AnswerUnavailable() => const ToolOutcome(ToolStatus.answerUnavailable),
      QuestionNotDelivered() => const ToolOutcome(
          ToolStatus.questionNotDelivered,
        ),
    };
  }
}
