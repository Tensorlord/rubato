import 'dart:async';

import 'agent_policy.dart';
import 'agent_prompts.dart';
import 'agent_protocol.dart';
import 'model_provider.dart';
import 'voice_run_guard.dart';
import 'voice_tool_registry.dart';

/// The bounded multi-round tool loop over the model provider port. It depends on the port, the registry and the run-generation fence
/// only; no provider name and no wire shape appears here.

/// Monotonic time source of the run deadline; tests supply a fake.
typedef MonotonicClock = Duration Function();

/// The run deadline: a budget that is spent while the clock runs and does not
/// move while it is paused (the spoken question and the user's answer).
class RunDeadline {
  RunDeadline(this._total, this._now) : _runningSince = _now();

  final Duration _total;
  final MonotonicClock _now;
  Duration _spent = Duration.zero;
  Duration? _runningSince;

  /// Stops the clock; a second call has no effect.
  void pause() {
    final since = _runningSince;
    if (since == null) return;
    _spent += _now() - since;
    _runningSince = null;
  }

  /// Resumes the clock after [pause]; a call while running has no effect.
  void resume() => _runningSince ??= _now();

  Duration get remaining {
    final since = _runningSince;
    final spent = since == null ? _spent : _spent + (_now() - since);
    return _total - spent;
  }

  bool get expired => remaining <= Duration.zero;
}

/// How a run ended. Everything but [replied] and [cancelled] ends visibly with
/// every trusted outcome kept.
enum AgentRunEnd {
  /// A usable final reply was produced.
  replied,

  /// A tool round failed for good (after the retry, or not retryable).
  providerFailed,

  /// The tools-disabled final request failed for good.
  replyFailed,

  /// `max_run_tokens` was reached before the next request.
  budgetExhausted,

  /// The provider in effect has no key; no request was made.
  configurationFault,

  /// The run generation was retired.
  cancelled,
}

/// One verified local outcome of a run, in order.
class OutcomeRecord {
  const OutcomeRecord({
    required this.outcome,
    this.step,
    this.callId,
    this.tool,
    this.arguments,
  });

  final ToolOutcome outcome;

  /// One-based tool-enabled request the outcome answers; null for an outcome
  /// the host made without a call (the round limit).
  final int? step;
  final String? callId;
  final String? tool;
  final Map<String, Object?>? arguments;
}

class AgentRunResult {
  const AgentRunResult({
    required this.end,
    required this.outcomes,
    required this.rounds,
    required this.requests,
    required this.retries,
    required this.tokensUsed,
    this.replyText,
    this.fault,
    this.limit,
    this.finishReason,
  });

  final AgentRunEnd end;
  final List<OutcomeRecord> outcomes;

  /// Tool-enabled requests that returned a usable call.
  final int rounds;

  /// Requests sent, retries and the final request included.
  final int requests;
  final int retries;
  final int tokensUsed;
  final String? replyText;
  final ProviderFault? fault;

  /// Set when the host stopped dispatching at the round limit or the deadline.
  final LimitKind? limit;

  /// The `reason` of the `finish` call, when the model finished.
  final String? finishReason;
}

class AgentRunner {
  AgentRunner({
    required this.policy,
    required this.provider,
    required this.port,
    required this.registry,
    required this.prompts,
    required this.guard,
    MonotonicClock? clock,
  }) : _clock = clock ?? _stopwatchClock() {
    if (provider.id != port.providerId) {
      throw ArgumentError('the provider section and the port differ');
    }
  }

  final AgentPolicy policy;

  /// The section of the provider the run starts with and keeps to the end.
  final ProviderPolicy provider;
  final ModelProvider port;
  final VoiceToolRegistry registry;
  final AgentPrompts prompts;
  final VoiceRunGuard guard;
  final MonotonicClock _clock;

  static MonotonicClock _stopwatchClock() {
    final watch = Stopwatch()..start();
    return () => watch.elapsed;
  }

  /// Runs one utterance. The prompt manual and the request template are chosen
  /// once, from whether [language] is given, and every request of the run
  /// carries them.
  Future<AgentRunResult> run({
    required String utterance,
    required HostContext context,
    required VoiceRunTicket ticket,
    UtteranceLanguage? language,
  }) {
    final run = _Run(
      runner: this,
      ticket: ticket,
      prompt: prompts.begin(
        utterance: utterance,
        context: context,
        language: language,
      ),
      deadline: RunDeadline(provider.runDeadline, _clock),
    );
    return run.execute();
  }
}

/// One tool-enabled request and what the host did with it.
class _Step {
  const _Step(this.call, this.outcome, this.number, [this.limit]);

  final ModelToolCall call;
  final ToolOutcome outcome;
  final int number;
  final LimitKind? limit;

  _Step withLimit(LimitKind kind) => _Step(call, outcome, number, kind);
}

sealed class _RequestResult {
  const _RequestResult();
}

final class _Usable extends _RequestResult {
  const _Usable(this.result);

  final ModelResult result;
}

/// A tool-enabled request ran into the run deadline: its timeout was clipped
/// to the time left and fired. The host stops dispatching like at the loop
/// top.
final class _DeadlineReached extends _RequestResult {
  const _DeadlineReached();
}

final class _Stopped extends _RequestResult {
  const _Stopped(this.end, this.fault);

  final AgentRunEnd end;
  final ProviderFault? fault;
}

class _Run {
  _Run({
    required this.runner,
    required this.ticket,
    required this.prompt,
    required this.deadline,
  });

  final AgentRunner runner;
  final VoiceRunTicket ticket;
  final RunPrompt prompt;
  final RunDeadline deadline;

  final List<_Step> _steps = <_Step>[];
  final List<OutcomeRecord> _outcomes = <OutcomeRecord>[];
  final Set<String> _seenCallIds = <String>{};
  int _rounds = 0;
  int _requests = 0;
  int _retries = 0;
  int _tokens = 0;
  int _askUserCalls = 0;
  bool _mutationsStopped = false;
  LimitKind? _limit;
  String? _finishReason;

  AgentPolicy get _policy => runner.policy;

  Future<AgentRunResult> execute() async {
    try {
      return await _loop();
    } on VoiceRunRetired {
      return _result(AgentRunEnd.cancelled);
    }
  }

  Future<AgentRunResult> _loop() async {
    if (!runner.port.keyPresent) {
      return _result(
        AgentRunEnd.configurationFault,
        fault: const ProviderFault(FaultClass.configuration),
      );
    }
    ticket.ensureCurrent();

    while (true) {
      if (_rounds >= _policy.roundLimit) {
        _markLimit(LimitKind.rounds);
        break;
      }
      if (deadline.expired) {
        _markLimit(LimitKind.deadline);
        break;
      }
      final request = await _request(ToolChoice.required);
      if (request is _DeadlineReached) {
        _markLimit(LimitKind.deadline);
        break;
      }
      if (request is _Stopped) {
        return _result(request.end, fault: request.fault);
      }
      final call = ((request as _Usable).result as ToolCallResult).call;
      _rounds++;
      _seenCallIds.add(call.id);
      final reachedEnd = await _dispatch(call, _rounds);
      if (reachedEnd) break;
      if (_rounds >= _policy.roundLimit) {
        _markLimit(LimitKind.rounds);
        break;
      }
    }

    final reply = await _request(ToolChoice.none);
    if (reply is _Stopped) {
      return _result(
        reply.end == AgentRunEnd.providerFailed
            ? AgentRunEnd.replyFailed
            : reply.end,
        fault: reply.fault,
      );
    }
    final text = ((reply as _Usable).result as ReplyResult).text.trim();
    return _result(AgentRunEnd.replied, replyText: text);
  }

  /// Handles one valid call. Returns true when the tool phase is over
  /// (`finish`, or the host stopped dispatching).
  Future<bool> _dispatch(ModelToolCall call, int step) async {
    if (call.name == finishToolName) {
      _finishReason = call.arguments['reason'] as String?;
      _record(call, step, const ToolOutcome(ToolStatus.finished));
      return true;
    }
    if (deadline.expired) {
      _record(call, step, const ToolOutcome(ToolStatus.limitReached));
      _limit = LimitKind.deadline;
      _steps[_steps.length - 1] = _steps.last.withLimit(LimitKind.deadline);
      return true;
    }

    final ToolOutcome outcome;
    if (runner.registry.isMutating(call.name)) {
      outcome = await _dispatchMutation(call);
    } else {
      outcome = await _dispatchAskUser(call);
    }
    // A mutation that was sent is reported even when the run was retired
    // while it was in flight; nothing after this point runs for a retired run.
    _record(call, step, outcome);
    ticket.ensureCurrent();
    return false;
  }

  Future<ToolOutcome> _dispatchMutation(ModelToolCall call) async {
    if (_mutationsStopped) {
      return const ToolOutcome(ToolStatus.notExecuted);
    }
    final dispatch = await runner.guard.dispatchMutation(
      ticket,
      () => runner.registry.dispatch(call, ticket),
    );
    final ToolOutcome outcome = switch (dispatch) {
      MutationRejected(:final reason) => throw VoiceRunRetired(reason),
      MutationCompleted(:final result) => result,
      MutationUnknown() => const ToolOutcome(ToolStatus.unknown),
    };
    if (outcome.status == ToolStatus.unknown) _mutationsStopped = true;
    return outcome;
  }

  Future<ToolOutcome> _dispatchAskUser(ModelToolCall call) async {
    _askUserCalls++;
    if (_askUserCalls > _policy.askUserLimit) {
      return const ToolOutcome(ToolStatus.clarificationLimitReached);
    }
    // The time of the spoken question and the user's answer is not counted.
    deadline.pause();
    try {
      return await runner.guard.checked(
        ticket,
        () => runner.registry.dispatch(call, ticket),
      );
    } finally {
      deadline.resume();
    }
  }

  void _record(ModelToolCall call, int step, ToolOutcome outcome) {
    _steps.add(_Step(call, outcome, step));
    _outcomes.add(
      OutcomeRecord(
        outcome: outcome,
        step: step,
        callId: call.id,
        tool: call.name,
        arguments: call.arguments,
      ),
    );
  }

  /// The host stops dispatching: the newest result carries the note and a
  /// typed `limit_reached` outcome is recorded.
  void _markLimit(LimitKind kind) {
    _limit = kind;
    if (_steps.isNotEmpty) {
      _steps[_steps.length - 1] = _steps.last.withLimit(kind);
    }
    _outcomes.add(const OutcomeRecord(outcome: ToolOutcome(ToolStatus.limitReached)));
  }

  /// One logical request with the same-request retry. Returns a usable result
  /// or the reason the run stops.
  Future<_RequestResult> _request(ToolChoice choice) async {
    final budget = choice == ToolChoice.required
        ? runner.provider.toolRound
        : runner.provider.finalReply;
    var attempt = 0;
    while (true) {
      if (_tokens >= _policy.maxRunTokens) {
        return const _Stopped(AgentRunEnd.budgetExhausted, null);
      }
      // A tool round never outlives the run deadline: its timeout is the
      // smaller of the request timeout and the time left (the loop and the
      // retry only ask while time is left). The final reply is asked for after
      // the deadline too and always has the full request timeout of its own,
      // whatever time is left.
      final requestTimeout = runner.provider.requestTimeout;
      final left = deadline.remaining;
      final timeout = choice == ToolChoice.none || left > requestTimeout
          ? requestTimeout
          : left;
      final result = await runner.guard.checked(
        ticket,
        () => runner.port.complete(
          ModelRequest(
            systemText: prompt.systemText,
            hostData: prompt.hostData,
            requestText: prompt.requestText,
            exchanges: _exchanges(),
            tools: runner.registry.definitions,
            toolChoice: choice,
            reasoningEffort: budget.reasoningEffort,
            maxOutputTokens: budget.maxOutputTokens,
            timeout: timeout,
          ),
        ),
      );
      _requests++;
      _tokens += result.usage?.totalTokens ?? 0;

      final fault = _faultOf(result, choice);
      if (fault == null) return _Usable(result);
      // The clipped timeout of a tool round fired because the deadline came
      // (the adapter reports a timeout as a transport fault): that is the
      // run deadline, not an unreachable provider.
      if (choice == ToolChoice.required &&
          fault.kind == FaultClass.networkError &&
          deadline.expired) {
        return const _DeadlineReached();
      }
      final mayRetry = fault.retryable &&
          attempt < _policy.maxRetries &&
          !deadline.expired &&
          _tokens < _policy.maxRunTokens;
      if (!mayRetry) {
        return _Stopped(AgentRunEnd.providerFailed, fault);
      }
      attempt++;
      _retries++;
    }
  }

  /// The fault of a result, or null when it is usable. The runner checks what
  /// the port returned itself: a port is never trusted to have validated.
  ProviderFault? _faultOf(ModelResult result, ToolChoice choice) {
    switch (result) {
      case FaultResult(:final fault):
        return fault;
      case ToolCallResult(:final call):
        if (choice == ToolChoice.none) {
          return const ProviderFault(FaultClass.toolCallInFinal);
        }
        final fault = checkToolCall(call, runner.registry.declared);
        if (fault != null) return ProviderFault(fault);
        if (_seenCallIds.contains(call.id)) {
          return const ProviderFault(FaultClass.duplicateCallId);
        }
        return null;
      case ReplyResult(:final text):
        if (choice == ToolChoice.required) {
          return const ProviderFault(FaultClass.textWithoutCall);
        }
        if (!isUsableReplyText(text, runner.registry.declared.keys)) {
          return const ProviderFault(FaultClass.invalidReply);
        }
        return null;
    }
  }

  List<ToolExchange> _exchanges() => <ToolExchange>[
        for (final step in _steps)
          ToolExchange(
            call: step.call,
            resultText: renderToolResult(
              tool: step.call.name,
              outcome: step.outcome,
              step: step.number,
              roundsLeft: _policy.roundLimit - step.number,
              format: _policy.resultFormat,
              limit: step.limit,
            ),
          ),
      ];

  AgentRunResult _result(
    AgentRunEnd end, {
    ProviderFault? fault,
    String? replyText,
  }) =>
      AgentRunResult(
        end: end,
        outcomes: List<OutcomeRecord>.unmodifiable(_outcomes),
        rounds: _rounds,
        requests: _requests,
        retries: _retries,
        tokensUsed: _tokens,
        replyText: replyText,
        fault: fault,
        limit: _limit,
        finishReason: _finishReason,
      );
}
