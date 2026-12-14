import 'dart:async';

import 'package:dio/dio.dart';

import 'stt_engine.dart';

/// Admission token shared with downstream command dispatch.
class CommandValidity {
  final CancelToken requestToken = CancelToken();
  final Completer<void> _cancelled = Completer<void>();
  final Set<Future<void>> _resources = {};
  final List<void Function()> _cancelHooks = <void Function()>[];

  bool get isValid => !_cancelled.isCompleted;
  Future<void> get cancelled => _cancelled.future;

  /// Runs [hook] at once when the command is cancelled (synchronously, in
  /// the same turn as [cancel]), or immediately when it already was. The
  /// dispatch fence of the agent run uses it, so no mutation can leave in the
  /// gap between a cancellation and the next microtask.
  void onCancel(void Function() hook) {
    if (!isValid) {
      hook();
      return;
    }
    _cancelHooks.add(hook);
  }

  /// Drops the cancellation hooks of a command that ended by itself: the
  /// final release of its resources is not a cancellation of the run.
  void completeWithoutCancellation() => _cancelHooks.clear();

  void cancel() {
    if (!isValid) return;
    _cancelled.complete();
    requestToken.cancel();
    final hooks = List<void Function()>.of(_cancelHooks);
    _cancelHooks.clear();
    for (final hook in hooks) {
      hook();
    }
  }

  void check() {
    if (!isValid) throw const CommandCancelled();
  }

  void trackResource(Future<Object?> operation) {
    final settled = operation.then<void>(
      (_) {},
      onError: (Object _, StackTrace _) {},
    );
    _resources.add(settled);
    unawaited(settled.then((_) => _resources.remove(settled)));
  }

  Future<void> get resourcesSettled async {
    while (_resources.isNotEmpty) {
      await Future.wait(_resources.toList());
    }
  }

  Future<void> wait(
    Duration duration, {
    Future<void> Function(Duration)? delay,
  }) async {
    check();
    Timer? timer;
    final Future<void> waiting;
    if (delay != null) {
      waiting = delay(duration);
    } else {
      final done = Completer<void>();
      timer = Timer(duration, done.complete);
      waiting = done.future;
    }
    try {
      await Future.any([waiting, cancelled]);
      check();
    } finally {
      timer?.cancel();
    }
  }
}

class CommandCancelled implements Exception {
  const CommandCancelled();
}

enum CommandOutcome { completed, cancelled }

/// Immutable speech-engine selection and distinct result and microphone
/// barriers. The agent that handles the recognised text is one object for the
/// whole controller; its run is fenced by the ticket the controller ties to
/// [validity].
class CommandSession {
  CommandSession({required this.generation, required this.stt});

  final int generation;
  final SttEngine stt;
  final CommandValidity validity = CommandValidity();
  final Completer<CommandOutcome> _result = Completer<CommandOutcome>();
  final Completer<bool> _microphoneTeardown = Completer<bool>();
  final Completer<void> _resourceTeardown = Completer<void>();

  Future<CommandOutcome> get result => _result.future;

  /// False means teardown was not confirmed and another owner must not start.
  Future<bool> get microphoneTeardown => _microphoneTeardown.future;
  Future<void> get resourceTeardown => _resourceTeardown.future;

  void cancel() {
    validity.cancel();
    if (!_result.isCompleted) _result.complete(CommandOutcome.cancelled);
  }

  void completeResult() {
    if (!_result.isCompleted) _result.complete(CommandOutcome.completed);
  }

  void completeMicrophoneTeardown({required bool released}) {
    if (!_microphoneTeardown.isCompleted) {
      _microphoneTeardown.complete(released);
    }
  }

  Future<void> completeResourceTeardown() async {
    await validity.resourcesSettled;
    if (!_resourceTeardown.isCompleted) _resourceTeardown.complete();
  }
}
