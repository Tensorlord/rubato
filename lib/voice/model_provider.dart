import 'agent_protocol.dart';

/// The model provider port. The agent loop, the
/// tool registry, the typed outcomes and their tests depend only on this file;
/// every wire difference between providers stays inside an adapter.

/// Tool choice of one request: `required` for a tool round, `none` for the
/// final reply (the adapter builds the provider-specific form; the tool list
/// stays in the request so that the adapter can keep or drop it).
enum ToolChoice { required, none }

/// One request of a run, rendered from typed run state: static system text,
/// host data, the user request, then the ordered tool exchanges.
class ModelRequest {
  const ModelRequest({
    required this.systemText,
    required this.hostData,
    required this.requestText,
    required this.exchanges,
    required this.tools,
    required this.toolChoice,
    required this.reasoningEffort,
    required this.maxOutputTokens,
    required this.timeout,
  });

  final String systemText;
  final String hostData;
  final String requestText;
  final List<ToolExchange> exchanges;
  final List<ToolDefinition> tools;
  final ToolChoice toolChoice;
  final String reasoningEffort;
  final int maxOutputTokens;

  /// For a tool-enabled request, the smaller of the configured request timeout
  /// and the time left in the run deadline; for the final reply request, the
  /// full configured request timeout whatever time is left.
  final Duration timeout;
}

/// Token counts of one response.
class ModelUsage {
  const ModelUsage({
    this.inputTokens = 0,
    this.outputTokens = 0,
    this.reasoningTokens = 0,
    this.cachedTokens = 0,
    this.cacheWriteTokens = 0,
  });

  final int inputTokens;
  final int outputTokens;
  final int reasoningTokens;
  final int cachedTokens;

  /// Input tokens written to the provider's prompt cache (billed above the
  /// plain input rate); already counted in [inputTokens].
  final int cacheWriteTokens;

  /// What a request costs against the run's token cap.
  int get totalTokens => inputTokens + outputTokens;
}

/// A failed request: the class, and for rate limits the variant and the wait
/// the provider advised. It carries no provider text.
class ProviderFault {
  const ProviderFault(
    this.kind, {
    this.httpStatus,
    this.rateLimit,
    this.retryAfter,
  });

  final FaultClass kind;
  final int? httpStatus;
  final RateLimitVariant? rateLimit;
  final Duration? retryAfter;

  bool get retryable => kind.retryable;

  @override
  String toString() => 'ProviderFault(${kind.name}'
      '${httpStatus == null ? '' : ', http $httpStatus'}'
      '${rateLimit == null ? '' : ', ${rateLimit!.name}'})';
}

/// The result of one round trip. `complete` never throws a provider
/// exception into the loop; every failure is a [FaultResult].
sealed class ModelResult {
  const ModelResult({this.usage, this.providerRequestId});

  /// Absent when the provider reported none (an HTTP 400 has no usage).
  final ModelUsage? usage;

  /// The provider's own request ID, for diagnostics only.
  final String? providerRequestId;
}

/// A tool round answered with exactly one call.
final class ToolCallResult extends ModelResult {
  const ToolCallResult(this.call, {super.usage, super.providerRequestId});

  final ModelToolCall call;
}

/// The final request answered with non-empty human text.
final class ReplyResult extends ModelResult {
  const ReplyResult(this.text, {super.usage, super.providerRequestId});

  final String text;
}

final class FaultResult extends ModelResult {
  const FaultResult(this.fault, {super.usage, super.providerRequestId});

  final ProviderFault fault;
}

/// What a provider adapter states about itself before a run starts.
abstract interface class ModelProvider {
  /// The id of the provider section of the configuration it serves.
  String get providerId;

  /// Whether the provider's API key is present in the build.
  bool get keyPresent;

  Future<ModelResult> complete(ModelRequest request);
}

/// What the configuration loader needs to know about a provider to validate
/// its section: the values the adapter accepts. Each adapter file exports one.
class ProviderDescriptor {
  const ProviderDescriptor({
    required this.id,
    required this.acceptedEfforts,
    required this.temperatureMustBeNull,
    required this.minOutputTokens,
    required this.keyPresentInBuild,
  });

  final String id;
  final Set<String> acceptedEfforts;

  /// True where the provider rejects a temperature (reasoning on).
  final bool temperatureMustBeNull;
  final int minOutputTokens;

  /// Whether the provider's key is present in this build.
  final bool Function() keyPresentInBuild;
}

/// Port fake for the host tests: answers from a script, records every
/// request, and can wait on a gate to let a test interleave other events.
class FakeModelProvider implements ModelProvider {
  FakeModelProvider({
    this.providerId = 'fake',
    this.keyPresent = true,
    Iterable<ModelResult> script = const <ModelResult>[],
  }) : _script = List<ModelResult>.of(script);

  @override
  final String providerId;

  @override
  bool keyPresent;

  final List<ModelResult> _script;

  /// Every request received, in order.
  final List<ModelRequest> requests = <ModelRequest>[];

  /// Called with each request before the answer is returned; a test can
  /// advance a fake clock or retire the run here.
  Future<void> Function(ModelRequest request)? onRequest;

  void enqueue(ModelResult result) => _script.add(result);

  @override
  Future<ModelResult> complete(ModelRequest request) async {
    requests.add(request);
    await onRequest?.call(request);
    if (_script.isEmpty) {
      throw StateError('FakeModelProvider script exhausted');
    }
    return _script.removeAt(0);
  }
}
