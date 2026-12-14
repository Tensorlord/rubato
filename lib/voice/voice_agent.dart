import '../spotify/models.dart';
import 'agent_policy.dart';
import 'agent_prompts.dart';
import 'agent_protocol.dart';
import 'agent_runner.dart';
import 'model_provider.dart';
import 'provider_selection.dart';
import 'voice_run_guard.dart';
import 'voice_tool_registry.dart';

/// What one agent run leaves for the controller: the provider it ran on and
/// the typed result.
class AgentRunReport {
  const AgentRunReport({required this.providerId, required this.result});

  /// The id of the provider section the run started with and kept; null when
  /// no provider could be chosen (the agent assets did not load).
  final String? providerId;
  final AgentRunResult result;
}

/// The seam of the voice controller to the agent loop: one recognised
/// utterance in, one terminal report out. It never throws a provider
/// exception; a retired run comes back as `AgentRunEnd.cancelled`.
abstract interface class VoiceAgent {
  Future<AgentRunReport> run({
    required String utterance,
    required VoiceRunTicket ticket,
    UtteranceLanguage? language,
  });
}

/// Runs the loop on the provider the stored preference selects. The choice is
/// read once, when the run starts: the run, its retries and its final reply
/// keep that provider whatever the settings do meanwhile, and a failure is
/// never retried on the other provider.
class SelectedProviderAgent implements VoiceAgent {
  SelectedProviderAgent({
    required this.selector,
    required this.registry,
    required this.prompts,
    required this.guard,
    required this.hostContext,
    this.clock,
  });

  final ModelProviderSelector selector;
  final VoiceToolRegistry registry;
  final AgentPrompts prompts;
  final VoiceRunGuard guard;

  /// Reads the Spotify context for the host-data message at the start of a run.
  final HostContext Function() hostContext;
  final MonotonicClock? clock;

  AgentPolicy get _policy => selector.policy;

  @override
  Future<AgentRunReport> run({
    required String utterance,
    required VoiceRunTicket ticket,
    UtteranceLanguage? language,
  }) async {
    final selected = selector.select();
    final runner = AgentRunner(
      policy: _policy,
      provider: selected.section,
      port: selected.port,
      registry: registry,
      prompts: prompts,
      guard: guard,
      clock: clock,
    );
    final result = await runner.run(
      utterance: utterance,
      context: hostContext(),
      ticket: ticket,
      language: language,
    );
    return AgentRunReport(
      providerId: selected.choice.providerId,
      result: result,
    );
  }
}

/// The agent of an app whose agent assets did not load. Every run ends at once
/// with the typed configuration fault and no outcome: there is no fallback to a
/// deterministic parser and no other provider, so the fault shows and the build
/// gets fixed.
class ConfigurationFaultAgent implements VoiceAgent {
  const ConfigurationFaultAgent();

  @override
  Future<AgentRunReport> run({
    required String utterance,
    required VoiceRunTicket ticket,
    UtteranceLanguage? language,
  }) async {
    ticket.ensureCurrent();
    return const AgentRunReport(
      providerId: null,
      result: AgentRunResult(
        end: AgentRunEnd.configurationFault,
        outcomes: <OutcomeRecord>[],
        rounds: 0,
        requests: 0,
        retries: 0,
        tokensUsed: 0,
        fault: ProviderFault(FaultClass.configuration),
      ),
    );
  }
}

/// Loads the agent assets and composes the agent from them. An asset that is
/// invalid or cannot be read does not stop the app from starting: the cause is
/// reported to [onAssetsUnusable] (file and key names only) and the result is
/// the [ConfigurationFaultAgent], so each run ends visibly with the typed
/// configuration fault.
Future<VoiceAgent> composeVoiceAgent({
  required Future<AgentAssets> Function() loadAssets,
  required VoiceAgent Function(AgentAssets assets) compose,
  required void Function(AgentAssetsException cause) onAssetsUnusable,
}) async {
  final AgentAssets assets;
  try {
    assets = await loadAssets();
  } on AgentAssetsException catch (cause) {
    onAssetsUnusable(cause);
    return const ConfigurationFaultAgent();
  }
  return compose(assets);
}

/// Longest title, artist list or device name put into the host data; the
/// names are untrusted data from Spotify.
const int _maxHostNameRunes = 120;
const int _maxHostArtists = 3;

/// What the host data says when nothing is known.
const String _nothingPlaying = 'nothing';
const String _noDevice = 'none';
const String _noLibraryHints = 'none';

/// The Spotify context of a run from the latest player snapshot. The library
/// hints stay empty until a capability supplies them.
HostContext hostContextOf(PlayerSnapshot? snapshot) {
  final track = snapshot?.track;
  final nowPlaying = track == null
      ? _nothingPlaying
      : "'${_bounded(track.name)}' by ${track.artists.take(_maxHostArtists).map((a) => _bounded(a.name)).join(', ')}";
  final device = snapshot?.device?.name;
  return HostContext(
    nowPlaying: nowPlaying,
    device: device == null || device.isEmpty ? _noDevice : _bounded(device),
    libraryHints: _noLibraryHints,
  );
}

String _bounded(String text) {
  final runes = text.runes;
  if (runes.length <= _maxHostNameRunes) return text;
  return String.fromCharCodes(runes.take(_maxHostNameRunes));
}

/// Agent fake for the controller tests: records what it was asked and answers
/// from a script.
class FakeVoiceAgent implements VoiceAgent {
  FakeVoiceAgent([Iterable<AgentRunReport> script = const <AgentRunReport>[]])
    : _script = List<AgentRunReport>.of(script);

  final List<AgentRunReport> _script;

  /// The utterances received, in order.
  final List<String> utterances = <String>[];

  /// The language handed over with each utterance (null when absent).
  final List<UtteranceLanguage?> languages = <UtteranceLanguage?>[];
  final List<VoiceRunTicket> tickets = <VoiceRunTicket>[];

  /// Runs while the request is in flight; a test can retire the run or wait
  /// here.
  Future<void> Function()? whileRunning;

  void enqueue(AgentRunReport report) => _script.add(report);

  @override
  Future<AgentRunReport> run({
    required String utterance,
    required VoiceRunTicket ticket,
    UtteranceLanguage? language,
  }) async {
    utterances.add(utterance);
    languages.add(language);
    tickets.add(ticket);
    await whileRunning?.call();
    if (_script.isEmpty) throw StateError('FakeVoiceAgent script exhausted');
    return _script.removeAt(0);
  }
}
