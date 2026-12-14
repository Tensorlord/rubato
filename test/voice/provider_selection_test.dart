// Provider selection. One stored preference,
// validated against the provider sections of the loaded configuration, read
// when a run starts; a provider without a key is not offered and a run on it
// ends with the typed configuration fault; a failure is never retried on the
// other provider. Every case runs on the model port fake.
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/voice/agent_policy.dart';
import 'package:rubato/voice/agent_prompts.dart';
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/agent_runner.dart';
import 'package:rubato/voice/model_provider.dart';
import 'package:rubato/voice/provider_selection.dart';
import 'package:rubato/voice/voice_agent.dart';
import 'package:rubato/voice/voice_run_guard.dart';
import 'package:rubato/voice/voice_tool_registry.dart';

import '../helpers/agent_test_support.dart';

/// Two registered providers whose keys and stored preference a case controls.
class Rig {
  Rig._(this.policy, this.prompts, this.registry);

  static Future<Rig> create() async {
    final assets = await loadShippedAssets();
    final policy = buildPolicy();
    return Rig._(
      policy,
      await AgentPrompts.load(policy.prompt, diskAssetLoader),
      VoiceToolRegistry.stubbed(
        descriptions: assets.toolDescriptions,
        dialogue: FakeDialoguePort(),
      ),
    );
  }

  final AgentPolicy policy;
  final AgentPrompts prompts;
  final VoiceToolRegistry registry;

  /// The stored preference; null means nothing is stored.
  String? stored;

  /// Which providers have a key in the build.
  final Map<String, bool> keys = <String, bool>{'groq': true, 'openai': true};

  /// The adapter built for each provider, replaced at every build.
  final Map<String, FakeModelProvider> ports = <String, FakeModelProvider>{};

  /// What each adapter answers; refilled by the cases.
  final Map<String, List<ModelResult>> scripts = <String, List<ModelResult>>{
    'groq': <ModelResult>[],
    'openai': <ModelResult>[],
  };

  /// Called inside the first request of a run.
  Future<void> Function(ModelRequest request)? onRequest;

  final VoiceRunGuard guard = VoiceRunGuard();

  ModelProviderRegistration _registration(String id) {
    final base = providerDescriptors.firstWhere((d) => d.id == id);
    return ModelProviderRegistration(
      descriptor: ProviderDescriptor(
        id: id,
        acceptedEfforts: base.acceptedEfforts,
        temperatureMustBeNull: base.temperatureMustBeNull,
        minOutputTokens: base.minOutputTokens,
        keyPresentInBuild: () => keys[id]!,
      ),
      build: (section) {
        final port = FakeModelProvider(
          providerId: id,
          keyPresent: keys[id]!,
          script: scripts[id]!,
        )..onRequest = onRequest;
        ports[id] = port;
        return port;
      },
    );
  }

  ModelProviderSelector selector() => ModelProviderSelector(
    policy: policy,
    registrations: <ModelProviderRegistration>[
      _registration('groq'),
      _registration('openai'),
    ],
    storedPreference: () => stored,
  );

  SelectedProviderAgent agent() => SelectedProviderAgent(
    selector: selector(),
    registry: registry,
    prompts: prompts,
    guard: guard,
    hostContext: () => hostContextOf(null),
  );

  Future<AgentRunReport> run({UtteranceLanguage? language}) => agent().run(
    utterance: 'pauza',
    ticket: guard.begin(),
    language: language,
  );

  int requestsOf(String id) => ports[id]?.requests.length ?? 0;
}

ModelResult _finish() => callResult('c1', 'finish', {'reason': 'completed'});

void main() {
  group('the provider in effect', () {
    test('nothing stored selects the default provider without a flag', () async {
      final rig = await Rig.create();

      final choice = rig.selector().choice;

      expect(choice.providerId, 'groq');
      expect(choice.storedValueInvalid, isFalse);
    });

    test('a stored provider id of the configuration is selected', () async {
      final rig = await Rig.create();
      rig.stored = 'openai';

      final choice = rig.selector().choice;

      expect(choice.providerId, 'openai');
      expect(choice.storedValueInvalid, isFalse);
    });

    test('an unknown stored value selects the default and raises the flag',
        () async {
      final rig = await Rig.create();
      for (final bad in <String>['gemini', '', 'OpenAI', 'groq ']) {
        rig.stored = bad;

        final choice = rig.selector().choice;

        expect(choice.providerId, 'groq', reason: 'stored "$bad"');
        expect(choice.storedValueInvalid, isTrue, reason: 'stored "$bad"');
      }
    });

    test('the stored value is read at every call, not cached', () async {
      final rig = await Rig.create();
      final selector = rig.selector();
      expect(selector.choice.providerId, 'groq');

      rig.stored = 'openai';

      expect(selector.choice.providerId, 'openai');
    });

    test('a provider section without an adapter is rejected at construction',
        () async {
      final rig = await Rig.create();

      expect(
        () => ModelProviderSelector(
          policy: rig.policy,
          registrations: <ModelProviderRegistration>[
            rig._registration('groq'),
          ],
          storedPreference: () => null,
        ),
        throwsArgumentError,
      );
    });
  });

  group('the providers offered to the settings screen', () {
    test('lists every provider with a key, in configuration order', () async {
      final rig = await Rig.create();

      expect(rig.selector().offeredProviderIds, <String>['groq', 'openai']);
    });

    test('leaves out a provider without a key, the default included',
        () async {
      final rig = await Rig.create();
      rig.keys['groq'] = false;

      expect(rig.selector().offeredProviderIds, <String>['openai']);
    });

    test('is empty when no key is present', () async {
      final rig = await Rig.create();
      rig.keys['groq'] = false;
      rig.keys['openai'] = false;

      expect(rig.selector().offeredProviderIds, isEmpty);
    });
  });

  group('a run on the selected provider', () {
    test('uses the stored provider only', () async {
      final rig = await Rig.create();
      rig.stored = 'openai';
      rig.scripts['openai']!.addAll(<ModelResult>[
        _finish(),
        const ReplyResult('Done.'),
      ]);

      final report = await rig.run();

      expect(report.providerId, 'openai');
      expect(report.result.end, AgentRunEnd.replied);
      expect(rig.requestsOf('openai'), 2);
      expect(rig.ports.containsKey('groq'), isFalse);
    });

    test('a change during a run applies to the next run only', () async {
      final rig = await Rig.create();
      rig.stored = 'groq';
      rig.scripts['groq']!.addAll(<ModelResult>[
        _finish(),
        const ReplyResult('First.'),
      ]);
      rig.scripts['openai']!.addAll(<ModelResult>[
        _finish(),
        const ReplyResult('Second.'),
      ]);
      rig.onRequest = (_) async => rig.stored = 'openai';

      final first = await rig.run();
      final second = await rig.run();

      expect(first.providerId, 'groq');
      expect(first.result.replyText, 'First.');
      expect(rig.requestsOf('groq'), 2); // the whole first run stayed on it
      expect(second.providerId, 'openai');
      expect(second.result.replyText, 'Second.');
      expect(rig.requestsOf('openai'), 2);
    });

    test('an unknown stored value runs on the default provider', () async {
      final rig = await Rig.create();
      rig.stored = 'gemini';
      rig.scripts['groq']!.addAll(<ModelResult>[
        _finish(),
        const ReplyResult('Done.'),
      ]);

      final report = await rig.run();

      expect(report.providerId, 'groq');
      expect(report.result.end, AgentRunEnd.replied);
    });

    test('a valid stored provider without a key ends with the configuration '
        'fault, no request, and the other adapter is never built', () async {
      final rig = await Rig.create();
      rig.stored = 'openai';
      rig.keys['openai'] = false;

      final report = await rig.run();

      expect(report.providerId, 'openai');
      expect(report.result.end, AgentRunEnd.configurationFault);
      expect(report.result.fault?.kind, FaultClass.configuration);
      expect(report.result.requests, 0);
      expect(rig.requestsOf('openai'), 0);
      expect(rig.ports.containsKey('groq'), isFalse);
    });

    test('a default provider without a key ends the same way when nothing is '
        'stored', () async {
      final rig = await Rig.create();
      rig.keys['groq'] = false;

      final report = await rig.run();

      expect(report.result.end, AgentRunEnd.configurationFault);
      expect(rig.ports.containsKey('openai'), isFalse);
    });

    for (final variant in RateLimitVariant.values) {
      test('a ${variant.name} rate limit ends the run visibly with no '
          'fallback to the other provider', () async {
        final rig = await Rig.create();
        rig.stored = 'groq';
        rig.scripts['groq']!.add(
          FaultResult(
            ProviderFault(FaultClass.rateLimited, rateLimit: variant),
          ),
        );

        final report = await rig.run();

        expect(report.providerId, 'groq');
        expect(report.result.end, AgentRunEnd.providerFailed);
        expect(report.result.fault?.kind, FaultClass.rateLimited);
        expect(report.result.fault?.rateLimit, variant);
        expect(rig.requestsOf('groq'), 1); // never retried
        expect(rig.ports.containsKey('openai'), isFalse);
      });
    }

    test('a provider failure after its retry is not tried on the other '
        'provider', () async {
      final rig = await Rig.create();
      rig.stored = 'openai';
      rig.scripts['openai']!.addAll(<ModelResult>[
        faultResult(FaultClass.serverError),
        faultResult(FaultClass.serverError),
      ]);

      final report = await rig.run();

      expect(report.result.end, AgentRunEnd.providerFailed);
      expect(rig.ports.containsKey('groq'), isFalse);
    });
  });

  group('the language handed to the request', () {
    test('a given language is in the request as its English name', () async {
      final rig = await Rig.create();
      rig.scripts['groq']!.addAll(<ModelResult>[
        _finish(),
        const ReplyResult('Done.'),
      ]);

      await rig.run(language: UtteranceLanguage.fromReport('pl'));

      final first = rig.ports['groq']!.requests.first;
      expect(first.requestText, contains('language: Polish'));
    });

    test('an absent language leaves the field out', () async {
      final rig = await Rig.create();
      rig.scripts['groq']!.addAll(<ModelResult>[
        _finish(),
        const ReplyResult('Done.'),
      ]);

      await rig.run();

      final first = rig.ports['groq']!.requests.first;
      expect(first.requestText, isNot(contains('language')));
    });

    test('a report outside the table is omitted', () {
      expect(UtteranceLanguage.fromReport('klingon'), isNull);
      expect(UtteranceLanguage.fromReport(null), isNull);
      expect(UtteranceLanguage.fromReport('PL'), UtteranceLanguage.fromReport('polish'));
    });
  });

  group('hostContextOf', () {
    const device = Device(name: 'Phone', isActive: true);

    PlayerSnapshot snapshot({TrackSummary? track, Device? device}) =>
        PlayerSnapshot(
          device: device,
          isPlaying: true,
          shuffleState: false,
          repeatState: RepeatMode.off,
          track: track,
        );

    test('without a snapshot nothing is known', () {
      final context = hostContextOf(null);

      expect(context.nowPlaying, 'nothing');
      expect(context.device, 'none');
      expect(context.libraryHints, 'none');
    });

    test('names the track and its artists and the device', () {
      final context = hostContextOf(
        snapshot(
          device: device,
          track: const TrackSummary(
            id: 't1',
            uri: 'spotify:track:t1',
            name: 'Song A',
            artists: <ArtistSummary>[
              ArtistSummary(id: 'a1', uri: 'spotify:artist:a1', name: 'One'),
              ArtistSummary(id: 'a2', uri: 'spotify:artist:a2', name: 'Two'),
            ],
          ),
        ),
      );

      expect(context.nowPlaying, "'Song A' by One, Two");
      expect(context.device, 'Phone');
    });

    test('keeps at most three artists and bounds a long name', () {
      final longName = 'x' * 500;
      final context = hostContextOf(
        snapshot(
          device: Device(name: longName, isActive: true),
          track: TrackSummary(
            id: 't1',
            uri: 'spotify:track:t1',
            name: longName,
            artists: <ArtistSummary>[
              for (var i = 0; i < 5; i++)
                ArtistSummary(id: 'a$i', uri: 'u$i', name: 'Artist$i'),
            ],
          ),
        ),
      );

      expect(context.nowPlaying, contains('Artist2'));
      expect(context.nowPlaying, isNot(contains('Artist3')));
      expect(context.nowPlaying.length, lessThan(160));
      expect(context.device.length, 120);
    });

    test('a snapshot without a track or device says so', () {
      final context = hostContextOf(snapshot());

      expect(context.nowPlaying, 'nothing');
      expect(context.device, 'none');
    });
  });
}
