import 'agent_policy.dart';
import 'model_provider.dart';

/// Which model provider a run uses.
///
/// The choice is one stored app preference, validated against the provider
/// sections of the loaded configuration. It is read when a run starts and the
/// run keeps the adapter it started with, so a change in the settings applies
/// to the next run only. There is no fallback from one provider to another: a
/// provider without a key in the build is not offered, and a run on it ends
/// with the typed configuration fault.

/// The provider in effect and whether the stored preference was usable.
class ProviderChoice {
  const ProviderChoice({
    required this.providerId,
    required this.storedValueInvalid,
  });

  /// The provider section the next run uses.
  final String providerId;

  /// True when a value is stored and is not the id of a provider section (a
  /// removed provider, a corrupted value): [providerId] is then the default
  /// and the settings screen says so. False when nothing is stored.
  final bool storedValueInvalid;
}

/// One adapter the app can run: what its section may hold and how to build it.
class ModelProviderRegistration {
  const ModelProviderRegistration({
    required this.descriptor,
    required this.build,
  });

  final ProviderDescriptor descriptor;

  /// Builds the adapter for its validated section. The adapter reads its own
  /// key; an absent key makes `keyPresent` false and the run end with the
  /// configuration fault before the first request.
  final ModelProvider Function(ProviderPolicy section) build;
}

/// The adapter and section of one run, fixed when the run starts.
class SelectedProvider {
  const SelectedProvider({
    required this.choice,
    required this.section,
    required this.port,
  });

  final ProviderChoice choice;
  final ProviderPolicy section;
  final ModelProvider port;
}

class ModelProviderSelector {
  /// Throws [ArgumentError] when a provider section of [policy] has no
  /// registration, so that selecting it can never meet a missing adapter.
  ModelProviderSelector({
    required this.policy,
    required Iterable<ModelProviderRegistration> registrations,
    required this._storedPreference,
  }) : _registrations = <String, ModelProviderRegistration>{
         for (final registration in registrations)
           registration.descriptor.id: registration,
       } {
    for (final id in policy.providerIds) {
      if (!_registrations.containsKey(id)) {
        throw ArgumentError('no adapter registered for provider $id');
      }
    }
  }

  final AgentPolicy policy;
  final String? Function() _storedPreference;
  final Map<String, ModelProviderRegistration> _registrations;

  /// The effective provider now: the stored value when it names a provider
  /// section, otherwise `default_provider`.
  ProviderChoice get choice {
    final stored = _storedPreference();
    if (stored != null && policy.providers.containsKey(stored)) {
      return ProviderChoice(providerId: stored, storedValueInvalid: false);
    }
    return ProviderChoice(
      providerId: policy.defaultProvider,
      storedValueInvalid: stored != null,
    );
  }

  /// The providers the settings screen offers: those of the configuration
  /// whose key is present in the build, in configuration order.
  List<String> get offeredProviderIds => List<String>.unmodifiable(
    policy.providerIds.where(
      (id) => _registrations[id]!.descriptor.keyPresentInBuild(),
    ),
  );

  /// Reads the preference and builds the adapter of the provider in effect.
  /// Called once at the start of a run.
  SelectedProvider select() {
    final current = choice;
    final section = policy.providers[current.providerId]!;
    return SelectedProvider(
      choice: current,
      section: section,
      port: _registrations[current.providerId]!.build(section),
    );
  }
}
