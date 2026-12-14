import '../core/config.dart';
import 'groq_model_provider.dart';
import 'model_provider.dart';
import 'openai_model_provider.dart';
import 'provider_selection.dart';

/// The adapters the app ships, each reading its key from the build defines.
/// The composition root passes this list to the configuration loader (to
/// validate every section) and to the provider selector (to build the adapter
/// of the provider in effect).
List<ModelProviderRegistration> shippedModelProviders() =>
    <ModelProviderRegistration>[
      ModelProviderRegistration(
        descriptor: GroqModelProvider.descriptor,
        build: (section) =>
            GroqModelProvider(policy: section, apiKey: AppConfig.groqApiKey),
      ),
      ModelProviderRegistration(
        descriptor: OpenAiProviderDescriptor.value,
        build: (section) => OpenAiModelProvider(
          policy: section,
          apiKey: AppConfig.openaiApiKey,
        ),
      ),
    ];

/// The descriptors of [registrations], for the configuration loader.
List<ProviderDescriptor> descriptorsOf(
  Iterable<ModelProviderRegistration> registrations,
) => <ProviderDescriptor>[for (final r in registrations) r.descriptor];
