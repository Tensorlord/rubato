import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../../l10n/app_localizations.dart';
import '../../voice/groq_model_provider.dart';
import '../../voice/openai_model_provider.dart';
import '../../voice/provider_selection.dart';
import '../../voice/voice_run_presentation.dart';
import '../state/app_settings_controller.dart';
import '../state/providers.dart';
import 'voice_run_card.dart' show faultNoticeText;

/// The name a user knows a provider by; a provider this build does not know
/// by name shows its configuration id.
String modelProviderDisplayName(String providerId) => switch (providerId) {
  OpenAiProviderDescriptor.providerId => 'OpenAI',
  GroqModelProvider.providerIdValue => 'Groq',
  _ => providerId,
};

/// The agent-mode disclosure and the provider choice of the Settings tab.
///
/// It names the provider in effect as the recipient of the command and of the
/// Spotify context, says that OpenAI may keep content cached for up to 24
/// hours, offers the providers that have a key in this build, and writes the
/// choice to the preference the provider selector reads at the start of each
/// run. It never validates the stored value itself: the selector does, and this
/// section shows what the selector decided.
class ModelProviderSection extends StatelessWidget {
  const ModelProviderSection({super.key});

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    final theme = Theme.of(context);
    // Watched so that a change of the preference rebuilds this section; the
    // selector reads the same preference.
    final settings = context.watch<AppSettingsController>();
    final selector = maybeWatch<ModelProviderSelector?>(context);

    if (selector == null) {
      // The agent assets did not load: every run ends with the configuration
      // fault, and there is no provider to name or to choose.
      return _Notice(
        key: const Key('agent-not-loaded'),
        icon: Icons.warning_amber_rounded,
        lines: <String>[l10n.settingsAgentNotLoaded],
      );
    }

    final choice = selector.choice;
    final offered = selector.offeredProviderIds;
    final effectiveName = modelProviderDisplayName(choice.providerId);
    final effectiveOffered = offered.contains(choice.providerId);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Padding(
          padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 4),
          child: Text(
            l10n.settingsAgentDisclosure(effectiveName),
            key: const Key('agent-disclosure'),
            style: theme.textTheme.bodyMedium,
          ),
        ),
        if (choice.providerId == OpenAiProviderDescriptor.providerId)
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 4),
            child: Text(
              l10n.settingsAgentProviderCache,
              key: const Key('agent-provider-cache'),
              style: theme.textTheme.bodyMedium,
            ),
          ),
        Padding(
          padding: const EdgeInsets.only(left: 16, top: 12),
          child: Text(
            l10n.settingsAgentProvider,
            style: theme.textTheme.titleMedium,
          ),
        ),
        Padding(
          padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 4),
          child: Text(
            l10n.settingsAgentInUse(effectiveName),
            key: const Key('agent-provider-in-use'),
          ),
        ),
        if (choice.storedValueInvalid)
          _Notice(
            key: const Key('agent-stored-choice-invalid'),
            icon: Icons.info_outline,
            lines: <String>[
              l10n.settingsAgentStoredChoiceInvalid(effectiveName),
            ],
          ),
        if (!effectiveOffered)
          _Notice(
            key: const Key('agent-configuration-fault'),
            icon: Icons.warning_amber_rounded,
            lines: <String>[faultNoticeText(l10n, FaultNotice.configuration)],
          ),
        if (offered.isEmpty)
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 4),
            child: Text(l10n.settingsAgentNoProviderOffered),
          )
        else
          RadioGroup<String>(
            // With an invalid stored value nothing is chosen yet: leaving every
            // radio unselected lets the user confirm the provider in use, which
            // writes it and ends the notice.
            groupValue: effectiveOffered && !choice.storedValueInvalid
                ? choice.providerId
                : null,
            onChanged: (id) {
              if (id != null) settings.setModelProviderPreference(id);
            },
            child: Column(
              children: <Widget>[
                for (final id in offered)
                  RadioListTile<String>(
                    key: Key('agent-provider-$id'),
                    value: id,
                    title: Text(modelProviderDisplayName(id)),
                  ),
              ],
            ),
          ),
        Padding(
          padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 4),
          child: Text(
            l10n.settingsAgentChangeApplies,
            style: theme.textTheme.bodySmall,
          ),
        ),
      ],
    );
  }
}

class _Notice extends StatelessWidget {
  const _Notice({super.key, required this.icon, required this.lines});

  final IconData icon;
  final List<String> lines;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 4),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Icon(icon, size: 20, color: scheme.error),
          const SizedBox(width: 8),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[for (final line in lines) Text(line)],
            ),
          ),
        ],
      ),
    );
  }
}
