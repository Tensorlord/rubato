import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../../blacklist/blacklist_repository.dart';
import '../../l10n/app_localizations.dart';
import '../state/blacklist_controller.dart';

/// Blacklist manager tab: list with swipe-to-remove,
/// per-row auto-skip / unlike toggles, and the global defaults applied to
/// new entries. All persistence goes through [BlacklistController] →
/// [BlacklistRepository]; the SQLite store is chosen at
/// composition only.
class BlacklistScreen extends StatefulWidget {
  const BlacklistScreen({super.key});

  @override
  State<BlacklistScreen> createState() => _BlacklistScreenState();
}

class _BlacklistScreenState extends State<BlacklistScreen> {
  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      context.read<BlacklistController>().load();
    });
  }

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    final controller = context.watch<BlacklistController>();

    return Scaffold(
      appBar: AppBar(title: Text(l10n.tabBlacklist)),
      body: controller.loading && controller.entries.isEmpty
          ? const Center(child: CircularProgressIndicator())
          : _Body(controller: controller),
    );
  }
}

class _Body extends StatelessWidget {
  const _Body({required this.controller});

  final BlacklistController controller;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    final entries = controller.entries;
    final defaults = controller.defaults;

    // The global-default switches stay visible even with an empty list:
    // a fresh install must be able to pre-configure defaults before the
    // first add, and they must not vanish when the last entry is removed.
    return ListView(
      padding: const EdgeInsets.all(16),
      children: <Widget>[
        if (controller.undoableVoiceMutation case final voice?)
          Card(
            key: const Key('blacklist-voice-mutation'),
            child: ListTile(
              title: Text(
                l10n.blacklistVoiceMutation(voice.trackName),
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
              ),
              trailing: TextButton(
                key: const Key('blacklist-voice-undo'),
                onPressed: controller.undoVoiceMutation,
                child: Text(l10n.blacklistVoiceUndo),
              ),
            ),
          ),
        if (controller.errorMessage != null)
          Card(
            key: const Key('blacklist-storage-error'),
            color: Theme.of(context).colorScheme.errorContainer,
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Text(controller.errorMessage!),
            ),
          ),
        Text(
          l10n.blacklistDefaultsHeader,
          style: Theme.of(context).textTheme.titleSmall,
        ),
        SwitchListTile(
          key: const Key('blacklist-default-autoskip'),
          value: defaults.autoSkipNewTracks,
          onChanged: controller.storageUnavailable
              ? null
              : (value) => controller.setDefaultAutoSkip(enabled: value),
          title: Text(l10n.blacklistAutoSkipDefault),
        ),
        SwitchListTile(
          key: const Key('blacklist-default-unlike'),
          value: defaults.unlikeNewTracks,
          onChanged: controller.storageUnavailable
              ? null
              : (value) => controller.setDefaultUnlike(enabled: value),
          title: Text(l10n.blacklistUnlikeDefault),
        ),
        SwitchListTile(
          key: const Key('blacklist-match-by-name'),
          value: defaults.matchByNameOnly,
          onChanged: controller.storageUnavailable
              ? null
              : (value) => controller.setMatchByNameOnly(enabled: value),
          title: Text(l10n.blacklistMatchByName),
          subtitle: Text(
            l10n.blacklistMatchByNameHint,
            style: Theme.of(context).textTheme.bodySmall,
          ),
          isThreeLine: true,
        ),
        if (entries.isEmpty)
          Padding(
            padding: const EdgeInsets.only(top: 24),
            child: Center(child: Text(l10n.blacklistEmpty)),
          )
        else ...<Widget>[
          const Divider(height: 32),
          for (final entry in entries)
            _EntryCard(entry: entry, controller: controller),
        ],
      ],
    );
  }
}

/// One blacklisted track: swipe right-to-left removes it; the trailing
/// switch is the per-track auto-skip flag and a dense second row toggles
/// the optional un-like (recommendation signal only).
class _EntryCard extends StatelessWidget {
  const _EntryCard({required this.entry, required this.controller});

  final BlacklistEntry entry;
  final BlacklistController controller;

  Future<bool> _confirmRemove(BuildContext context) async {
    final l10n = AppLocalizations.of(context)!;
    final result = await controller.remove(entry.trackUri);
    if (!context.mounted) return false;
    switch (result) {
      case BlacklistMutationSaved():
        ScaffoldMessenger.of(context)
          ..hideCurrentSnackBar()
          ..showSnackBar(
            SnackBar(content: Text(l10n.blacklistRemoved(entry.trackName))),
          );
        return true;
      case BlacklistMutationUnavailable() || BlacklistMutationFailed():
        ScaffoldMessenger.of(context)
          ..hideCurrentSnackBar()
          ..showSnackBar(SnackBar(content: Text(l10n.blacklistRemoveFailed)));
        return false;
    }
  }

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    return Padding(
      padding: const EdgeInsets.only(bottom: 12),
      child: Dismissible(
        key: ValueKey<String>(entry.trackUri),
        direction: DismissDirection.endToStart,
        confirmDismiss: (_) => _confirmRemove(context),
        background: Container(
          alignment: Alignment.centerRight,
          padding: const EdgeInsets.only(right: 24),
          color: Theme.of(context).colorScheme.errorContainer,
          child: Icon(
            Icons.delete_outline,
            color: Theme.of(context).colorScheme.onErrorContainer,
          ),
        ),
        child: Card(
          margin: EdgeInsets.zero,
          child: Column(
            children: <Widget>[
              ListTile(
                key: ValueKey<String>('${entry.trackUri}-title'),
                title: Text(
                  entry.trackName,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                ),
                subtitle: Text(
                  entry.artistName,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                ),
                trailing: Tooltip(
                  message: l10n.blacklistAutoSkipLabel,
                  child: Switch(
                    key: Key('blacklist-autoskip-${entry.trackUri}'),
                    value: entry.autoSkip,
                    onChanged: (value) =>
                        controller.setAutoSkip(entry.trackUri, enabled: value),
                  ),
                ),
              ),
              SizedBox(
                width: double.infinity,
                child: SwitchListTile(
                  key: Key('blacklist-unlike-${entry.trackUri}'),
                  dense: true,
                  title: Text(l10n.blacklistUnlikeLabel),
                  value: entry.unlike,
                  onChanged: (value) =>
                      controller.setUnlike(entry.trackUri, enabled: value),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
