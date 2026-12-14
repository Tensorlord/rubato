import 'dart:async';

import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../../blacklist/current_track_resolver.dart';
import '../../blacklist/blacklist_current_operation.dart';
import '../../core/app_links.dart';
import '../../core/config.dart';
import '../../core/permissions_hub.dart';
import '../../l10n/app_localizations.dart';
import '../../playback/playback_actions.dart';
import '../../playback/playback_controller.dart';
import '../../spotify/models.dart';
import '../../trackwatch/track_change_service.dart';
import '../../trackwatch/track_event.dart';
import '../../voice/stt_engine.dart';
import '../../voice/voice_controller.dart';
import '../../voice/voice_run_result.dart';
import '../../voice/voice_service_supervisor.dart';
import '../state/auth_controller.dart';
import '../state/blacklist_controller.dart';
import '../state/providers.dart';
import '../widgets/voice_run_card.dart';

/// Gives each durable blacklist-current outcome truthful user feedback.
///
/// In particular, an accepted skip is only a request acknowledgement, not
/// evidence that playback has moved. The retryable target message carries no
/// captured playback metadata.
String _blacklistCurrentResultFeedback(
  AppLocalizations l10n,
  BlacklistCurrentResult result,
) => switch (result.kind) {
  BlacklistCurrentResultKind.committedAndSkipAccepted =>
    l10n.voiceBlacklistSavedSkipRequested,
  BlacklistCurrentResultKind.committedSkipDeferred =>
    l10n.voiceBlacklistSavedSkipDeferred,
  BlacklistCurrentResultKind.committedSkipPending =>
    l10n.voiceBlacklistSavedSkipPending,
  BlacklistCurrentResultKind.committedAndSkipRejected =>
    l10n.voiceBlacklistSavedSkipRejected,
  BlacklistCurrentResultKind.committedAndSkipUnconfirmed =>
    l10n.voiceBlacklistSavedSkipUnconfirmed,
  BlacklistCurrentResultKind.committedAlreadyMoved =>
    l10n.voiceBlacklistSavedAlreadyMoved,
  BlacklistCurrentResultKind.targetUnavailable =>
    l10n.voiceBlacklistTargetUnavailable,
  BlacklistCurrentResultKind.storageUnavailable =>
    l10n.voiceBlacklistStorageUnavailable,
  BlacklistCurrentResultKind.storageFailed => l10n.voiceBlacklistStorageFailed,
};

/// Home tab: now-playing card, transport + volume controls,
/// the voice-command button (tap-to-talk via [VoiceController]),
/// the playback status chip, and the no-active-device banner ("Open
/// Spotify"). The one-tap
/// re-login banner stays at the top.
///
/// When a [VoiceServiceSupervisor] reports
/// [VoiceServiceLifecycle.micDenied], a guided re-grant banner appears —
/// the degraded tap-to-talk path stays fully usable underneath.
/// When the native service stops unexpectedly, Home provides the same
/// explicit restart action as the notification. This remains available when
/// POST_NOTIFICATIONS is denied and the native reminder cannot be shown.
///
/// The [PlaybackController] arrives via provider; compositions without one
/// (legacy widget tests) render the static shell with controls disabled.
class HomeScreen extends StatefulWidget {
  const HomeScreen({
    super.key,
    this.openSpotify,
    this.permissionHub,
    this.trackChangeService,
  });

  /// Opens Spotify from the no-device banner; injectable so tests never hit
  /// platform channels. Defaults to [AppLinks.openSpotifyApp].
  final Future<void> Function()? openSpotify;

  /// Permissions seam for the guided mic re-grant banner; injectable
  /// in tests. Defaults to [PlatformPermissionHub].
  final PermissionHub? permissionHub;

  /// Deduped MediaSession push events. When provided, the Home
  /// screen updates title/artist immediately on a real track change and
  /// debounces a [PlaybackController.refresh] to fill in album art / volume /
  /// duration. Production wires this via provider; tests may inject a fake.
  final TrackChangeService? trackChangeService;

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  bool _initialRefreshScheduled = false;
  StreamSubscription<TrackEvent>? _eventSub;
  TrackEvent? _lastEvent;
  Timer? _refreshDebounce;

  @override
  void initState() {
    super.initState();
    final service =
        widget.trackChangeService ?? maybeRead<TrackChangeService?>(context);
    if (service != null) {
      _eventSub = service.events.listen(_onTrackEvent);
    }
  }

  @override
  void dispose() {
    _refreshDebounce?.cancel();
    _eventSub?.cancel();
    super.dispose();
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    // One initial device/state fetch so the card + chip reflect reality
    // without waiting for a user action. Post-frame: refresh() notifies.
    final playback = maybeWatch<PlaybackController>(context);
    if (!_initialRefreshScheduled && playback != null) {
      _initialRefreshScheduled = true;
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted) playback.refresh();
      });
    }
  }

  /// One transport or volume button: the action runs through the controller,
  /// which observes the state Spotify reports afterwards, and the typed
  /// outcome is what the screen shows (the status chip and, when the outcome
  /// needs words, a message). A request Spotify only accepted is never shown
  /// as done.
  Future<void> _runAction(PlaybackAction action) async {
    final controller = maybeRead<PlaybackController>(context);
    if (controller == null) return;
    final outcome = await controller.perform(action);
    if (!mounted) return;
    final message = _outcomeMessage(AppLocalizations.of(context)!, outcome);
    if (message != null) _showSnackbar(message);
    if (outcome is PlaybackVerified) await controller.refresh();
  }

  /// The words for an outcome that the chip alone does not tell; null when a
  /// verified change or the chip's own state says it all.
  String? _outcomeMessage(AppLocalizations l10n, PlaybackOutcome outcome) =>
      switch (outcome) {
        PlaybackVerified(:final volume?) =>
          l10n.homeOutcomeVolume(volume.percent),
        PlaybackVerified(alreadyInState: true) => l10n.homeOutcomeAlreadyInState,
        PlaybackVerified() => null,
        PlaybackAccepted() => l10n.homeOutcomeNotConfirmed,
        PlaybackUnknown() => l10n.homeOutcomeUnknown,
        PlaybackUnavailable(:final reason) => switch (reason) {
            UnavailableReason.nothingToPlay => l10n.homeOutcomeNothingToPlay,
            UnavailableReason.noActiveDevice => l10n.homeOutcomeTransferFailed,
            UnavailableReason.volumeNotControllable =>
              l10n.homeOutcomeVolumeNotControllable,
            _ => null,
          },
        PlaybackAuthorizationRequired() ||
        PlaybackRateLimited() ||
        PlaybackAccessDenied() ||
        PlaybackRejected() =>
          null,
      };

  Future<void> _openSpotify() async {
    final l10n = AppLocalizations.of(context)!;
    final injectedAction = widget.openSpotify;
    if (injectedAction != null) {
      await injectedAction();
      return;
    }
    final outcome = await AppLinks().openSpotifyApp();
    if (outcome == SpotifyLaunchOutcome.spotifyUnavailable && mounted) {
      ScaffoldMessenger.of(context)
        ..hideCurrentSnackBar()
        ..showSnackBar(SnackBar(content: Text(l10n.homeStatusError)));
    }
  }

  /// Mic button: tap-to-talk through the [VoiceController]
  /// when the voice pipeline is part of the composition; the placeholder
  /// snackbar remains for compositions without it (legacy widget tests).
  void _onMicTap(VoiceController? voice) {
    if (voice == null) {
      final l10n = AppLocalizations.of(context)!;
      ScaffoldMessenger.of(context)
        ..hideCurrentSnackBar()
        ..showSnackBar(SnackBar(content: Text(l10n.homeVoicePlaceholder)));
      return;
    }
    voice.tapToTalk(visibleUserTap: true);
  }

  /// The add path of the on-screen button:
  /// resolve the playing track (API authoritative, hint fallback → search)
  /// and insert it with the global defaults applied. Confirmation is a
  /// snackbar.
  Future<void> _blacklistCurrentTrack(TrackSummary hint) async {
    final l10n = AppLocalizations.of(context)!;
    final playback = maybeRead<PlaybackController>(context);
    final blacklist = maybeRead<BlacklistController>(context);
    if (playback == null || blacklist == null) return;

    final sharedOperation = maybeRead<BlacklistCurrentOperation>(context);
    if (sharedOperation != null) {
      // Click admission pins the shared raw observation before any resolver
      // or UI await. It is valid even when Home is later unmounted.
      final operationResult = await sharedOperation.blacklist(
        sharedOperation.admitTarget(),
      );
      if (!mounted) return;
      _showSnackbar(_blacklistCurrentResultFeedback(l10n, operationResult));
      return;
    }

    if (blacklist.storageUnavailable) {
      _showSnackbar(l10n.homeBlacklistFailed);
      return;
    }

    // Legacy compositions without the shared runtime retain the historical
    // resolver-only UI path; production always installs the operation above.
    final result = await CurrentTrackResolver(api: playback.api)
        .resolve(mediaSessionHint: hint);
    if (!mounted) return;
    switch (result) {
      case ResolvedTrack(:final uri, :final name, :final artist):
        if (uri.isEmpty) {
          _showSnackbar(l10n.homeBlacklistFailed);
          return;
        }
        final write = await blacklist.addWithCurrentDefaults(
          trackUri: uri,
          trackName: name,
          artistName: artist,
          addedAt: DateTime.now(),
        );
        if (!mounted) return;
        switch (write) {
          case BlacklistMutationSaved():
            _showSnackbar(l10n.homeBlacklistAdded(name));
          case BlacklistMutationUnavailable() || BlacklistMutationFailed():
            _showSnackbar(l10n.homeBlacklistFailed);
        }
      case ResolutionFailed():
        _showSnackbar(l10n.homeBlacklistFailed);
    }
  }

  void _showSnackbar(String message) {
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(message)));
  }

  // --- Track-change push path ---

  void _onTrackEvent(TrackEvent event) {
    if (!mounted) return;
    setState(() {
      _lastEvent = event;
    });
    if (event.sessionGone) return;

    final playback = maybeRead<PlaybackController>(context);
    if (playback == null) return;

    // A successful poll is a liveness signal. Refresh when the track changed
    // OR the status is a stale non-active state (a transient error that has
    // since recovered) — otherwise the chip would stay stuck on the error
    // until the next command.
    final trackChanged = !_eventMatchesTrack(event, playback.lastState?.track);
    final staleError = playback.status != PlaybackStatus.active;
    if (!trackChanged && !staleError) return;

    _refreshDebounce?.cancel();
    _refreshDebounce = Timer(AppConfig.trackChangeRefreshDebounce, () {
      if (!mounted) return;
      final currentPlayback = maybeRead<PlaybackController>(context);
      if (currentPlayback == null) return;
      // Skip only when the API snapshot already caught up AND the status is
      // healthy — a stale error still needs the refresh to clear it.
      final caughtUp = _eventMatchesTrack(
        event,
        currentPlayback.lastState?.track,
      );
      final stillStale = currentPlayback.status != PlaybackStatus.active;
      if (caughtUp && !stillStale) return;
      currentPlayback.refresh();
    });
  }

  bool _eventMatchesTrack(TrackEvent event, TrackSummary? track) {
    if (track == null) return false;
    return event.title == track.name &&
        event.artist == track.artists.map((a) => a.name).join(', ') &&
        event.durationMs == track.durationMs;
  }

  TrackSummary _trackFromEvent(TrackEvent event) => TrackSummary(
    id: '',
    uri: '',
    name: event.title ?? '',
    artists: <ArtistSummary>[
      ArtistSummary(id: '', uri: '', name: event.artist ?? ''),
    ],
    durationMs: event.durationMs,
  );

  TrackSummary? _displayTrack(TrackEvent? event, TrackSummary? apiTrack) {
    if (event == null) return apiTrack;
    if (event.sessionGone) return null;
    if (_eventMatchesTrack(event, apiTrack)) return apiTrack;
    return _trackFromEvent(event);
  }

  /// Guided mic re-grant: the platform refused the wake-word
  /// service (RECORD_AUDIO missing / SecurityException) — offer one tap to
  /// re-grant, then ask the supervisor to listen again (a visible user
  /// enable). Tap-to-talk never blocks.
  Future<void> _regrantMicrophone(VoiceServiceSupervisor supervisor) async {
    final hub = widget.permissionHub ?? PlatformPermissionHub();
    await hub.requestMicrophone();
    await supervisor.enableListening();
  }

  /// Restart recovery: an explicit visible tap is required after native
  /// service loss. The tap is the visible user enable; the supervisor performs
  /// the permission check and only then attempts the foreground-service start.
  Future<void> _restartVoiceService(VoiceServiceSupervisor supervisor) async {
    await supervisor.enableListening();
  }

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    final auth = context.watch<AuthController>();
    final playback = maybeWatch<PlaybackController>(context);
    final blacklist = maybeWatch<BlacklistController>(context);
    final voice = maybeWatch<VoiceController>(context);
    final supervisor = maybeWatch<VoiceServiceSupervisor>(context);
    final presentation = voice?.presentation;
    final snapshot = playback?.lastState;
    final event = _lastEvent;
    final displayTrack = _displayTrack(event, snapshot?.track);
    final blacklistTrack = snapshot?.track;
    final playing = snapshot?.isPlaying ?? false;

    return Scaffold(
      appBar: AppBar(
        title: Text(l10n.tabHome),
        actions: <Widget>[
          if (playback != null)
            Padding(
              padding: const EdgeInsets.only(right: 12),
              child: Center(child: _StatusChip(status: playback.status)),
            ),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: <Widget>[
          if (auth.reauthBannerVisible) ...<Widget>[
            _ReauthBanner(
              onReauth: () async {
                final ok = await auth.signIn();
                if (!ok && auth.errorMessage != null && context.mounted) {
                  ScaffoldMessenger.of(
                    context,
                  ).showSnackBar(SnackBar(content: Text(l10n.authSignInError)));
                }
              },
            ),
            const SizedBox(height: 16),
          ],
          if (playback?.status == PlaybackStatus.noDevice) ...<Widget>[
            _NoActiveDeviceBanner(onOpenSpotify: _openSpotify),
            const SizedBox(height: 16),
          ],
          if (supervisor != null &&
              supervisor.lifecycle ==
                  VoiceServiceLifecycle.micDenied) ...<Widget>[
            _MicPermissionBanner(onGrant: () => _regrantMicrophone(supervisor)),
            const SizedBox(height: 16),
          ],
          if (supervisor != null &&
              supervisor.lifecycle ==
                  VoiceServiceLifecycle.stoppedUnexpectedly) ...<Widget>[
            _VoiceServiceStoppedBanner(
              onRestart: () => _restartVoiceService(supervisor),
            ),
            const SizedBox(height: 16),
          ],
          _NowPlayingCard(
            track: displayTrack,
            onBlacklist:
                playback == null || blacklist == null || blacklistTrack == null
                ? null
                : () => _blacklistCurrentTrack(blacklistTrack),
          ),
          const SizedBox(height: 16),
          _TransportRow(
            enabled: playback != null,
            playing: playing,
            onPrevious: () => _runAction(PlaybackAction.skipToPrevious),
            onPlayPause: () => _runAction(
              playing ? PlaybackAction.pause : PlaybackAction.resume,
            ),
            onNext: () => _runAction(PlaybackAction.skipToNext),
            onVolumeUp: () => _runAction(PlaybackAction.volumeUp),
            onVolumeDown: () => _runAction(PlaybackAction.volumeDown),
          ),
          const SizedBox(height: 24),
          Center(child: _MicButton(onPressed: () => _onMicTap(voice))),
          if (voice != null) ...<Widget>[
            const SizedBox(height: 12),
            Center(
              child: _VoiceStatusLine(
                controller: voice,
                routeCleanupUnavailable:
                    supervisor?.routeCleanupUnavailable ?? false,
              ),
            ),
            if (!presentation!.isEmpty) ...<Widget>[
              const SizedBox(height: 12),
              VoiceRunCard(presentation: presentation),
            ],
          ],
        ],
      ),
    );
  }
}

/// Typed mapping of [PlaybackStatus] onto chip label/color.
class _StatusChip extends StatelessWidget {
  const _StatusChip({required this.status});

  final PlaybackStatus status;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    final scheme = Theme.of(context).colorScheme;
    final (label, background, foreground) = switch (status) {
      PlaybackStatus.unknown => (
        l10n.homeStatusUnknown,
        scheme.surfaceContainerHighest,
        scheme.onSurfaceVariant,
      ),
      PlaybackStatus.active => (
        l10n.homeStatusActive,
        scheme.primaryContainer,
        scheme.onPrimaryContainer,
      ),
      PlaybackStatus.noDevice => (
        l10n.homeStatusNoDevice,
        scheme.errorContainer,
        scheme.onErrorContainer,
      ),
      PlaybackStatus.authRequired => (
        l10n.homeStatusAuthRequired,
        scheme.errorContainer,
        scheme.onErrorContainer,
      ),
      PlaybackStatus.rateLimited => (
        l10n.homeStatusRateLimited,
        scheme.tertiaryContainer,
        scheme.onTertiaryContainer,
      ),
      PlaybackStatus.error => (
        l10n.homeStatusError,
        scheme.secondaryContainer,
        scheme.onSecondaryContainer,
      ),
    };
    return Chip(
      avatar: Icon(Icons.graphic_eq, size: 16, color: foreground),
      label: Text(label),
      backgroundColor: background,
      labelStyle: TextStyle(color: foreground),
      visualDensity: VisualDensity.compact,
      materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
    );
  }
}

/// Now-playing metadata (title / artist / album art). Without a track
/// (nothing played yet, 204 session) it shows an idle state instead of
/// stale data. The trailing action is the "blacklist this song"
/// button; null [onBlacklist] hides it.
class _NowPlayingCard extends StatelessWidget {
  const _NowPlayingCard({this.track, this.onBlacklist});

  final TrackSummary? track;

  /// Resolves + inserts the playing track; null when the composition has no
  /// playback/blacklist providers (degraded shells) or nothing is playing.
  final VoidCallback? onBlacklist;

  static const double _artSize = 64;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    final theme = Theme.of(context);
    final track = this.track;

    if (track == null) {
      return Card(
        child: Padding(
          padding: const EdgeInsets.symmetric(vertical: 32, horizontal: 16),
          child: Column(
            children: <Widget>[
              Icon(
                Icons.music_off_outlined,
                size: 40,
                color: theme.colorScheme.outline,
              ),
              const SizedBox(height: 8),
              Text(
                l10n.homeNothingPlayingTitle,
                style: theme.textTheme.titleMedium,
              ),
              const SizedBox(height: 4),
              Text(
                l10n.homeNothingPlayingSubtitle,
                style: theme.textTheme.bodySmall,
                textAlign: TextAlign.center,
              ),
            ],
          ),
        ),
      );
    }

    final artistName = track.artists.map((a) => a.name).join(', ');
    final artUrl = track.albumArtUrl;
    return Card(
      child: ListTile(
        contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
        leading: ClipRRect(
          borderRadius: BorderRadius.circular(8),
          child: SizedBox(
            width: _artSize,
            height: _artSize,
            child: artUrl == null
                ? ColoredBox(
                    color: theme.colorScheme.surfaceContainerHighest,
                    child: Icon(
                      Icons.album_outlined,
                      color: theme.colorScheme.outline,
                    ),
                  )
                : Image.network(
                    artUrl,
                    fit: BoxFit.cover,
                    errorBuilder: (_, _, _) => ColoredBox(
                      color: theme.colorScheme.surfaceContainerHighest,
                      child: Icon(
                        Icons.album_outlined,
                        color: theme.colorScheme.outline,
                      ),
                    ),
                  ),
          ),
        ),
        title: Text(track.name, maxLines: 1, overflow: TextOverflow.ellipsis),
        subtitle: Text(
          artistName.isEmpty ? l10n.homeNothingPlayingTitle : artistName,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
        ),
        trailing: onBlacklist == null
            ? null
            : IconButton(
                key: const Key('home-blacklist-current'),
                tooltip: l10n.homeBlacklistTooltip,
                onPressed: onBlacklist,
                icon: const Icon(Icons.block_outlined),
              ),
      ),
    );
  }
}

class _TransportRow extends StatelessWidget {
  const _TransportRow({
    required this.enabled,
    required this.playing,
    required this.onPrevious,
    required this.onPlayPause,
    required this.onNext,
    required this.onVolumeUp,
    required this.onVolumeDown,
  });

  final bool enabled;
  final bool playing;
  final VoidCallback onPrevious;
  final VoidCallback onPlayPause;
  final VoidCallback onNext;
  final VoidCallback onVolumeUp;
  final VoidCallback onVolumeDown;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    return Row(
      mainAxisAlignment: MainAxisAlignment.center,
      children: <Widget>[
        IconButton(
          tooltip: l10n.homeVolumeDownTooltip,
          onPressed: enabled ? onVolumeDown : null,
          icon: const Icon(Icons.volume_down),
        ),
        const SizedBox(width: 4),
        IconButton(
          tooltip: l10n.homePreviousTooltip,
          onPressed: enabled ? onPrevious : null,
          icon: const Icon(Icons.skip_previous),
        ),
        const SizedBox(width: 8),
        DecoratedBox(
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            color: Theme.of(context).colorScheme.primaryContainer,
          ),
          child: IconButton(
            tooltip: playing ? l10n.homePauseTooltip : l10n.homePlayTooltip,
            onPressed: enabled ? onPlayPause : null,
            iconSize: 36,
            icon: Icon(playing ? Icons.pause_circle_outline : Icons.play_arrow),
            color: Theme.of(context).colorScheme.onPrimaryContainer,
          ),
        ),
        const SizedBox(width: 8),
        IconButton(
          tooltip: l10n.homeNextTooltip,
          onPressed: enabled ? onNext : null,
          icon: const Icon(Icons.skip_next),
        ),
        const SizedBox(width: 4),
        IconButton(
          tooltip: l10n.homeVolumeUpTooltip,
          onPressed: enabled ? onVolumeUp : null,
          icon: const Icon(Icons.volume_up),
        ),
      ],
    );
  }
}

/// Voice feedback line under the mic button: pipeline state while
/// busy, then the heard transcript / "didn't catch that".
class _VoiceStatusLine extends StatelessWidget {
  const _VoiceStatusLine({
    required this.controller,
    this.routeCleanupUnavailable = false,
  });

  final VoiceController controller;

  /// The last headset route release ended at its deadline without a release
  /// edge; a tap starts a fresh attempt.
  final bool routeCleanupUnavailable;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    final theme = Theme.of(context);
    final String text = switch (controller.state) {
      VoicePipelineState.capture => switch (controller.captureFeedback) {
        VoiceCaptureFeedback.none => l10n.voiceListening,
        VoiceCaptureFeedback.connecting => l10n.voiceRouteConnecting,
        VoiceCaptureFeedback.headsetVerified => l10n.voiceHeadsetVerified,
        VoiceCaptureFeedback.headsetReady => l10n.voiceHeadsetReady,
        VoiceCaptureFeedback.phoneVerified => l10n.voicePhoneMicrophone,
      },
      VoicePipelineState.stt ||
      VoicePipelineState.agent => l10n.voiceListening,
      _ when controller.wakeRecoveryUnavailable =>
        l10n.voiceWakeRecoveryUnavailable,
      _ when controller.wakePausedByForeignHolder =>
        l10n.voiceWakePausedForeignHolder,
      _ => switch (controller.lastResult) {
        VoiceRunNoSpeech() =>
          controller.lastTranscript == null
              ? l10n.voiceTapToTalk
              : l10n.voiceDidntCatch,
        VoiceRunSetupRequired(:final issue) => _setupMessage(l10n, issue),
        VoiceRunSttFailed() => l10n.voiceSttFailed,
        VoiceRunUnavailable(kind: VoiceRunUnavailableKind.routeNotReleased) =>
          l10n.voiceRouteNotReleased,
        VoiceRunUnavailable(kind: VoiceRunUnavailableKind.callSuspended) =>
          l10n.voiceCallSuspended,
        VoiceRunUnavailable(kind: VoiceRunUnavailableKind.headsetUnavailable) =>
          l10n.voiceHeadsetUnavailable,
        VoiceRunUnavailable(kind: VoiceRunUnavailableKind.signInRequired) =>
          l10n.voiceSignInRequired,
        VoiceRunUnavailable(kind: VoiceRunUnavailableKind.microphonePermissionRequired) =>
          l10n.voiceMicrophonePermissionRequired,
        VoiceRunUnavailable(kind: VoiceRunUnavailableKind.appNotVisible) =>
          l10n.voiceAppNotVisible,
        VoiceRunUnavailable(kind: VoiceRunUnavailableKind.microphoneCleanupIncomplete) =>
          l10n.voiceMicrophoneCleanupIncomplete,
        _ when routeCleanupUnavailable => l10n.voiceRouteCleanupUnavailable,
        // The heard text, the dialogue, the reply and the outcomes are shown
        // apart by the run card; the status line only invites the next command.
        _ => l10n.voiceTapToTalk,
      },
    };
    return Text(
      text,
      style: theme.textTheme.bodySmall,
      textAlign: TextAlign.center,
    );
  }

  static String _setupMessage(
    AppLocalizations l10n,
    SttConfigurationIssue issue,
  ) {
    return switch (issue) {
      SttConfigurationIssue.groqApiKey => l10n.voiceSttSetupGroq,
      SttConfigurationIssue.elevenLabsApiKey => l10n.voiceSttSetupElevenLabs,
      SttConfigurationIssue.speechRecognitionConfig =>
        l10n.voiceSttSetupConfiguration,
      SttConfigurationIssue.offlineCtcModel => l10n.voiceSttSetupOfflineCtc,
      SttConfigurationIssue.whisperBaseModel => l10n.voiceSttSetupWhisper,
      SttConfigurationIssue.systemRecognizer => l10n.voiceSttSetupSystem,
      SttConfigurationIssue.unknown => l10n.voiceSttSetupUnknown,
    };
  }
}

/// The big voice-command button — tap-to-talk entry point (the
/// wake-word path triggers the same state machine without a tap).
class _MicButton extends StatelessWidget {
  const _MicButton({required this.onPressed});

  final VoidCallback onPressed;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    final scheme = Theme.of(context).colorScheme;
    return Semantics(
      button: true,
      label: l10n.micButtonLabel,
      child: Tooltip(
        message: l10n.micButtonLabel,
        child: InkResponse(
          onTap: onPressed,
          customBorder: const CircleBorder(),
          child: Container(
            width: AppConfig.micButtonDiameter,
            height: AppConfig.micButtonDiameter,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: scheme.primaryContainer,
            ),
            child: Icon(
              Icons.mic,
              size: AppConfig.micButtonIconSize,
              color: scheme.onPrimaryContainer,
            ),
          ),
        ),
      ),
    );
  }
}

/// Banner shown when the playback path reports [PlaybackStatus.noDevice]:
/// Spotify is closed/killed and the API cannot start playback for it
/// — deep-link the app back open.
class _NoActiveDeviceBanner extends StatelessWidget {
  const _NoActiveDeviceBanner({required this.onOpenSpotify});

  final Future<void> Function() onOpenSpotify;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    final scheme = Theme.of(context).colorScheme;
    return Card(
      color: scheme.errorContainer,
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Row(
          children: <Widget>[
            Icon(Icons.volume_off_outlined, color: scheme.onErrorContainer),
            const SizedBox(width: 12),
            Expanded(
              child: Text(
                l10n.homeNoDeviceBanner,
                style: TextStyle(color: scheme.onErrorContainer),
              ),
            ),
            const SizedBox(width: 8),
            TextButton(
              onPressed: onOpenSpotify,
              child: Text(l10n.homeOpenSpotify),
            ),
          ],
        ),
      ),
    );
  }
}

/// Guided mic re-grant banner: shown when the wake-word
/// service was refused for lack of RECORD_AUDIO. Same visual idiom as the
/// re-auth / no-device banners; the tap-to-talk path below stays usable.
class _MicPermissionBanner extends StatelessWidget {
  const _MicPermissionBanner({required this.onGrant});

  final Future<void> Function() onGrant;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    final scheme = Theme.of(context).colorScheme;
    return Card(
      color: scheme.errorContainer,
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Row(
          children: <Widget>[
            Icon(Icons.mic_off_outlined, color: scheme.onErrorContainer),
            const SizedBox(width: 12),
            Expanded(
              child: Text(
                l10n.homeMicPermissionBanner,
                style: TextStyle(color: scheme.onErrorContainer),
              ),
            ),
            const SizedBox(width: 8),
            TextButton(
              onPressed: onGrant,
              child: Text(l10n.homeMicPermissionGrant),
            ),
          ],
        ),
      ),
    );
  }
}

/// Visible fallback for the native restart reminder when notification access
/// is unavailable, or while the user has Home open after an OEM kill.
class _VoiceServiceStoppedBanner extends StatelessWidget {
  const _VoiceServiceStoppedBanner({required this.onRestart});

  final Future<void> Function() onRestart;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    final scheme = Theme.of(context).colorScheme;
    return Card(
      color: scheme.errorContainer,
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Row(
          children: <Widget>[
            Icon(Icons.mic_off_outlined, color: scheme.onErrorContainer),
            const SizedBox(width: 12),
            Expanded(
              child: Text(
                l10n.homeVoiceServiceStoppedBanner,
                style: TextStyle(color: scheme.onErrorContainer),
              ),
            ),
            const SizedBox(width: 8),
            TextButton(
              onPressed: onRestart,
              child: Text(l10n.homeVoiceServiceRestart),
            ),
          ],
        ),
      ),
    );
  }
}

/// Material banner: "session ends soon" + one-tap re-login.
class _ReauthBanner extends StatelessWidget {
  const _ReauthBanner({required this.onReauth});

  final VoidCallback onReauth;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    final scheme = Theme.of(context).colorScheme;
    return Card(
      color: scheme.errorContainer,
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Row(
          children: <Widget>[
            Icon(Icons.warning_amber_rounded, color: scheme.onErrorContainer),
            const SizedBox(width: 12),
            Expanded(
              child: Text(
                l10n.homeReauthBanner,
                style: TextStyle(color: scheme.onErrorContainer),
              ),
            ),
            const SizedBox(width: 8),
            TextButton(onPressed: onReauth, child: Text(l10n.reauthNow)),
          ],
        ),
      ),
    );
  }
}
