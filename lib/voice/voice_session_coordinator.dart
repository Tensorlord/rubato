/// Coordinates intent and ownership for a voice session.
///
/// A command may be cancelled before its microphone and route finish
/// releasing. Its service-bound lease stays alive until both have released,
/// or the route's clearing deadline reports unavailable.
///
/// Once a routed command's microphone has been released, only its route
/// release is outstanding and the next accepted capture may start: it is the
/// route lifecycle's one queued start, which waits natively for that release.
/// The earlier lease keeps counting as service demand until its settlement.
///
/// An explicit Stop records two intents. The wake and service intent
/// ([stopped]) is cleared only by [resume]. The capture intent
/// ([captureStopped]) is cleared by [resume] or by a deliberate user capture
/// (`userInitiated` in [beginCapture]), which then runs as an activity-only
/// capture: it binds to no service, wakes nothing and starts nothing.
class VoiceSessionCoordinator {
  bool _authenticated = false;
  bool _microphoneGranted = false;
  bool _wakeEnabled = false;
  bool _wakeAvailable = false;
  bool _wakeIntentReady = false;
  bool _visible = false;
  bool _stopped = false;
  bool _captureStopped = false;
  int? _healthyService;
  int _nextCapture = 0;
  VoiceCaptureLease? _lease;
  final Set<int> _readersAwaitingRelease = <int>{};
  final Map<int, VoiceCaptureLease> _routesAwaitingRelease =
      <int, VoiceCaptureLease>{};
  bool _routeCleanupUnavailable = false;

  /// The capture whose release deadline set [_routeCleanupUnavailable]. Its
  /// late release edge ends the notice even when a later tap was admitted
  /// meanwhile and the capture is no longer tracked as a lease or a reader.
  int? _unavailableRouteGeneration;

  /// Captures whose microphone release native did not confirm in time. The
  /// reader may still run: Dart forwards no new owner until a released
  /// settlement of the capture's route arrives or native admits an explicit
  /// tap past its microphone-owner gate, either of which ends the wait. A
  /// released settlement usually follows the reader's exit but is not proof of
  /// it (native can settle as released after its teardown deadline while the
  /// reader still runs); native's owner gate and wake admission, not this set,
  /// keep a second owner from starting.
  final Set<int> _unconfirmedMicrophones = <int>{};

  /// Captures whose route reached Released (a settlement the route held).
  /// Kept only until the capture's microphone release is known.
  final Set<int> _releasedRoutes = <int>{};

  /// Called when a microphone release that the capture's own cancel reply
  /// could not confirm became known, with that capture's generation: by a late
  /// settlement of its route, or because native admitted a later explicit tap.
  void Function(int generation)? onMicrophoneReleaseConfirmed;

  /// Wake and service intent: true after an explicit Stop until [resume].
  bool get stopped => _stopped;

  /// Capture intent: true after an explicit Stop until [resume] or an
  /// admitted deliberate user capture.
  bool get captureStopped => _captureStopped;
  bool get microphoneGranted => _microphoneGranted;
  int? get healthyService => _healthyService;
  VoiceCaptureLease? get activeLease => _lease;
  bool get wakeWanted => wakeIntended && _microphoneGranted;

  /// Whether the user wants wake listening, whatever the microphone
  /// permission says: every [wakeWanted] condition but the permission. A
  /// wish that only the missing permission blocks is the guided re-grant
  /// state of the supervisor.
  bool get wakeIntended =>
      !_stopped &&
      _authenticated &&
      _wakeEnabled &&
      _wakeAvailable &&
      _wakeIntentReady;

  /// Demand survives cancellation and permission loss while a service-bound
  /// capture is still releasing. A dead service is never restarted by this
  /// property; the caller must establish an eligible user-initiated start.
  bool get serviceDemand =>
      wakeWanted ||
      (_lease?.serviceBound ?? false) ||
      _routesAwaitingRelease.values.any((lease) => lease.serviceBound);

  /// A lease or a superseded lease still awaits its microphone or route
  /// release, so a late settlement still has to be applied.
  bool get releaseOutstanding =>
      _lease != null || _routesAwaitingRelease.isNotEmpty;

  /// The latest route release ended at its deadline without a release edge
  /// (the route is unavailable until a later settlement says otherwise).
  bool get routeCleanupUnavailable => _routeCleanupUnavailable;

  void setWakeEnabled(bool enabled) => _wakeEnabled = enabled;
  void setWakeAvailable(bool available) => _wakeAvailable = available;

  /// The wake setting is known (restored) and the platform hosts the voice
  /// service. Until then the toggle's default value must not demand a service.
  void setWakeIntentReady(bool ready) => _wakeIntentReady = ready;

  void setAuthenticated(bool authenticated) {
    _authenticated = authenticated;
    if (!authenticated) {
      _healthyService = null;
      _cancelLease();
    }
  }

  void setMicrophoneGranted(bool granted) {
    _microphoneGranted = granted;
    if (!granted) {
      _healthyService = null;
      _cancelLease();
    }
  }

  void setVisible(bool visible) {
    _visible = visible;
    if (!visible && !(_lease?.serviceBound ?? false)) _cancelLease();
  }

  /// Only a deliberate user action may clear an explicit Stop: this is the
  /// wake toggle, the restart button and the mic re-grant, which restore both
  /// intents. A mic tap clears only the capture intent ([beginCapture]).
  void resume() {
    _stopped = false;
    _captureStopped = false;
  }

  void stop() {
    _stopped = true;
    _captureStopped = true;
    _healthyService = null;
    _cancelLease();
  }

  /// Records the identity of a service after confirmed foreground entry.
  void serviceStarted(int identity) {
    if (!_stopped && _authenticated && _microphoneGranted) {
      _healthyService = identity;
    }
  }

  /// A planned stop of [identity] is on its way: no capture may bind to it.
  /// Only the caller that has verified there is no demand may use this, so no
  /// lease is bound to the retiring service and nothing is cancelled.
  void serviceRetired(int identity) {
    if (_healthyService == identity) _healthyService = null;
  }

  /// An old service cannot invalidate a newer service or its command.
  void serviceDestroyed(int identity) {
    if (_healthyService == identity) _healthyService = null;
    if (_lease?.serviceIdentity == identity) _cancelLease();
  }

  /// Why a capture is refused now, or null when only a lease or reader still
  /// awaiting release would refuse it. The order is the order a user can act on.
  CaptureRefusal? captureRefusal({bool userInitiated = false}) {
    if (!_authenticated) return CaptureRefusal.notAuthenticated;
    if (!_microphoneGranted) return CaptureRefusal.microphonePermission;
    if (!_visible && _healthyService == null) return CaptureRefusal.notVisible;
    if (_captureStopped && !userInitiated) return CaptureRefusal.stopped;
    return null;
  }

  /// Returns null unless capture is eligible now and no lease is outstanding,
  /// except that a lease whose microphone is released and which only awaits
  /// its route release does not block the next capture.
  ///
  /// A [userInitiated] capture (a visible, deliberate mic tap) is admitted
  /// after an explicit Stop: it clears the capture intent only. It keeps the
  /// wake and service intent stopped, so [wakeWanted] and [serviceDemand] stay
  /// false and the lease is not service-bound. It still needs authentication,
  /// microphone permission and visibility (no healthy service owns it).
  ///
  /// A capture whose microphone release native did not confirm blocks every
  /// later capture, except that one with [retryUnconfirmedRelease] (an
  /// explicit tap) is admitted when nothing else blocks. Such a capture may
  /// never be settled by native (a phone fallback holds no route; a route
  /// past its release deadline settles only on a release edge), so the tap
  /// goes to native, whose idle gate refuses it while a reader still runs.
  VoiceCaptureLease? beginCapture({
    required bool routeRequired,
    bool userInitiated = false,
    bool retryUnconfirmedRelease = false,
  }) {
    final previous = _lease;
    final blocked =
        (previous != null &&
            !(previous._microphoneReleased && !previous._routeReleased)) ||
        _readersAwaitingRelease.isNotEmpty;
    if (captureRefusal(userInitiated: userInitiated) != null ||
        (blocked &&
            !(retryUnconfirmedRelease && _onlyUnconfirmedReleasesBlock))) {
      return null;
    }
    if (userInitiated) _captureStopped = false;
    if (previous != null && !previous._routeReleased) {
      _routesAwaitingRelease[previous.generation] = previous;
    }
    final lease = VoiceCaptureLease._(
      ++_nextCapture,
      _healthyService,
      routeRequired,
    );
    _lease = lease;
    return lease;
  }

  void microphoneReleased(int generation) {
    _releasedRoutes.remove(generation);
    _unconfirmedMicrophones.remove(generation);
    _readersAwaitingRelease.remove(generation);
    final lease = _lease;
    if (lease == null || lease.generation != generation) return;
    lease._microphoneReleased = true;
    _finishIfReleased(lease);
  }

  /// The capture's microphone release was not confirmed by native's reply.
  /// Dart stops forwarding new owners until the route of that same capture
  /// settles as released (now, if it already did, or later), or until native
  /// admits an explicit tap ([microphoneFreeAtStart]). That settlement is a
  /// hint, not a guarantee: native can report Released after its own teardown
  /// deadline with the reader still running. The fence against a second owner
  /// is native's: a start while the reader still runs ends as unavailable
  /// (`microphone_owner`) and wake admission is denied.
  void microphoneReleaseUnconfirmed(int generation) {
    if (_releasedRoutes.contains(generation)) {
      _confirmMicrophoneRelease(generation);
      return;
    }
    _unconfirmedMicrophones.add(generation);
  }

  /// Native admitted a command start past its microphone-owner gate, which
  /// holds while any earlier reader runs: every capture whose release was
  /// unconfirmed has therefore released it.
  void microphoneFreeAtStart() {
    for (final generation in _unconfirmedMicrophones.toList()) {
      _confirmMicrophoneRelease(generation);
    }
  }

  /// True when every capture still awaiting release is one whose microphone
  /// release native reported as unconfirmed.
  bool get _onlyUnconfirmedReleasesBlock {
    final previous = _lease;
    if (previous != null &&
        !(previous._microphoneReleased && !previous._routeReleased) &&
        !_unconfirmedMicrophones.contains(previous.generation)) {
      return false;
    }
    return _readersAwaitingRelease.every(_unconfirmedMicrophones.contains);
  }

  void _confirmMicrophoneRelease(int generation) {
    microphoneReleased(generation);
    onMicrophoneReleaseConfirmed?.call(generation);
  }

  /// A clearing deadline ends the lease even if the reader has not exited.
  ///
  /// [acquired] is false for a start that never held a route: it settles its
  /// lease but says nothing about whether the route itself was released.
  void routeSettled(
    int generation, {
    required bool released,
    bool acquired = true,
  }) {
    _applyRouteSettlement(generation, released: released, acquired: acquired);
    if (released && acquired) _noteRouteReleased(generation);
  }

  void _applyRouteSettlement(
    int generation, {
    required bool released,
    required bool acquired,
  }) {
    if (_routesAwaitingRelease.remove(generation) != null) {
      if (acquired) _noteRouteCleanup(generation, released: released);
      return;
    }
    final lease = _lease;
    if (lease == null || lease.generation != generation) return;
    if (acquired) _noteRouteCleanup(generation, released: released);
    if (!released) {
      lease._cancelled = true;
      if (!lease._microphoneReleased) {
        _readersAwaitingRelease.add(generation);
      }
      _lease = null;
      return;
    }
    lease._routeReleased = true;
    _finishIfReleased(lease);
  }

  void _noteRouteCleanup(int generation, {required bool released}) {
    _routeCleanupUnavailable = !released;
    _unavailableRouteGeneration = released ? null : generation;
  }

  /// A released route settles an unconfirmed microphone of the same capture.
  /// While that capture's microphone release is still unknown the settlement is
  /// remembered, for a report of the unconfirmed release that comes after it.
  void _noteRouteReleased(int generation) {
    // The deadline of this capture's route passed earlier; its release edge
    // is the later settlement that ends the unavailable route.
    if (_unavailableRouteGeneration == generation ||
        _readersAwaitingRelease.contains(generation)) {
      _routeCleanupUnavailable = false;
      _unavailableRouteGeneration = null;
    }
    if (_unconfirmedMicrophones.contains(generation)) {
      _confirmMicrophoneRelease(generation);
      return;
    }
    final lease = _lease;
    final microphoneUnknown =
        _readersAwaitingRelease.contains(generation) ||
        (lease != null &&
            lease.generation == generation &&
            !lease._microphoneReleased);
    if (microphoneUnknown) _releasedRoutes.add(generation);
  }

  void _cancelLease() {
    _lease?._cancelled = true;
  }

  void _finishIfReleased(VoiceCaptureLease lease) {
    if (lease._microphoneReleased && lease._routeReleased) _lease = null;
  }
}

/// Why [VoiceSessionCoordinator.beginCapture] refused a capture the user can
/// act on.
enum CaptureRefusal {
  /// Not signed in.
  notAuthenticated,

  /// Microphone permission is missing.
  microphonePermission,

  /// The app is not visible and no healthy service owns a capture.
  notVisible,

  /// An explicit Stop is recorded and the capture was not a deliberate tap.
  stopped,
}

/// Identifies one capture and its independently observable release barriers.
class VoiceCaptureLease {
  VoiceCaptureLease._(this.generation, this.serviceIdentity, bool routeRequired)
    : _routeReleased = !routeRequired;

  final int generation;
  final int? serviceIdentity;
  bool get serviceBound => serviceIdentity != null;
  bool _cancelled = false;
  bool get cancelled => _cancelled;
  bool _microphoneReleased = false;
  bool _routeReleased;
}
