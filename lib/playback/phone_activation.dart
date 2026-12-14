import 'package:flutter/foundation.dart';

import '../spotify/models.dart';
import '../spotify/spotify_api.dart';
import '../spotify/spotify_exceptions.dart';
import 'mutation_fence.dart';
import '../spotify/playback_requests.dart';
import 'playback_actions.dart';
import 'voice_mutation_dispatcher.dart';

/// Makes this phone the active Spotify device when a command finds none.
///
/// After the App Remote connection Spotify lists the phone but leaves it
/// inactive, and Spotify's Web API refuses an untargeted command without an
/// active device. One transfer with `play: false` makes the phone active.
/// The transfer is only ever sent when no controllable device is active, so
/// playback is never taken from another device, and at most once per command.
///
/// Spotify answers the transfer with 204 at once but reports the phone active
/// only later (about 3.2 s measured), and the order of execution between
/// player calls is not guaranteed. The command is therefore sent only after a
/// read of `GET /me/player` shows this phone as the active device; if that
/// does not happen within the bound the command ends as `noActiveDevice`,
/// nothing is sent and the transfer is not repeated.

/// The device type Spotify reports for a phone.
const String phoneDeviceType = 'Smartphone';

sealed class PhoneActivationResult {
  const PhoneActivationResult();
}

/// The transfer took effect: Spotify reports the phone [deviceId] as the
/// active device. [state] is the playback state read at that moment (its
/// `device` is the phone's entry, with the volume Spotify reports for it); the
/// command is sent explicitly to [deviceId].
final class PhoneActivated extends PhoneActivationResult {
  const PhoneActivated(this.deviceId, this.state);

  final String deviceId;
  final PlayerSnapshot state;
}

/// No transfer was made, or it did not take effect within the bound; [reason]
/// is what the command reports.
final class PhoneNotActivated extends PhoneActivationResult {
  const PhoneNotActivated(this.reason);

  final UnavailableReason reason;
}

/// The device a command is sent to, resolved from one device listing.
sealed class CommandDevice {
  const CommandDevice();
}

/// The command can be sent; [deviceId] is the device to address, or null for
/// the active one. [activatedState] is the playback state read after this
/// command made the phone active (null when no transfer was needed): the
/// phone's entry in it is current, which a read before the transfer is not.
final class CommandDeviceReady extends CommandDevice {
  const CommandDeviceReady(this.deviceId, {this.activatedState});

  final String? deviceId;
  final PlayerSnapshot? activatedState;
}

/// The command is not sent; [reason] is what it reports.
final class CommandDeviceUnavailable extends CommandDevice {
  const CommandDeviceUnavailable(this.reason);

  final UnavailableReason reason;
}

/// The one place that decides, for every command that is sent to a device
/// (voice actions, voice starts and the Home buttons), which device it goes to
/// and whether this phone is made active first.
///
/// [devices] is the listing the command just read; [forced] is the device id
/// of the "force this phone" setting, or null. When the listing has no active
/// controllable device and [phoneNames] is set, [PhoneActivation] sends its one
/// transfer, waits until the phone is reported active and the command is
/// addressed to it; a null [phoneNames] never transfers. [sleep] waits between
/// the reads of that wait. [fence] is consulted before the transfer and after
/// each await of the wait; a closed fence ends the wait with [MutationFenced].
Future<CommandDevice> resolveCommandDevice({
  required SpotifyApi api,
  required List<Device> devices,
  required String? forced,
  required Future<List<String>> Function()? phoneNames,
  Future<void> Function(Duration delay)? sleep,
  MutationFence fence = openFence,
  VoiceMutationDispatcher? mutations,
}) async {
  final unavailable = unavailableReasonOf(devices, forced);
  if (unavailable == UnavailableReason.noActiveDevice && phoneNames != null) {
    final activation = await PhoneActivation(
      api: api,
      phoneNames: phoneNames,
      sleep: sleep ?? Future.delayed,
      mutations: mutations,
    ).activate(devices, fence: fence);
    return switch (activation) {
      PhoneActivated(:final deviceId, :final state) =>
        CommandDeviceReady(deviceId, activatedState: state),
      PhoneNotActivated(:final reason) => CommandDeviceUnavailable(reason),
    };
  }
  if (unavailable != null) return CommandDeviceUnavailable(unavailable);
  return CommandDeviceReady(forced);
}

/// What a "phone not listed" log line says about the listing, without names or
/// ids: per device its type, `is_active`, `is_restricted` and which of the
/// phone's own names its listed name equals (`ownName` is the index into
/// [ownNames], or `none`). The type is Spotify's closed device-type word
/// (`Smartphone`, `Computer`, ...).
String _describeListedDevices(List<Device> devices, List<String> ownNames) =>
    devices.map((d) {
      final index = _ownNameIndex(d, ownNames);
      return '{type=${d.type}, active=${d.isActive}, '
          'restricted=${d.isRestricted}, '
          'ownName=${index < 0 ? 'none' : index}}';
    }).join(', ');

/// The index in [ownNames] of the name [device] is listed under, or -1.
int _ownNameIndex(Device device, List<String> ownNames) =>
    ownNames.indexWhere((n) => n.isNotEmpty && n == device.name);

class PhoneActivation {
  const PhoneActivation({
    required this.api,
    required this.phoneNames,
    required this.sleep,
    this.mutations,
  });

  /// The guarded transport the transfer goes through when the command has a
  /// fence that can close; null sends it directly (the Home buttons).
  final VoiceMutationDispatcher? mutations;

  /// Reads of `GET /me/player` while the transfer takes effect: one every
  /// [effectInterval], at most [effectAttempts] (4.5 s in all). Internal
  /// limits, not settings: Spotify reported the phone active 3.2 s after the
  /// transfer in the one measurement, so the bound leaves a margin.
  static const int effectAttempts = 9;
  static const Duration effectInterval = Duration(milliseconds: 500);

  final SpotifyApi api;

  /// Waits between the reads of the wait for the transfer to take effect.
  final Future<void> Function(Duration delay) sleep;

  /// The names Spotify may list this phone under: the device model and the
  /// user-visible device name. The Spotify app does not always register the
  /// same one (one session listed the model, another the device name), so the
  /// listed name of this phone is any of them. Empty when none is known.
  final Future<List<String>> Function() phoneNames;

  /// The device that is this phone: controllable, with an id, of type
  /// [phoneDeviceType] and listed under one of the phone's own [names]. Null
  /// when none or more than one device fits; with several, which one is this
  /// phone cannot be told.
  static Device? phoneIn(List<Device> devices, List<String> names) {
    if (names.isEmpty) return null;
    final matches = devices
        .where((d) =>
            !d.isRestricted &&
            d.id != null &&
            d.type == phoneDeviceType &&
            _ownNameIndex(d, names) >= 0)
        .toList(growable: false);
    return matches.length == 1 ? matches.single : null;
  }

  /// Sends the one transfer for a command that found [devices] without an
  /// active controllable device, then waits until Spotify reports the phone as
  /// the active device. A failure that keeps its own class (401, 403, 429, a
  /// dead session) is rethrown for the caller's usual mapping; any other
  /// transfer failure, and a transfer that did not take effect within the
  /// bound, leave [UnavailableReason.noActiveDevice] (nothing is retried).
  ///
  /// [fence] is consulted after the lookup of the phone's names and
  /// immediately before the transfer (a closed fence there throws
  /// [MutationFenced] with nothing sent), and after every await of the wait
  /// (a closed fence there throws it with the transfer already sent).
  Future<PhoneActivationResult> activate(
    List<Device> devices, {
    MutationFence fence = openFence,
  }) async {
    final names = await phoneNames();
    final phone = phoneIn(devices, names);
    if (phone == null) {
      debugPrint('[transfer] phone not listed: ${devices.length} device(s), '
          'no single $phoneDeviceType with one of this phone\'s names; '
          '${_describeListedDevices(devices, names)}');
      return const PhoneNotActivated(UnavailableReason.phoneNotListed);
    }
    final id = phone.id!;
    ensureFenceOpen(fence);
    final guardedMutations = mutations;
    try {
      if (guardedMutations == null) {
        await api.transferPlayback(id);
      } else {
        await CommandMutations(guardedMutations, fence).send(
          () => PlaybackRequests.transfer(id),
          () => api.transferPlayback(id),
        );
      }
    } on SpotifyApiException catch (error) {
      final status = error.statusCode;
      if (status == 401 || status == 403 || status == 429) rethrow;
      debugPrint('[transfer] failed, status $status');
      return const PhoneNotActivated(UnavailableReason.noActiveDevice);
    }
    debugPrint('[transfer] accepted, ownName=${_ownNameIndex(phone, names)}');
    return _awaitEffect(id, fence);
  }

  /// Reads the playback state until it names the phone [id] as the active
  /// device. A read that fails with a status that is not one of the classes
  /// above, or that finds no state, counts as "not yet".
  Future<PhoneActivationResult> _awaitEffect(
    String id,
    MutationFence fence,
  ) async {
    final clock = Stopwatch()..start();
    for (var attempt = 0; attempt < effectAttempts; attempt++) {
      await sleep(effectInterval);
      ensureFenceOpen(fence, earlierSent: true);
      PlayerSnapshot? state;
      try {
        state = await api.getPlayerState();
      } on SpotifyApiException catch (error) {
        final status = error.statusCode;
        if (status == 401 || status == 403 || status == 429) rethrow;
      }
      ensureFenceOpen(fence, earlierSent: true);
      final device = state?.device;
      if (state != null && device != null && device.id == id && device.isActive) {
        debugPrint('[transfer] effective after ${clock.elapsedMilliseconds} ms');
        return PhoneActivated(id, state);
      }
    }
    debugPrint('[transfer] not effective within '
        '${clock.elapsedMilliseconds} ms');
    return const PhoneNotActivated(UnavailableReason.noActiveDevice);
  }
}
