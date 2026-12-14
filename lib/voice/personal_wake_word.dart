import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import '../core/config.dart';
import '../core/personal_wake_word_asset_configuration.dart';
import 'openwakeword.dart';
import 'wake_word.dart';

/// Explicitly opted-in local manual-test engine. Configuration values remain
/// in the caller-supplied asset and are validated by the native boundary.
final class PersonalWakeWordConfigurationException implements Exception {
  const PersonalWakeWordConfigurationException(this.message);

  final String message;

  @override
  String toString() => 'PersonalWakeWordConfigurationException($message)';
}

typedef PersonalWakeWordAssetLoader = Future<String> Function(String asset);
typedef PersonalWakeWordTerminationHandler = void Function(
  OpenWakeWordException error,
);

// Identity of the personal runtime manifest. The native boundary
// (`PersonalWakeWordConfiguration.kt`) accepts the same schema, version and
// model version grammar.
const String _manifestSchema = 'personal-wake-word-runtime';
const int _manifestVersion = 2;

/// `MAJOR.MINOR.PATCH`: three ASCII decimal numbers without leading zeros.
final RegExp _modelVersionGrammar = RegExp(
  r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$',
);

/// Checked before the grammar; it also bounds the load log line.
const int _modelVersionMaximumCharacters = 32;

/// The model version of a manifest with the supported identity.
String _requireModelVersion(Map<String, dynamic> manifest) {
  final version = manifest['version'];
  if (manifest['schema'] != _manifestSchema ||
      version is! int ||
      version != _manifestVersion) {
    throw const PersonalWakeWordConfigurationException(
      'Personal wake-word configuration schema is unsupported',
    );
  }
  final modelVersion = manifest['modelVersion'];
  if (modelVersion is! String ||
      modelVersion.length > _modelVersionMaximumCharacters ||
      !_modelVersionGrammar.hasMatch(modelVersion)) {
    throw const PersonalWakeWordConfigurationException(
      'Personal wake-word model version is missing or malformed',
    );
  }
  return modelVersion;
}

final class PersonalWakeWordEngine
    implements
        WakeWordEngine,
        WakeCaptureTerminationSource,
        WakeCaptureStatusSource {
  PersonalWakeWordEngine(this.detector, {required String modelVersion}) {
    var modelLoadLogged = false;
    detector.initializedObserver = () {
      if (modelLoadLogged) return;
      modelLoadLogged = true;
      debugPrint(
        '[voice] personal wake-word model loaded: version=$modelVersion',
      );
    };
    detector.terminalObserver = (error) {
      _terminationHandler?.call(WakeCaptureTermination(_generation, error));
    };
    detector.nativeRecorderObserver = (state) {
      _statusHandler?.call(_generation, state);
    };
  }

  int _generation = 0;
  void Function(WakeCaptureTermination)? _terminationHandler;
  void Function(int, WakeRecorderState)? _statusHandler;

  @override
  void setCaptureStatusHandler(void Function(int, WakeRecorderState)? handler) {
    _statusHandler = handler;
  }

  @override
  int get nextCaptureGeneration => _generation + 1;

  @override
  void setCaptureTerminationHandler(
    void Function(WakeCaptureTermination)? handler,
  ) {
    _terminationHandler = handler;
  }

  final OpenWakeWordDetector detector;

  static Future<PersonalWakeWordEngine> fromAsset(
    String asset, {
    PersonalWakeWordTerminationHandler? onCaptureTerminated,
    PersonalWakeWordAssetLoader? assetLoader,
  }) async {
    final configuration = PersonalWakeWordConfigAsset.fromBuildConfiguration(
      asset,
    );
    final String contents;
    try {
      contents = await (assetLoader ?? rootBundle.loadString)(
        configuration.value,
      );
    } on FlutterError {
      throw const PersonalWakeWordConfigurationException(
        'Personal wake-word configuration is unavailable',
      );
    }
    final Object? decoded;
    try {
      decoded = jsonDecode(contents);
    } on FormatException {
      throw const PersonalWakeWordConfigurationException(
        'Personal wake-word configuration is unavailable',
      );
    }
    if (decoded is! Map<String, dynamic>) {
      throw const PersonalWakeWordConfigurationException(
        'Personal wake-word configuration must be an object',
      );
    }
    final modelVersion = _requireModelVersion(decoded);
    final forwardedConfiguration = <String, Object?>{
      ...decoded,
      // The private manifest owns model/trigger values. The shared admission
      // bound remains an app contract and is forwarded without inspecting or
      // logging any private asset value.
      AppConfig.openWakeWordMaxPendingAdmissionsField:
          AppConfig.openWakeWordMaxPendingAdmissions,
    };
    return PersonalWakeWordEngine(
      OpenWakeWordDetector(
        modelConfiguration: Map<String, Object?>.unmodifiable(
          forwardedConfiguration,
        ),
        captureMode: WakeWordCaptureMode.native,
        onTerminalFailure: onCaptureTerminated,
        // Native error details can originate from a private local manifest.
        // The controller receives the typed failure through the bridge; logs
        // deliberately expose neither the error payload nor asset names.
        onError: (_) => debugPrint('[voice] personal wake-word error'),
      ),
      modelVersion: modelVersion,
    );
  }

  @override
  Future<void> start(void Function(int keywordIndex) onWake) async {
    _generation++;
    try {
      await detector.start(onWake);
    } on OpenWakeWordException catch (error) {
      // The route lifecycle refused this start; nothing was opened.
      if (error.code == OpenWakeWordCode.wakeNotAdmitted) {
        throw const WakeStartNotAdmittedException();
      }
      rethrow;
    }
  }

  @override
  Future<void> stop() => detector.stop();
  @override
  Future<void> dispose() => detector.dispose();
}
