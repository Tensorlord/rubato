import 'package:rubato/voice/openwakeword.dart';

/// Independently named terminal-event inputs and expected recovery outcomes.
final class WakeWordRecoveryFixture {
  const WakeWordRecoveryFixture({required this.terminalCode});

  final String terminalCode;

  OpenWakeWordException error() =>
      OpenWakeWordException(terminalCode, 'synthetic terminal failure');
}

const List<WakeWordRecoveryFixture> terminalWakeWordRecoveryFixtures =
    <WakeWordRecoveryFixture>[
      WakeWordRecoveryFixture(terminalCode: OpenWakeWordCode.capture),
      WakeWordRecoveryFixture(terminalCode: OpenWakeWordCode.modelLoad),
      WakeWordRecoveryFixture(terminalCode: OpenWakeWordCode.inference),
    ];

const WakeWordRecoveryFixture ineligibleWakeWordRecoveryFixture =
    WakeWordRecoveryFixture(terminalCode: OpenWakeWordCode.capture);
