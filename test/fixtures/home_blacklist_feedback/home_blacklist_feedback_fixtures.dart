import 'package:rubato/blacklist/blacklist_current_operation.dart';

/// Independently authored, user-visible outcomes for Home's shared
/// blacklist-current action. The strings deliberately contain neither a
/// captured URI nor playback metadata.
class HomeBlacklistFeedbackFixture {
  const HomeBlacklistFeedbackFixture({
    required this.resultKind,
    required this.expectedMessage,
  });

  final BlacklistCurrentResultKind resultKind;
  final String expectedMessage;

  BlacklistCurrentResult result() => BlacklistCurrentResult(kind: resultKind);
}

abstract final class HomeBlacklistFeedbackFixtures {
  static const String acceptedMessage = 'Saved to blacklist. Skip requested.';
  static const String pendingMessage =
      'Saved to blacklist. Automatic skip decision pending.';
  static const String deferredMessage = 'Saved to blacklist. Skip deferred.';
  static const String rejectedMessage =
      'Saved to blacklist. Skip was rejected.';
  static const String unconfirmedMessage =
      'Saved to blacklist. Skip status is unconfirmed.';
  static const String alreadyMovedMessage =
      'Saved to blacklist. Playback already moved.';
  static const String targetUnavailableMessage =
      "Couldn't identify the current track. Try again.";
  static const String storageUnavailableMessage =
      'Blacklist storage is unavailable.';
  static const String storageFailedMessage =
      "Couldn't save the blacklist entry.";

  static const HomeBlacklistFeedbackFixture targetUnavailable =
      HomeBlacklistFeedbackFixture(
        resultKind: BlacklistCurrentResultKind.targetUnavailable,
        expectedMessage: targetUnavailableMessage,
      );

  static const List<HomeBlacklistFeedbackFixture> all =
      <HomeBlacklistFeedbackFixture>[
        HomeBlacklistFeedbackFixture(
          resultKind: BlacklistCurrentResultKind.committedAndSkipAccepted,
          expectedMessage: acceptedMessage,
        ),
        HomeBlacklistFeedbackFixture(
          resultKind: BlacklistCurrentResultKind.committedSkipDeferred,
          expectedMessage: deferredMessage,
        ),
        HomeBlacklistFeedbackFixture(
          resultKind: BlacklistCurrentResultKind.committedSkipPending,
          expectedMessage: pendingMessage,
        ),
        HomeBlacklistFeedbackFixture(
          resultKind: BlacklistCurrentResultKind.committedAndSkipRejected,
          expectedMessage: rejectedMessage,
        ),
        HomeBlacklistFeedbackFixture(
          resultKind: BlacklistCurrentResultKind.committedAndSkipUnconfirmed,
          expectedMessage: unconfirmedMessage,
        ),
        HomeBlacklistFeedbackFixture(
          resultKind: BlacklistCurrentResultKind.committedAlreadyMoved,
          expectedMessage: alreadyMovedMessage,
        ),
        targetUnavailable,
        HomeBlacklistFeedbackFixture(
          resultKind: BlacklistCurrentResultKind.storageUnavailable,
          expectedMessage: storageUnavailableMessage,
        ),
        HomeBlacklistFeedbackFixture(
          resultKind: BlacklistCurrentResultKind.storageFailed,
          expectedMessage: storageFailedMessage,
        ),
      ];
}
