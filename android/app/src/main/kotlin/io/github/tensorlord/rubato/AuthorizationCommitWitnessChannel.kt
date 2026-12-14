package io.github.tensorlord.rubato

import android.content.Context
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodChannel

/**
 * Synchronous Android durability witness for the encrypted auth envelope.
 *
 * This preference contains only an opaque, locally generated revision. It
 * never contains an OAuth token, Spotify identity, or any other credential.
 */
object AuthorizationCommitWitnessChannel {
    const val CHANNEL_NAME = "rubato/authorization_commit_witness"
    const val READ_COMMITTED_REVISION_METHOD = "readCommittedRevision"
    const val COMMIT_REVISION_METHOD = "commitRevision"
    const val REVISION_ARGUMENT = "revision"
    const val PREFERENCES_NAME = "authorization_commit_witness"
    const val COMMITTED_REVISION_KEY = "committed_revision"
    const val INVALID_ARGUMENT_CODE = "INVALID_ARGUMENT"
    const val COMMIT_FAILED_CODE = "COMMIT_FAILED"

    fun register(messenger: BinaryMessenger, context: Context) {
        val preferences = context.getSharedPreferences(PREFERENCES_NAME, Context.MODE_PRIVATE)
        MethodChannel(messenger, CHANNEL_NAME).setMethodCallHandler { call, result ->
            when (call.method) {
                READ_COMMITTED_REVISION_METHOD -> result.success(
                    preferences.getString(COMMITTED_REVISION_KEY, null),
                )
                COMMIT_REVISION_METHOD -> {
                    val revision = call.argument<String>(REVISION_ARGUMENT)
                    if (revision.isNullOrEmpty()) {
                        result.error(INVALID_ARGUMENT_CODE, "A non-empty commit revision is required.", null)
                    } else if (preferences.edit().putString(COMMITTED_REVISION_KEY, revision).commit()) {
                        result.success(null)
                    } else {
                        result.error(COMMIT_FAILED_CODE, "Authorization commit witness was not durable.", null)
                    }
                }
                else -> result.notImplemented()
            }
        }
    }
}
