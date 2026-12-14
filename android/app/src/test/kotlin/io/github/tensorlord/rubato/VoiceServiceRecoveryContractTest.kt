package io.github.tensorlord.rubato

import android.content.ContextWrapper
import android.content.pm.PackageManager
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.StandardMethodCodec
import java.nio.ByteBuffer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Test

/**
 * Native-facing recovery contracts which cannot be represented by Dart's
 * notification-listener permission fake.
 */
class VoiceServiceRecoveryContractTest {
    @Test
    fun deniedPostNotificationsSuppressesRestartReminder() {
        // A denied native permission must return before it touches any
        // notification service or PendingIntent API. The null-base context
        // deliberately throws if the guard is bypassed.
        VoiceServiceAlerts.postRestartReminder(DeniedPermissionContext())
        assertFalse(VoiceServiceAlerts.canPostRestartReminder(PackageManager.PERMISSION_DENIED))
    }

    @Test
    fun unexpectedServiceLossRetainsDartFacingServiceStoppedPayload() {
        val messenger = RecordingBinaryMessenger()
        VoiceServiceChannel.register(messenger, ContextWrapper(null))

        VoiceServiceChannel.notifyServiceStopped(
            userInitiated = false,
            requestedByDart = false,
            permissionRevoked = false,
        )

        val encodedCall = requireNotNull(messenger.sentMessage)
        encodedCall.rewind()
        val call = StandardMethodCodec.INSTANCE.decodeMethodCall(encodedCall)
        assertEquals("serviceStopped", call.method)
        val arguments = call.arguments as Map<*, *>
        assertEquals(false, arguments["userInitiated"])
        assertEquals(false, arguments["requestedByDart"])
        assertEquals(false, arguments["permissionRevoked"])
        assertEquals(null, arguments["serviceIdentity"])
        assertEquals(true, (arguments["engineGeneration"] as Number).toLong() > 0L)
    }

    @Test
    fun oldServiceDestructionDoesNotClearNewService() {
        val old = VoiceServiceIdentity.started()
        val current = VoiceServiceIdentity.started()
        assertFalse(VoiceServiceIdentity.stop(old, false))
        assertEquals(current, VoiceServiceIdentity.current)
    }

    @Test
    fun userStopFencesIntentBeforeServiceIsReleased() {
        val identity = VoiceServiceIdentity.started()
        assertEquals(true, VoiceServiceIdentity.requestUserStop(identity))
        assertEquals(true, VoiceServiceIdentity.stoppedByUser)
        assertEquals(identity, VoiceServiceIdentity.current)
        val stopGeneration = VoiceServiceIdentity.stopGeneration
        assertFalse(VoiceServiceIdentity.resume(stopGeneration - 1))
        assertEquals(true, VoiceServiceIdentity.stoppedByUser)
        assertEquals(true, VoiceServiceIdentity.resume(stopGeneration))
        assertFalse(VoiceServiceIdentity.stoppedByUser)
        assertEquals(true, VoiceServiceIdentity.stop(identity, false))
        assertEquals(null, VoiceServiceIdentity.current)
    }

    @Test
    fun aStartIsNotSatisfiedByAServiceWhoseStopIsAlreadyOnItsWay() {
        VoiceServiceIdentity.started()
        assertEquals(true, VoiceServiceIdentity.startIsAlreadySatisfied(running = true))
        assertEquals(false, VoiceServiceIdentity.startIsAlreadySatisfied(running = false))

        VoiceServiceIdentity.markPlannedStop()
        assertEquals(false, VoiceServiceIdentity.startIsAlreadySatisfied(running = true))

        // The next service that enters the foreground is not affected by the old stop.
        VoiceServiceIdentity.started()
        assertEquals(true, VoiceServiceIdentity.startIsAlreadySatisfied(running = true))
    }

    private fun decodeSent(messenger: RecordingBinaryMessenger): io.flutter.plugin.common.MethodCall {
        val encoded = requireNotNull(messenger.sentMessage)
        encoded.rewind()
        return StandardMethodCodec.INSTANCE.decodeMethodCall(encoded)
    }

    @Test
    fun routeSettlementReachesDartWithTheCaptureGenerationAndEngineGeneration() {
        val messenger = RecordingBinaryMessenger()
        VoiceServiceChannel.platformThreadPoster = { it.run() }
        VoiceServiceChannel.register(messenger, ContextWrapper(null))

        VoiceServiceChannel.notifyRouteEffect(CommandRouteEffect.RouteSettled(3, true, 41))

        val call = decodeSent(messenger)
        assertEquals("routeSettled", call.method)
        val arguments = call.arguments as Map<*, *>
        assertEquals(41L, (arguments["captureGeneration"] as Number).toLong())
        assertEquals(true, arguments["released"])
        assertEquals(true, arguments["acquired"])
        assertEquals(true, (arguments["engineGeneration"] as Number).toLong() > 0L)
    }

    @Test
    fun clearingExpiryReportsUnavailableAndAStartThatNeverAcquiredReportsReleased() {
        assertEquals(
            mapOf("captureGeneration" to 5L, "released" to false, "acquired" to true),
            VoiceServiceChannel.routeSettledArguments(CommandRouteEffect.RouteSettled(2, false, 5)),
        )
        assertEquals(
            mapOf("captureGeneration" to 6L, "released" to true, "acquired" to false),
            VoiceServiceChannel.routeSettledArguments(CommandRouteEffect.RouteNotAcquired(6)),
        )
    }

    @Test
    fun aWakeRearmOfferReachesDartAsAnEventWithoutPolicyDetail() {
        val messenger = RecordingBinaryMessenger()
        VoiceServiceChannel.platformThreadPoster = { it.run() }
        VoiceServiceChannel.register(messenger, ContextWrapper(null))

        VoiceServiceChannel.notifyRouteEffect(CommandRouteEffect.WakeRearmAllowed(verifiedBuiltInRequired = true))

        val call = decodeSent(messenger)
        assertEquals("wakeRearmAllowed", call.method)
        assertEquals(setOf("engineGeneration"), (call.arguments as Map<*, *>).keys)
    }

    @Test
    fun aForeignHolderChangeReachesDartAsAHeldFlagOnly() {
        val messenger = RecordingBinaryMessenger()
        VoiceServiceChannel.platformThreadPoster = { it.run() }
        VoiceServiceChannel.register(messenger, ContextWrapper(null))

        VoiceServiceChannel.notifyRouteEffect(CommandRouteEffect.ForeignHolderChanged(held = true, wakeStopped = true))

        val call = decodeSent(messenger)
        assertEquals("foreignHolderChanged", call.method)
        val arguments = call.arguments as Map<*, *>
        assertEquals(setOf("held", "engineGeneration"), arguments.keys)
        assertEquals(true, arguments["held"])
    }

    @Test
    fun effectsOfUntaggedStartsAndOtherEffectsAreNotSentToDart() {
        val messenger = RecordingBinaryMessenger()
        VoiceServiceChannel.platformThreadPoster = { it.run() }
        VoiceServiceChannel.register(messenger, ContextWrapper(null))

        VoiceServiceChannel.notifyRouteEffect(
            CommandRouteEffect.RouteSettled(1, true, CommandRouteLifecycle.NO_CAPTURE),
        )
        VoiceServiceChannel.notifyRouteEffect(CommandRouteEffect.UseBuiltInCommandPath)

        assertEquals(null, messenger.sentMessage)
    }

    private class DeniedPermissionContext : ContextWrapper(null) {
        override fun checkSelfPermission(permission: String): Int =
            PackageManager.PERMISSION_DENIED

        override fun checkPermission(permission: String, pid: Int, uid: Int): Int =
            PackageManager.PERMISSION_DENIED
    }

    private class RecordingBinaryMessenger : BinaryMessenger {
        var sentMessage: ByteBuffer? = null

        override fun send(channel: String, message: ByteBuffer?) {
            sentMessage = message?.duplicate()?.also { it.rewind() }
        }

        override fun send(
            channel: String,
            message: ByteBuffer?,
            callback: BinaryMessenger.BinaryReply?,
        ) {
            send(channel, message)
            callback?.reply(null)
        }

        override fun setMessageHandler(
            channel: String,
            handler: BinaryMessenger.BinaryMessageHandler?,
        ) = Unit
    }
}
