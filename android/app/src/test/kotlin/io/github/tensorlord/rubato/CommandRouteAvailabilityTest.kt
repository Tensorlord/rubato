package io.github.tensorlord.rubato

import java.io.File
import javax.xml.parsers.DocumentBuilderFactory
import org.junit.Assert.assertEquals
import org.junit.Test

class CommandRouteAvailabilityTest {
    private fun rolloutEnabled() = routingCaseRows().single { it.first == "validRolloutEnabled" }.second.let {
        VoiceAudioRoutingConfiguration.parse(routingValues(it), routingDeadlines(it), it[10].toLong())
    }

    @Test
    fun api_24_to_30_keep_the_built_in_path() {
        for (sdk in 24..30) {
            assertEquals(
                CommandRouteAvailability.Unavailable(CommandRouteUnavailability.API_LEVEL),
                CommandRouteAvailability.evaluate(sdk) { rolloutEnabled() },
            )
        }
    }

    @Test
    fun a_rejected_manifest_or_disabled_rollout_keeps_headset_capture_off() {
        assertEquals(
            CommandRouteAvailability.Unavailable(CommandRouteUnavailability.MANIFEST_REJECTED),
            CommandRouteAvailability.evaluate(31) { throw IllegalArgumentException("unknown input") },
        )
        assertEquals(
            CommandRouteAvailability.Unavailable(CommandRouteUnavailability.ROLLOUT_DISABLED),
            CommandRouteAvailability.evaluate(31) { validRoutingConfiguration() },
        )
        val enabled = rolloutEnabled()
        assertEquals(CommandRouteAvailability.Available(enabled), CommandRouteAvailability.evaluate(31) { enabled })
    }

    /** The production service never reaches the evaluation route; every other pairing is admitted. */
    @Test
    fun evaluation_fence_refuses_only_the_production_service_evaluation_pairing() {
        val expected = mapOf(
            (CaptureChannelCaller.PRODUCTION_SERVICE to CaptureRoutePurpose.EVALUATION) to false,
            (CaptureChannelCaller.PRODUCTION_SERVICE to CaptureRoutePurpose.COMMAND) to true,
            (CaptureChannelCaller.ACTIVITY to CaptureRoutePurpose.EVALUATION) to true,
            (CaptureChannelCaller.ACTIVITY to CaptureRoutePurpose.COMMAND) to true,
        )
        for ((pairing, admitted) in expected) {
            assertEquals(pairing.toString(), admitted, CaptureRouteFence.admits(pairing.first, pairing.second))
        }
    }

    /**
     * Permission scope: the route needs only
     * MODIFY_AUDIO_SETTINGS beside RECORD_AUDIO; no Bluetooth, location, phone or
     * contacts permission is declared.
     */
    @Test
    fun declared_permissions_are_exactly_the_audited_set() {
        val document = DocumentBuilderFactory.newInstance().apply { isNamespaceAware = true }
            .newDocumentBuilder().parse(File("src/main/AndroidManifest.xml"))
        val nodes = document.getElementsByTagName("uses-permission")
        val declared = (0 until nodes.length).map {
            nodes.item(it).attributes.getNamedItemNS(ANDROID_NAMESPACE, "name").nodeValue
        }.toSet()
        assertEquals(
            setOf(
                "android.permission.INTERNET",
                "android.permission.BIND_NOTIFICATION_LISTENER_SERVICE",
                "android.permission.RECORD_AUDIO",
                "android.permission.MODIFY_AUDIO_SETTINGS",
                "android.permission.POST_NOTIFICATIONS",
                "android.permission.FOREGROUND_SERVICE",
                "android.permission.FOREGROUND_SERVICE_MICROPHONE",
                "android.permission.WAKE_LOCK",
                "android.permission.RECEIVE_BOOT_COMPLETED",
                "android.permission.REQUEST_IGNORE_BATTERY_OPTIMIZATIONS",
            ),
            declared,
        )
    }

    private companion object {
        const val ANDROID_NAMESPACE = "http://schemas.android.com/apk/res/android"
    }
}
