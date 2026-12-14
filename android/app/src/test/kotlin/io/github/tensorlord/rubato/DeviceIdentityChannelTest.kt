package io.github.tensorlord.rubato

import org.junit.Assert.assertEquals
import org.junit.Test

class DeviceIdentityChannelTest {
    @Test
    fun theModelComesFirstThenTheDeviceName() {
        assertEquals(
            listOf("model-x", "Owner's phone"),
            DeviceIdentityChannel.namesOf("model-x", "Owner's phone"),
        )
    }

    @Test
    fun aMissingOrBlankNameIsLeftOut() {
        assertEquals(listOf("model-x"), DeviceIdentityChannel.namesOf("model-x", null))
        assertEquals(listOf("model-x"), DeviceIdentityChannel.namesOf("model-x", "  "))
        assertEquals(listOf(" padded "), DeviceIdentityChannel.namesOf(" padded ", null))
        assertEquals(listOf("Owner's phone"), DeviceIdentityChannel.namesOf(null, "Owner's phone"))
        assertEquals(emptyList<String>(), DeviceIdentityChannel.namesOf(null, ""))
    }

    @Test
    fun theSameNameIsListedOnce() {
        assertEquals(listOf("model-x"), DeviceIdentityChannel.namesOf("model-x", "model-x"))
    }
}
