package io.github.tensorlord.rubato

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioDeviceInfo
import android.media.AudioManager
import androidx.annotation.RequiresApi
import java.util.concurrent.Executor

/** Registers the persistent route listeners; the session registers them before any snapshot. */
internal fun interface CommandRouteListeners {
    fun register(executor: Executor, onCommunicationDevice: () -> Unit, onAudioMode: () -> Unit): AutoCloseable
}

/**
 * AudioManager-only adapter (API 31+): no Bluetooth, call or contact API is
 * used, so `MODIFY_AUDIO_SETTINGS` and `RECORD_AUDIO` are the only permissions.
 * Devices are re-enumerated on every acquisition; IDs and addresses stay in
 * memory for that acquisition and nothing is matched by name.
 */
@RequiresApi(31)
internal class AndroidCommandRoutePlatform(private val context: Context) : CommandRoutePlatform, CommandRouteListeners {
    private val audioManager: AudioManager =
        context.getSystemService(AudioManager::class.java) ?: throw IllegalStateException("audio manager unavailable")

    override fun recordPermissionGranted(): Boolean =
        context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    override fun audioMode(): AudioModeRead = try {
        if (audioManager.mode == AudioManager.MODE_NORMAL) AudioModeRead.NORMAL else AudioModeRead.NOT_NORMAL
    } catch (_: RuntimeException) {
        AudioModeRead.UNKNOWN
    }

    override fun communicationDevice(): CommunicationDeviceRead = try {
        if (audioManager.communicationDevice?.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO) {
            CommunicationDeviceRead.SCO
        } else {
            CommunicationDeviceRead.NOT_SCO
        }
    } catch (_: RuntimeException) {
        CommunicationDeviceRead.UNKNOWN
    }

    override fun currentScoPair(): CurrentScoPair<AudioDeviceInfo>? {
        val sinks = audioManager.availableCommunicationDevices
            .filter { it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO }
            .map { CurrentScoDevice(it, it.id, it.address) }
        val inputs = audioManager.getDevices(AudioManager.GET_DEVICES_INPUTS)
            .filter { it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO }
            .map { CurrentScoDevice(it, it.id, it.address) }
        return uniqueCurrentScoPair(sinks, inputs)
    }

    override fun requestCommunicationDevice(pair: CurrentScoPair<*>): Boolean =
        audioManager.setCommunicationDevice(pair.sink.device as AudioDeviceInfo)

    override fun clearCommunicationDevice() = audioManager.clearCommunicationDevice()

    override fun register(executor: Executor, onCommunicationDevice: () -> Unit, onAudioMode: () -> Unit): AutoCloseable {
        val deviceListener = AudioManager.OnCommunicationDeviceChangedListener { onCommunicationDevice() }
        val modeListener = AudioManager.OnModeChangedListener { onAudioMode() }
        audioManager.addOnCommunicationDeviceChangedListener(executor, deviceListener)
        try {
            audioManager.addOnModeChangedListener(executor, modeListener)
        } catch (error: RuntimeException) {
            audioManager.removeOnCommunicationDeviceChangedListener(deviceListener)
            throw error
        }
        return AutoCloseable {
            audioManager.removeOnModeChangedListener(modeListener)
            audioManager.removeOnCommunicationDeviceChangedListener(deviceListener)
        }
    }
}
