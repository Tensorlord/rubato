package io.github.tensorlord.rubato

import android.content.Context
import android.os.Build
import android.provider.Settings
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodChannel

/**
 * The names under which Spotify may list this phone as a Connect device: the
 * model (`Build.MODEL`) and the user-visible device name
 * (`Settings.Global.DEVICE_NAME`). Which of them the Spotify app registers is
 * not stable: the Web API device list has named the same phone by its model in
 * one session and by its device name in another. The device name is user-editable, so it is read on each call. Dart recognises "this phone" in
 * `GET /me/player/devices` as the one Smartphone listed under any of them.
 *
 * Registered on every engine that can run voice commands (the voice service's
 * engine and the Activity's own fallback engine).
 */
internal object DeviceIdentityChannel {
    const val CHANNEL_NAME = "rubato/device_identity"
    private const val DEVICE_NAMES = "deviceNames"

    /** The distinct, non-blank names, unchanged, in the given order (the model first). */
    fun namesOf(model: String?, deviceName: String?): List<String> =
        listOf(model, deviceName)
            .filterNotNull()
            .filter { it.isNotBlank() }
            .distinct()

    fun register(messenger: BinaryMessenger, context: Context) {
        MethodChannel(messenger, CHANNEL_NAME).setMethodCallHandler { call, result ->
            when (call.method) {
                DEVICE_NAMES -> result.success(
                    namesOf(
                        Build.MODEL,
                        Settings.Global.getString(context.contentResolver, Settings.Global.DEVICE_NAME),
                    ),
                )
                else -> result.notImplemented()
            }
        }
    }
}
