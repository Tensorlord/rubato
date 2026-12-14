package io.github.tensorlord.rubato

import android.content.Context
import android.media.AudioManager
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodChannel
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** The index scale of one Android audio stream: 0..[maxIndex], read and set by index. */
internal interface MusicStream {
    val maxIndex: Int
    var index: Int
}

internal class AudioManagerMusicStream(private val audio: AudioManager) : MusicStream {
    override val maxIndex: Int
        get() = audio.getStreamMaxVolume(AudioManager.STREAM_MUSIC)

    override var index: Int
        get() = audio.getStreamVolume(AudioManager.STREAM_MUSIC)
        set(value) = audio.setStreamVolume(AudioManager.STREAM_MUSIC, value, 0)
}

/**
 * Steps the music stream (`AudioManager.STREAM_MUSIC`) of this phone. Dart uses it for the
 * Home volume buttons when Spotify refuses its own volume control on this phone (the Web API
 * answers 403 "Cannot control device volume" or reports `supports_volume: false`).
 */
internal object SystemMusicVolume {
    private const val FULL_PERCENT = 100

    /**
     * Moves [stream] by [deltaPercent] of its range, at least one index when it can move at all,
     * and returns the level read back as a percent. Null when the stream has no range or did not
     * take the new index (a fixed-volume output), so a level that did not change is never
     * reported as a result.
     */
    fun step(stream: MusicStream, deltaPercent: Int): Int? {
        val range = stream.maxIndex
        if (range <= 0) return null
        val current = stream.index
        val targetPercent = (percentOf(current, range) + deltaPercent).coerceIn(0, FULL_PERCENT)
        var target = (targetPercent * range / FULL_PERCENT.toDouble()).roundToInt()
        if (deltaPercent > 0 && target <= current) target = min(range, current + 1)
        if (deltaPercent < 0 && target >= current) target = max(0, current - 1)
        stream.index = target
        val readBack = stream.index
        return if (readBack == target) percentOf(readBack, range) else null
    }

    private fun percentOf(index: Int, range: Int): Int =
        (index * FULL_PERCENT / range.toDouble()).roundToInt()
}

/** `rubato/system_volume`: `stepMusicVolume(deltaPercent)` returns the percent read back or null. */
internal object SystemVolumeChannel {
    const val CHANNEL_NAME = "rubato/system_volume"
    private const val STEP_MUSIC_VOLUME = "stepMusicVolume"
    private const val DELTA_PERCENT = "deltaPercent"

    fun register(messenger: BinaryMessenger, context: Context) {
        MethodChannel(messenger, CHANNEL_NAME).setMethodCallHandler { call, result ->
            when (call.method) {
                STEP_MUSIC_VOLUME -> {
                    val delta = call.argument<Int>(DELTA_PERCENT)
                    val audio = context.getSystemService(AudioManager::class.java)
                    if (delta == null || audio == null) {
                        result.success(null)
                    } else {
                        result.success(
                            try {
                                SystemMusicVolume.step(AudioManagerMusicStream(audio), delta)
                            } catch (error: SecurityException) {
                                null
                            },
                        )
                    }
                }
                else -> result.notImplemented()
            }
        }
    }
}
