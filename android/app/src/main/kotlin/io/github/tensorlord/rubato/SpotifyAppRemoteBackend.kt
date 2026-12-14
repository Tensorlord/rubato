package io.github.tensorlord.rubato

import android.content.Context
import android.content.ContextWrapper
import android.content.Intent
import android.content.ServiceConnection
import android.os.Build
import android.util.Log
import com.spotify.android.appremote.api.ConnectionParams
import com.spotify.android.appremote.api.Connector
import com.spotify.android.appremote.api.SpotifyAppRemote
import com.spotify.android.appremote.api.error.AuthenticationFailedException
import com.spotify.android.appremote.api.error.CouldNotFindSpotifyApp
import com.spotify.android.appremote.api.error.NotLoggedInException
import com.spotify.android.appremote.api.error.OfflineModeException
import com.spotify.android.appremote.api.error.SpotifyRemoteServiceException
import com.spotify.android.appremote.api.error.UnsupportedFeatureVersionException
import com.spotify.android.appremote.api.error.UserNotAuthorizedException

/**
 * Maps the library's connection failure onto the outcome the app reports.
 * Any other failure, including a terminated connection, is [SpotifyConnectOutcome.failed].
 */
fun classifyConnectFailure(failure: Throwable): SpotifyConnectOutcome = when (failure) {
    is UserNotAuthorizedException,
    is AuthenticationFailedException,
    -> SpotifyConnectOutcome.authorizationRequired
    is CouldNotFindSpotifyApp -> SpotifyConnectOutcome.spotifyMissing
    is NotLoggedInException -> SpotifyConnectOutcome.notLoggedIn
    is OfflineModeException -> SpotifyConnectOutcome.offline
    is UnsupportedFeatureVersionException -> SpotifyConnectOutcome.unsupported
    is SpotifyRemoteServiceException -> SpotifyConnectOutcome.serviceRefused
    else -> SpotifyConnectOutcome.failed
}

/**
 * The flags of the library's one service binding. When [allowActivityStarts]
 * is set and the platform knows the flag (Android 14), the binding lets
 * Spotify start its authorization view while this app is visible: without it
 * the platform treats the view as a background activity start of Spotify and
 * blocks it (Android 14 and later, `BIND_ALLOW_ACTIVITY_STARTS`).
 */
fun serviceBindFlags(flags: Int, allowActivityStarts: Boolean, sdkInt: Int): Int =
    if (allowActivityStarts && sdkInt >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
        flags or Context.BIND_ALLOW_ACTIVITY_STARTS
    } else {
        flags
    }

/**
 * The context given to the library. The library binds Spotify's service on
 * `getApplicationContext()` and keeps no handle before the connection exists,
 * so this wrapper is the place that adds the bind flag and that can undo a
 * binding that is still pending.
 */
private class SpotifyBindingContext(
    base: Context,
    private val allowActivityStarts: Boolean,
) : ContextWrapper(base) {
    private var binding: ServiceConnection? = null

    override fun getApplicationContext(): Context = this

    override fun bindService(service: Intent, conn: ServiceConnection, flags: Int): Boolean {
        val bound = super.bindService(
            service,
            conn,
            serviceBindFlags(flags, allowActivityStarts, Build.VERSION.SDK_INT),
        )
        if (bound) binding = conn
        return bound
    }

    override fun unbindService(conn: ServiceConnection) {
        if (conn === binding) binding = null
        super.unbindService(conn)
    }

    /** Ends a binding the library has not unbound itself; no-op otherwise. */
    fun unbindPending() {
        val pending = binding ?: return
        unbindService(pending)
    }
}

/**
 * The Spotify App Remote library behind [SpotifyRemoteBackend]. Must be used
 * from the main thread while the app is visible: the library binds Spotify's
 * service and warns that connecting while the app is not in the foreground may
 * misbehave.
 */
class SpotifyAppRemoteBackend(private val context: Context) : SpotifyRemoteBackend {
    private var remote: SpotifyAppRemote? = null
    private var bindingContext: SpotifyBindingContext? = null

    override fun connect(
        clientId: String,
        redirectUri: String,
        showAuthorizationView: Boolean,
        onResult: (Throwable?) -> Unit,
    ) {
        disconnect()
        val startedAt = System.nanoTime()
        val connectionContext = SpotifyBindingContext(
            context.applicationContext,
            allowActivityStarts = showAuthorizationView,
        )
        bindingContext = connectionContext
        val parameters = ConnectionParams.Builder(clientId)
            .setRedirectUri(redirectUri)
            // Spotify's one-time authorization view is shown only when the
            // caller is a user-initiated attempt; the automatic attempt gets
            // an authorizationRequired failure instead.
            .showAuthView(showAuthorizationView)
            .build()
        SpotifyAppRemote.connect(
            connectionContext,
            parameters,
            object : Connector.ConnectionListener {
                override fun onConnected(spotifyAppRemote: SpotifyAppRemote) {
                    remote = spotifyAppRemote
                    Log.i(TAG, "connected after ${elapsedMillis(startedAt)} ms")
                    onResult(null)
                }

                override fun onFailure(error: Throwable) {
                    Log.i(
                        TAG,
                        "failed after ${elapsedMillis(startedAt)} ms: ${error.javaClass.simpleName}",
                    )
                    onResult(error)
                }
            },
        )
    }

    override fun disconnect() {
        val held = remote ?: return
        remote = null
        bindingContext = null
        // The library unbinds a connected binding itself.
        SpotifyAppRemote.disconnect(held)
        Log.i(TAG, "disconnected")
    }

    override fun abandonPending() {
        val pending = bindingContext ?: return
        bindingContext = null
        pending.unbindPending()
        Log.i(TAG, "pending connection abandoned")
    }

    private fun elapsedMillis(startedAt: Long): Long =
        (System.nanoTime() - startedAt) / NANOS_PER_MILLI

    private companion object {
        const val TAG = "SpotifyAppRemote"
        const val NANOS_PER_MILLI = 1_000_000L
    }
}
