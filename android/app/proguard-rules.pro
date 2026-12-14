# R8 rules of the release build (minify is on by default in Flutter release builds).
# Only what the Spotify App Remote library (android/app/libs/spotify-app-remote.aar,
# fetched by tool/fetch_spotify_app_remote.ps1)
# needs beyond its own consumer rules. Not a blanket -dontwarn or -keep.

# The library's JacksonMapper (and ImageUriJson, whose serializer and deserializer extend
# Jackson classes) is never used: ConnectionParams.Builder.build() always installs GsonMapper,
# and this app does not call setJsonMapper. Jackson is therefore not a dependency, and its
# classes are absent at compile time. The library's own consumer rule
# "-dontwarn com.fasterxml.jackson.*" matches one package level only, so these two
# superclasses are reported. Exactly the classes R8 reported (missing_rules.txt):
-dontwarn com.fasterxml.jackson.databind.deser.std.StdDeserializer
-dontwarn com.fasterxml.jackson.databind.ser.std.StdSerializer

# Spotify's internal @NotNull annotation on SpotifyServiceBinder is not shipped in the AAR.
# An annotation has no run-time effect here.
-dontwarn com.spotify.base.annotations.NotNull

# SpotifyAppRemoteBackend logs the failure's class name (error.javaClass.simpleName, logcat
# tag SpotifyAppRemote), and that name identifies the failure. The app maps these classes with `is`
# checks, which survive renaming, but the logged name would become "xd0" in a release build.
# Keeps the names only; R8 may still shrink them.
-keepnames class com.spotify.android.appremote.api.error.*
