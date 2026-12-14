import java.io.File
import java.nio.charset.StandardCharsets
import java.util.Base64
import java.util.Properties

plugins {
    id("com.android.application")
    // The Flutter Gradle Plugin must be applied after the Android and Kotlin Gradle plugins.
    id("dev.flutter.flutter-gradle-plugin")
}

// Device candidates must package the configured VAD model and the owner
// manifest. Resolve Dart from the Flutter SDK already configured for this
// checkout; no secret is decoded, logged, or passed to the standalone tool.
val flutterProperties = Properties()
rootProject.file("local.properties").inputStream().use {
    flutterProperties.load(it)
}
val flutterSdkPath = requireNotNull(flutterProperties.getProperty("flutter.sdk")) {
    "flutter.sdk not set in android/local.properties"
}
val dartExecutableName = if (
    System.getProperty("os.name").startsWith("Windows", ignoreCase = true)
) {
    "dart.exe"
} else {
    "dart"
}
val dartExecutable = File(
    flutterSdkPath,
    "bin/cache/dart-sdk/bin/$dartExecutableName",
)
val personalWakeWordConfigAssetEnvironmentVariable =
    "PERSONAL_WAKE_WORD_CONFIG_ASSET"
val flutterDartDefinesProperty = "dart-defines"

// Flutter forwards each --dart-define as base64 UTF-8 text in one comma-
// delimited Gradle property. Select exactly one configuration entry without
// rendering it. A malformed or duplicate entry is deliberately forwarded as
// absent, so the bare-Dart preflight fails closed without consulting stale
// Gradle-daemon environment state.
fun personalWakeWordConfigAssetFromFlutterDartDefines(
    encodedDartDefines: String,
): String? {
    val configurationPrefix = "$personalWakeWordConfigAssetEnvironmentVariable="
    val configuredAssets = encodedDartDefines
        .split(",")
        .mapNotNull { encodedDefine ->
            runCatching {
                String(
                    Base64.getDecoder().decode(encodedDefine),
                    StandardCharsets.UTF_8,
                )
            }.getOrNull()
                ?.takeIf { decodedDefine ->
                    decodedDefine.startsWith(configurationPrefix)
                }
                ?.removePrefix(configurationPrefix)
        }
    return configuredAssets.singleOrNull()
}

val flutterDartDefines = providers.gradleProperty(flutterDartDefinesProperty)
val processPersonalWakeWordConfigAsset = providers.environmentVariable(
    personalWakeWordConfigAssetEnvironmentVariable,
)
val deviceCandidateAssetPreflight = tasks.register<Exec>(
    "verifyDeviceCandidateAssets",
) {
    group = "verification"
    description = "Rejects candidate Android artifact packaging without configured voice assets."
    workingDir = rootProject.projectDir.parentFile
    executable = dartExecutable.absolutePath
    args("run", "tool/device_candidate_asset_preflight.dart")
    doFirst {
        val configuredPersonalWakeWordAsset = flutterDartDefines.orNull?.let(
            ::personalWakeWordConfigAssetFromFlutterDartDefines,
        ) ?: if (flutterDartDefines.isPresent) {
            null
        } else {
            processPersonalWakeWordConfigAsset.orNull
        }
        // Explicitly set even the missing case. Exec otherwise inherits the
        // daemon environment, which could contain an unrelated old value.
        environment(
            personalWakeWordConfigAssetEnvironmentVariable,
            configuredPersonalWakeWordAsset ?: "",
        )
    }
    outputs.upToDateWhen { false }
}

// Keep the guard at the actual candidate artifact packaging boundaries. It
// deliberately does not attach to broad preBuild/assemble tasks so unrelated
// Gradle work remains possible on a model-less source checkout. Flutter's
// debug/release APK commands reach packageDebug/packageRelease; its release
// app-bundle command reaches packageReleaseBundle through bundleRelease.
val deviceCandidatePackagingTaskNames = setOf(
    "packageDebug",
    "packageRelease",
    "packageReleaseBundle",
    "bundleRelease",
)
tasks.configureEach {
    if (name in deviceCandidatePackagingTaskNames) {
        dependsOn(deviceCandidateAssetPreflight)
    }
}

// Release signing: the keystore and its passwords are a
// human secret, never committed. `android/key.properties` (gitignored;
// template: android/key.properties.example) points at the keystore. When it
// is absent we fall back to debug signing with a loud warning so
// `flutter run --release` keeps working on dev machines — but the artifact
// is NOT distributable then. Setup steps: android/key.properties.example.
val keyPropertiesFile = rootProject.file("key.properties")
val keyProperties = Properties()
val hasReleaseKeystore = keyPropertiesFile.exists()
if (hasReleaseKeystore) {
    keyPropertiesFile.inputStream().use { keyProperties.load(it) }
} else {
    println(
        "WARNING: android/key.properties not found — the release build will " +
            "be signed with the DEBUG key (dev-only). Generate the release " +
            "keystore (see android/key.properties.example) before building a " +
            "distributable appbundle."
    )
}

android {
    namespace = "io.github.tensorlord.rubato"
    // Pinned to 37 (above flutter.compileSdkVersion = 36): the
    // flutter_secure_storage and permission_handler_android plugins require
    // compileSdk >= 37 (checkDebugAarMetadata hard error). AGP 9.1.0
    // officially supports up to 36 — see android.suppressUnsupportedCompileSdk
    // in android/gradle.properties. minSdk/targetSdk unchanged.
    compileSdk = 37
    ndkVersion = flutter.ndkVersion

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    defaultConfig {
        applicationId = "io.github.tensorlord.rubato"
        // OAuth redirect scheme for flutter_appauth (redirect URI
        // io.github.tensorlord.rubato://callback): the appauth library's
        // RedirectUriReceiverActivity picks this placeholder up in its
        // manifest intent filter. Do NOT add a second intent-filter for the
        // scheme on MainActivity — two exported receivers for the same scheme
        // make the redirect resolution ambiguous.
        manifestPlaceholders["appAuthRedirectScheme"] = "io.github.tensorlord.rubato"
        // You can update the following values to match your application needs.
        // For more information, see: https://flutter.dev/to/review-gradle-config.
        minSdk = flutter.minSdkVersion
        targetSdk = flutter.targetSdkVersion
        // Uses the version code from pubspec.yaml. When using split APKs, 1000 * ABI_VERSION
        // is added automatically by Flutter. (https://developer.android.com/studio/build/configure-apk-splits#configure-APK-versions)
        // You can force using the value of versionCode by specifying the `-P force-version-code-ignoring-abi=true`
        // flag during build.
        versionCode = flutter.versionCode
        versionName = flutter.versionName
    }

    signingConfigs {
        if (hasReleaseKeystore) {
            create("release") {
                keyAlias = keyProperties.getProperty("keyAlias")
                keyPassword = keyProperties.getProperty("keyPassword")
                storeFile = keyProperties.getProperty("storeFile")?.let { file(it) }
                storePassword = keyProperties.getProperty("storePassword")
            }
        }
    }

    // The wake-stream capture exists only in debug builds (src/debug). Release
    // and profile builds compile the no-op object of the same name in
    // src/release, so neither contains a capture class or string.
    sourceSets {
        getByName("profile").java.srcDir("src/release/kotlin")
    }

    buildTypes {
        release {
            // Signed with the release keystore when android/key.properties
            // exists (see top of file); otherwise debug keys so
            // `flutter run --release` works on dev machines.
            signingConfig = if (hasReleaseKeystore) {
                signingConfigs.getByName("release")
            } else {
                signingConfigs.getByName("debug")
            }
            // R8 rules for the Spotify App Remote library: see the file.
            proguardFiles("proguard-rules.pro")
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

// Spotify's terms do not allow redistributing the App Remote SDK, so it is
// fetched per checkout instead of being committed.
val spotifyAppRemoteAar = file("libs/spotify-app-remote.aar")
if (!spotifyAppRemoteAar.exists()) {
    throw GradleException(
        "Missing ${spotifyAppRemoteAar.absolutePath}. Run " +
            "tool/fetch_spotify_app_remote.ps1 from the repository root to " +
            "download the Spotify App Remote SDK."
    )
}

dependencies {
    testImplementation("junit:junit:4.13.2")
    // The Android stub of org.json throws in JVM tests; the debug-only capture
    // sidecar tests need the real implementation.
    testDebugImplementation("org.json:json:20240303")
    // NotificationCompat + ContextCompat for the voice foreground service:
    // minSdk-safe notification/permission APIs.
    implementation("androidx.core:core-ktx:1.13.1")
    // JVM contract tests for the native recovery boundaries.
    testImplementation("junit:junit:4.13.2")
    // Personal LiteRT wake runtime CPU Interpreter; no delegate is enabled.
    implementation("com.google.ai.edge.litert:litert:1.4.2")
    // Spotify App Remote (third party, Spotify's terms apply): connects to the installed
    // Spotify app without showing its UI. The AAR is not in the repository:
    // tool/fetch_spotify_app_remote.ps1 downloads version 0.8.0 from Spotify's
    // GitHub releases (spotify/android-sdk) and verifies its SHA-256.
    implementation(files(spotifyAppRemoteAar))
    // The App Remote library serializes with Gson and does not bundle it.
    implementation("com.google.code.gson:gson:2.10.1")
}

flutter {
    source = "../.."
}
