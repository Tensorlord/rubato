allprojects {
    repositories {
        google()
        mavenCentral()
    }
}

val newBuildDir: Directory =
    rootProject.layout.buildDirectory
        .dir("../../build")
        .get()
rootProject.layout.buildDirectory.value(newBuildDir)

subprojects {
    val newSubprojectBuildDir: Directory = newBuildDir.dir(project.name)
    project.layout.buildDirectory.value(newSubprojectBuildDir)
}
// compileSdk floor for Android library subprojects (Flutter plugins).
// flutter_voice_processor pins compileSdk 31, but the androidx libraries it
// resolves through the Flutter embedding (tracing 1.2.0, exifinterface 1.4.1,
// arch.core 2.2.0, window.extensions.core) declare minCompileSdk 33-34, so
// checkDebugAarMetadata hard-fails. Bumping the floor here avoids forking the
// plugin; modules already at or above it are untouched. This block must run
// BEFORE the evaluationDependsOn(":app") block below — that one evaluates
// :app eagerly, and afterEvaluate on an already-evaluated project throws.
val pluginCompileSdkFloor = 34
subprojects {
    project.afterEvaluate {
        project.extensions
            .findByType(com.android.build.api.dsl.LibraryExtension::class.java)
            ?.let { android ->
                val current = android.compileSdk
                if (current == null || current < pluginCompileSdkFloor) {
                    android.compileSdk = pluginCompileSdkFloor
                }
            }
    }
}

subprojects {
    project.evaluationDependsOn(":app")
}

tasks.register<Delete>("clean") {
    delete(rootProject.layout.buildDirectory)
}
