#define _POSIX_C_SOURCE 200809L
#include <jni.h>
#include <time.h>

/* Java System.nanoTime has a different epoch from CLOCK_MONOTONIC on some
 * platforms. The solver and parent must use the very same clock, not an
 * estimated offset or a timestamp rebased after JVM startup. */
JNIEXPORT jlong JNICALL Java_srs_ManagedClock_monotonicNs(JNIEnv *environment,
                                                        jclass klass)
{
    struct timespec value;
    (void)klass;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) {
        jclass error = (*environment)->FindClass(environment,
                                               "java/lang/IllegalStateException");
        if (error != NULL)
            (*environment)->ThrowNew(environment, error,
                                    "Cannot read CLOCK_MONOTONIC");
        return (jlong)0;
    }
    return (jlong)value.tv_sec * (jlong)1000000000 + (jlong)value.tv_nsec;
}
