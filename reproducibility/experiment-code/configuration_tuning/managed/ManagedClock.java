package srs;

/** Use exactly the parent's POSIX CLOCK_MONOTONIC epoch, including on macOS. */
public final class ManagedClock {
    static {
        String library = System.getProperty("srs.clockLibrary");
        if (library == null || library.length() == 0)
            throw new IllegalStateException("Missing srs.clockLibrary");
        System.load(library);
    }
    private ManagedClock() {}
    private static native long monotonicNs();
    public static long nanoTime() { return monotonicNs(); }
}
