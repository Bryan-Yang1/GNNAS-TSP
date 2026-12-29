package srs;

/** One seeded stream replaces every Math.random and new Random path in this snapshot. */
public final class ManagedRandom {
    private static final java.util.Random RNG = new java.util.Random(
        Long.parseLong(System.getProperty("srs.seed")));
    private ManagedRandom() {}
    public static double nextDouble() { return RNG.nextDouble(); }
    public static int nextInt() { return RNG.nextInt(); }
}
