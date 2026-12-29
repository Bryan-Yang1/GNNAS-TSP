package srs;

import java.io.FileWriter;
import java.io.IOException;
import implement.TSP.represent.RealProblemData;
import maosKernel.represent.landscape.space.SearchState;

/** Incumbents include construction and local-search states before a full cycle finishes. */
public final class ManagedEvents {
    private static RealProblemData data;
    private static long best = Long.MAX_VALUE;
    private static long nextEventId;
    private static final java.util.Map<String, Number> parameters = new java.util.LinkedHashMap<String, Number>();
    private ManagedEvents() {}
    public static void configure(RealProblemData value) { data = value; }
    public static void parameter(String name, Number value) {
        parameters.put(name, value);
        if (!parameters.containsKey("N") || !parameters.containsKey("Cd") ||
            !parameters.containsKey("Nmtm") || !parameters.containsKey("Knni")) return;
        StringBuilder row = new StringBuilder("{\"event\":\"configuration\",\"elapsed_wall_seconds\":");
        double elapsed = (ManagedClock.nanoTime() - Long.parseLong(System.getenv("SRS_START_MONOTONIC_NS"))) / 1e9;
        row.append(elapsed).append(",\"effective_parameters\":{");
        boolean first = true;
        for (java.util.Map.Entry<String, Number> entry : parameters.entrySet()) {
            if (!first) row.append(',');
            first = false;
            row.append('"').append(entry.getKey()).append("\":").append(entry.getValue());
        }
        row.append(",\"seed\":").append(System.getProperty("srs.seed")).append("}}\n");
        try {
            FileWriter writer = new FileWriter(System.getenv("SRS_EVENT_LOG"), true);
            writer.write(row.toString()); writer.flush(); writer.close();
        } catch (IOException e) { throw new IllegalStateException("Cannot flush MAOS parameters", e); }
    }
    public static void consider(SearchState state, double reported) {
        if (data == null || !Double.isFinite(reported) || reported >= best || reported < 0) return;
        int[] tour = state.getIArray();
        if (!valid(tour)) return;
        long actual = Math.round(data.getGlobalCost(tour));
        // Some intermediate EncodedStates carry stale delta values. Never export these.
        if (reported != (double) actual) return;
        emit(tour, actual);
    }
    public static void considerTour(SearchState state) { considerTour(state.getIArray()); }
    public static void considerTour(int[] tour) {
        if (data != null && valid(tour)) emit(tour, Math.round(data.getGlobalCost(tour)));
    }
    private static boolean valid(int[] tour) {
        if (data == null || tour.length != data.getNodeNumber()) return false;
        boolean[] seen = new boolean[tour.length];
        for (int value : tour) {
            if (value < 0 || value >= tour.length || seen[value]) return false;
            seen[value] = true;
        }
        return true;
    }
    private static void emit(int[] tour, long cost) {
        if (cost >= best) return;
        String log = System.getenv("SRS_EVENT_LOG");
        String start = System.getenv("SRS_START_MONOTONIC_NS");
        if (log == null || start == null) throw new IllegalStateException("Missing SRS event environment");
        double elapsed = (ManagedClock.nanoTime() - Long.parseLong(start)) / 1e9;
        if (elapsed < 0) throw new IllegalStateException("Incompatible monotonic clock epochs");
        long eventId = ++nextEventId;
        StringBuilder row = new StringBuilder("{\"event_id\":");
        row.append(eventId).append(",\"elapsed_wall_seconds\":");
        row.append(elapsed).append(",\"reported_cost\":").append(cost).append(",\"tour\":[");
        for (int i = 0; i < tour.length; ++i) {
            if (i > 0) row.append(',');
            row.append(tour[i]);
        }
        row.append("]}\n");
        try {
            FileWriter writer = new FileWriter(log, true);
            writer.write(row.toString());
            writer.flush();
            writer.close();
            // The complete tour must be flushed before taking this timestamp.
            // A killed process cannot make a late-written tour eligible using
            // its earlier solution-discovery timestamp.
            double committed = (ManagedClock.nanoTime() - Long.parseLong(start)) / 1e9;
            FileWriter marker = new FileWriter(log, true);
            marker.write("{\"event\":\"commit\",\"event_id\":" + eventId +
                         ",\"elapsed_wall_seconds\":" + committed + "}\n");
            marker.flush();
            marker.close();
            best = cost;
        } catch (IOException e) { throw new IllegalStateException("Cannot flush SRS incumbent", e); }
    }
}
