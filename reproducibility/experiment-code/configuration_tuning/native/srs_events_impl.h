/* Include exactly once in an executable, after its normal system headers. */
#include "srs_events.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <limits.h>
#include <errno.h>

static long long srs_best = LLONG_MAX;
static unsigned long long srs_event_id = 0;
static int *srs_permutation = NULL;
static int srs_permutation_size = 0;

void srs_event_configuration(const char *json)
{
    const char *path = getenv("SRS_EVENT_LOG");
    FILE *stream;
    if (!path || !*path) return;
    stream = fopen(path,"a");
    if (!stream) { perror("SRS configuration log"); exit(97); }
    fprintf(stream,"{\"event\":\"configuration\",\"effective_parameters\":%s}\n",json);
    if (fflush(stream) || ferror(stream) || fclose(stream)) {
        fprintf(stderr,"SRS configuration flush failed\n"); exit(97);
    }
}

int srs_event_wanted(long long cost)
{
    const char *path = getenv("SRS_EVENT_LOG");
    return path && *path && cost >= 0 && cost < srs_best;
}

void srs_event_set_perm(int n, const int *permutation)
{
    int i;
    int *copy;
    if (!getenv("SRS_EVENT_LOG")) return;
    copy = (int *) malloc((size_t)n * sizeof(int));
    if (!copy) { perror("SRS permutation allocation"); exit(97); }
    for (i = 0; i < n; i++) copy[i] = permutation[i];
    free(srs_permutation);
    srs_permutation = copy;
    srs_permutation_size = n;
}

void srs_event_emit(int n, long long cost, const int *tour,
                    const int *permutation, int index_base)
{
    const char *path, *start;
    char *end;
    unsigned long long start_ns;
    struct timespec now;
    long double elapsed;
    FILE *stream;
    int i, node;
    unsigned long long event_id;
    if (!srs_event_wanted(cost)) return;
    path = getenv("SRS_EVENT_LOG");
    start = getenv("SRS_START_MONOTONIC_NS");
    if (!start || !*start) {
        fprintf(stderr, "SRS_START_MONOTONIC_NS must accompany SRS_EVENT_LOG\n");
        exit(97);
    }
    errno = 0;
    start_ns = strtoull(start, &end, 10);
    if (errno || *end || clock_gettime(CLOCK_MONOTONIC, &now)) {
        fprintf(stderr, "Invalid SRS monotonic clock\n"); exit(97);
    }
    elapsed = ((long double)now.tv_sec * 1000000000.0L + now.tv_nsec -
               (long double)start_ns) / 1000000000.0L;
    if (elapsed < 0) { fprintf(stderr, "SRS clock precedes parent\n"); exit(97); }
    if (!permutation && srs_permutation) {
        if (srs_permutation_size != n) {
            fprintf(stderr, "SRS permutation dimension mismatch\n"); exit(97);
        }
        permutation = srs_permutation;
    }
    stream = fopen(path, "a");
    if (!stream) { perror("SRS event log"); exit(97); }
    event_id = ++srs_event_id;
    fprintf(stream, "{\"event\":\"incumbent\",\"event_id\":%llu,\"elapsed_wall_seconds\":%.9Lf,\"reported_cost\":%lld,\"tour\":[",
            event_id, elapsed, cost);
    for (i = 0; i < n; i++) {
        node = tour[i] - index_base;
        if (node < 0 || node >= n) {
            fprintf(stderr, "SRS invalid tour node\n"); fclose(stream); exit(97);
        }
        fprintf(stream, "%s%d", i ? "," : "", permutation ? permutation[node] : node);
    }
    fprintf(stream, "]}\n");
    if (fflush(stream) || ferror(stream)) {
        fprintf(stderr, "SRS event flush failed\n"); fclose(stream); exit(97);
    }
    if (fclose(stream)) { perror("SRS event close"); exit(97); }
    /* A completed commit proves that the full tour record was flushed before
       this timestamp. If killed between records, the parent ignores this tour. */
    if (clock_gettime(CLOCK_MONOTONIC, &now)) {
        fprintf(stderr, "Cannot read SRS commit clock\n"); exit(97);
    }
    elapsed = ((long double)now.tv_sec * 1000000000.0L + now.tv_nsec -
               (long double)start_ns) / 1000000000.0L;
    stream = fopen(path, "a");
    if (!stream) { perror("SRS commit log"); exit(97); }
    fprintf(stream, "{\"event\":\"commit\",\"event_id\":%llu,\"elapsed_wall_seconds\":%.9Lf}\n",
            event_id, elapsed);
    if (fflush(stream) || ferror(stream)) {
        fprintf(stderr, "SRS commit flush failed\n"); fclose(stream); exit(97);
    }
    if (fclose(stream)) { perror("SRS commit close"); exit(97); }
    srs_best = cost;
}
