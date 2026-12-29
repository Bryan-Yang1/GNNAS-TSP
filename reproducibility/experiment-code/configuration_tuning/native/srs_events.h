#ifndef SRS_EVENTS_H
#define SRS_EVENTS_H
/* Shared across translation units; the solver never owns the parent's clock. */
int srs_event_wanted(long long cost);
void srs_event_configuration(const char *json);
void srs_event_set_perm(int n, const int *permutation);
void srs_event_emit(int n, long long cost, const int *tour,
                    const int *permutation, int index_base);
#endif
