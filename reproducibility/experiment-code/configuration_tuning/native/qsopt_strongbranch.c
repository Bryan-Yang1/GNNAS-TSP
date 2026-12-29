int CClp_strongbranch (CClp *lp, int *candidatelist, int ncand,
        double *downpen, double *uppen, int iterations, double upperbound)
{
    int rval = 0, status = 0, i, cold = 0;
    double lower, upper;
    double *candidates = (double *) NULL;
    char *column_status = (char *) NULL, *row_status = (char *) NULL;
    static int reported = 0;
    static int reported_cold = 0;

    if (ncand == 0) return 0;
    candidates = CC_SAFE_MALLOC (ncand, double);
    if (!candidates) {
        fprintf (stderr, "Unable to allocate strong branch candidates\n");
        rval = 1; goto CLEANUP;
    }
    for (i = 0; i < ncand; i++) {
        rval = QSget_bound (lp->p, candidatelist[i], 'L', &lower);
        CCcheck_rval (rval, "Unable to read the lower bound before strong branching");
        rval = QSget_bound (lp->p, candidatelist[i], 'U', &upper);
        CCcheck_rval (rval, "Unable to read the upper bound before strong branching");
        if (lower != 0.0 || upper != 1.0) {
            fprintf (stderr, "Strong branching expected a free binary edge\n");
            rval = 1; goto CLEANUP;
        }
        /* Any fractional point induces the same 0/1 branches. A different
         * optimal basis after the refresh cannot change the branch bounds. */
        candidates[i] = 0.5;
    }

    /* Reapply the existing bound to invalidate QSopt's cached factorization
     * and solution. A fresh dual solve rebuilds the active basis and norms
     * for the same LP. The loop above verified the existing lower bound. */
    rval = QSchange_bound (lp->p, candidatelist[0], 'L', 0.0);
    CCcheck_rval (rval, "Unable to invalidate the QSopt factorization");
    rval = QSopt_dual (lp->p, &status);
    CCcheck_rval (rval, "QSopt dual refresh failed before strong branching");
    if (status == QS_LP_OPTIMAL && QStest_row_norms (lp->p) != 1) {
        int ncols = QSget_colcount (lp->p), nrows = QSget_rowcount (lp->p);

        /* An already-optimal warm start can exit before building pricing
         * norms. Start from the logical-variable basis on the same LP. */
        column_status = CC_SAFE_MALLOC (ncols, char);
        row_status = CC_SAFE_MALLOC (nrows, char);
        if (!column_status || !row_status) {
            fprintf (stderr, "Unable to allocate QSopt logical basis\n");
            rval = 1; goto CLEANUP;
        }
        memset (column_status, QS_COL_BSTAT_LOWER, ncols);
        memset (row_status, QS_ROW_BSTAT_BASIC, nrows);
        rval = QSload_basis_array (lp->p, column_status, row_status);
        CCcheck_rval (rval, "Unable to load the QSopt logical basis");
        rval = QSchange_bound (lp->p, candidatelist[0], 'L', 0.0);
        CCcheck_rval (rval, "Unable to invalidate QSopt after loading the logical basis");
        rval = QSopt_dual (lp->p, &status);
        CCcheck_rval (rval, "QSopt logical basis solve failed before strong branching");
        cold = 1;
    }
    if (status != QS_LP_OPTIMAL || QStest_row_norms (lp->p) != 1) {
        fprintf (stderr, "QSopt strong branching requires an optimal basis with row norms (status %d)\n", status);
        rval = 1; goto CLEANUP;
    }
    iterations = (iterations * 0.25) + 1;
    rval = QSopt_strongbranch (lp->p, ncand, candidatelist, candidates,
                               downpen, uppen, iterations, upperbound);
    CCcheck_rval (rval, "QSopt_strongbranch failed");
    if (cold && !reported_cold) {
        printf ("SRS_QSOPT_COLD_BASIS_OK\n");
        fflush (stdout);
        reported_cold = 1;
    }
    if (!reported) {
        printf ("SRS_QSOPT_BRANCH_REFRESH_OK\n");
        fflush (stdout);
        reported = 1;
    }

CLEANUP:
    CC_IFFREE (candidates, double);
    CC_IFFREE (column_status, char);
    CC_IFFREE (row_status, char);
    return rval;
}
