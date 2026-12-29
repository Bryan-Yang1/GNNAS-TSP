static int srs_verify_dfs_prune (CCtsp_lp *lp, int *prune, int silent)
{
    int rval = CCtsp_verify_lp_prune (lp, prune, silent);

    /* Cutting and pricing can improve the LP without changing the number
     * of cuts. Retry a declined certificate using the current dual. */
    if (!rval && !*prune) {
        CCtsp_free_bigdual (&lp->exact_dual);
        rval = CCtsp_verify_lp_prune (lp, prune, silent);
        if (!rval && *prune) {
            printf ("SRS_EXACT_PRUNE_REFRESH_OK\n");
            fflush (stdout);
        }
    }
    return rval;
}
