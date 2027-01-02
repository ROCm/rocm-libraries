* [Conv] Fixed repeated Find calls in Hybrid and Dynamic Hybrid modes when a solver
  needs more workspace than the caller provides. MIOpen now caches measured results
  in the user find-db and retries skipped solvers when enough workspace is available.
