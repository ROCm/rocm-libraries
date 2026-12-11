# Unified cache multi-node test

RFC 0026 asks for a multi-node run before the unified cache moves past `Planned` (§15, §16.1).
`run_multinode.sh` runs one on a Slurm allocation. Every node runs several cache processes, each
with its own node-local L1 in `/tmp`. Node 0 also hosts a PostgreSQL server in Docker, which is
the networked L2. A directory on the shared file system is the file L2.

## Requirements

- Slurm, with nodes that run Docker and can reach each other over TCP.
- A home directory, or `HIPDNN_MULTINODE_DIR`, on a file system every node mounts (NFS, Lustre).
  Case 5 runs on it.
- A build with `-DHIPDNN_CACHE_ENABLE_POSTGRES=ON`, and the `hipdnn_cache_multinode_test` target
  built.

## Running

```bash
ninja -C <build> hipdnn_cache_multinode_test
projects/hipdnn/backend/tests/cache/multinode/run_multinode.sh <build> \
    -p <partition> -N 4 [--constraint=<features>]
```

The script copies the driver and the ROCm libraries it links into the shared directory, submits
itself with `sbatch --wait`, prints the job log and exits 0 only if every check passed. Per-process
results stay in `work-<job>/`. Arguments after the build directory go to `sbatch`; choose nodes
that all mount the shared directory at the same path.

`TASKS_PER_NODE` (4), `KEYS` (200), `SOAK_SECONDS` (60), `NFS_SECONDS` (30) and `POSTGRES_IMAGE`
(`postgres:17-alpine`) change the size of the run. `TIME_LIMIT` (00:15:00) is the job's limit.

## Latency

`SUITE=latency` measures how long single store calls take instead of running the checks. The
deadline in RFC 0026 C9 should be chosen from these numbers. It times `get` of 64 KB and 1 KB
entries and `put` of 64 KB entries, on the PostgreSQL store and on the file store in the shared
directory, from 1, N, 2N and 8N processes on N nodes. The stores are opened with 10 s deadlines,
so no call is cut short. Each row gives calls, failures, the 50th, 90th, 99th and 99.9th
percentiles, the slowest call, and the share of calls that took 100 ms or longer.

```bash
SUITE=latency TIME_LIMIT=00:40:00 projects/hipdnn/backend/tests/cache/multinode/run_multinode.sh \
    <build> -p <partition> -N 8 [--constraint=<features>]
```

`LAT_SECONDS` (15) is the length of each measurement.

## Cases

| Case | What happens | What must hold |
|---|---|---|
| 1 | Every process writes its own entries through the runtime writer, then every process reads all of them with a new L1, twice | Every read is an L2 hit the first time and an L1 hit the second; no value is wrong |
| 2 | From a common start, every process writes the same write-once keys with writer mode `all` | Each key holds one whole value; no writer sees an L2 write error (C2) |
| 3 | In the same run, every process merges records of random width into the same keys; one process writes the widest once | Every key ends with the widest record (§16.2) |
| 4 | Every process writes for 60 s; the server stops after 15 s and starts again 15 s later | Every put still reaches L1; no call takes 3 s or more (C9); L2 writes fail during the stop and resume after it |
| 5 | Every process publishes its L1 to a staging directory on NFS; one merge writes the shared L2; every process reads it for 30 s while one process rewrites records in it; a second publish runs | No misses, wrong values, damaged or torn reads; the second publish adds nothing |

`hipdnn_cache_multinode_test` is the process each case runs. Its roles are listed at the top of
`CacheMultiNodeDriver.cpp`.
