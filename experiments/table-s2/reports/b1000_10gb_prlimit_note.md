# B=1000 run prlimit adjustment

At 2026-07-05 CST, the live B=1000 Table S2 reproduction runner was raised from 7.8GB to 10GB address/RSS limits after several early per-job `MemoryError` rows under the 7.8GB cap.

Updated live PIDs with:

```bash
prlimit --pid <pid> --as=10000000000:10000000000 --rss=10000000000:10000000000
```

Affected PIDs included the wrapper shell/timeout, the Python resumable runner, the current per-job timeout, and the current per-job Python child. Future per-job children should inherit the runner's 10GB limit.

Important: the runner had already moved past some failed jobs before the cap was raised, so those failures will not be retried until a later resume pass. After the current full pass finishes, rerun `run_b1000_table_s2_resumable.py` with a 10GB cap; it will skip completed OK rows and retry failed rows because `job_done()` returns false for `status != ok`.
