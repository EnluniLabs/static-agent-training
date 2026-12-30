# Maxwell dense host path

Use the same trainer arguments with `--fast-host`. An existing legacy gzip checkpoint can seed the run. Each completed generation writes `checkpoint.zip` in the run directory, and the next resume with the flag uses that file first. The gzip seed remains unchanged. Transfer and back up the ZIP, and keep the separately configured `adapt-every` file and the sensor table. The ordinary champion, wiring, covering, and history files keep their original schemas. All evolutionary state stays in the checkpoint, including both RNG states, species, seed budgets, and wiring.

The ZIP stores JSON structural metadata, little-endian float64 tables and int32 wiring with CRC checking. Each generation flushes and fsyncs a temporary archive, atomically replaces the old archive and fsyncs the directory. A damaged ZIP aborts resume rather than falling back to a stale seed. Legacy export for a separate directory:

```sh
python -m static_agent_training.experimental.maxwell_host RUN_DIRECTORY EXPORT_DIRECTORY
```

Native Gaussian generation uses CPython's own random source with the same draw ordering and spare normal variate. It checks against the running interpreter on startup. The fallback on other interpreters, non-little-endian hosts, or incompatible libm behavior is the standard Python loop. g++ is required for native compilation. The ordinary host path remains the default.

## CPU validation on WSL, gen 202 probe

The trained source checkpoint in ../maxwell-dual/probe contained 64 members with 9600-bit input and output tables. Times are isolated operations on this machine and cannot be added to GPU speedup claims as end-to-end measurements.

| Operation | Original | Dense |
|---|---:|---:|
| Save population including fsync | 9.661s | 0.495s (median of 3) |
| Checkpoint size | 243,003,949 bytes | 202,581,915 bytes |
| Read and decode | 6.393s | 0.251s |
| Save first candidate as champion | 0.670s | 0.144s |
| Fingerprint | 0.380s | 0.104s |
| Mutate 24 offspring, inherited structures | 1.314s | 0.278s |

The full checkpoint and legacy export matched, all individual weights and 24 child mutations matched, and an incomplete save left the previous checkpoint intact. Trainer lifecycle tests compare standard and optimized progression over three generations with a resume between the first and second. They exercise actual reproduction and checkpointing with synthetic scores. No GPU evaluations were performed by these checks.

```sh
python -m unittest -v test_maxwell_fast_host
python bench_before.py
python bench_after.py ../maxwell-dual/probe --check-export
```
