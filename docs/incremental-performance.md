# Rolling localization: selected incremental vs. batch

## Method

- 2026-12-12, AMD Ryzen AI 9 HX PRO 370, Linux 7.3.6 x86-64. Baseline runs executed serially with `taskset -c 4 target/release/examples/incremental WINDOW VISUAL STEPS MODE`.
  CPU 4 shares a core with CPU 16; the governor was `powersave` and boost was enabled. Host flags include FMA, AVX, AVX2, and AVX-512F/DQ/BW/VL.
- Baseline release executable: rustc 1.100.1, faer 0.24.4 with sequential kernels. The example's Cargo fingerprint records `-fuse-ld` selecting mold and no `target-cpu` or `target-feature` override.
  Binary SHA-256: `5c6856df3afe9922f3c7606bed9654338c47976c8b14fde136820e3bc10350cc`.
- Deterministic linear `f64` workload: one 15-DOF navigation state and motion factor per frame, plus the requested number of 3-row visual observations in a persistent batch sharing a 3-DOF alignment state. The window is the number of navigation states retained after retirement.
- Each process runs a six-frame reference check, fills the window, and runs three complete warm-up frames before sampling. The measured frame appends the state and factors, updates estimates, queries joint covariance of the newest state and alignment, then retires the oldest state. The driver checks one covariance entry against the analytic variance at each reporting boundary.
- Selected mode uses threshold relinearization for constant Jacobians, queries the cached factorization, and retires a leaf. Batch uses a standalone Gauss–Newton `DenseQr` solve, a separate fresh covariance query, and marginalization. Update timing includes estimate reads; total also includes graph edits. Statistics are nearest-rank percentiles computed independently per phase.
- To reproduce the benchmark source, build the snapshot at `f39a394` with `cargo build --release --example incremental`. Modes: `selected`, `batch`, `selected-alloc`.

## Selected latency

1,024 measured frames per row. Each cell is **median / p95 / p99 / max** in µs.

| Window | Visual | Update | Covariance | Retire | Total |
|---:|---:|---:|---:|---:|---:|
| 2 | 0 | 29.275 / 32.091 / 38.032 / 43.743 | 7.644 / 7.785 / 9.478 / 13.495 | 6.412 / 6.582 / 8.677 / 11.852 | 43.482 / 47.300 / 53.061 / 58.661 |
| 2 | 4 | 50.165 / 52.550 / 54.022 / 77.716 | 8.586 / 8.686 / 11.051 / 12.323 | 9.789 / 9.979 / 11.481 / 37.451 | 68.900 / 71.806 / 72.918 / 101.180 |
| 2 | 16 | 79.931 / 82.836 / 84.409 / 114.285 | 8.697 / 8.777 / 9.037 / 12.463 | 15.430 / 15.809 / 18.194 / 32.411 | 104.918 / 108.034 / 109.456 / 139.834 |
| 2 | 32 | 121.539 / 125.737 / 127.801 / 163.518 | 8.586 / 8.677 / 9.017 / 12.304 | 23.284 / 23.975 / 27.061 / 30.768 | 154.992 / 159.221 / 162.286 / 199.617 |
| 5 | 0 | 25.498 / 27.783 / 30.929 / 72.717 | 6.642 / 7.214 / 7.374 / 11.051 | 5.561 / 6.041 / 6.362 / 11.201 | 37.892 / 41.278 / 44.353 / 85.882 |
| 5 | 4 | 35.958 / 38.903 / 39.936 / 72.196 | 6.171 / 6.603 / 8.586 / 11.502 | 7.063 / 7.575 / 7.915 / 22.031 | 49.404 / 53.340 / 55.614 / 86.593 |
| 5 | 16 | 57.208 / 60.013 / 62.618 / 96.953 | 6.142 / 6.202 / 6.743 / 25.969 | 11.181 / 11.511 / 11.893 / 14.387 | 75.162 / 78.108 / 80.622 / 115.147 |
| 5 | 32 | 87.384 / 90.791 / 93.416 / 105.389 | 6.142 / 6.242 / 6.792 / 11.502 | 16.762 / 17.263 / 19.888 / 52.749 | 111.360 / 114.967 / 118.223 / 146.706 |
| 10 | 0 | 20.830 / 21.180 / 23.484 / 25.689 | 5.500 / 5.571 / 6.052 / 45.115 | 4.579 / 4.689 / 4.890 / 15.359 | 31.039 / 31.610 / 34.305 / 71.825 |
| 10 | 4 | 36.198 / 37.591 / 40.055 / 54.964 | 6.181 / 6.242 / 6.352 / 9.118 | 7.083 / 7.263 / 7.454 / 41.288 | 49.724 / 52.009 / 53.661 / 84.309 |
| 10 | 16 | 57.048 / 59.872 / 61.366 / 96.021 | 6.151 / 6.222 / 6.352 / 9.959 | 11.312 / 11.662 / 13.555 / 26.760 | 75.122 / 78.288 / 82.456 / 114.245 |
| 10 | 32 | 86.724 / 90.010 / 92.585 / 106.842 | 6.142 / 6.222 / 6.843 / 11.001 | 17.093 / 17.634 / 20.288 / 39.524 | 111.060 / 114.556 / 117.271 / 134.784 |
| 20 | 0 | 20.959 / 21.200 / 24.266 / 63.911 | 5.480 / 5.541 / 6.692 / 8.977 | 4.569 / 4.669 / 5.210 / 7.975 | 31.139 / 31.630 / 35.046 / 74.470 |
| 20 | 4 | 36.238 / 37.220 / 40.637 / 73.498 | 6.141 / 6.212 / 8.426 / 9.858 | 7.123 / 7.343 / 10.079 / 21.711 | 49.764 / 52.399 / 55.435 / 87.896 |
| 20 | 16 | 71.064 / 122.380 / 135.435 / 553.093 | 6.242 / 9.718 / 12.063 / 83.207 | 21.470 / 42.150 / 50.415 / 113.063 | 100.410 / 173.417 / 190.970 / 623.616 |
| 20 | 32 | 156.295 / 227.409 / 451.211 / 3061.884 | 9.117 / 10.089 / 17.583 / 79.400 | 49.313 / 62.538 / 79.630 / 868.107 | 217.360 / 297.050 / 661.066 / 3180.258 |
| 50 | 0 | 33.633 / 42.871 / 101.070 / 8697.692 | 8.076 / 8.647 / 19.877 / 3212.568 | 9.017 / 10.600 / 28.834 / 2897.203 | 51.086 / 64.592 / 382.742 / 8744.119 |
| 50 | 4 | 59.793 / 73.148 / 117.091 / 3054.561 | 8.957 / 9.629 / 18.726 / 85.431 | 15.940 / 20.609 / 32.652 / 3059.971 | 85.522 / 103.255 / 183.206 / 3122.809 |
| 50 | 16 | 105.298 / 129.313 / 1915.502 / 4639.429 | 9.568 / 10.510 / 16.621 / 2894.579 | 31.349 / 42.120 / 67.858 / 3202.509 | 147.669 / 184.347 / 3046.365 / 4717.386 |
| 50 | 32 | 174.749 / 200.558 / 242.938 / 3165.580 | 10.440 / 11.782 / 21.040 / 24.316 | 54.232 / 68.218 / 78.528 / 162.687 | 242.497 / 275.750 / 328.249 / 3265.307 |
| 100 | 0 | 39.444 / 44.794 / 53.792 / 96.802 | 9.428 / 9.869 / 10.560 / 29.335 | 10.260 / 11.161 / 21.711 / 48.080 | 59.513 / 70.603 / 77.496 / 118.954 |
| 100 | 4 | 73.859 / 85.391 / 94.368 / 473.903 | 11.141 / 11.963 / 20.699 / 23.534 | 18.324 / 19.778 / 30.167 / 52.269 | 104.127 / 117.001 / 127.761 / 505.433 |
| 100 | 16 | 122.722 / 138.802 / 149.341 / 341.003 | 11.442 / 12.654 / 22.783 / 24.677 | 34.775 / 38.803 / 48.581 / 84.219 | 170.882 / 189.848 / 201.740 / 426.093 |
| 100 | 32 | 197.212 / 218.953 / 243.620 / 592.768 | 11.802 / 12.904 / 21.631 / 31.248 | 58.119 / 67.848 / 79.179 / 265.621 | 269.899 / 296.439 / 426.664 / 661.758 |

**Four visuals: selected total latency (µs/frame).** Each `#` is approximately 5 µs.

```text
Window   Median                           p95
     2   ##############          68.900   ##############          71.806
     5   ##########              49.404   ###########             53.340
    10   ##########              49.724   ##########              52.009
    20   ##########              49.764   ##########              52.399
    50   #################       85.522   #####################  103.255
   100   #####################  104.127   ####################### 117.001
```

## Batch latency

Four visuals. Each cell is **median / p95 / p99 / max** in µs. The six runs took 11.10 s combined wall time.

| Window | Frames | Update | Covariance | Retire | Total |
|---:|---:|---:|---:|---:|---:|
| 2 | 100 | 106.010 / 109.908 / 111.370 / 155.062 | 37.130 / 38.132 / 41.298 / 42.260 | 43.572 / 45.246 / 47.219 / 51.507 | 187.614 / 192.002 / 195.829 / 238.560 |
| 5 | 100 | 354.348 / 365.630 / 376.901 / 397.660 | 87.295 / 91.182 / 92.595 / 92.785 | 48.091 / 50.405 / 51.888 / 52.649 | 491.767 / 505.013 / 517.406 / 540.539 |
| 10 | 100 | 1299.540 / 1368.741 / 1380.372 / 1384.521 | 188.626 / 198.264 / 201.229 / 220.165 | 53.331 / 57.499 / 58.200 / 61.627 | 1543.551 / 1625.355 / 1639.332 / 1647.677 |
| 20 | 100 | 6500.538 / 6664.087 / 6730.292 / 6808.449 | 640.779 / 704.809 / 742.510 / 749.663 | 74.962 / 111.701 / 119.615 / 138.221 | 7216.970 / 7448.216 / 7617.134 / 7649.705 |
| 50 | 5 | 74579.141 / 76073.389 / 76073.389 / 76073.389 | 4864.243 / 5090.179 / 5090.179 / 5090.179 | 178.757 / 216.969 / 216.969 / 216.969 | 79532.773 / 81117.100 / 81117.100 / 81117.100 |
| 100 | 5 | 1165160.972 / 1338319.573 / 1338319.573 / 1338319.573 | 31349.088 / 37640.963 / 37640.963 / 37640.963 | 233.971 / 280.739 / 280.739 / 280.739 | 1196677.045 / 1376243.660 / 1376243.660 / 1376243.660 |

## Selected update work

Per-frame maxima were identical across windows for the counters below. The four allocation-run intervals at each window matched the corresponding timed run's work counters.

| Visual | Factors linearized | Dependencies visited | Nodes rebuilt | Separator DOF | Front DOF | Blocks solved |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 2 | 2 | 15 | 30 | 2 |
| 4 | 5 | 10 | 3 | 18 | 33 | 2 |
| 16 | 17 | 34 | 3 | 18 | 33 | 2 |
| 32 | 33 | 66 | 3 | 18 | 33 | 2 |

**Four visuals: selected update work (maximum counts per frame).** Each `#` is one item.

```text
Window   Factors linearized   Nodes rebuilt   Blocks solved
     2   #####                ###             ##
     5   #####                ###             ##
    10   #####                ###             ##
    20   #####                ###             ##
    50   #####                ###             ##
   100   #####                ###             ##
```

Every measured interval had zero full rebuilds, zero blocks relinearized, and zero prior blocks backsolved. The maximum previous-model blocks left unchecked by thresholding at windows 2/5/10/20/50/100 was 1/4/9/19/49/99 for every visual count. These counters cover the update; they do not count covariance or retirement work. Batch did not emit work counters.

## Selected allocation settling before row reuse

Four visuals, 4,096 untimed frames per window. Each interval shows **total calls / max calls in one frame**. The counter covers current-thread `alloc`, `alloc_zeroed`, and `realloc` across the complete measured frame; it excludes deallocations, warm-up, and reporting. Batch allocations were not measured.

| Window | 1–1,024 | 1,025–2,048 | 2,049–3,072 | 3,073–4,096 | Total calls |
|---:|---:|---:|---:|---:|---:|
| 2 | 11 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 11 |
| 5 | 25 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 25 |
| 10 | 43 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 43 |
| 20 | 88 / 2 | 0 / 0 | 0 / 0 | 0 / 0 | 88 |
| 50 | 204 / 2 | 4 / 1 | 0 / 0 | 0 / 0 | 208 |
| 100 | 367 / 2 | 38 / 1 | 3 / 1 | 0 / 0 | 408 |

The first observed zero-call interval began at step 1,025 for windows 2–20, 2,049 for window 50, and 3,073 for window 100. Interval totals do not identify the exact last allocating frame or measure allocation bytes.

## Selected allocations with bounded row reuse

Four untimed runs per version pinned to CPU 22 at window 5 with four visuals recorded 25–26 calls each before size-matched row reuse and two each with the initial reuse implementation. Each run covered 10,000 measured frames; all calls occurred within the first 1,024.

With bounded row reuse, a release build of `90ebaf1` plus pending initial anchor indexing ran once per window using `taskset -c 4 target/release/examples/incremental WINDOW 4 10240 selected-alloc`. Counts cover the same complete measured frame as above.

| Window | Calls in frames 1–1,024 | Calls in frames 1,025–10,240 | Max calls per frame |
|---:|---:|---:|---:|
| 5 | 2 | 0 | 1 |
| 20 | 4 | 0 | 1 |
| 100 | 5 | 0 | 1 |

## Selected heap usage before row reuse optimization

These runs predate size-matched reuse of cached factor row buffers. The temporary source snapshot was verified against `bb752ef` plus in-progress budgeted-refresh changes; the benchmark used threshold relinearization.

Five untimed release runs per window, with four visuals. A Rust global allocator wrapper tracked successful requested bytes. Peak and retained live bytes subtract the baseline taken after the reference check, immediately before graph creation. Frame 0 is after window fill and three warm-up frames, both included in the peak; later checkpoints are after retirement. Cumulative allocated bytes include only post-warm-up requests. A realloc contributes its full new size to that total and only its size change to live bytes.

| Window | Post-warm-up frames | Peak live bytes | Retained live bytes | Cumulative allocated bytes |
|---:|---:|---:|---:|---:|
| 5 | 0 | 184,716–189,252 | 184,716–189,252 | 0 |
| 5 | 1,000 | 272,340–276,572 | 267,652–271,884 | 94,920–106,976 |
| 5 | 10,000 | 275,988–276,572 | 271,812–271,884 | 103,256–106,976 |
| 20 | 0 | 460,188–481,172 | 460,188–479,772 | 0 |
| 20 | 1,000 | 763,836 | 763,836 | 335,112–374,312 |
| 20 | 10,000 | 763,836 | 763,836 | 335,112–374,312 |
| 100 | 0 | 1,954,756–1,957,948 | 1,954,756–1,957,948 | 0 |
| 100 | 1,000 | 3,269,908–3,365,772 | 3,253,892–3,333,508 | 1,590,264–1,738,400 |
| 100 | 10,000 | 3,467,260–3,467,332 | 3,467,260–3,467,332 | 1,887,080–1,890,920 |

Ranges are observed minima and maxima. Dropping the workload returned live bytes to baseline in every run. The counters exclude allocator overhead, RSS, and allocations outside Rust's global allocator. Batch and post-optimization heap usage were not measured here.

## Comparisons and limits

- At four visuals, batch/selected total median ratios were 2.7×, 10×, 31× and 145× for windows 2–20. The ratios at 50 and 100 (roughly 930× and 11,500×) are exploratory: only five batch samples versus 1,024 selected. These compare complete frame paths, including separate fresh covariance in batch mode and different retirement methods.
- Selected total medians increased from 31.039 to 111.060 µs at window 10 as visuals went from 0 to 32. At four visuals, medians ranged from 49.404 to 104.127 µs despite matching reported numerical work maxima across windows.
- Selected and batch latency use one run per configuration on one host. CPU frequency, scheduling, and sibling contention were not controlled; the selected maximum reached 8.744 ms at window 50 with no visuals. The batch p95 and p99 at windows 50 and 100 are both the maximum of five frames.
- This constant-Jacobian chain with a shared alignment and selected output does not exercise nonlinear relinearization, arbitrary graph topology, or full estimate publication. Zero allocation calls describe the observed intervals of this workload.

## Nonlinear relinearization: Full, Threshold, and Budgeted

```sh
cargo run --release --example incremental_nonlinear
```

In this deterministic `f64` 2-D scenario, each frame adds odometry and nonlinear ranges to two elevated beacons. All range factors share an estimated 2-D map translation. One range is an outlier every 23 frames; clean ranges for the affected pose arrive four frames later. Each mode takes one incremental Gauss–Newton step, publishes the live window, and retires the oldest pose once the window exceeds 10 poses. Threshold and Budgeted use a 45 mm per-coordinate refresh threshold; Budgeted allows 1,200 units of estimated work and at most two eligible deferrals per point.

One release run, 1,024 measured frames per mode, in fixed order (Full, Threshold, Budgeted) each frame. Errors compare the newest pose estimate at each frame in the same coordinate system. Full refreshes all moved points and serves as the incremental reference. Latency includes graph edits, update, and retirement; it excludes input generation and warm-up.

| Mode | Truth RMSE (mm) | RMSE vs Full (mm) | Peak drift vs Full (mm) | Blocks relinearized | Point deferrals / forced refreshes | Refresh-budget overrun frames | p50 / p95 / p99 (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 115.47 | 0 | 0 | 11,263 | 0 / 0 | 0 | 38.14 / 39.06 / 42.85 |
| Threshold | 115.44 | 0.31 | 1.54 | 1,752 | 0 / 0 | 0 | 13.38 / 34.78 / 38.27 |
| Budgeted | 115.41 | 0.43 | 2.33 | 1,633 | 899 / 327 | 123 | 13.90 / 37.45 / 38.51 |

Budgeted refreshed fewer blocks than Threshold, but all three observed latency percentiles were higher: this run provides no evidence of a latency gain from budgeting. The budget limits estimated optional refresh work, so it does not bound frame latency. The errors and timings describe one synthetic trajectory and one configuration; they do not establish accuracy or latency on other workloads.

## Selected updates with delayed factor invalidation

Two release runs of `6fe6c707`, pinned to CPU 2 on the Ryzen host above, with 100 retained navigation states, four visual observations per frame, and 2,048 samples per case per run. Each selected update requests the newest navigation state and alignment.

| Pending edits at update | Factors linearized | Dependencies visited | Nodes rebuilt | Run 1 median / p95 (µs) | Run 2 median / p95 (µs) |
|---|---:|---:|---:|---:|---:|
| Empty, synchronized | 0 | 0 | 0 | 0.701 / 0.732 | 1.222 / 1.342 |
| Append-only | 5 | 10 | 3 | 24.586 / 24.857 | 48.912 / 53.121 |
| Invalidate age 0 | 1 | 2 | 2 | 8.847 / 8.937 | 16.852 / 17.563 |
| Invalidate age 4 | 1 | 2 | 6 | 61.325 / 64.401 | 120.047 / 128.773 |
| Invalidate age 19 | 1 | 2 | 21 | 257.736 / 271.532 | 507.938 / 576.858 |
| Invalidate age 49 | 1 | 2 | 51 | 658.722 / 691.715 | 887.093 / 1443.010 |
| Invalidate age 99 | 1 | 2 | 101 | 1326.701 / 1519.335 | 1559.360 / 2402.049 |

For each work counter, median and p95 were identical across both runs, including two blocks backsolved and zero full rebuilds. Invalidation relinearized just one factor at every age; the repair reached more nodes as the factor aged. Absolute timings varied across the two runs.

**Reproduce:** Adapt the selected driver for `examples/incremental.rs` at `6fe6c707` (`examples/incremental/selected.rs`). Keep its threshold settings and frame generator. Start a fresh session per case in table order, fill the window, and discard 67 rolling iterations (the usual three plus 64). Record 2,048 samples, taking independent nearest-rank median and p95 for elapsed time and each `UpdateStatistics` counter. Build with `cargo build --locked --release --example incremental` and pin the adapted executable with `taskset -c 2`.

1. Retain the last camera factor key from each appended frame in a deque parallel to the navigation states. Each iteration appends one navigation state, its motion factor, and four camera factors, then calls `update_selected`, queries covariance, and retires the oldest state and its deque entry.
2. **Append-only:** Time that first `update_selected`. The only pending edits are the new state and five factors. It runs with 101 navigation states before retirement; the rolling window still returns to 100 each frame.
3. **Empty and invalidation:** After retirement, time a second `update_selected` with the same requested blocks. For empty, leave the graph synchronized with no pending edits. For invalidation, first call `invalidate_factor` on the saved camera key at deque index `99 - age`, leaving its measurement unchanged. Age 0 is newest; age 99 is oldest.

Start the timer immediately before the measured `update_selected` and stop it on return. Appending, marking the factor stale, reading estimates, querying covariance, and retiring the leaf are all outside the timer.

## Ordinary batch across revisions

Compared `5a22e73` with `373440e` using the existing release benchmarks on the Ryzen host above (Rust 1.100.1, pinned to CPU 2). Each pair ran the baseline first, then the newer binary in a fresh process. The warmed dense GN chain used 12 pairs with one measured solve per process. Nonlinear GN/LM scalar chains used six pairs; the table reports medians of process medians (31 measured solves per case after three warm-ups).

| Workload | Baseline → newer median | Median paired change | Newer slower |
|---|---:|---:|---:|
| Dense GN, 1,000 DOF | 5.640 → 5.654 ms | +0.04% | 6/12 pairs |
| Square LM, 256 DOF | 191.0 → 193.0 µs | +1.04% | 6/6 pairs |
| Log GN, 256 DOF (time to error) | 134.1 → 136.3 µs | +1.83% | 6/6 pairs |

The other ten nonlinear cases had median paired changes from −2.29% to −0.01%. Per revision, 1,488 of 2,232 nonlinear solves met the accuracy criterion, 372 missed it and 372 returned API errors. Outcomes and work counts for the median-time solves matched by case. Every dense solve accepted one step, and all measured solves allocated zero heap memory on the measured thread.

There was no broad slowdown on these warm synthetic workloads; one successful case was consistently about 1% slower. These timings do not cover cold solves, real datasets, or rolling updates.

**Reproduce:** Build both revisions with `cargo test --locked --release --test optimizer --test levenberg_marquardt --no-run`. Alternate the resulting test executables between revisions under `taskset -c 2`, filtering `optimizer` to `thousand_dof_dense_solve` and `levenberg_marquardt` to `benchmark`, with `--exact --ignored --nocapture --test-threads=1`.

## Nonlinear selected output with wildfire

```sh
cargo run --release --example incremental_nonlinear -- --selected
```

One release run on the nonlinear range stream above: a 10-pose window and 1,024 measured frames. Full refreshes every moved point and publishes the window. Both selected modes use the 45 mm per-coordinate relinearization threshold and publish the newest pose and alignment; those estimates matched exactly on every frame. Wildfire additionally propagates history at a 10 mm cutoff and reads the oldest surviving pose after retirement.

| Mode | p50 / p95 / p99 (µs) | Alignment RMSE / peak vs Full (mm) | Oldest pose RMSE / peak vs same-model exact (mm) |
|---|---:|---:|---:|
| Full | 42.86 / 46.30 / 59.46 | 0 / 0 | — |
| Selected | 12.74 / 17.23 / 19.25 | 0.247 / 0.247 | — |
| Selected + wildfire | 13.88 / 19.00 / 20.66 | 0.247 / 0.247 | 7.045 / 20.110 |

Wildfire visited 11,242 history fronts and backsolved 5,817 over the measured frames; visits include skipped fronts. The oldest-pose reference was a separate selected session propagating with cutoff zero outside the timers. Its final oldest estimate matched `materialize_all()` exactly. The cutoff applies to separator-coordinate changes and does not bound pose error.

Latency covers edits, update, newest-pose read and retirement, plus propagation and the oldest-pose read in the wildfire mode. Only the selected modes include the alignment read. These fixed-order timings are from one synthetic run. Full and selected use different refresh policies, so their timings do not isolate publication cost.

## Selected profile: scatter offsets vs. identity charts

Profiled release `incremental 20 4 10000 selected` at `6fe6c707`, before the rank-screening and prior-anchor indexing changes, on the Ryzen host above pinned to CPU 2. `perf record` sampled user cycles; a release build with frame pointers and line tables attributed assembly call sites. Front elimination including QR accounted for about 47% of cycles. Pre-QR assembly accounted for about 9%, including 3.1% for the metadata pass (input iteration and validation included) and 0.8% for scatter-offset lookup. Eliminating both latter costs would save about 4% at perfect reuse. Here, each append adds a front, changes the previous tail's separator, and replaces the alignment root's child. The root's alignment offset stays zero, and unchanged interior fronts already skip repair. A structural cache therefore has little to reuse in this workload.

On the same revision, a prototype copied the prior Jacobian block directly when the validated inverse chart Jacobian was exactly identity. Other charts still used matrix multiplication. Ten pairs of ordinary release runs alternated which variant ran first. Times are medians of the per-run interval-median summaries.

| Phase | Existing (µs) | Identity fast path (µs) |
|---|---:|---:|
| Retirement | 4.90 | 3.61 |
| Total frame | 33.66 | 32.52 |

Median paired savings were 26.6% for retirement and 3.4% for the total frame (2.8–4.1% across pairs); the median paired reduction in user cycles was 3.35%. The scatter-cache estimate is an optimistic upper bound on sampled user cycles because validation may still be necessary. These results cover a single synthetic linear workload and the pre-rank-screening, pre-indexing revision. The comparison did not cover fixed-topology nonlinear relinearization.

## Final combined solver snapshot

Release build of `b23ab25` with cross-front rank screening, before the final comparison change for subnormal tolerances. Four visual observations per frame, one run per window and mode, pinned to CPU 4 with a concurrent `incremental_nonlinear --selected` run on CPU 2. Run `target/release/examples/incremental WINDOW 4 1024 selected` for latency and `target/release/examples/incremental WINDOW 4 10240 selected-alloc` for allocation counts, both with `taskset -c 4`.

| Window | Total frame median / p95 / p99 / max (µs) | Selected user CPU (ms) | Allocation calls, first three 1,024-frame intervals | Max calls/frame |
|---:|---:|---:|---:|---:|
| 2 | 70.773 / 73.649 / 75.533 / 87.445 | 75.552 | 0 / 0 / 1 | 1 |
| 5 | 50.635 / 53.180 / 56.617 / 87.895 | 54.642 | 2 / 0 / 0 | 1 |
| 10 | 50.776 / 52.779 / 54.633 / 85.932 | 55.552 | 0 / 0 / 0 | 0 |
| 20 | 51.227 / 55.124 / 56.977 / 81.404 | 55.923 | 5 / 0 / 0 | 2 |
| 50 | 50.986 / 54.653 / 57.137 / 88.918 | 56.260 | 5 / 0 / 0 | 1 |
| 100 | 51.397 / 55.575 / 57.919 / 113.595 | 57.067 | 4 / 1 / 0 | 1 |

Total frame latency covers measured frames from append through retirement. User CPU is for the whole `selected` process, including startup, the reference check, window fill, warm-up, and reporting. All windows recorded zero current-thread allocation calls from frame 3,073 through 10,240.

Both modes reported zero full rebuilds. Per-frame update maxima were five factors linearized, ten dependencies visited, three nodes rebuilt, and two blocks solved (18 separator DOF, 33 front DOF). Rank screening maintains a tree of projected column norms for the shared alignment separator: each changed contribution updates a path logarithmic in the number of projection slots, without rescanning all contributing fronts.

## Planar sensor example

`cargo run --release --example incremental_sensors` simulates body-frame inertial increments and leg odometry, plus camera poses every third frame arriving four frames late. It retains 12 navigation states and a shared alignment. One unpinned run on the same host measured 4,096 frames with thresholded selected output. Frame latency from graph edits through retirement was 23.52 / 36.49 / 53.78 / 212.54 µs (median / p95 / p99 / maximum), pooling frames with and without camera arrivals.

There were 1,371 delayed camera updates including warm-up. Excluding warm-up, the solver relinearized 4,001 blocks. Newest-state RMSE was 0.0546 m for position, 0.0190 m/s for velocity and 0.0171 rad for yaw. Alignment moved at most 0.0006 m and 0.0002 rad from the first measured estimate, but its final error against truth was 0.0358 m and 0.0087 rad. Low drift alone does not establish accuracy. The generator uses the same measurement equations as the factors with deterministic periodic noise, so these results do not establish statistical consistency or performance on robot hardware.
