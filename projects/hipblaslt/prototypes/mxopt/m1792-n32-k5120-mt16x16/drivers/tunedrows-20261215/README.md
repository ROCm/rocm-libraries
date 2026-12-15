# Fresh tuned-row evidence

`manifest.json` records every timed source SHA256, exact source configuration, launch grid, mapping word, and metadata bridge settings for both PLSIN modes. Absolute `/sweep` paths identify this task’s private benchmark snapshot; the linked case-study kernels contain the same plain assembly bytes. `source-provenance.json` identifies stock develop and the unchanged accepted generator, their exported source snapshots, and exact timing/capture source hashes.

`raw/` preserves complete event samples, all paired orders, duplicate controls, telemetry, drift gates, and static findings. `validation/` preserves each full-slot strict/20-repeat/300-stress result, negative control, unmapped head/tail check, and GPU activity gate. Historical hand-row timings are explicitly frozen in `historical-v16-results.json.gz`; current tables use only the fresh paired orders.

Run `python3 verify.py <case-study-directory>` for an independent CPU audit of source hashes, accepted chain identity, software source snapshots, and both-mode paired arithmetic. The runtime used a complete SHA256-verified develop CI attempt2 prefix at `/opt/rocm`, AITER 78f41670, TheRock Torch 2.16 and FlyDSL 0.4.0, in a private container exposing only its assigned physical GPU as logical GPU0.
