# Direct compiler work (gfx950 conv): what is on this branch

- `rocke/platform/rust/rocke-codeobj`: all crate levers (dmaprov, dmaprovadd, ldsalign1k, onetrip, ldsspillbase, u24mul, dsrdwin + occupancy gate, if/else hoist support in regalloc). Default off, byte-identical off; `cargo test` 574 pass.
- `rocke/platform/python/rocke/runtime/direct_lift.py`: the DMA lift pass and `ROCKE_DIRECT_LIFT_IFELSE_HOIST`.
- `rocke/platform/python/rocke/helpers/compile.py`: `set_family_direct_levers`, `DIRECT_HOIST_ATTR`, lift(hoist=).
- `KNOWLEDGE.md`: what worked, what did not, how to continue.
- `kernel_side_reference.patch`: REFERENCE ONLY, not applied. The kernel-side opt-ins (levers per family, pgrdb knob, abl hooks, tests) from the gfx950 stack. They need the conv kernels and IR features (e.g. result-bearing `scf_if_else`) that this branch's base does not have; the full stack is on `gfx950-rustcc-gaps`.

Untested on this base: the Python files only import-check here (the lift hoist test needs `scf_if_else(result_types=...)`, absent from this base). The crate was tested with `cargo test` on the full stack.
