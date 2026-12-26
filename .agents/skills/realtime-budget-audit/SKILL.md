---
name: realtime-budget-audit
description: >-
  Use this skill to verify real-time, graphics/GPU, audio DSP, embedded, driver,
  or low-level FFI software against hard quantitative budgets—checking zero-alloc
  hot paths, binary/RAM/CPU/GPU budgets, unsafe HAL quarantine, ABI layout parity,
  validation layers, and simulation determinism.
---

# Real-Time Budget & Hardware Safety Audit

Verify that low-level and real-time changes meet strict latency, footprint, ABI, and safety guarantees using measured data.

## Ground Rules

- **Measure, Never Estimate:** Every latency, allocation, and binary/RAM claim must cite observed benchmark, profiler, or test-harness output.
- **Zero-Findings Permission:** If all resource budgets, ABI assertions, validation layers, and determinism checks pass, issue **`PASS — Within Hardware & Real-Time Budgets`**.

## Checks

1. **Hot-Path Allocation & Lock Audit:**
   - Run allocation-counting benchmarks/tests across real-time callbacks (frame update, audio DSP, render graph, packet/driver hot loop) and confirm **`0` steady-state heap allocations** and zero blocking syscalls/locks.
2. **Quantitative Footprint & Timing Budgets:**
   - Measure release binary/flash size and peak RAM against defined ceilings.
   - Run CPU microbenchmarks (`µs`) and GPU/DSP timing benchmarks (`ms`, when hardware is available) and report **Before vs. After** deltas.
3. **`unsafe`, FFI & ABI Layout Parity:**
   - Verify safe-code enforcement (`#![forbid(unsafe_code)]`) holds on all non-HAL modules and every HAL `unsafe` block has a verified `// SAFETY:` invariant proof.
   - Verify compile-time `size_of` / `offset_of` assertions across host↔shader/FFI/register boundaries and run sanitizers/Miri plus graphics/OS validation layers (**0 errors**).
4. **Determinism & Sandboxing (where applicable):**
   - Run deterministic replay/rollback checks (identical seed + inputs → identical state) and verify fuel/memory limits on embedded plugin/script VMs.
5. **Verdict:** Report concrete measurements and issue **`PASS`** or **`BLOCKED`**.
