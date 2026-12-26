# ADR-001: Separate Go Control Plane and C++/CUDA Execution Plane

- **Status**: Accepted
- **Date**: 2026-12-26

## Context
Aegis Runtime coordinates CPU sandboxed workloads (Linux namespaces, `cgroups v2`, `seccomp-bpf`) and GPU workloads (CUDA on an RTX 2060 with 6 GB VRAM) on a single Linux node.

Embedding CUDA directly inside Go via `cgo` couples Go's goroutine scheduler and garbage collector to CUDA contexts, OS threads, and native C++ crashes. A single segfault or CUDA driver error would tear down the control plane alongside the worker.

## Decision
1. **Split into two OS processes**:
   - **Control Plane (Go)**: job lifecycle, scheduling, admission control, timeouts, persistence, and worker supervision.
   - **Execution Plane (C++ / CUDA)**: Linux sandbox launcher (`aegis-cpu-worker`) and CUDA runtime executor (`aegis-gpu-worker`).
2. **Communicate over a versioned Unix Domain Socket (UDS)** using length-prefixed framing (`pkg/protocol`).
3. **Restrict v1 GPU workloads to a predefined registry** (`vector_add`, `matmul`, `reduction`). Do not accept arbitrary user-uploaded `.so`, `.ptx`, or CUDA binaries.

## Consequences
### Positive
- Worker crashes (`SIGSEGV`, `SIGKILL`, GPU OOM) do not crash the Go control plane.
- Clean separation of concerns: scheduling and policy can evolve independently of CUDA kernels.
- Explicit IPC boundary enables future upgrades (e.g., `memfd` zero-copy buffers, `SO_PEERCRED` auth, or remote workers over gRPC).
- Smaller GPU attack surface in v1.

### Negative
- Extra IPC serialization and context-switch latency compared to in-process calls.
- Requires explicit worker lifecycle management, heartbeats, and crash recovery semantics.
