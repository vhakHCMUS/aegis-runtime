# Aegis Runtime

A single-node, resource-aware execution runtime that schedules CPU and GPU workloads, enforces Linux OS isolation policies, and measures performance and reliability.

## Architecture

Aegis cleanly separates the **Control Plane** from the **Execution Plane** over a versioned Unix Domain Socket (UDS) IPC protocol:

```text
CLI / API ──▶ Go Control Plane (Scheduler, Admission Control, Policy, SQLite)
                    │
                    ▼  (Versioned IPC over Unix Domain Socket)
              C++ Execution Plane
                ├── CPU Worker (Linux namespaces, cgroups v2, seccomp-bpf)
                └── GPU Worker (CUDA Runtime, VRAM accounting, CUDA events)
```

### Design Principles
- **Control vs. Execution Separation**: Go handles scheduling, admission control, timeouts, and crash recovery; C++/CUDA handles OS primitives and GPU execution.
- **Dynamic VRAM Admission Control**: Queries live free VRAM (`cudaMemGetInfo`) and enforces a reserved safety margin rather than assuming 100% of VRAM is available.
- **Honest Security Scope**: CPU workloads are isolated using Linux primitives (namespaces, `cgroups v2`, `seccomp`). GPU workloads are restricted to registered runtime kernels—v1 does not claim hardware-level isolation against arbitrary untrusted CUDA binaries.

## Repository Structure

```text
aegis-runtime/
├── cmd/
│   ├── aegis/              # CLI client
│   └── aegis-controller/   # Go control plane daemon
├── internal/               # api, jobs, scheduler, admission, resources, policy, worker, persistence, telemetry
├── pkg/protocol/           # Versioned IPC message schemas
├── execution/
│   ├── cpu/                # Linux sandbox launcher (namespaces, cgroups v2, seccomp)
│   └── gpu/                # C++/CUDA worker, kernels, memory & stream management
├── configs/                # Development & policy configs
└── docs/                   # Architecture, ADRs, threat model
```

## Quickstart (Ubuntu WSL2)

```bash
make build
make probe
```

## Roadmap
- **Phase 1 (Weeks 1–4)**: CUDA fundamentals, GPU probe, C++/CUDA execution worker.
- **Phase 2 (Weeks 5–8)**: Go control plane, UDS IPC, SQLite state machine, GPU scheduler (FIFO / Priority / SJF) & VRAM admission control.
- **Phase 3 (Weeks 9–12)**: Linux CPU sandbox (`cgroups v2`, namespaces, `seccomp`), worker supervision & crash recovery.
- **Phase 4 (Weeks 13–16)**: Observability, scheduling & isolation benchmarks, threat model & documentation.
EOF
