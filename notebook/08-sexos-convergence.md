# SexOS convergence — Soma inside the operating system

Soma's other half is SexOS: a pure-Rust microkernel (Single Environment
XIPC, single address space, capability IPC, PKU isolation) that merged 586
pull requests in the month to 13 Dec 2026, brought up two real laptops
(Alienware x17, ASUS TUF A14), and gained a browser with WebRTC, a
hypervisor, native rustc/cargo, and a GPU compiler measured against
NVIDIA's ptxas.

On 11 Dec Soma landed inside it: a `no_std` SOMA engine with host gate,
OS-wide client hooks, a native daemon, GPU compute kernels, and an
end-to-end Q4_K + LoRA `.craft` flip proof (SexOS PRs #1442–#1454).
Vegavis, Soma's assistant, is a native SexOS program; Zebra is its LLM
engine. Zero-copy PKU arenas — the same isolation primitive the kernel
uses for programs — are spreading across graphics, media, networking,
and AI data paths.

The convergence thesis: an operating system designed around capabilities
and one address space is the natural body for a cartridge-based
intelligence. Skills become OS objects — signed, capability-scoped,
hot-folded, quarantined if poisoned. The A14 arriving 15–17 Dec is the
next body; the 2028 goal is a grant-funded wall of Mac Studios running
large open-weight models locally as the forge.

Video angle: two projects, one organism — the microkernel is the body,
Soma is the mind, cartridges are the memories it can print.
