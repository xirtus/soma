There is a new driver service for NVIDIA GPUs, `sexgpu-nv`, which boots Ampere and Ada GPUs through
GSP-RM. The hardware database does not know about it yet: there is no service for it, no lease kind,
no manifest, and the lease lookup cannot handle a service that a boot entry did not start (the GPU
service is opt-in per boot entry).

Add, in `src/lib.rs`:

- A variant `Service::Gpu`, whose `name()` is `"sexgpu-nv"`.

Add, in `src/manifest.rs`:

- A variant `Lease::NvidiaGpu` (all of BAR0, 16 MiB; memory + bus-master command grant; a 64 MiB DMA
  pool; the GSP firmware pack).
- `pub const GPU: Manifest` for `Service::Gpu`: at most 1 device, 0 interrupt vectors. It claims
  every NVIDIA (vendor `0x10de`) display controller, any class 03 subclass (VGA 03:00 when a laptop's
  mux puts the panel on the dGPU, 3D controller 03:02 under Optimus), with `Lease::NvidiaGpu`, first
  slot 16. NVIDIA's HD Audio functions (class 04:03) are not the GPU service's and stay with sound.
- `pub fn claim_present(id: Id, present: impl Fn(Service) -> bool) -> Option<(&'static Manifest, Match)>`:
  like `claim`, but only manifests whose service `present` accepts are consulted. A device whose first
  claimant is absent goes to the next manifest that matches it; for example, without `sexgpu-nv` an
  NVIDIA GPU goes to Display as identity only (`Lease::Display`). `claim(id)` is `claim_present` with
  every service present.
- The GPU manifest is in `ALL` (so `of(Service::Gpu)` finds it), consulted before Display, so that with
  every service present an NVIDIA GPU is claimed by `Service::Gpu`.

The census (`describe`, `advice`) does not change: NVIDIA GPUs are still reported as Display, firmware
framebuffer. Every other claim and slot stays as it is.

Change only: `src/lib.rs`, `src/manifest.rs`.
