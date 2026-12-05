sexnet now has a driver for modern virtio-net, but BOOT never leases a virtio network card to it: the
driver manifests in `src/manifest.rs` give the network service only Intel and Realtek Ethernet and
Intel Wi-Fi, so `claim` returns `None` for QEMU's `virtio-net-pci`.

Required:

- A modern virtio-net device (vendor `0x1af4`, device `0x1041`, class 02:00:00) is claimed by
  `Service::Net` with `Lease::Virtio`, first slot 19 (the same slot sexnet reads its wired NIC from).
  It is matched by its exact id, not by class.
- The legacy/transitional virtio-net id (`0x1af4:0x1000`) has no driver and stays unclaimed.
- The census in `src/lib.rs` must agree: `describe` for `0x1af4:0x1041` reports model
  `"network device"`, `Service::Net`, `Support::Driven`; `0x1af4:0x1000` is now listed on its own as
  `"network device (legacy)"`, `Service::Net`, `Support::Planned`.

Every other claim, slot and census entry stays as it is.

Change only: `src/lib.rs`, `src/manifest.rs`.
