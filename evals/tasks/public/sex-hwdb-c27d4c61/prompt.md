On the Alienware x17 R1, the hardware report lists the PCH's SPI flash controller, `8086:43a4`
(class `0c:80`), with no name as a planned input device. It is not an input device: it is platform
plumbing that the kernel owns and that already works.

`describe` must report it with model `"Tiger Lake-H SPI Flash"`, service `Service::Kernel` and support
`Support::Platform`. Other Intel `0c:80` devices are unchanged.

Change only: `src/lib.rs`.
