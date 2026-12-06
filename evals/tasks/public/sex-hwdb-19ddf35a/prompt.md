The hardware census in `src/lib.rs` does not know the new AMD test machine, an ASUS TUF A14 (2026,
FA401EA) with a Ryzen AI Max+ 392 (Strix Halo, Radeon 8060S). On its first boot most of its parts fall
back to class guesses: the Wi-Fi card is reported as unsupported and told to "use Ethernet" (the
laptop has no Ethernet port), the audio coprocessor is reported as nothing, and the Radeon gets no
warning that it is running on the firmware framebuffer.

Name these parts exactly (vendor:device, model string, service, support):

| id          | model                                           | service   | support    |
|-------------|-------------------------------------------------|-----------|------------|
| `1002:1586` | `Radeon 8060S / 8050S (Strix Halo, RDNA 3.5)`   | `Display` | `Firmware` |
| `1002:1640` | `Radeon HD Audio (HDMI/DP, Strix Halo)`         | `Bell`    | `Planned`  |
| `1022:15e2` | `AMD Audio Coprocessor (ACP, built-in mics)`    | `Bell`    | `Planned`  |
| `1022:17e0` | `AMD Platform Security Processor (CCP/ASP)`     | `Kernel`  | `Platform` |
| `1022:17f0` | `AMD XDNA 2 NPU`                                | `Nothing` | `Planned`  |
| `1022:1587` | `AMD USB 3.x xHCI (Strix Halo)`                 | `Usb`     | `Driven`   |
| `10ec:c852` | `Realtek RTL8852CE Wi-Fi 6E`                    | `Net`     | `Planned`  |
| `144d:a80d` | `NVMe SSD (Samsung PM9C1a)`                     | `Drive`   | `Driven`   |

`advice` must also speak to the person at the A14:

- For the Radeon 8060S (`1002:1586`, any display class 03:xx): a message saying it runs on the
  firmware framebuffer until the native display takeover lands, so the panel stays at its boot mode.
  It must contain the words `firmware framebuffer`.
- For the RTL8852CE (`10ec:c852`, class 02:80): a message saying its Wi-Fi driver is planned, not
  written, and to use a USB Ethernet adapter or USB tether. It must contain `RTL8852CE`.

Other vendors' Wi-Fi and other GPUs keep their current advice. The driver manifests (`claim`) do not
change: the Radeon is still leased to Display with the AMD display lease.

Change only: `src/lib.rs`.
