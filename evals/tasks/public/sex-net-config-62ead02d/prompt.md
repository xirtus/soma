Profile 1 of the BOOT network configuration in `src/lib.rs` now also has a TLS peer. Callers need to
ask the configuration where it is; they must not be able to supply their own address or port.

Add:

- `pub const TLS_PORT: u16 = 46080;`
- `Config::tls_endpoint(&self) -> Option<([u8; 4], u16)>`: for a configuration that passes `valid()`,
  the TLS peer is the configured `http` address with port `TLS_PORT` (the `http_port` is not used).
  For any configuration that is not valid (including any profile other than 1), it returns `None`.

Validation, the word encoding and the other accessors do not change.

Change only: `src/lib.rs`.
