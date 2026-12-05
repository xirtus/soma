Voice clients must authenticate to the voice worker with a bearer token that they read from a file named
`voice.token` in their own folder. `src/lib.rs` needs to provide the file name and a safe parser for it.

Add to `src/lib.rs`:

- `pub const TOKEN_FILE: &str = "voice.token";`
- `pub fn bearer_token(file: &[u8]) -> Option<&[u8]>`: given the file's raw bytes, return the token to
  put after `Authorization: Bearer `, or `None` if the file holds no usable token.

Rules for `bearer_token`:

- Leading and trailing ASCII whitespace (spaces, tabs, `\r`, `\n`, ...) is trimmed; the result borrows
  from the input.
- What remains must be 1 to 256 bytes long, and every byte must be visible ASCII (0x21..=0x7e). Anything
  else (empty or whitespace-only file, inner spaces, control characters such as an embedded CR/LF that
  could end or split a header, non-ASCII bytes, more than 256 bytes) gives `None`.

Example: `b"  s3cret-token\n"` gives `Some(b"s3cret-token")`; `b"two words"` gives `None`.

The crate is `no_std`; the message encoding and decoding do not change.

Change only: `src/lib.rs`.
