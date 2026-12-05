`sex-bobbin` compiles SPIR-V compute shaders to GPU machine code. A storage-buffer access is lowered to
LDG/STG instructions, which carry a signed 24-bit displacement.

Bug: a struct member whose `Offset` decoration is 8 MiB (`1 << 23`) or more does not fit in that
displacement and is silently truncated, so the generated code reads and writes the wrong address.

Expected: `compile` refuses such a shader with `Err(Error::Shape(..))` (any message) whenever a buffer
access uses a member offset of `1 << 23` or more. Smaller offsets compile exactly as before. The address
computation lives in `src/lower.rs`.

Change only: `src/lower.rs`.
