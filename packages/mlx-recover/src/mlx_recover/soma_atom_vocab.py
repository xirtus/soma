"""Soma-LT2-EGM structural atom vocabulary with layout-shift-invariant relative coordinates."""

from __future__ import annotations

from dataclasses import dataclass

# Base Layer: 0..255 are raw UTF-8 bytes.
BASE_BYTE_LIMIT = 256
MAX_VOCAB_SIZE = 4096

# Typed Structural Atoms (256..4095)
RUST_C_KEYWORDS: tuple[str, ...] = (
    "fn",
    "struct",
    "impl",
    "unsafe",
    "mut",
    "pub",
    "match",
    "return",
    "let",
    "const",
    "volatile",
    "enum",
    "trait",
    "type",
    "where",
    "for",
    "while",
    "loop",
    "if",
    "else",
    "break",
    "continue",
    "static",
    "extern",
    "typedef",
    "sizeof",
    "switch",
    "case",
    "default",
    "inline",
    "register",
    "asm",
    "mod",
    "use",
    "crate",
    "self",
    "Self",
    "as",
    "in",
    "ref",
    "move",
    "async",
    "await",
    "dyn",
    "union",
)

ABI_TYPES: tuple[str, ...] = (
    "u8",
    "u16",
    "u32",
    "u64",
    "u128",
    "usize",
    "i32",
    "i64",
    "f32",
    "f64",
    "bool",
    "i8",
    "i16",
    "i128",
    "isize",
    "void",
    "char",
    "size_t",
    "uint8_t",
    "uint16_t",
    "uint32_t",
    "uint64_t",
    "int32_t",
    "int64_t",
    "uintptr_t",
)

MMIO_REGISTER_PRIMITIVES: tuple[str, ...] = (
    "CR0",
    "CR3",
    "MSR",
    "MMIO",
    "BAR0",
    "0x1000",
    "0x100000",
    "CR2",
    "CR4",
    "EFER",
    "APIC",
    "BAR1",
    "DMA",
    "IRQ",
    "MMU",
    "TLB",
    "PTE",
    "PDE",
    "PML4",
    "RAX",
    "RBX",
    "RCX",
    "RDX",
    "RSP",
    "RBP",
    "RSI",
    "RDI",
    "RIP",
    "RFLAGS",
)

AST_DELIMITERS: tuple[str, ...] = (
    "->",
    "=>",
    "::",
    "==",
    "!=",
    "<=",
    ">=",
    "&&",
    "||",
    "<<",
    ">>",
    "+=",
    "-=",
    "*=",
    "/=",
    "&=",
    "|=",
    "^=",
    "..=",
    "..",
    "/*",
    "*/",
    "//",
)

HANDBOOK_CONTROL_SLOTS: tuple[str, ...] = (
    "<|handbook_lock|>",
    "<|think|>",
    "<|/think|>",
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|organ_call|>",
    "<|organ_ret|>",
    "<|verify|>",
    "<|rollback|>",
)


def _is_word_byte(b: int) -> bool:
    return (
        (48 <= b <= 57)   # 0-9
        or (65 <= b <= 90)  # A-Z
        or (97 <= b <= 122)  # a-z
        or b == 95  # _
    )


def _is_ws_byte(b: int) -> bool:
    return b in (9, 10, 11, 12, 13, 32)


@dataclass(frozen=True)
class _AtomEntry:
    atom_id: int
    text: str
    raw_bytes: bytes
    require_word_boundary: bool


class SomaAtomVocab:
    """Lossless byte-backed structural atom vocabulary (`0..4095`).

    - IDs ``0..255`` encode raw UTF-8 bytes so binary, hex, registers, and
      arbitrary formatting never fragment or fail round-trip decoding.
    - IDs ``256..4095`` encode typed structural atoms: Rust/C keywords, ABI
      types, MMIO/register primitives, AST delimiters, and ``.handbook``
      control slots.
    - ``encode_with_coords`` returns ``(atom_ids, rel_coords)`` where each
      coordinate tuple ``(scope_depth, relative_byte_offset, dependency_hop,
      causal_order)`` is measured relative to its enclosing top-level unit so
      prepending blank lines or swapping independent functions preserves
      identical local coordinates.
    """

    def __init__(self, vocab_size: int = MAX_VOCAB_SIZE) -> None:
        if vocab_size < 384 or vocab_size > MAX_VOCAB_SIZE:
            raise ValueError(
                f"vocab_size must be in [384, {MAX_VOCAB_SIZE}], got {vocab_size}"
            )
        self.vocab_size = vocab_size
        self.atom_to_id: dict[str, int] = {}
        self.id_to_bytes: dict[int, bytes] = {b: bytes([b]) for b in range(BASE_BYTE_LIMIT)}
        self._entries: list[_AtomEntry] = []

        ordered_groups: list[tuple[tuple[str, ...], bool]] = [
            (HANDBOOK_CONTROL_SLOTS, False),
            (AST_DELIMITERS, False),
            (RUST_C_KEYWORDS, True),
            (ABI_TYPES, True),
            (MMIO_REGISTER_PRIMITIVES, True),
        ]

        next_id = BASE_BYTE_LIMIT
        for group, req_boundary in ordered_groups:
            for token in group:
                if token in self.atom_to_id:
                    continue
                if next_id >= vocab_size:
                    raise ValueError(
                        f"vocab_size ({vocab_size}) too small for structural atoms"
                    )
                raw = token.encode("utf-8")
                self.atom_to_id[token] = next_id
                self.id_to_bytes[next_id] = raw
                self._entries.append(
                    _AtomEntry(
                        atom_id=next_id,
                        text=token,
                        raw_bytes=raw,
                        require_word_boundary=req_boundary,
                    )
                )
                next_id += 1

        self.num_defined_atoms = next_id
        # Longest-first matching ensures e.g. `0x100000` beats `0x1000`, `..=` beats `..`.
        self._entries.sort(key=lambda e: len(e.raw_bytes), reverse=True)
        self._by_first_byte: dict[int, list[_AtomEntry]] = {}
        for entry in self._entries:
            self._by_first_byte.setdefault(entry.raw_bytes[0], []).append(entry)

    def _match_atom(self, data: bytes, pos: int) -> _AtomEntry | None:
        candidates = self._by_first_byte.get(data[pos])
        if not candidates:
            return None
        n = len(data)
        for entry in candidates:
            m = len(entry.raw_bytes)
            if pos + m > n:
                continue
            if data[pos : pos + m] != entry.raw_bytes:
                continue
            if entry.require_word_boundary:
                if pos > 0 and _is_word_byte(data[pos - 1]):
                    continue
                if pos + m < n and _is_word_byte(data[pos + m]):
                    continue
            return entry
        return None

    def encode_with_coords(
        self, text: str
    ) -> tuple[list[int], list[tuple[int, int, int, int]]]:
        """Encode ``text`` into ``(atom_ids, rel_coords)``.

        Each coordinate is ``(scope_depth, relative_byte_offset, dependency_hop,
        causal_order)``, anchored locally per top-level unit so blank-line
        padding and independent function reordering leave local coordinates
        invariant.
        """
        data = text.encode("utf-8")
        n = len(data)
        atom_ids: list[int] = []
        rel_coords: list[tuple[int, int, int, int]] = []

        scope_depth = 0
        in_unit = False
        unit_start_byte = 0
        unit_causal_idx = 0
        unit_stmt_idx = 0
        unit_defs: dict[bytes, int] = {}
        expect_rhs_hop = 0

        pos = 0
        while pos < n:
            entry = self._match_atom(data, pos)
            if entry is not None:
                atom_id = entry.atom_id
                token_bytes = entry.raw_bytes
                step = len(token_bytes)
            else:
                atom_id = data[pos]
                token_bytes = data[pos : pos + 1]
                step = 1

            is_ws = all(_is_ws_byte(b) for b in token_bytes)

            if not in_unit:
                if is_ws and scope_depth == 0:
                    atom_ids.append(atom_id)
                    rel_coords.append((0, 0, 0, 0))
                    pos += step
                    continue
                in_unit = True
                unit_start_byte = pos
                unit_causal_idx = 0
                unit_stmt_idx = 0
                unit_defs = {}
                expect_rhs_hop = 0

            # Closing brace reduces scope depth on the brace token itself.
            if token_bytes == b"}":
                scope_depth = max(0, scope_depth - 1)

            rel_byte = pos - unit_start_byte
            causal_order = unit_causal_idx

            if entry is not None and entry.require_word_boundary:
                if token_bytes in unit_defs:
                    dep_hop = max(1, unit_stmt_idx - unit_defs[token_bytes] + expect_rhs_hop)
                else:
                    unit_defs[token_bytes] = unit_stmt_idx
                    dep_hop = expect_rhs_hop
            elif token_bytes in (b"=", b"->", b"=>", b":", b"::"):
                dep_hop = 1
                expect_rhs_hop = 1
            elif is_ws:
                dep_hop = 0
            else:
                dep_hop = expect_rhs_hop

            atom_ids.append(atom_id)
            rel_coords.append((scope_depth, rel_byte, dep_hop, causal_order))

            unit_causal_idx += 1

            if token_bytes == b"{":
                scope_depth += 1
                expect_rhs_hop = 0
            elif token_bytes == b";":
                unit_stmt_idx += 1
                expect_rhs_hop = 0
                if scope_depth == 0:
                    in_unit = False
            elif token_bytes == b"}" and scope_depth == 0:
                in_unit = False
            elif token_bytes == b"\n":
                expect_rhs_hop = 0

            pos += step

        return atom_ids, rel_coords

    def encode(self, text: str) -> list[int]:
        """Encode ``text`` into atom IDs."""
        atom_ids, _ = self.encode_with_coords(text)
        return atom_ids

    def decode(self, atom_ids: list[int]) -> str:
        """Losslessly decode a sequence of atom IDs back into a UTF-8 string."""
        chunks: list[bytes] = []
        for atom_id in atom_ids:
            if not (0 <= atom_id < self.vocab_size):
                raise ValueError(
                    f"atom_id {atom_id} out of range [0, {self.vocab_size - 1}]"
                )
            chunk = self.id_to_bytes.get(atom_id)
            if chunk is not None:
                chunks.append(chunk)
        return b"".join(chunks).decode("utf-8")
