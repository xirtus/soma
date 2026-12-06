//! MLX affine quantization in pure Rust: bit-identical `mx.quantize` / `mx.dequantize`, the
//! mixed-bit `quantize_mixed` transform, `plan_bits` sensitivity and allocation, and
//! safetensors I/O in the layout `mlx_lm` (and Zebra) load.

pub mod affine;
pub mod io;
pub mod mixed;
#[cfg(feature = "mlx")]
pub mod mlxk;
pub mod plan;

/// Quantization params of one layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Params {
    pub bits: u32,
    pub group_size: usize,
}

impl From<crate::recipe::QuantParams> for Params {
    fn from(p: crate::recipe::QuantParams) -> Params {
        Params { bits: p.bits, group_size: p.group_size as usize }
    }
}
