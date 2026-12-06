#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(clippy::all)]

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

// Linux test shim (not upstream): mlx-c defines half types only on aarch64.
#[cfg(not(target_arch = "aarch64"))]
mod half_shim {
    use super::mlx_array;
    use std::os::raw::c_int;
    #[repr(transparent)] #[derive(Debug, Default, Copy, Clone)] pub struct float16_t(pub u16);
    pub type bfloat16_t = u16;
    #[no_mangle] pub unsafe extern "C" fn mlx_array_item_float16(_r: *mut float16_t, _a: mlx_array) -> c_int { 1 }
    #[no_mangle] pub unsafe extern "C" fn mlx_array_item_bfloat16(_r: *mut bfloat16_t, _a: mlx_array) -> c_int { 1 }
    #[no_mangle] pub unsafe extern "C" fn mlx_array_data_float16(_a: mlx_array) -> *const float16_t { std::ptr::null() }
    #[no_mangle] pub unsafe extern "C" fn mlx_array_data_bfloat16(_a: mlx_array) -> *const bfloat16_t { std::ptr::null() }
}
#[cfg(not(target_arch = "aarch64"))]
pub use half_shim::*;
#[cfg(target_os = "linux")]
#[no_mangle]
pub extern "C" fn mach_approximate_time() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0)
}
