//! Rockchip's NPU runtime, dlopened: the handful of calls one model needs.
//!
//! Struct layouts are `rknn_api.h` of rknn-toolkit2 v2.3.2, the runtime the duck carries
//! (`[workspace.metadata.rknpu]`), for a 64-bit target where `rknn_context` is a `uint64_t`.

use std::ffi::{c_int, c_void};
use std::path::Path;

type Context = u64;

#[repr(C)]
#[derive(Clone, Copy)]
struct TensorAttr {
    index: u32,
    n_dims: u32,
    dims: [u32; 16],
    name: [u8; 256],
    n_elems: u32,
    size: u32,
    fmt: c_int,
    kind: c_int,
    qnt_type: c_int,
    fl: i8,
    zp: i32,
    scale: f32,
    w_stride: u32,
    size_with_stride: u32,
    pass_through: u8,
    h_stride: u32,
}

#[repr(C)]
struct Input {
    index: u32,
    buf: *mut c_void,
    size: u32,
    pass_through: u8,
    kind: c_int,
    fmt: c_int,
}

#[repr(C)]
struct Output {
    want_float: u8,
    is_prealloc: u8,
    index: u32,
    buf: *mut c_void,
    size: u32,
}

const QUERY_IN_OUT_NUM: c_int = 0;
const QUERY_INPUT_ATTR: c_int = 1;
const QUERY_OUTPUT_ATTR: c_int = 2;
const TENSOR_UINT8: c_int = 3;
const TENSOR_NCHW: c_int = 0;
const TENSOR_NHWC: c_int = 1;

type InitFn = unsafe extern "C" fn(*mut Context, *mut c_void, u32, u32, *mut c_void) -> c_int;
type DestroyFn = unsafe extern "C" fn(Context) -> c_int;
type QueryFn = unsafe extern "C" fn(Context, c_int, *mut c_void, u32) -> c_int;
type InputsSetFn = unsafe extern "C" fn(Context, u32, *mut Input) -> c_int;
type RunFn = unsafe extern "C" fn(Context, *mut c_void) -> c_int;
type OutputsGetFn = unsafe extern "C" fn(Context, u32, *mut Output, *mut c_void) -> c_int;
type OutputsReleaseFn = unsafe extern "C" fn(Context, u32, *mut Output) -> c_int;

/// One loaded model with one input (`side`×`side` RGB) and one output.
pub struct Model {
    ctx: Context,
    destroy: DestroyFn,
    query: QueryFn,
    inputs_set: InputsSetFn,
    run: RunFn,
    outputs_get: OutputsGetFn,
    outputs_release: OutputsReleaseFn,
    /// The input's side, pixels.
    pub side: usize,
    /// The output's shape after the batch: `[channels, anchors]`.
    pub out_shape: [usize; 2],
    _lib: libloading::Library,
}

impl Model {
    pub fn load(path: &Path) -> Result<Self, String> {
        let mut blob = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        // SAFETY: loading Rockchip's runtime runs its initialisers, which is what it is for.
        let lib = unsafe { libloading::Library::new("librknnrt.so") }
            .map_err(|e| format!("librknnrt.so: {e}"))?;
        macro_rules! sym {
            ($name:literal, $ty:ty) => {
                // SAFETY: the signature is rknn_api.h's.
                *unsafe { lib.get::<$ty>($name) }.map_err(|e| format!("{}: {e}", stringify!($name)))?
            };
        }
        let init: InitFn = sym!(b"rknn_init\0", InitFn);
        let destroy: DestroyFn = sym!(b"rknn_destroy\0", DestroyFn);
        let query: QueryFn = sym!(b"rknn_query\0", QueryFn);
        let inputs_set: InputsSetFn = sym!(b"rknn_inputs_set\0", InputsSetFn);
        let run: RunFn = sym!(b"rknn_run\0", RunFn);
        let outputs_get: OutputsGetFn = sym!(b"rknn_outputs_get\0", OutputsGetFn);
        let outputs_release: OutputsReleaseFn = sym!(b"rknn_outputs_release\0", OutputsReleaseFn);

        let mut ctx: Context = 0;
        // SAFETY: the blob outlives the call; the runtime copies what it keeps.
        let flags = if std::env::var_os("DETECTD_PERF").is_some() { 8 } else { 0 };
        let rc = unsafe { init(&mut ctx, blob.as_mut_ptr().cast(), blob.len() as u32, flags, std::ptr::null_mut()) };
        if rc != 0 {
            return Err(format!("rknn_init {}: {rc}", path.display()));
        }
        let mut io = [0u32; 2];
        // SAFETY: rknn_input_output_num is two u32s.
        let rc = unsafe { query(ctx, QUERY_IN_OUT_NUM, io.as_mut_ptr().cast(), 8) };
        if rc != 0 || io != [1, 1] {
            // SAFETY: ctx came from rknn_init.
            unsafe { destroy(ctx) };
            return Err(format!("{}: {} inputs and {} outputs, one of each wanted (rc {rc})", path.display(), io[0], io[1]));
        }
        let attr = |cmd: c_int| -> Result<TensorAttr, String> {
            // SAFETY: an all-zero rknn_tensor_attr is a valid query argument.
            let mut a: TensorAttr = unsafe { std::mem::zeroed() };
            // SAFETY: the size is the struct's own.
            let rc = unsafe { query(ctx, cmd, (&mut a as *mut TensorAttr).cast(), size_of::<TensorAttr>() as u32) };
            if rc != 0 { Err(format!("rknn_query {cmd}: {rc}")) } else { Ok(a) }
        };
        let (input, output) = match (attr(QUERY_INPUT_ATTR), attr(QUERY_OUTPUT_ATTR)) {
            (Ok(i), Ok(o)) => (i, o),
            (Err(e), _) | (_, Err(e)) => {
                // SAFETY: ctx came from rknn_init.
                unsafe { destroy(ctx) };
                return Err(e);
            }
        };
        let side = if input.fmt == TENSOR_NCHW { input.dims[2] } else { input.dims[1] } as usize;
        let out_shape = [output.dims[1] as usize, output.dims[2] as usize];
        tracing::info!(
            model = %path.display(),
            input = ?&input.dims[..input.n_dims as usize],
            input_fmt = input.fmt,
            output = ?&output.dims[..output.n_dims as usize],
            "model loaded on the NPU"
        );
        Ok(Self { ctx, destroy, query, inputs_set, run, outputs_get, outputs_release, side, out_shape, _lib: lib })
    }

    /// One inference: `rgb` is `side`×`side`×3, NHWC. The output as floats, channel-major.
    pub fn infer(&mut self, rgb: &mut [u8]) -> Result<Vec<f32>, String> {
        let t0 = std::time::Instant::now();
        let mut input = Input {
            index: 0,
            buf: rgb.as_mut_ptr().cast(),
            size: rgb.len() as u32,
            pass_through: 0,
            kind: TENSOR_UINT8,
            fmt: TENSOR_NHWC,
        };
        // SAFETY: the buffer is live for the call; ctx came from rknn_init.
        let rc = unsafe { (self.inputs_set)(self.ctx, 1, &mut input) };
        if rc != 0 {
            return Err(format!("rknn_inputs_set: {rc}"));
        }
        let t1 = std::time::Instant::now();
        // SAFETY: as above.
        let rc = unsafe { (self.run)(self.ctx, std::ptr::null_mut()) };
        if rc != 0 {
            return Err(format!("rknn_run: {rc}"));
        }
        let t2 = std::time::Instant::now();
        let mut out = Output { want_float: 1, is_prealloc: 0, index: 0, buf: std::ptr::null_mut(), size: 0 };
        // SAFETY: as above; the runtime owns `out.buf` until released.
        let rc = unsafe { (self.outputs_get)(self.ctx, 1, &mut out, std::ptr::null_mut()) };
        if rc != 0 || out.buf.is_null() {
            return Err(format!("rknn_outputs_get: {rc}"));
        }
        // SAFETY: want_float makes it `size` bytes of f32.
        let floats = unsafe { std::slice::from_raw_parts(out.buf as *const f32, out.size as usize / 4) }.to_vec();
        // SAFETY: released once, after the copy.
        unsafe { (self.outputs_release)(self.ctx, 1, &mut out) };
        let t3 = std::time::Instant::now();
        tracing::debug!(set_ms = (t1 - t0).as_secs_f64() * 1e3, run_ms = (t2 - t1).as_secs_f64() * 1e3, get_ms = (t3 - t2).as_secs_f64() * 1e3, "infer");
        Ok(floats)
    }
}

impl Model {
    /// The runtime's per-layer timing of the last run, with `DETECTD_PERF` set at load.
    pub fn perf_detail(&self) -> String {
        #[repr(C)]
        struct Detail {
            data: *const std::ffi::c_char,
            len: u64,
        }
        let mut d = Detail { data: std::ptr::null(), len: 0 };
        // SAFETY: rknn_perf_detail is a pointer and a length; the runtime owns the text.
        let rc = unsafe { (self.query)(self.ctx, 3, (&mut d as *mut Detail).cast(), size_of::<Detail>() as u32) };
        if rc != 0 || d.data.is_null() {
            return format!("no perf detail (rc {rc})");
        }
        // SAFETY: a NUL-terminated string the runtime keeps.
        unsafe { std::ffi::CStr::from_ptr(d.data) }.to_string_lossy().into_owned()
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: ctx came from rknn_init and is destroyed once.
        unsafe { (self.destroy)(self.ctx) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_are_the_headers() {
        // rknn_api.h on aarch64, measured with the C compiler's sizeof.
        assert_eq!(size_of::<TensorAttr>(), 376);
        assert_eq!(size_of::<Input>(), 32);
        assert_eq!(size_of::<Output>(), 24);
    }
}
