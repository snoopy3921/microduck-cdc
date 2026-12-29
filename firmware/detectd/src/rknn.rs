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
const TENSOR_INT8: c_int = 2;
const TENSOR_UINT8: c_int = 3;
const QNT_AFFINE: c_int = 2;
const TENSOR_NCHW: c_int = 0;
const TENSOR_NHWC: c_int = 1;

type InitFn = unsafe extern "C" fn(*mut Context, *mut c_void, u32, u32, *mut c_void) -> c_int;
type DestroyFn = unsafe extern "C" fn(Context) -> c_int;
type QueryFn = unsafe extern "C" fn(Context, c_int, *mut c_void, u32) -> c_int;
type InputsSetFn = unsafe extern "C" fn(Context, u32, *mut Input) -> c_int;
type RunFn = unsafe extern "C" fn(Context, *mut c_void) -> c_int;
type OutputsGetFn = unsafe extern "C" fn(Context, u32, *mut Output, *mut c_void) -> c_int;
type OutputsReleaseFn = unsafe extern "C" fn(Context, u32, *mut Output) -> c_int;

/// One loaded model with one input (`side`×`side` RGB) and any number of outputs.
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
    /// Each output's shape after the batch, as the runtime reports it (NCHW for a feature map).
    pub out_shapes: Vec<Vec<usize>>,
    /// Each output's affine INT8 quantisation `(zero point, scale)`, or `None` for one that is
    /// not affine INT8 — those are read as floats.
    pub out_quant: Vec<Option<(i32, f32)>>,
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
        if rc != 0 || io[0] != 1 || io[1] == 0 {
            // SAFETY: ctx came from rknn_init.
            unsafe { destroy(ctx) };
            return Err(format!("{}: {} inputs and {} outputs, one input wanted (rc {rc})", path.display(), io[0], io[1]));
        }
        let attr = |cmd: c_int, index: u32| -> Result<TensorAttr, String> {
            // SAFETY: an all-zero rknn_tensor_attr is a valid query argument.
            let mut a: TensorAttr = unsafe { std::mem::zeroed() };
            a.index = index;
            // SAFETY: the size is the struct's own.
            let rc = unsafe { query(ctx, cmd, (&mut a as *mut TensorAttr).cast(), size_of::<TensorAttr>() as u32) };
            if rc != 0 { Err(format!("rknn_query {cmd}: {rc}")) } else { Ok(a) }
        };
        let outputs: Result<Vec<TensorAttr>, String> = (0..io[1]).map(|i| attr(QUERY_OUTPUT_ATTR, i)).collect();
        let (input, outputs) = match (attr(QUERY_INPUT_ATTR, 0), outputs) {
            (Ok(i), Ok(o)) => (i, o),
            (Err(e), _) | (_, Err(e)) => {
                // SAFETY: ctx came from rknn_init.
                unsafe { destroy(ctx) };
                return Err(e);
            }
        };
        let side = if input.fmt == TENSOR_NCHW { input.dims[2] } else { input.dims[1] } as usize;
        let out_shapes: Vec<Vec<usize>> =
            outputs.iter().map(|o| o.dims[1..o.n_dims as usize].iter().map(|&d| d as usize).collect()).collect();
        let out_quant: Vec<Option<(i32, f32)>> = outputs
            .iter()
            .map(|o| (o.kind == TENSOR_INT8 && o.qnt_type == QNT_AFFINE).then_some((o.zp, o.scale)))
            .collect();
        tracing::info!(
            model = %path.display(),
            input = ?&input.dims[..input.n_dims as usize],
            input_fmt = input.fmt,
            outputs = ?out_shapes,
            "model loaded on the NPU"
        );
        Ok(Self { ctx, destroy, query, inputs_set, run, outputs_get, outputs_release, side, out_shapes, out_quant, _lib: lib })
    }

    /// One inference: `rgb` is `side`×`side`×3, NHWC. Every output as floats, NCHW.
    pub fn infer(&mut self, rgb: &mut [u8]) -> Result<Vec<Vec<f32>>, String> {
        self.infer_as(rgb, true, |b, n| {
            // SAFETY: want_float makes each buffer `n` bytes of f32.
            unsafe { std::slice::from_raw_parts(b as *const f32, n / 4) }.to_vec()
        })
    }

    /// One inference with every output as the model's own INT8, NCHW: no conversion in the
    /// runtime. For models whose outputs are all affine INT8 ([`Model::out_quant`]).
    pub fn infer_int8(&mut self, rgb: &mut [u8]) -> Result<Vec<Vec<i8>>, String> {
        self.infer_as(rgb, false, |b, n| {
            // SAFETY: without want_float each buffer is `n` bytes of the output's own type, int8.
            unsafe { std::slice::from_raw_parts(b as *const i8, n) }.to_vec()
        })
    }

    fn infer_as<T>(&mut self, rgb: &mut [u8], want_float: bool, copy: impl Fn(*mut c_void, usize) -> Vec<T>) -> Result<Vec<Vec<T>>, String> {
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
        let n = self.out_shapes.len();
        let mut outs: Vec<Output> = (0..n)
            .map(|i| Output { want_float: want_float as u8, is_prealloc: 0, index: i as u32, buf: std::ptr::null_mut(), size: 0 })
            .collect();
        // SAFETY: as above; the runtime owns each `buf` until released.
        let rc = unsafe { (self.outputs_get)(self.ctx, n as u32, outs.as_mut_ptr(), std::ptr::null_mut()) };
        if rc != 0 || outs.iter().any(|o| o.buf.is_null()) {
            return Err(format!("rknn_outputs_get: {rc}"));
        }
        let floats = outs.iter().map(|o| copy(o.buf, o.size as usize)).collect();
        // SAFETY: released once, after the copies.
        unsafe { (self.outputs_release)(self.ctx, n as u32, outs.as_mut_ptr()) };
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
