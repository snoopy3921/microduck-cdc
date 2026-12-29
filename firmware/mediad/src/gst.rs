//! Just enough GStreamer, loaded at run time: a pipeline from a launch line, its bus, element
//! properties set from strings, signal handlers, and an appsink's samples.
//!
//! dlopened rather than linked so the crate cross-builds like the rest (no target pkg-config, no
//! GStreamer at build time) and runs against whatever 1.2x the duck has, as `detectd` does with
//! the NPU runtime. Layouts are GStreamer 1.x's public structs on a 64-bit target.

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr;

use libloading::Library;

pub type Obj = *mut c_void;

#[repr(C)]
struct GError {
    domain: u32,
    code: c_int,
    message: *const c_char,
}

/// `GstMapInfo`: memory, flags, data, size, maxsize, user_data[4], _gst_reserved[4].
#[repr(C)]
pub struct MapInfo {
    memory: *mut c_void,
    flags: c_uint,
    pub data: *const u8,
    pub size: usize,
    maxsize: usize,
    user_data: [*mut c_void; 4],
    reserved: [*mut c_void; 4],
}

const GST_STATE_NULL: c_int = 1;
const GST_STATE_PLAYING: c_int = 4;
const GST_STATE_CHANGE_FAILURE: c_int = 0;
const GST_MESSAGE_EOS: c_uint = 1 << 0;
const GST_MESSAGE_ERROR: c_uint = 1 << 1;
const GST_MAP_READ: c_uint = 1;

/// The functions used, resolved once. The libraries stay loaded for the process's life.
pub struct Gst {
    _libs: Vec<Library>,
    gst_init: unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char),
    parse_launch: unsafe extern "C" fn(*const c_char, *mut *mut GError) -> Obj,
    bin_get_by_name: unsafe extern "C" fn(Obj, *const c_char) -> Obj,
    element_set_state: unsafe extern "C" fn(Obj, c_int) -> c_int,
    element_get_bus: unsafe extern "C" fn(Obj) -> Obj,
    bus_timed_pop_filtered: unsafe extern "C" fn(Obj, u64, c_uint) -> Obj,
    message_parse_error: unsafe extern "C" fn(Obj, *mut *mut GError, *mut *mut c_char),
    mini_object_unref: unsafe extern "C" fn(Obj),
    object_unref: unsafe extern "C" fn(Obj),
    util_set_object_arg: unsafe extern "C" fn(Obj, *const c_char, *const c_char),
    app_sink_try_pull_sample: unsafe extern "C" fn(Obj, u64) -> Obj,
    sample_get_buffer: unsafe extern "C" fn(Obj) -> Obj,
    buffer_map: unsafe extern "C" fn(Obj, *mut MapInfo, c_uint) -> c_int,
    buffer_unmap: unsafe extern "C" fn(Obj, *mut MapInfo),
    g_signal_connect_data: unsafe extern "C" fn(Obj, *const c_char, *const c_void, *mut c_void, *const c_void, c_uint) -> u64,
    g_object_get: unsafe extern "C" fn(Obj, *const c_char, ...),
    g_object_set: unsafe extern "C" fn(Obj, *const c_char, ...),
    g_object_class_find_property: unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void,
    g_object_unref: unsafe extern "C" fn(Obj),
    g_error_free: unsafe extern "C" fn(*mut GError),
    g_free: unsafe extern "C" fn(*mut c_void),
}

// SAFETY: plain function pointers into thread-safe libraries.
unsafe impl Send for Gst {}
unsafe impl Sync for Gst {}

fn cstr(s: &str) -> CString {
    CString::new(s).expect("no NUL in names this program writes")
}

impl Gst {
    /// Load GStreamer, GObject and gstapp, and `gst_init`.
    pub fn load() -> Result<Self, String> {
        // SAFETY: well-known system libraries, whose initialisers are safe to run.
        let open = |n: &str| unsafe { Library::new(n) }.map_err(|e| format!("{n}: {e}"));
        let gst = open("libgstreamer-1.0.so.0")?;
        let gobject = open("libgobject-2.0.so.0")?;
        let glib = open("libglib-2.0.so.0")?;
        let app = open("libgstapp-1.0.so.0")?;
        macro_rules! sym {
            ($lib:expr, $name:literal) => {
                // SAFETY: the declared type is the C prototype of this symbol.
                *unsafe { $lib.get(concat!($name, "\0").as_bytes()) }.map_err(|e| format!("{}: {e}", $name))?
            };
        }
        let g = Gst {
            gst_init: sym!(gst, "gst_init"),
            parse_launch: sym!(gst, "gst_parse_launch"),
            bin_get_by_name: sym!(gst, "gst_bin_get_by_name"),
            element_set_state: sym!(gst, "gst_element_set_state"),
            element_get_bus: sym!(gst, "gst_element_get_bus"),
            bus_timed_pop_filtered: sym!(gst, "gst_bus_timed_pop_filtered"),
            message_parse_error: sym!(gst, "gst_message_parse_error"),
            mini_object_unref: sym!(gst, "gst_mini_object_unref"),
            object_unref: sym!(gst, "gst_object_unref"),
            util_set_object_arg: sym!(gst, "gst_util_set_object_arg"),
            sample_get_buffer: sym!(gst, "gst_sample_get_buffer"),
            buffer_map: sym!(gst, "gst_buffer_map"),
            buffer_unmap: sym!(gst, "gst_buffer_unmap"),
            app_sink_try_pull_sample: sym!(app, "gst_app_sink_try_pull_sample"),
            g_signal_connect_data: sym!(gobject, "g_signal_connect_data"),
            g_object_get: sym!(gobject, "g_object_get"),
            g_object_set: sym!(gobject, "g_object_set"),
            g_object_class_find_property: sym!(gobject, "g_object_class_find_property"),
            g_object_unref: sym!(gobject, "g_object_unref"),
            g_error_free: sym!(glib, "g_error_free"),
            g_free: sym!(glib, "g_free"),
            _libs: vec![gst, gobject, glib, app],
        };
        // SAFETY: NULL argc/argv is allowed.
        unsafe { (g.gst_init)(ptr::null_mut(), ptr::null_mut()) };
        Ok(g)
    }

    fn take_error(&self, err: *mut GError) -> String {
        if err.is_null() {
            return "unknown error".into();
        }
        // SAFETY: a GError GStreamer handed us; freed once here.
        unsafe {
            let m = CStr::from_ptr((*err).message).to_string_lossy().into_owned();
            (self.g_error_free)(err);
            m
        }
    }

    /// A pipeline from a launch line, not yet started.
    pub fn parse_launch(&self, line: &str) -> Result<Obj, String> {
        let mut err = ptr::null_mut();
        // SAFETY: a NUL-terminated line and an error out-pointer.
        let p = unsafe { (self.parse_launch)(cstr(line).as_ptr(), &mut err) };
        if p.is_null() {
            return Err(self.take_error(err));
        }
        if !err.is_null() {
            // A recoverable warning (an unknown property, say): the pipeline exists but says so.
            return Err(self.take_error(err));
        }
        Ok(p)
    }

    /// The named element of a bin, with a reference the caller keeps for the process's life.
    pub fn by_name(&self, bin: Obj, name: &str) -> Result<Obj, String> {
        // SAFETY: a live bin and a NUL-terminated name.
        let e = unsafe { (self.bin_get_by_name)(bin, cstr(name).as_ptr()) };
        if e.is_null() { Err(format!("no element named {name}")) } else { Ok(e) }
    }

    pub fn play(&self, pipeline: Obj) -> Result<(), String> {
        // SAFETY: a live element.
        let r = unsafe { (self.element_set_state)(pipeline, GST_STATE_PLAYING) };
        if r == GST_STATE_CHANGE_FAILURE { Err("the pipeline would not start".into()) } else { Ok(()) }
    }

    pub fn stop(&self, pipeline: Obj) {
        // SAFETY: a live element.
        unsafe { (self.element_set_state)(pipeline, GST_STATE_NULL) };
    }

    /// Wait on the pipeline's bus until an error or the end of stream, and say which.
    pub fn wait_end(&self, pipeline: Obj) -> String {
        // SAFETY: a live element; the bus and each message are unreffed after use.
        unsafe {
            let bus = (self.element_get_bus)(pipeline);
            loop {
                let msg = (self.bus_timed_pop_filtered)(bus, u64::MAX, GST_MESSAGE_ERROR | GST_MESSAGE_EOS);
                if msg.is_null() {
                    continue;
                }
                // GstMessage: a 64-byte GstMiniObject, then the type.
                let kind = *(msg as *const u8).add(64).cast::<c_uint>();
                let text = if kind == GST_MESSAGE_ERROR {
                    let (mut err, mut debug) = (ptr::null_mut(), ptr::null_mut());
                    (self.message_parse_error)(msg, &mut err, &mut debug);
                    let mut t = self.take_error(err);
                    if !debug.is_null() {
                        t = format!("{t} ({})", CStr::from_ptr(debug).to_string_lossy());
                        (self.g_free)(debug.cast());
                    }
                    t
                } else {
                    "end of stream".into()
                };
                (self.mini_object_unref)(msg);
                (self.object_unref)(bus);
                return text;
            }
        }
    }

    /// `gst_util_set_object_arg`: a property from its string form, enums by nick.
    pub fn set_arg(&self, obj: Obj, name: &str, value: &str) {
        // SAFETY: a live GObject and NUL-terminated strings.
        unsafe { (self.util_set_object_arg)(obj, cstr(name).as_ptr(), cstr(value).as_ptr()) };
    }

    /// Whether a GObject's class has this property.
    pub fn has_property(&self, obj: Obj, name: &str) -> bool {
        // SAFETY: a GTypeInstance starts with its class pointer.
        unsafe { !(self.g_object_class_find_property)(*(obj as *const *mut c_void), cstr(name).as_ptr()).is_null() }
    }

    /// An object-valued property, with a reference the caller must give back with [`Gst::unref`].
    pub fn get_object(&self, obj: Obj, name: &str) -> Option<Obj> {
        if !self.has_property(obj, name) {
            return None;
        }
        let mut out: Obj = ptr::null_mut();
        // SAFETY: an object-typed property read into a pointer, NULL-terminated varargs.
        unsafe { (self.g_object_get)(obj, cstr(name).as_ptr(), &mut out as *mut Obj, ptr::null::<c_char>()) };
        (!out.is_null()).then_some(out)
    }

    /// A boolean property.
    pub fn set_bool(&self, obj: Obj, name: &str, value: bool) {
        // SAFETY: a gboolean property, NULL-terminated varargs.
        unsafe { (self.g_object_set)(obj, cstr(name).as_ptr(), value as c_int, ptr::null::<c_char>()) };
    }

    pub fn unref(&self, obj: Obj) {
        // SAFETY: a reference this program holds.
        unsafe { (self.g_object_unref)(obj) };
    }

    /// Connect a C callback to a signal. `data` must outlive the connection (here: the process).
    ///
    /// # Safety
    /// `callback` must be an `extern "C"` function with the signal's exact signature.
    pub unsafe fn connect(&self, obj: Obj, signal: &str, callback: *const c_void, data: *mut c_void) -> Result<(), String> {
        // SAFETY: per the caller; no destroy notify, default flags.
        let id = unsafe { (self.g_signal_connect_data)(obj, cstr(signal).as_ptr(), callback, data, ptr::null(), 0) };
        if id == 0 { Err(format!("no signal {signal}")) } else { Ok(()) }
    }

    /// The next sample of an appsink, mapped, given to `f`; `None` on a timeout or at the end.
    pub fn pull<R>(&self, appsink: Obj, timeout_ns: u64, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        // SAFETY: the sample holds the buffer; mapped for reading, unmapped and unreffed after.
        unsafe {
            let sample = (self.app_sink_try_pull_sample)(appsink, timeout_ns);
            if sample.is_null() {
                return None;
            }
            let buffer = (self.sample_get_buffer)(sample);
            let mut info: MapInfo = std::mem::zeroed();
            let out = if !buffer.is_null() && (self.buffer_map)(buffer, &mut info, GST_MAP_READ) != 0 {
                let r = f(std::slice::from_raw_parts(info.data, info.size));
                (self.buffer_unmap)(buffer, &mut info);
                Some(r)
            } else {
                None
            };
            (self.mini_object_unref)(sample);
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_map_info_is_gstreamers() {
        // gst/gstmemory.h on a 64-bit target.
        assert_eq!(size_of::<MapInfo>(), 104);
        assert_eq!(std::mem::offset_of!(MapInfo, data), 16);
        assert_eq!(std::mem::offset_of!(MapInfo, size), 24);
    }
}
