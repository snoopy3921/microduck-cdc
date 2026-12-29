//! Just enough V4L2: one multi-planar capture node read by mmap, and integer controls on a
//! sub-device. Layouts and ioctl numbers are `linux/videodev2.h` on a 64-bit target, checked
//! against the C compiler's `sizeof` (see the tests).

use std::ffi::CString;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::Path;

#[repr(C)]
#[derive(Clone, Copy)]
struct PlanePixFormat {
    sizeimage: u32,
    bytesperline: u32,
    reserved: [u16; 6],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PixFormatMplane {
    width: u32,
    height: u32,
    pixelformat: u32,
    field: u32,
    colorspace: u32,
    plane_fmt: [PlanePixFormat; 8],
    num_planes: u8,
    flags: u8,
    ycbcr_enc: u8,
    quantization: u8,
    xfer_func: u8,
    reserved: [u8; 7],
}

#[repr(C)]
union FormatUnion {
    pix_mp: PixFormatMplane,
    raw: [u8; 200],
    _align: [u64; 25],
}

#[repr(C)]
struct Format {
    kind: u32,
    fmt: FormatUnion,
}

#[repr(C)]
struct RequestBuffers {
    count: u32,
    kind: u32,
    memory: u32,
    capabilities: u32,
    flags: u8,
    reserved: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Timeval {
    sec: i64,
    usec: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Timecode {
    kind: u32,
    flags: u32,
    frames: u8,
    seconds: u8,
    minutes: u8,
    hours: u8,
    userbits: [u8; 4],
}

#[repr(C)]
struct Buffer {
    index: u32,
    kind: u32,
    bytesused: u32,
    flags: u32,
    field: u32,
    timestamp: Timeval,
    timecode: Timecode,
    sequence: u32,
    memory: u32,
    planes: *mut Plane,
    length: u32,
    reserved2: u32,
    request_fd: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Plane {
    bytesused: u32,
    length: u32,
    /// `mem_offset` in the low half on a little-endian target.
    m: u64,
    data_offset: u32,
    reserved: [u32; 11],
}

#[repr(C)]
struct Control {
    id: u32,
    value: i32,
}

const fn ioc(dir: u64, nr: u64, size: usize) -> u64 {
    (dir << 30) | ((size as u64) << 16) | ((b'V' as u64) << 8) | nr
}
const RW: u64 = 3;
const W: u64 = 1;
const VIDIOC_S_FMT: u64 = ioc(RW, 5, size_of::<Format>());
const VIDIOC_REQBUFS: u64 = ioc(RW, 8, size_of::<RequestBuffers>());
const VIDIOC_QUERYBUF: u64 = ioc(RW, 9, size_of::<Buffer>());
const VIDIOC_QBUF: u64 = ioc(RW, 15, size_of::<Buffer>());
const VIDIOC_DQBUF: u64 = ioc(RW, 17, size_of::<Buffer>());
const VIDIOC_STREAMON: u64 = ioc(W, 18, 4);
const VIDIOC_STREAMOFF: u64 = ioc(W, 19, 4);
const VIDIOC_G_CTRL: u64 = ioc(RW, 27, size_of::<Control>());
const VIDIOC_S_CTRL: u64 = ioc(RW, 28, size_of::<Control>());

const BUF_TYPE_CAPTURE_MPLANE: u32 = 9;
const MEMORY_MMAP: u32 = 1;
const FIELD_NONE: u32 = 1;
const FLAG_TIMESTAMP_MASK: u32 = 0xe000;
const FLAG_TIMESTAMP_MONOTONIC: u32 = 0x2000;

pub const fn fourcc(s: &[u8; 4]) -> u32 {
    (s[0] as u32) | ((s[1] as u32) << 8) | ((s[2] as u32) << 16) | ((s[3] as u32) << 24)
}
pub const NV12: u32 = fourcc(b"NV12");

fn xioctl<T>(fd: i32, req: u64, arg: &mut T) -> io::Result<()> {
    loop {
        // SAFETY: `arg` is the struct this request is defined over.
        let rc = unsafe { libc::ioctl(fd, req as _, arg as *mut T) };
        if rc == 0 {
            return Ok(());
        }
        let e = io::Error::last_os_error();
        if e.raw_os_error() != Some(libc::EINTR) {
            return Err(e);
        }
    }
}

fn open(path: &Path) -> io::Result<OwnedFd> {
    let c = CString::new(path.as_os_str().as_encoded_bytes()).map_err(io::Error::other)?;
    // SAFETY: a valid C string; the fd is owned from here.
    let fd = unsafe { libc::open(c.as_ptr(), libc::O_RDWR | libc::O_NONBLOCK | libc::O_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::other(format!("{}: {}", path.display(), io::Error::last_os_error())));
    }
    // SAFETY: just opened, owned by nobody else.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// One picture, copied out of the driver's buffer.
pub struct Frame {
    pub data: Vec<u8>,
    /// When the driver stamped it, CLOCK_MONOTONIC nanoseconds — the clock `Instant` reads.
    pub at_ns: i64,
    pub sequence: u32,
}

/// A capture node streaming into mmapped buffers.
pub struct Capture {
    fd: OwnedFd,
    maps: Vec<(*mut libc::c_void, usize)>,
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub monotonic: bool,
}

// SAFETY: the mappings are only touched through `&mut self`.
unsafe impl Send for Capture {}

impl Capture {
    /// Open `path`, ask for `width`×`height` NV12 in one plane, start streaming.
    pub fn start(path: &Path, width: u32, height: u32, buffers: u32) -> io::Result<Self> {
        let fd = open(path)?;
        let raw = fd.as_raw_fd();
        // SAFETY: an all-zero v4l2_format is a valid start.
        let mut f: Format = unsafe { std::mem::zeroed() };
        f.kind = BUF_TYPE_CAPTURE_MPLANE;
        f.fmt.pix_mp.width = width;
        f.fmt.pix_mp.height = height;
        f.fmt.pix_mp.pixelformat = NV12;
        f.fmt.pix_mp.field = FIELD_NONE;
        f.fmt.pix_mp.num_planes = 1;
        xioctl(raw, VIDIOC_S_FMT, &mut f)?;
        // SAFETY: the driver filled the same variant.
        let pm = unsafe { f.fmt.pix_mp };
        if pm.pixelformat != NV12 || pm.num_planes != 1 {
            return Err(io::Error::other(format!(
                "{}: got format {:#x} in {} planes, NV12 in one wanted",
                path.display(),
                pm.pixelformat,
                pm.num_planes
            )));
        }
        let mut cap = Self {
            fd,
            maps: Vec::new(),
            width: pm.width as usize,
            height: pm.height as usize,
            stride: pm.plane_fmt[0].bytesperline.max(pm.width) as usize,
            monotonic: true,
        };
        let mut req = RequestBuffers { count: buffers, kind: BUF_TYPE_CAPTURE_MPLANE, memory: MEMORY_MMAP, capabilities: 0, flags: 0, reserved: [0; 3] };
        xioctl(raw, VIDIOC_REQBUFS, &mut req)?;
        for index in 0..req.count {
            // SAFETY: zeroed plane and buffer structs are valid query arguments.
            let mut plane: Plane = unsafe { std::mem::zeroed() };
            let mut buf = cap.buffer(index, &mut plane);
            xioctl(raw, VIDIOC_QUERYBUF, &mut buf)?;
            let len = plane.length as usize;
            // SAFETY: mapping what the driver offered at the offset it named.
            let ptr = unsafe {
                libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, raw, (plane.m & 0xffff_ffff) as libc::off_t)
            };
            if ptr == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            cap.maps.push((ptr, len));
            let mut buf = cap.buffer(index, &mut plane);
            xioctl(raw, VIDIOC_QBUF, &mut buf)?;
        }
        let mut kind = BUF_TYPE_CAPTURE_MPLANE as i32;
        xioctl(raw, VIDIOC_STREAMON, &mut kind)?;
        Ok(cap)
    }

    fn buffer(&self, index: u32, plane: &mut Plane) -> Buffer {
        // SAFETY: zero is valid for every field; the plane pointer outlives the ioctl.
        let mut b: Buffer = unsafe { std::mem::zeroed() };
        b.index = index;
        b.kind = BUF_TYPE_CAPTURE_MPLANE;
        b.memory = MEMORY_MMAP;
        b.planes = plane;
        b.length = 1;
        b
    }

    /// The next picture into `into`, waiting at most `timeout_ms`: whether a whole one came.
    pub fn grab(&mut self, timeout_ms: i32, into: &mut Frame) -> io::Result<bool> {
        let raw = self.fd.as_raw_fd();
        let mut pfd = libc::pollfd { fd: raw, events: libc::POLLIN, revents: 0 };
        // SAFETY: one valid pollfd.
        let n = unsafe { libc::poll(&mut pfd, 1, timeout_ms.max(0)) };
        if n < 0 {
            let e = io::Error::last_os_error();
            return if e.raw_os_error() == Some(libc::EINTR) { Ok(false) } else { Err(e) };
        }
        if n == 0 {
            return Ok(false);
        }
        // SAFETY: as in `start`.
        let mut plane: Plane = unsafe { std::mem::zeroed() };
        let mut buf = self.buffer(0, &mut plane);
        match xioctl(raw, VIDIOC_DQBUF, &mut buf) {
            Ok(()) => {}
            Err(e) if e.raw_os_error() == Some(libc::EAGAIN) => return Ok(false),
            Err(e) => return Err(e),
        }
        let (ptr, len) = self.maps[buf.index as usize];
        let used = (plane.bytesused as usize).min(len);
        into.data.clear();
        // SAFETY: the driver handed this buffer back and it is mapped for `len` bytes.
        into.data.extend_from_slice(unsafe { std::slice::from_raw_parts(ptr as *const u8, used) });
        into.at_ns = buf.timestamp.sec * 1_000_000_000 + buf.timestamp.usec * 1000;
        into.sequence = buf.sequence;
        self.monotonic = buf.flags & FLAG_TIMESTAMP_MASK == FLAG_TIMESTAMP_MONOTONIC;
        let index = buf.index;
        let mut again = self.buffer(index, &mut plane);
        xioctl(raw, VIDIOC_QBUF, &mut again)?;
        Ok(used >= self.stride * self.height * 3 / 2)
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        let raw = self.fd.as_raw_fd();
        let mut kind = BUF_TYPE_CAPTURE_MPLANE as i32;
        let _ = xioctl(raw, VIDIOC_STREAMOFF, &mut kind);
        for &(ptr, len) in &self.maps {
            // SAFETY: mapped in `start`, unmapped once.
            unsafe { libc::munmap(ptr, len) };
        }
        let mut req = RequestBuffers { count: 0, kind: BUF_TYPE_CAPTURE_MPLANE, memory: MEMORY_MMAP, capabilities: 0, flags: 0, reserved: [0; 3] };
        let _ = xioctl(raw, VIDIOC_REQBUFS, &mut req);
    }
}

/// CLOCK_MONOTONIC now, nanoseconds.
pub fn monotonic_ns() -> i64 {
    // SAFETY: a valid timespec out-pointer.
    let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec * 1_000_000_000 + ts.tv_nsec
}

/// A sub-device's integer controls: the sensor's exposure and gains.
pub struct Controls {
    fd: OwnedFd,
}

impl Controls {
    pub fn open(path: &Path) -> io::Result<Self> {
        Ok(Self { fd: open(path)? })
    }

    pub fn get(&self, id: u32) -> io::Result<i32> {
        let mut c = Control { id, value: 0 };
        xioctl(self.fd.as_raw_fd(), VIDIOC_G_CTRL, &mut c)?;
        Ok(c.value)
    }

    pub fn set(&self, id: u32, value: i32) -> io::Result<()> {
        let mut c = Control { id, value };
        xioctl(self.fd.as_raw_fd(), VIDIOC_S_CTRL, &mut c)
    }
}

/// The first `/dev/v4l-subdev*` whose name contains `needle`.
pub fn find_subdev(needle: &str) -> Option<std::path::PathBuf> {
    let mut names: Vec<_> = std::fs::read_dir("/sys/class/video4linux").ok()?.flatten().map(|e| e.file_name()).collect();
    names.sort();
    names.into_iter().find_map(|n| {
        let n = n.to_string_lossy().into_owned();
        let name = std::fs::read_to_string(format!("/sys/class/video4linux/{n}/name")).ok()?;
        (n.starts_with("v4l-subdev") && name.contains(needle)).then(|| std::path::PathBuf::from(format!("/dev/{n}")))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_and_requests_are_the_headers() {
        // linux/videodev2.h on a 64-bit target, measured with the C compiler.
        assert_eq!(size_of::<Format>(), 208);
        assert_eq!(size_of::<PixFormatMplane>(), 192);
        assert_eq!(size_of::<RequestBuffers>(), 20);
        assert_eq!(size_of::<Buffer>(), 88);
        assert_eq!(std::mem::offset_of!(Buffer, planes), 64);
        assert_eq!(std::mem::offset_of!(Buffer, length), 72);
        assert_eq!(size_of::<Plane>(), 64);
        assert_eq!(std::mem::offset_of!(Plane, m), 8);
        assert_eq!(
            [VIDIOC_S_FMT, VIDIOC_REQBUFS, VIDIOC_QUERYBUF, VIDIOC_QBUF, VIDIOC_DQBUF, VIDIOC_STREAMON, VIDIOC_STREAMOFF, VIDIOC_S_CTRL, VIDIOC_G_CTRL],
            [0xc0d05605, 0xc0145608, 0xc0585609, 0xc058560f, 0xc0585611, 0x40045612, 0x40045613, 0xc008561c, 0xc008561b]
        );
    }
}
