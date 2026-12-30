//! One look, without hardware: the ISP's small NV12 picture into the model's square input, and
//! the model's answer back into the boxes and rays `mediad` would have sent.
//!
//! The picture arrives as the sensor sees it (landscape) and the camera is mounted turned a
//! quarter, so the upright picture is it turned **clockwise**: upright `(u, v)` is raw
//! `(x = v, y = raw_h - 1 - u)`. That, the IMX219 calibration and the ray convention were checked
//! against `mediad`'s own answers on the duck: the same box gave the same rays to 1e-5.

use robotd_params::CameraIntrinsics;

/// The grey YOLO letterboxes with.
pub const PAD: u8 = 114;

/// How a raw picture sits in the model's square input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Letterbox {
    /// The raw (sensor-way-up) picture, pixels.
    pub raw_w: usize,
    pub raw_h: usize,
    /// The model's input side, pixels.
    pub side: usize,
    /// Input pixels per upright pixel.
    pub scale: f64,
    /// Where the upright picture starts in the input.
    pub pad_x: f64,
    pub pad_y: f64,
}

impl Letterbox {
    pub fn new(raw_w: usize, raw_h: usize, side: usize) -> Self {
        // Upright is raw turned a quarter: its width is the raw height.
        let (up_w, up_h) = (raw_h as f64, raw_w as f64);
        let scale = side as f64 / up_w.max(up_h);
        Self {
            raw_w,
            raw_h,
            side,
            scale,
            pad_x: ((side as f64 - up_w * scale) / 2.0).floor(),
            pad_y: ((side as f64 - up_h * scale) / 2.0).floor(),
        }
    }
}

/// NV12 (one plane, `stride` bytes a row, chroma after the luma) into RGB NHWC, turned upright
/// and letterboxed. Nearest neighbour: at the size the ISP is asked for there is no scaling.
pub fn to_input(nv12: &[u8], stride: usize, lb: &Letterbox, out: &mut [u8]) {
    let side = lb.side;
    let uv_base = stride * lb.raw_h;
    // Where each input row and column lands in the raw picture, worked out once.
    let raw_x: Vec<Option<usize>> = (0..side)
        .map(|iy| {
            let v = ((iy as f64 - lb.pad_y + 0.5) / lb.scale).floor();
            (v >= 0.0 && v < lb.raw_w as f64).then_some(v as usize)
        })
        .collect();
    let raw_y: Vec<Option<usize>> = (0..side)
        .map(|ix| {
            let u = ((ix as f64 - lb.pad_x + 0.5) / lb.scale).floor();
            // Upright (u, v) → raw (x = v, y = raw_h - 1 - u).
            (u >= 0.0 && u < lb.raw_h as f64).then(|| lb.raw_h - 1 - u as usize)
        })
        .collect();
    for (iy, x) in raw_x.iter().enumerate() {
        let row = &mut out[iy * side * 3..(iy + 1) * side * 3];
        let Some(x) = *x else {
            row.fill(PAD);
            continue;
        };
        for (px, y) in row.chunks_exact_mut(3).zip(&raw_y) {
            let Some(y) = *y else {
                px.fill(PAD);
                continue;
            };
            let luma = nv12[y * stride + x] as i32;
            let c = uv_base + (y / 2) * stride + (x & !1);
            let (cb, cr) = (nv12[c] as i32 - 128, nv12[c + 1] as i32 - 128);
            // BT.601 full range: the ISP labels its output JPEG colorspace.
            px[0] = (luma + ((91881 * cr) >> 16)).clamp(0, 255) as u8;
            px[1] = (luma - ((22554 * cb + 46802 * cr) >> 16)).clamp(0, 255) as u8;
            px[2] = (luma + ((116130 * cb) >> 16)).clamp(0, 255) as u8;
        }
    }
}

/// A box of the model's input, stretched to `w`×`h` RGB (bilinear): what the re-ID model looks at.
/// `None` for one too small to tell anybody by.
pub fn crop(input: &[u8], side: usize, b: &[f64; 4], w: usize, h: usize) -> Option<Vec<u8>> {
    let max = side as f64;
    let [x0, y0, x1, y1] = b.map(|v| v.clamp(0.0, max));
    let (bw, bh) = (x1 - x0, y1 - y0);
    if bw < 16.0 || bh < 40.0 {
        return None;
    }
    let step = |i: usize, n: usize, from: f64, len: f64| {
        let v = (from + (i as f64 + 0.5) * len / n as f64 - 0.5).clamp(0.0, max - 1.0);
        let a = v.floor() as usize;
        (a, (a + 1).min(side - 1), ((v - v.floor()) * 256.0) as u32)
    };
    let xs: Vec<_> = (0..w).map(|i| step(i, w, x0, bw)).collect();
    let mut out = Vec::with_capacity(w * h * 3);
    for iy in 0..h {
        let (ya, yb, fy) = step(iy, h, y0, bh);
        for &(xa, xb, fx) in &xs {
            for c in 0..3 {
                let at = |x: usize, y: usize| input[(y * side + x) * 3 + c] as u32;
                let top = at(xa, ya) * (256 - fx) + at(xb, ya) * fx;
                let bottom = at(xa, yb) * (256 - fx) + at(xb, yb) * fx;
                out.push(((top * (256 - fy) + bottom * fy) >> 16) as u8);
            }
        }
    }
    Some(out)
}

/// Mean luma of a picture, every 4th pixel of every 4th row: what exposure is steered by.
pub fn mean_luma(nv12: &[u8], stride: usize, w: usize, h: usize) -> f64 {
    let (mut sum, mut n) = (0u64, 0u64);
    for y in (0..h).step_by(4) {
        for x in (0..w).step_by(4) {
            sum += nv12[y * stride + x] as u64;
            n += 1;
        }
    }
    if n == 0 { 0.0 } else { sum as f64 / n as f64 }
}

/// One box the model is sure enough of, in input pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Det {
    pub score: f32,
    pub b: [f64; 4],
}

/// YOLO's single output, `[4 + classes][n]` channel-major, one class here: centre, size, score.
/// Boxes come in input pixels, or as fractions of the input from a model exported that way —
/// told apart by size, since no real anchor of a pixel model is under two pixels wide.
pub fn decode(out: &[f32], n: usize, side: usize, threshold: f32, iou: f64, max: usize) -> Vec<Det> {
    if out.len() < 5 * n {
        return Vec::new();
    }
    let unit = if out[2 * n..3 * n].iter().cloned().fold(0.0f32, f32::max) <= 2.0 {
        side as f64
    } else {
        1.0
    };
    let dets: Vec<Det> = (0..n)
        .filter(|&i| out[4 * n + i] >= threshold)
        .map(|i| {
            let (cx, cy) = (out[i] as f64 * unit, out[n + i] as f64 * unit);
            let (w, h) = (out[2 * n + i] as f64 * unit, out[3 * n + i] as f64 * unit);
            Det {
                score: out[4 * n + i],
                b: [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0],
            }
        })
        .collect();
    nms(dets, iou, max)
}

/// How a model's outputs read.
#[derive(Debug, Clone, PartialEq)]
pub enum Head {
    /// YOLO's whole head in the model: one `[5, anchors]` output (Pollen's export).
    Whole { anchors: usize },
    /// The head cut before its DFL: per scale, the box branch's `[64, h, w]` (4 sides × 16 bins)
    /// and the class branch's `[1, h, w]` logits — every layer of it on the NPU, and the
    /// decoding here, for the few cells that pass.
    Cut { scales: Vec<Scale> },
}

/// One scale of a cut head: which outputs, and the grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scale {
    pub boxes: usize,
    pub class: usize,
    pub h: usize,
    pub w: usize,
}

/// DFL bins per side.
pub const BINS: usize = 16;

impl Head {
    pub fn from_shapes(shapes: &[Vec<usize>]) -> Result<Self, String> {
        if let [s] = shapes
            && s.len() == 2
            && s[0] == 5
        {
            return Ok(Head::Whole { anchors: s[1] });
        }
        let grid = |i: usize| (shapes[i].len() == 3).then(|| (shapes[i][0], shapes[i][1], shapes[i][2]));
        let mut scales = Vec::new();
        for i in 0..shapes.len() {
            let Some((c, h, w)) = grid(i) else { continue };
            if c != 4 * BINS {
                continue;
            }
            let class = (0..shapes.len())
                .find(|&j| grid(j) == Some((1, h, w)))
                .ok_or_else(|| format!("no class output for the {h}x{w} box output"))?;
            scales.push(Scale { boxes: i, class, h, w });
        }
        if scales.is_empty() || scales.len() * 2 != shapes.len() {
            return Err(format!("outputs {shapes:?} are neither [5, anchors] nor box/class pairs"));
        }
        Ok(Head::Cut { scales })
    }
}

/// A cut head's outputs into boxes, in input pixels: Ultralytics' DFL and `dist2bbox`, anchors at
/// cell centres. The threshold is compared on the logit, so a cell that fails costs a compare.
pub fn decode_cut(outs: &[Vec<f32>], scales: &[Scale], side: usize, threshold: f32, iou: f64, max: usize) -> Vec<Det> {
    decode_cut_with(|o, i| outs[o][i], &outs.iter().map(Vec::len).collect::<Vec<_>>(), scales, side, threshold, iou, max)
}

/// [`decode_cut`] on the model's INT8 outputs, `(zero point, scale)` each: only the cells that
/// pass are ever turned into floats.
pub fn decode_cut_int8(outs: &[Vec<i8>], quant: &[(i32, f32)], scales: &[Scale], side: usize, threshold: f32, iou: f64, max: usize) -> Vec<Det> {
    let at = |o: usize, i: usize| (outs[o][i] as i32 - quant[o].0) as f32 * quant[o].1;
    decode_cut_with(at, &outs.iter().map(Vec::len).collect::<Vec<_>>(), scales, side, threshold, iou, max)
}

fn decode_cut_with(at: impl Fn(usize, usize) -> f32, lens: &[usize], scales: &[Scale], side: usize, threshold: f32, iou: f64, max: usize) -> Vec<Det> {
    let p = (threshold as f64).clamp(1e-6, 1.0 - 1e-6);
    let logit = (p / (1.0 - p)).ln() as f32;
    let mut dets = Vec::new();
    for sc in scales {
        let cells = sc.h * sc.w;
        if lens[sc.class] < cells || lens[sc.boxes] < 4 * BINS * cells {
            continue;
        }
        let stride = side as f64 / sc.w as f64;
        for cell in 0..cells {
            let z = at(sc.class, cell);
            if z < logit {
                continue;
            }
            let mut d = [0.0f64; 4];
            for (k, dk) in d.iter_mut().enumerate() {
                let bin = |b: usize| at(sc.boxes, (k * BINS + b) * cells + cell) as f64;
                let top = (0..BINS).map(bin).fold(f64::MIN, f64::max);
                let (mut sum, mut acc) = (0.0, 0.0);
                for b in 0..BINS {
                    let e = (bin(b) - top).exp();
                    sum += e;
                    acc += e * b as f64;
                }
                *dk = acc / sum;
            }
            let (ax, ay) = ((cell % sc.w) as f64 + 0.5, (cell / sc.w) as f64 + 0.5);
            dets.push(Det {
                score: 1.0 / (1.0 + (-z).exp()),
                b: [(ax - d[0]) * stride, (ay - d[1]) * stride, (ax + d[2]) * stride, (ay + d[3]) * stride],
            });
        }
    }
    nms(dets, iou, max)
}

fn nms(mut dets: Vec<Det>, iou: f64, max: usize) -> Vec<Det> {
    dets.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Det> = Vec::new();
    for d in dets {
        if kept.len() >= max {
            break;
        }
        if kept.iter().all(|k| overlap(&k.b, &d.b) < iou) {
            kept.push(d);
        }
    }
    kept
}

fn overlap(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = w * h;
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// The upright picture at the calibration's size — what `box_px` and `frame` are in, as `mediad`
/// sends them: `[intrinsics.height, intrinsics.width]`, the 1280×720 frame turned.
pub fn upright_frame(intr: &CameraIntrinsics) -> [u32; 2] {
    intr.upright_size()
}

/// An input-pixel box into the full-size upright picture.
pub fn to_upright(b: &[f64; 4], lb: &Letterbox, intr: &CameraIntrinsics) -> [f64; 4] {
    // Raw pixels at the calibration's size per raw pixel of the small picture.
    let k = intr.width as f64 / lb.raw_w as f64;
    let [fw, fh] = upright_frame(intr).map(|v| v as f64);
    let x = |v: f64| (((v - lb.pad_x) / lb.scale) * k).clamp(0.0, fw);
    let y = |v: f64| (((v - lb.pad_y) / lb.scale) * k).clamp(0.0, fh);
    [x(b[0]), y(b[1]), x(b[2]), y(b[3])]
}

/// The direction of an upright pixel as a cv2 ray `[x, y]` (z = 1) of the camera upright, the
/// lens undone — `LaserDot::ray`'s convention.
pub fn ray(intr: &CameraIntrinsics, u: f64, v: f64) -> [f64; 2] {
    intr.upright_ray(u, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_crop_is_the_box_stretched() {
        // Left half dark, right half bright, in the box's own coordinates.
        let side = 64;
        let mut img = vec![7u8; side * side * 3];
        for y in 10..60 {
            for x in 20..40 {
                let v = if x < 30 { 50 } else { 200 };
                img[(y * side + x) * 3..][..3].copy_from_slice(&[v, v, v]);
            }
        }
        let c = crop(&img, side, &[20.0, 10.0, 40.0, 60.0], 40, 100).unwrap();
        assert_eq!(c.len(), 40 * 100 * 3);
        let at = |x: usize, y: usize| c[(y * 40 + x) * 3];
        assert_eq!((at(5, 50), at(35, 50)), (50, 200));
        assert!(crop(&img, side, &[20.0, 10.0, 30.0, 60.0], 40, 100).is_none(), "too narrow to tell");
    }

    #[test]
    fn rays_match_what_mediad_sent_for_the_same_box() {
        // A person box mediad answered on the duck, 2026-12-29, with its two rays.
        let intr = CameraIntrinsics::alpha();
        let b = [20.18212890625, 984.2508544921875, 285.727783203125, 1278.6602783203125];
        let centre = ray(&intr, (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0);
        let foot = ray(&intr, (b[0] + b[2]) / 2.0, b[3]);
        for (got, want) in [
            (centre, [-0.09600894704253297, 0.5603310795691075]),
            (foot, [-0.1034799619266155, 0.7688620439745576]),
        ] {
            assert!((got[0] - want[0]).abs() < 1e-4 && (got[1] - want[1]).abs() < 1e-4, "{got:?} vs {want:?}");
        }
    }

    #[test]
    fn the_small_picture_letterboxes_like_the_big_one() {
        let lb = Letterbox::new(320, 180, 320);
        assert_eq!((lb.scale, lb.pad_x, lb.pad_y), (1.0, 70.0, 0.0));
        let intr = CameraIntrinsics::alpha();
        assert_eq!(upright_frame(&intr), [720, 1280]);
        assert_eq!(to_upright(&[70.0, 0.0, 250.0, 320.0], &lb, &intr), [0.0, 0.0, 720.0, 1280.0]);
    }

    #[test]
    fn the_picture_is_turned_clockwise() {
        // A raw 4×2 picture whose luma is its raw x + 10 y, grey chroma.
        let (w, h) = (4, 2);
        let mut nv12 = vec![128u8; w * h * 3 / 2];
        for y in 0..h {
            for x in 0..w {
                nv12[y * w + x] = (x + 10 * y) as u8 * 10;
            }
        }
        let lb = Letterbox::new(w, h, 4);
        let mut out = vec![0u8; 4 * 4 * 3];
        to_input(&nv12, w, &lb, &mut out);
        // Upright is 2 wide, 4 high, centred: columns 1 and 2. Its top-left is raw (0, h - 1).
        let at = |ix: usize, iy: usize| out[(iy * 4 + ix) * 3];
        assert_eq!(at(0, 0), PAD);
        assert_eq!(at(1, 0), 100); // raw (0, 1)
        assert_eq!(at(2, 0), 0); // raw (0, 0)
        assert_eq!(at(1, 3), 130); // raw (3, 1)
    }

    #[test]
    fn decode_keeps_the_best_of_overlapping_boxes() {
        let n = 3;
        // cx, cy, w, h, score per anchor, channel-major; pixel boxes.
        let out = [
            100.0, 102.0, 250.0, //
            100.0, 100.0, 50.0, //
            40.0, 40.0, 20.0, //
            80.0, 80.0, 20.0, //
            0.9, 0.6, 0.3,
        ];
        let d = decode(&out, n, 320, 0.45, 0.45, 10);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].score, 0.9);
        assert_eq!(d[0].b, [80.0, 60.0, 120.0, 140.0]);
    }

    #[test]
    fn a_cut_head_decodes_like_ultralytics() {
        // One 2x2 scale on a 64-pixel input (stride 32). Cell 3 (x 1, y 1) is sure; its bins put
        // all the weight on 1, 2, 0, 3 for left, top, right, bottom.
        let shapes = vec![vec![64, 2, 2], vec![1, 2, 2]];
        let head = Head::from_shapes(&shapes).unwrap();
        let Head::Cut { scales } = &head else { panic!("{head:?}") };
        let mut boxes = vec![-20.0f32; 64 * 4];
        for (k, b) in [1usize, 2, 0, 3].into_iter().enumerate() {
            boxes[(k * BINS + b) * 4 + 3] = 20.0;
        }
        let class = vec![-9.0, -9.0, -9.0, 3.0];
        let d = decode_cut(&[boxes, class], scales, 64, 0.45, 0.45, 10);
        assert_eq!(d.len(), 1);
        assert!((d[0].score - 0.9526).abs() < 1e-3);
        let want = [(1.5 - 1.0) * 32.0, (1.5 - 2.0) * 32.0, (1.5 + 0.0) * 32.0, (1.5 + 3.0) * 32.0];
        for (g, w) in d[0].b.iter().zip(want) {
            assert!((g - w).abs() < 1e-6, "{:?} vs {want:?}", d[0].b);
        }
    }

    #[test]
    fn int8_outputs_decode_like_their_floats() {
        let shapes = vec![vec![64, 2, 2], vec![1, 2, 2]];
        let Head::Cut { scales } = Head::from_shapes(&shapes).unwrap() else { panic!() };
        let (zp, scale) = (-5, 0.25f32);
        let boxes: Vec<i8> = (0..256).map(|i| ((i * 37) % 200) as i8).collect();
        let class: Vec<i8> = vec![-100, 7, -100, 20];
        let f = |q: &[i8]| q.iter().map(|&v| (v as i32 - zp) as f32 * scale).collect::<Vec<f32>>();
        let a = decode_cut(&[f(&boxes), f(&class)], &scales, 64, 0.45, 0.45, 10);
        let b = decode_cut_int8(&[boxes, class], &[(zp, scale), (zp, scale)], &scales, 64, 0.45, 0.45, 10);
        assert_eq!(a, b);
        assert!(!a.is_empty());
    }

    #[test]
    fn heads_are_told_apart_by_their_shapes() {
        assert_eq!(Head::from_shapes(&[vec![5, 2100]]).unwrap(), Head::Whole { anchors: 2100 });
        let cut = Head::from_shapes(&[vec![64, 40, 40], vec![1, 40, 40], vec![64, 20, 20], vec![1, 20, 20], vec![64, 10, 10], vec![1, 10, 10]]).unwrap();
        let Head::Cut { scales } = cut else { panic!() };
        assert_eq!(scales.iter().map(|s| (s.boxes, s.class, s.w)).collect::<Vec<_>>(), [(0, 1, 40), (2, 3, 20), (4, 5, 10)]);
        assert!(Head::from_shapes(&[vec![64, 40, 40]]).is_err());
    }

    #[test]
    fn decode_reads_fractional_boxes_as_fractions() {
        let out = [0.5, 0.5, 0.25, 0.5, 0.8];
        let d = decode(&out, 1, 320, 0.45, 0.45, 10);
        assert_eq!(d[0].b, [120.0, 80.0, 200.0, 240.0]);
    }
}
