//! Opacity micromaps (VK_EXT_opacity_micromap) for alpha-tested meshes: each triangle is cut
//! into 4^level micro-triangles, and those whose every texel the alpha test could read is below
//! the cutoff are marked transparent. A ray meeting a transparent micro-triangle is let through
//! by the hardware, without running the any-hit shader (`alpha.rahit`) at all. Everything else
//! is marked "unknown", which runs the any-hit shader exactly as before (it does more than the
//! alpha test: sunlight leaks through foliage there), so the picture is the same.
//!
//! The classification reads the texture exactly as the GPU has it: the BC7 blocks of mip 1 (the
//! level `alpha.rahit` samples), decoded here.

use crate::bc7;

/// The texels of mip 1 of a colour texture (BC7 blocks, as uploaded): what the alpha test reads.
pub struct AlphaSrc {
    pub w: u32,
    pub h: u32,
    pub blocks: Vec<u8>,
    decoded: std::sync::OnceLock<Vec<u8>>,
}

impl AlphaSrc {
    pub fn new(w: u32, h: u32, blocks: Vec<u8>) -> Self {
        Self { w, h, blocks, decoded: std::sync::OnceLock::new() }
    }

    /// One alpha byte per texel, decoded once.
    pub fn alpha(&self) -> &[u8] {
        self.decoded.get_or_init(|| {
            let (w, h) = (self.w as usize, self.h as usize);
            let bw = w.div_ceil(4);
            let mut out = vec![0u8; w * h];
            for (bi, b) in self.blocks.chunks_exact(16).enumerate() {
                let (bx, by) = (bi % bw, bi / bw);
                let px = bc7::decode_block(b.try_into().unwrap());
                for (k, p) in px.iter().enumerate() {
                    let (x, y) = (bx * 4 + k % 4, by * 4 + k / 4);
                    if x < w && y < h {
                        out[y * w + x] = p[3];
                    }
                }
            }
            out
        })
    }
}

/// The index of the micro-triangle holding barycentrics (u, v) at a subdivision level: the
/// spec's reference code (Vulkan-Docs, appendices/VK_EXT_opacity_micromap.adoc,
/// `BarycentricsToSpaceFillingCurveIndex`). u weighs the triangle's second vertex, v its third.
pub fn bary_to_index(u: f32, v: f32, level: u32) -> u32 {
    let u = u.clamp(0.0, 1.0);
    let v = v.clamp(0.0, 1.0);
    let n = 1u32 << level;
    let fu = u * n as f32;
    let fv = v * n as f32;
    let mut iu = fu as u32;
    let mut iv = fv as u32;
    let uf = fu - iu as f32;
    let vf = fv - iv as f32;
    if iu >= n {
        iu = n - 1;
    }
    if iv >= n {
        iv = n - 1;
    }
    let iuv = iu + iv;
    if iuv >= n {
        iu -= iuv - n + 1;
    }
    let mut iw = !(iu + iv);
    if uf + vf >= 1.0 && iuv < n - 1 {
        iw = iw.wrapping_sub(1);
    }
    let mut b0 = !(iu ^ iw);
    b0 &= n - 1;
    let t = (iu ^ iv) & b0;
    let mut f = t;
    f ^= f >> 1;
    f ^= f >> 2;
    f ^= f >> 4;
    f ^= f >> 8;
    let mut b1 = ((f ^ iu) & !b0) | t;
    let spread = |mut x: u32| {
        x = (x | (x << 8)) & 0x00ff_00ff;
        x = (x | (x << 4)) & 0x0f0f_0f0f;
        x = (x | (x << 2)) & 0x3333_3333;
        (x | (x << 1)) & 0x5555_5555
    };
    b0 = spread(b0);
    b1 = spread(b1);
    b0 | (b1 << 1)
}

/// The micro-triangles of a level, each as its three barycentric corners (u, v), in no order:
/// the upright ones of the grid and the inverted ones between them.
pub fn micro_triangles(level: u32) -> Vec<[[f32; 2]; 3]> {
    let n = 1u32 << level;
    let s = 1.0 / n as f32;
    let mut out = Vec::with_capacity((n * n) as usize);
    for i in 0..n {
        for j in 0..n - i {
            let (u, v) = (i as f32 * s, j as f32 * s);
            out.push([[u, v], [u + s, v], [u, v + s]]);
            if i + j + 1 < n {
                out.push([[u + s, v], [u + s, v + s], [u, v + s]]);
            }
        }
    }
    out
}

/// `VkOpacityMicromapSpecialIndexEXT`
pub const FULLY_TRANSPARENT: i32 = -1;
pub const FULLY_UNKNOWN_OPAQUE: i32 = -4;
/// 4-state values
const STATE_TRANSPARENT: u8 = 0;
const STATE_UNKNOWN_OPAQUE: u8 = 3;
/// The finest subdivision used (4^5 = 1024 micro-triangles, 256 bytes a triangle).
pub const MAX_LEVEL: u32 = 5;

/// A mesh's micromap, ready to build: for each triangle its micromap index (or a special index),
/// the triangle records (data offset, level), the 4-state data, and how many records there are of
/// each level.
#[derive(Default)]
pub struct MeshOmm {
    pub indices: Vec<i32>,
    pub triangles: Vec<(u32, u16)>,
    pub data: Vec<u8>,
    pub usage: Vec<(u32, u32)>,
    /// micro-triangles marked transparent, of all (for the log)
    pub transparent: u64,
    pub total: u64,
}

/// Classifies a mesh's triangles against an alpha texture: transparent where `alpha * base_a`
/// is under `cutoff` at every texel bilinear filtering could reach, unknown elsewhere.
pub fn build(indices: &[u32], uvs: &[[f32; 2]], src: &AlphaSrc, base_a: f32, cutoff: f32) -> MeshOmm {
    // (alpha rising with the texel is what the test below assumes)
    if !(base_a >= 0.0 && base_a.is_finite() && cutoff.is_finite()) {
        return MeshOmm { indices: vec![FULLY_UNKNOWN_OPAQUE; indices.len() / 3], ..Default::default() };
    }
    let alpha = src.alpha();
    let (w, h) = (src.w as i64, src.h as i64);
    // the largest texel value that is surely cut: filtering can't round past the next one up
    let opaque_from = (0..=255u32).find(|&a| ((a + 1).min(255) as f32 / 255.0) * base_a >= cutoff).unwrap_or(256);
    // max alpha over the texels a sample anywhere in a uv box could blend (wrapped or clamped
    // past the edge: both, as the sampler's mode isn't known here)
    // (in f64, and a little past the box: a hit's interpolated uv can sit a hair outside its
    // micro-triangle, and filter weights are coarse)
    let max_in = |lo: [f32; 2], hi: [f32; 2]| -> u32 {
        let pad = 1.0 / 64.0;
        let x0 = (lo[0] as f64 * w as f64 - 0.5 - pad).floor() as i64;
        let x1 = (hi[0] as f64 * w as f64 - 0.5 + pad).floor() as i64 + 1;
        let y0 = (lo[1] as f64 * h as f64 - 0.5 - pad).floor() as i64;
        let y1 = (hi[1] as f64 * h as f64 - 0.5 + pad).floor() as i64 + 1;
        if (x1 - x0 + 1).saturating_mul(y1 - y0 + 1) > 1 << 22 {
            return 255;
        }
        let mut m = 0u8;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let a = alpha[(y.rem_euclid(h) * w + x.rem_euclid(w)) as usize];
                let b = alpha[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize];
                m = m.max(a).max(b);
                if m as u32 >= opaque_from {
                    return 255;
                }
            }
        }
        m as u32
    };
    let bbox = |p: &[[f32; 2]]| {
        let mut lo = [f32::MAX; 2];
        let mut hi = [f32::MIN; 2];
        for q in p {
            for k in 0..2 {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
        }
        (lo, hi)
    };
    let micro: Vec<Vec<([[f32; 2]; 3], u32)>> = (0..=MAX_LEVEL)
        .map(|l| micro_triangles(l).into_iter().map(|t| {
            let c = [(t[0][0] + t[1][0] + t[2][0]) / 3.0, (t[0][1] + t[1][1] + t[2][1]) / 3.0];
            (t, bary_to_index(c[0], c[1], l))
        }).collect())
        .collect();
    let mut out = MeshOmm::default();
    let mut usage = [0u32; MAX_LEVEL as usize + 1];
    for tri in indices.chunks_exact(3) {
        let t = [uvs[tri[0] as usize], uvs[tri[1] as usize], uvs[tri[2] as usize]];
        // (uvs this far out lose the precision the footprint needs: left to the shader)
        let far = (1u64 << 20) as f32 / w.max(h) as f32;
        if t.iter().any(|q| !q[0].is_finite() || !q[1].is_finite() || q[0].abs() > far || q[1].abs() > far) {
            out.indices.push(FULLY_UNKNOWN_OPAQUE);
            continue;
        }
        let (lo, hi) = bbox(&t);
        if max_in(lo, hi) < opaque_from {
            out.indices.push(FULLY_TRANSPARENT);
            continue;
        }
        // as fine as about 4 texels a micro-triangle
        let area = ((t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1])).abs() * 0.5 * (w * h) as f32;
        let level = if area <= 4.0 { 0 } else { ((area / 4.0).log2() / 2.0).ceil() as u32 }.min(MAX_LEVEL);
        if level == 0 {
            out.indices.push(FULLY_UNKNOWN_OPAQUE);
            continue;
        }
        let at = |b: [f32; 2]| {
            let w0 = 1.0 - b[0] - b[1];
            [t[0][0] * w0 + t[1][0] * b[0] + t[2][0] * b[1], t[0][1] * w0 + t[1][1] * b[0] + t[2][1] * b[1]]
        };
        let count = 1usize << (2 * level);
        let mut states = vec![STATE_UNKNOWN_OPAQUE; count];
        let mut clear = 0u64;
        for (m, idx) in &micro[level as usize] {
            let (lo, hi) = bbox(&[at(m[0]), at(m[1]), at(m[2])]);
            if max_in(lo, hi) < opaque_from {
                states[*idx as usize] = STATE_TRANSPARENT;
                clear += 1;
            }
        }
        out.total += count as u64;
        if clear == 0 {
            out.indices.push(FULLY_UNKNOWN_OPAQUE);
            continue;
        }
        out.transparent += clear;
        // two bits each, packed from the least significant bit of each byte
        let offset = out.data.len() as u32;
        let bytes = (count * 2).div_ceil(8);
        let mut d = vec![0u8; bytes];
        for (i, s) in states.iter().enumerate() {
            d[i / 4] |= s << ((i % 4) * 2);
        }
        out.data.extend_from_slice(&d);
        out.indices.push(out.triangles.len() as i32);
        out.triangles.push((offset, level as u16));
        usage[level as usize] += 1;
    }
    out.usage = usage.iter().enumerate().filter(|(_, &c)| c > 0).map(|(l, &c)| (c, l as u32)).collect();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every micro-triangle of a level has its own index, and they are all of 0..4^level.
    #[test]
    fn the_curve_numbers_each_micro_triangle_once() {
        for level in 0..=6 {
            let mut seen = vec![false; 1 << (2 * level)];
            for t in micro_triangles(level) {
                let c = [(t[0][0] + t[1][0] + t[2][0]) / 3.0, (t[0][1] + t[1][1] + t[2][1]) / 3.0];
                let i = bary_to_index(c[0], c[1], level) as usize;
                assert!(!seen[i], "level {level}: index {i} twice");
                seen[i] = true;
            }
            assert!(seen.iter().all(|s| *s), "level {level}: an index unused");
        }
    }

    /// The spec's order at level 1: the corner at vertex 0, the middle, the corner at vertex 1
    /// (u = 1), the corner at vertex 2 (v = 1).
    #[test]
    fn level_one_is_corner_middle_corner_corner() {
        assert_eq!(bary_to_index(0.1, 0.1, 1), 0);
        assert_eq!(bary_to_index(1.0 / 3.0, 1.0 / 3.0, 1), 1);
        assert_eq!(bary_to_index(0.8, 0.1, 1), 2);
        assert_eq!(bary_to_index(0.1, 0.8, 1), 3);
    }

    /// The curve never jumps: each micro-triangle touches the next (an edge or a corner).
    #[test]
    fn the_curve_steps_to_a_neighbour() {
        for level in 1..=6 {
            let mut by: Vec<[[f32; 2]; 3]> = vec![[[0.0; 2]; 3]; 1 << (2 * level)];
            for t in micro_triangles(level) {
                let c = [(t[0][0] + t[1][0] + t[2][0]) / 3.0, (t[0][1] + t[1][1] + t[2][1]) / 3.0];
                by[bary_to_index(c[0], c[1], level) as usize] = t;
            }
            let key = |p: [f32; 2]| ((p[0] * 4096.0).round() as i32, (p[1] * 4096.0).round() as i32);
            for k in 1..by.len() {
                let shared = by[k].iter().filter(|p| by[k - 1].iter().any(|q| key(*q) == key(**p))).count();
                assert!(shared >= 1, "level {level}: {} and {k} do not touch", k - 1);
            }
        }
    }

    /// The curve starts at the corner of the first vertex (u = v = 0).
    #[test]
    fn the_curve_starts_at_vertex_zero() {
        for level in 1..=6 {
            let s = 1.0 / (1u32 << level) as f32;
            assert_eq!(bary_to_index(s * 0.3, s * 0.3, level), 0);
        }
    }
}
