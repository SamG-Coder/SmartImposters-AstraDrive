//! The lawn, ported from SmartImposter (its src/lawn.rs, shaders/lawn.glsl): short grass as a
//! tiling parallax layer instead of geometry.
//!
//! One small square of real blades (`tile`) is baked once, like a plant impostor, into views from
//! a grid of directions (renderer/impostor.rs `bake_lawn`, shaders/bake.rgen): per view and texel,
//! how high the first blade is that a ray from that direction meets, its colour, normal, coverage
//! and how much sky it sees. The views wrap around (the square is baked between copies of
//! itself), so the square tiles the plane. A ray that hits lawn (the terrain's garden lawns, or a
//! mesh whose material is named `*lawn_surface*`: MAT_LAWN) is marched through that height field
//! in the slab of one blade height above the surface (shaders/lawn.glsl, from hit.rchit). Nothing
//! is added to the acceleration structures, and far lawn is a coarser mip of the same atlas.
//!
//! The frames of a view from direction f (towards the viewer) are laid out on the plane of the
//! blade tips: texel (u, v) is the line through the point (u, v) x tile of that plane along f,
//! and stores where the first blade on that line is, as a height above the ground. A lawn is
//! mostly seen at a low angle, so the views are spaced evenly in azimuth and geometrically in
//! slope (cot of the elevation, from SLOPE_MIN to SLOPE_MAX: ~79 to ~2.4 degrees).
//!
//! Repetition: every copy of the square is shifted by its own random amount (lawn.glsl
//! lawnTile), with ragged borders between copies, so no clump lines up into rows.
//!
//! Not ported: SmartImposter's real blades drawn as geometry around the camera. They give tall
//! grass a silhouette close up; Kazehana's lawns and turf are a few centimetres high and seen from
//! standing height, where the layer alone holds up.

use crate::scene::MeshData;
use glam::Vec3;

/// Views: azimuths (evenly round the compass) x slopes.
pub const AZIMUTHS: u32 = 16;
pub const SLOPES: u32 = 12;
/// cot(elevation) of the steepest and the flattest views; the ones between are geometric.
pub const SLOPE_MIN: f32 = 0.2;
pub const SLOPE_MAX: f32 = 24.0;
/// Texels per view, and how many of them on each side repeat the neighbouring copy (so filtered
/// lookups at the tile's edge read the right texels; a texel of the coarsest level).
pub const RES: u32 = 320;
pub const GUTTER: u32 = 20;
/// Atlas levels.
pub const MIPS: u32 = 6;

/// The lawn as baked: its blades' height (m). Each surface stands them at a part of it (the
/// layer squashes or stretches the blades: lawn.glsl).
#[derive(Clone, Copy, Debug)]
pub struct LawnParams {
    /// tallest blade (m)
    pub height: f32,
    /// blades in the tile
    pub blades: usize,
    /// rice (`rice_tile`): hills of leaves in planting rows, not a lawn's random blades
    pub rice: bool,
    /// rice as just planted: a few narrow upright leaves a hill, the water between them
    pub seedlings: bool,
}

impl Default for LawnParams {
    fn default() -> Self {
        Self { height: 0.035, blades: 6500, rice: false, seedlings: false }
    }
}

/// Rice as planted: rows `RICE_ROW` m apart (along z), hills `RICE_HILL` m apart in a row (along x).
pub const RICE_ROW: f32 = 0.3;
pub const RICE_HILL: f32 = 0.15;

impl LawnParams {
    /// Rice: a crop near its full height (0.9 m), hills of leaves in rows.
    pub fn rice() -> Self {
        Self { height: 0.9, blades: 0, rice: true, seedlings: false }
    }
    /// Rice seedlings as transplanted in May: 0.22 m, a few upright leaves a hill.
    pub fn seedlings() -> Self {
        Self { height: 0.22, blades: 0, rice: true, seedlings: true }
    }
    /// Edge of the square that is baked and repeated (m): four blade heights, ~1.3 mm a texel
    /// (rice: four rows by eight hills).
    pub fn tile_size(&self) -> f32 {
        if self.rice {
            return 4.0 * RICE_ROW;
        }
        (4.0 * self.height).clamp(0.42, 1.6)
    }
    /// How many copies of the tile the bake needs on each side of it: the flattest view's rays
    /// run SLOPE_MAX blade heights sideways before they reach the ground.
    pub fn copies(&self) -> i32 {
        (self.height * SLOPE_MAX / self.tile_size() + 0.05).ceil() as i32
    }
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// One square (`tile_size`) of grass blades, bases at y = 0: curved, tapering ribbons in clumps,
/// leaning every way, mown to about one length. Each blade's colour is in its vertex colours
/// (linear: darker and bluer at the root, lighter and yellower at the tip, every blade its own
/// shade, a few straw); the material multiplies them.
pub fn tile(p: &LawnParams) -> MeshData {
    let t_size = p.tile_size();
    let height = p.height;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let grown = (height / 0.045).sqrt().min(2.6);
    let n = p.blades;
    // (a clump: where it stands and its shade of green, which its blades share)
    let clumps: Vec<[f32; 3]> = (0..n / 28).map(|_| [rng.f() * t_size, rng.f() * t_size, rng.f()]).collect();
    // taller and shorter patches a hand across (wrapping round the tile)
    let patches = |x: f32, z: f32| {
        let (u, v) = (x / t_size * std::f32::consts::TAU, z / t_size * std::f32::consts::TAU);
        0.5 + 0.25 * ((2.0 * u + 1.3).sin() * (3.0 * v + 0.4).cos() + (3.0 * u - 2.0 * v + 2.1).sin())
    };
    let mut m = MeshData { name: "lawn tile".into(), ..Default::default() };
    const SEG: usize = 4;
    for _ in 0..n {
        // most blades stand in clumps a couple of centimetres across, the rest anywhere
        let (bx, bz, shade) = if rng.f() < 0.7 {
            let c = clumps[(rng.f() * clumps.len() as f32) as usize % clumps.len()];
            let (r, a) = (0.018 * grown * rng.f().sqrt(), rng.f() * std::f32::consts::TAU);
            ((c[0] + r * a.cos()).rem_euclid(t_size), (c[1] + r * a.sin()).rem_euclid(t_size), c[2] + 0.3 * (rng.f() - 0.5))
        } else {
            (rng.f() * t_size, rng.f() * t_size, rng.f())
        };
        let (r_len, r_bend) = (rng.f(), rng.f() * rng.f());
        let length = height * (0.35 + 0.65 * r_len.powf(0.6)) * (0.78 + 0.22 * patches(bx, bz));
        let bend = (0.12 + 0.8 * r_bend).min(0.95); // how far the tip hangs over, x its length
        let az = rng.f() * std::f32::consts::TAU;
        let lean = Vec3::new(az.cos(), 0.0, az.sin());
        let twist = (rng.f() - 0.5) * 1.2;
        let width = (0.0024 + 0.0012 * rng.f()) * grown;
        // the blade's own colour (SmartImposter tri.rchit's lawn blade, here in vertex colours)
        let (h1, h2) = (shade.clamp(0.0, 1.0), rng.f());
        let tintb = Vec3::new(1.10, 1.0, 0.72).lerp(Vec3::new(0.90, 1.0, 1.10), h1) * (0.78 + 0.42 * h2);
        let straw = h2 > 0.9; // (here: a few blades still green at the root)
        let first = m.positions.len() as u32;
        for s in 0..=SEG {
            let t = s as f32 / SEG as f32;
            let centre = Vec3::new(bx, 0.0, bz) + lean * (length * bend * t * t) + Vec3::Y * (length * t * (1.0 - 0.3 * bend * t));
            // along the blade, and across it (turning a little towards the tip)
            let along = (lean * (2.0 * bend * t) + Vec3::Y * (1.0 - 0.6 * bend * t)).normalize();
            let a = az + std::f32::consts::FRAC_PI_2 + twist * t;
            let across = Vec3::new(a.cos(), 0.0, a.sin());
            let across = (across - along * across.dot(along)).normalize();
            let half = 0.5 * width * (1.0 - 0.8 * t.powf(1.6));
            let mut face = across.cross(along).normalize();
            if face.y < 0.0 {
                face = -face;
            }
            let k = (t / 0.85).min(1.0);
            let k = k * k * (3.0 - 2.0 * k);
            // RealisticDrive: grass cured in the summer (wild oats, wallaby grass, phalaris): straw
            // and gold, some silver-grey, some dead brown, a little green left at the root
            let _ = tintb;
            let kind = (h1 * 3.0) as u32;
            let tip = match kind {
                0 => Vec3::new(0.56, 0.45, 0.24),  // gold
                1 => Vec3::new(0.48, 0.45, 0.37),  // silver-grey
                _ => Vec3::new(0.50, 0.37, 0.21),  // tawny
            } * (0.8 + 0.35 * h2);
            let root = if straw { Vec3::new(0.10, 0.12, 0.04) } else { Vec3::new(0.22, 0.16, 0.08) };
            let col = root.lerp(tip, k);
            for side in [-1.0f32, 1.0] {
                let pos = centre + across * (half * side);
                // normals lean up (a blade is lit from above whichever way it faces), and the
                // two edges fold apart a little (the blade's V section)
                let nrm = (face * 0.6 + Vec3::Y * 0.4 + across * (0.3 * side)).normalize();
                m.positions.push(pos.to_array());
                m.normals.push(nrm.to_array());
                m.uvs.push([0.5 + 0.5 * side, t]);
                // (the midrib a little darker than the edges)
                m.colors.push((col * 0.93).to_array());
            }
        }
        for s in 0..SEG as u32 {
            let k = first + 2 * s;
            m.indices.extend_from_slice(&[k, k + 1, k + 2, k + 1, k + 3, k + 2]);
        }
    }
    m
}

/// One square of rice (`tile_size`): hills of 16 - 26 leaves on the planting grid (rows along x,
/// RICE_ROW apart in z; hills RICE_HILL apart in x), a little off the grid as planted. A leaf is a
/// long narrow ribbon rising from the hill, arching out and its last third bowing over; colours
/// as the lawn's blades (the material and the shading tint them: young green, deep green, gold).
pub fn rice_tile(p: &LawnParams) -> MeshData {
    let t_size = p.tile_size();
    let height = p.height;
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut m = MeshData { name: "rice tile".into(), ..Default::default() };
    const SEG: usize = 6;
    let rows = (t_size / RICE_ROW).round() as usize;
    let hills = (t_size / RICE_HILL).round() as usize;
    for r in 0..rows {
        for h in 0..hills {
            let hx = (h as f32 + 0.5) * RICE_HILL + (rng.f() - 0.5) * 0.025;
            let hz = (r as f32 + 0.5) * RICE_ROW + (rng.f() - 0.5) * 0.02;
            let vigour = 0.85 + 0.3 * rng.f();
            let young = p.seedlings;
            let leaves = if young { 5 + (rng.f() * 4.0) as usize } else { 16 + (rng.f() * 10.0) as usize };
            let shade = rng.f();
            for _ in 0..leaves {
                let az = rng.f() * std::f32::consts::TAU;
                let out = Vec3::new(az.cos(), 0.0, az.sin());
                let spread = if young { 0.004 } else { 0.012 };
                let (bx, bz) = (hx + out.x * spread * rng.f(), hz + out.z * spread * rng.f());
                let length = height * vigour * (0.62 + 0.38 * rng.f().powf(0.7));
                // leaning out from the hill (more for the outer leaves), the tip bowing over (a
                // seedling's leaves stand nearly straight)
                let lean = if young { 0.04 + 0.16 * rng.f() * rng.f() } else { 0.08 + 0.32 * rng.f() * rng.f() };
                let droop = if young { 0.05 + 0.2 * rng.f() } else { 0.25 + 0.45 * rng.f() };
                let width = if young { 0.004 + 0.002 * rng.f() } else { 0.007 + 0.005 * rng.f() };
                let twist = (rng.f() - 0.5) * 0.9;
                let tintb = Vec3::new(1.06, 1.0, 0.8).lerp(Vec3::new(0.92, 1.0, 1.08), shade) * (0.85 + 0.3 * rng.f());
                let first = m.positions.len() as u32;
                let mut centre = Vec3::new(bx, 0.0, bz);
                let mut dir = (Vec3::Y + out * lean).normalize();
                for s in 0..=SEG {
                    let t = s as f32 / SEG as f32;
                    if s > 0 {
                        // bend: past half way the leaf turns down by `droop`
                        let bend = ((t - 0.45) / 0.55).clamp(0.0, 1.0) * droop * 1.6 / SEG as f32 * 2.0;
                        dir = (dir + out * bend - Vec3::Y * bend * 0.6).normalize();
                        centre += dir * (length / SEG as f32);
                    }
                    let a = az + std::f32::consts::FRAC_PI_2 + twist * t;
                    let across = Vec3::new(a.cos(), 0.0, a.sin());
                    let across = (across - dir * across.dot(dir)).normalize();
                    let half = 0.5 * width * if t < 0.15 { 0.6 + t / 0.15 * 0.4 } else { 1.0 - 0.85 * ((t - 0.15) / 0.85).powf(1.8) };
                    let mut face = across.cross(dir).normalize();
                    if face.y < 0.0 {
                        face = -face;
                    }
                    let col = Vec3::new(0.030, 0.056, 0.014).lerp(Vec3::new(0.066, 0.112, 0.026), (t / 0.8).min(1.0)) * tintb;
                    for side in [-1.0f32, 1.0] {
                        let pos = centre + across * (half * side);
                        let nrm = (face * 0.65 + Vec3::Y * 0.35 + across * (0.25 * side)).normalize();
                        m.positions.push([pos.x, pos.y.min(height), pos.z]);
                        m.normals.push(nrm.to_array());
                        m.uvs.push([0.5 + 0.5 * side, t]);
                        m.colors.push((col * 0.94).to_array());
                    }
                }
                for s in 0..SEG as u32 {
                    let k = first + 2 * s;
                    m.indices.extend_from_slice(&[k, k + 1, k + 2, k + 1, k + 3, k + 2]);
                }
            }
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tile_is_blades_under_the_lawn_height() {
        let p = LawnParams::default();
        let m = tile(&p);
        assert!(m.indices.len() / 3 > 40_000);
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for q in &m.positions {
            lo = lo.min(Vec3::from(*q));
            hi = hi.max(Vec3::from(*q));
        }
        assert!(lo.y >= -1e-4 && hi.y <= p.height, "{} .. {}", lo.y, hi.y);
        // blades lean over the tile's edge (the bake puts copies around it), but not far
        assert!(lo.x > -p.height && hi.x < p.tile_size() + p.height);
        // the flattest view's rays end inside the copies the bake puts around the tile
        assert!(p.copies() as f32 * p.tile_size() >= p.height * SLOPE_MAX);
        assert!(AZIMUTHS.is_multiple_of(4) && SLOPES.is_multiple_of(4) && RES > 2 * GUTTER);
    }
}
