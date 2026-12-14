//! Read the original Unreal Astra Test mesh stream directly. Metres and UVs
//! are retained. Unreal's forward/right/up becomes Akari's -Z/X/Y.
use akari::{
    glam::{Affine3A, Quat, Vec3},
    scene::*,
    textures::{TexJob, TexKind, TexSource},
    Renderer,
};
use anyhow::{ensure, Context, Result};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Cursor, Read},
    path::{Path, PathBuf},
};

const VERTEX_FINISH: u32 = 1 << 27;
const ADDITIVE: u32 = 1 << 28;
const CONTACT: u32 = 1 << 29;
const SKY_DOME: u32 = 1 << 30;
pub fn point(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(y, z, -x)
}
pub fn lines<const N: usize>(path: PathBuf) -> Result<Vec<[f32; N]>> {
    let txt = fs::read_to_string(&path).with_context(|| path.display().to_string())?;
    txt.lines().map(values).collect()
}
fn values<const N: usize>(s: &str) -> Result<[f32; N]> {
    let v: Vec<f32> = s.split(',').map(str::parse).collect::<Result<_, _>>()?;
    ensure!(
        v.len() == N && v.iter().all(|n| n.is_finite()),
        "invalid coordinates {s}"
    );
    Ok(v.try_into().unwrap())
}
fn textures(r: &mut Renderer, root: &Path) -> Result<BTreeMap<String, TextureId>> {
    let mut jobs = vec![];
    for e in fs::read_dir(root)? {
        let path = e?.path();
        if path.extension().is_none_or(|v| v != "png") {
            continue;
        }
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        let kind = if name.ends_with("Normal") {
            TexKind::Normal
        } else {
            TexKind::Color
        };
        let key = format!(
            "astra-{}-{}",
            name,
            fs::metadata(&path)?
                .modified()?
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        );
        jobs.push(TexJob {
            key,
            name,
            kind,
            source: TexSource::File(path),
        });
    }
    jobs.sort_by_key(|t| t.name.clone());
    let ids = r.add_textures(&jobs)?;
    println!("Loaded {} texture maps", ids.len());
    Ok(jobs.into_iter().map(|t| t.name).zip(ids).collect())
}
fn material(label: &str, textures: &BTreeMap<String, TextureId>) -> Result<Material> {
    let (kind, tex) = label.split_once('|').context("finish label")?;
    let lookup = |key: &str| {
        textures
            .get(key)
            .copied()
            .with_context(|| format!("missing map {key}"))
    };
    let mut mat = Material {
        base_color: [1.; 4],
        emissive: [0.000091; 3],
        roughness: 0.5,
        alpha_cutoff: 0.38,
        flags: MAT_DOUBLE_SIDED | VERTEX_FINISH,
        ..Default::default()
    };
    if !tex.is_empty() {
        mat.base_tex = Some(lookup(tex)?);
    }
    match kind {
        "Pane" => mat.flags |= MAT_GLASS,
        "Glow" => mat.flags |= MAT_GLASS | ADDITIVE,
        "Sky" => mat.flags |= MAT_GLASS | SKY_DOME,
        "Shadow" => mat.flags |= MAT_GLASS | CONTACT,
        "Leaves" if !tex.is_empty() => {
            mat.flags |= MAT_ALPHA_MASK;
            if tex.ends_with("leaf") {
                mat.flags |= MAT_FOLIAGE;
                mat.transmission = 0.28;
            }
        }
        "Road" | "Zinc" | "Paver" | "Aggregate" => {
            mat.normal_tex = Some(lookup(&format!("{kind}Normal"))?)
        }
        "Surface" | "Gloss" | "Leaves" => {}
        _ => anyhow::bail!("unmapped material {label}"),
    }
    Ok(mat)
}
fn number(r: &mut Cursor<Vec<u8>>) -> Result<usize> {
    let mut b = [0; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b) as usize)
}
fn mesh(
    file: &Path,
    r: &mut Renderer,
    tex: &BTreeMap<String, TextureId>,
    mats: &mut BTreeMap<String, MaterialId>,
) -> Result<Vec<MeshData>> {
    let mut c = Cursor::new(fs::read(file).with_context(|| file.display().to_string())?);
    let mut magic = [0u8; 4];
    c.read_exact(&mut magic)?;
    ensure!(&magic == b"RDG2", "invalid mesh header");
    let count = number(&mut c)?;
    ensure!((1..1024).contains(&count), "bad section count");
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut name = [0; 64];
        c.read_exact(&mut name)?;
        let label = std::str::from_utf8(&name)?.trim_end_matches('\0');
        let (n, faces) = (number(&mut c)?, number(&mut c)?);
        ensure!(
            n >= 3
                && faces > 0
                && (n * 56 + faces * 12) as u64 <= c.get_ref().len() as u64 - c.position(),
            "invalid mesh dimensions"
        );
        let id = if let Some(id) = mats.get(label) {
            *id
        } else {
            let id = r.add_material(material(label, tex)?);
            mats.insert(label.to_string(), id);
            id
        };
        let mut m = MeshData {
            name: format!("{} {}", file.file_stem().unwrap().to_string_lossy(), label),
            material: Some(id),
            positions: Vec::with_capacity(n),
            normals: Vec::with_capacity(n),
            colors: Vec::with_capacity(n),
            tangents: Vec::with_capacity(n),
            uvs: Vec::with_capacity(n),
            indices: Vec::with_capacity(faces * 3),
        };
        for _ in 0..n {
            let mut data = [0; 56];
            c.read_exact(&mut data)?;
            let a: [f32; 14] = std::array::from_fn(|i| {
                f32::from_le_bytes(data[4 * i..4 * i + 4].try_into().unwrap())
            });
            ensure!(a.iter().all(|f| f.is_finite()), "nonfinite vertex");
            m.positions.push(point(a[0], a[1], a[2]).to_array());
            m.normals
                .push(point(a[3], a[4], a[5]).normalize_or(Vec3::Y).to_array());
            m.uvs.push([a[6], a[7]]);
            m.colors.push([a[10], a[11], a[12]]);
            m.tangents.push([
                a[8],
                a[9],
                if label.starts_with("Pane|") {
                    0.105
                } else {
                    a[13]
                },
                a[13],
            ]);
        }
        for _ in 0..faces * 3 {
            let j = number(&mut c)?;
            ensure!(j < n, "triangle out of range");
            m.indices.push(j as u32);
        }
        out.push(m)
    }
    ensure!(
        c.position() == c.get_ref().len() as u64,
        "unparsed mesh data"
    );
    Ok(out)
}
pub struct Assets {
    pub models: BTreeMap<String, Vec<MeshId>>,
    pub fixed: Vec<Instance>,
    pub lights: Vec<Light>,
    pub route: Vec<[f32; 10]>,
}
impl Assets {
    pub fn load(root: &Path, r: &mut Renderer) -> Result<Self> {
        let d = root.join("Content/Data");
        let tex = textures(r, &root.join("Art/Maps"))?;
        let mut keys: BTreeSet<String> = ["GT", "GT_Glass", "Rim", "Sky", "Shade"]
            .into_iter()
            .map(String::from)
            .collect();
        for i in 0..9 {
            keys.insert(format!("Traffic{i}"));
            keys.insert(format!("Traffic{i}_Glass"));
        }
        let mut entries = vec![];
        for row in fs::read_to_string(d.join("Blocks.csv"))?.lines() {
            let (name, xyz) = row.split_once(',').context("block transform")?;
            keys.insert(name.to_string());
            let [x, y, z, t, sx, sy, sz] = values(xyz)?;
            entries.push((
                name.to_owned(),
                Affine3A::from_scale_rotation_translation(
                    Vec3::new(sy, sz, sx),
                    Quat::from_rotation_y(-t),
                    point(x, y, z),
                ),
            ));
        }
        let mut mats = BTreeMap::new();
        let mut models: BTreeMap<String, Vec<MeshId>> = BTreeMap::new();
        let mut sum = 0;
        let mut batch = vec![];
        let mut owners = vec![];
        let mut verts = 0;
        let num = keys.len();
        for (i, key) in keys.into_iter().enumerate() {
            for m in mesh(&d.join(format!("{key}.rmesh")), r, &tex, &mut mats)? {
                sum += m.indices.len() / 3;
                verts += m.positions.len();
                owners.push(key.clone());
                batch.push(m);
            }
            if verts > 650000 || i + 1 == num {
                for (name, id) in owners.drain(..).zip(r.add_meshes(&batch)?) {
                    models.entry(name).or_default().push(id)
                }
                batch.clear();
                verts = 0;
            }
        }
        ensure!(num == models.len(), "partial mesh load");
        let mut fixed = vec![];
        for (key, transform) in &entries {
            for &mesh in &models[key] {
                fixed.push(Instance {
                    mesh,
                    transform: *transform,
                });
            }
        }
        let route: Vec<[f32; 10]> = lines(d.join("Route.csv"))?;
        ensure!(
            route.len() == 2195
                && route
                    .iter()
                    .enumerate()
                    .all(|(i, p)| p[0] == i as f32 - 144.),
            "unexpected road"
        );
        let mut lights = vec![];
        for [x, y, z, w, _] in lines(d.join("Lamps.csv"))? {
            let color = if w == 1. {
                Vec3::new(1., 0.493, 0.198)
            } else {
                Vec3::new(0.805, 0.893, 1.)
            };
            let power = match w as u32 {
                3 => 1395.,
                1 => 648.,
                2 => 250.,
                _ => 432.,
            };
            lights.push(Light {
                position: point(x, y, z),
                intensity: color * power * 0.000082,
                range: 32.,
                radius: 0.34,
                spot: Some((Vec3::NEG_Y, 68f32.to_radians().cos())),
            })
        }
        println!("{} original meshes, {sum} triangles, {} finishes, {} placements, {} lamps, {} route samples",num,mats.len(),entries.len(),lights.len(),route.len());
        Ok(Self {
            fixed,
            models,
            lights,
            route,
        })
    }
    pub fn place(&self, instances: &mut Vec<Instance>, key: &str, transform: Affine3A) {
        for &mesh in &self.models[key] {
            instances.push(Instance { mesh, transform });
        }
    }
}
