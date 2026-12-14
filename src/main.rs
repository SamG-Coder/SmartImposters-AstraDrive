#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]
mod assets;
mod audio;
mod sony;
use akari::{
    glam::{Affine3A, Quat, Vec3},
    winit::{
        application::ApplicationHandler,
        dpi::PhysicalSize,
        event::{ElementState, WindowEvent},
        event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
        keyboard::{KeyCode, KeyCode::*, PhysicalKey},
        window::{Fullscreen, Window, WindowId},
    },
    Camera, FrameDesc, Instance, Light, Renderer, RendererOptions,
};
use anyhow::{ensure, Context, Result};
use assets::{point, Assets};
use std::f32::consts::PI;
use std::{
    collections::HashSet,
    env,
    path::{Path, PathBuf},
    time::Instant,
};
const CHECKS: [f32; 6] = [2.38, 17.68, 30.12, 33.75, 45.22, 53.];
fn opt(s: &str) -> Option<String> {
    env::args().skip_while(|v| v != s).nth(1)
}
fn flag(s: &str) -> bool {
    env::args().any(|a| a == s)
}
fn smooth(t: f32, a: f32, b: f32) -> f32 {
    let k = ((t - a) / (b - a)).clamp(0., 1.);
    k * k * (3. - 2. * k)
}
fn distance(t: f32) -> f32 {
    let ramp = |a: f32, b: f32| {
        if t > b {
            t - (a + b) * 0.5
        } else {
            0.5 * (t - a).max(0.).powi(2) / (b - a)
        }
    };
    32. * t - 15.2 * ramp(28., 35.) + 7.2 * ramp(45., 51.)
}
fn drift(t: f32) -> f32 {
    -3.57 * smooth(t, 3.4, 6.9) + 3.56 * smooth(t, 16.6, 20.1) + 0.084 * (1.22 * t).sin()
}
#[derive(Clone, Copy)]
struct Car {
    model: usize,
    x: f32,
    y: f32,
    v: f32,
    opposite: bool,
    exit: bool,
}
fn traffic(t: f32) -> Vec<Car> {
    let mut list = vec![];
    let van = |t: f32| {
        distance(t) + 19. + 0.23 * (35. - t).max(0.).powi(2) + 0.035 * (t - 47.).max(0.).powi(2)
    };
    list.push(Car {
        model: 3,
        x: van(t),
        y: 3.64 * (1. - smooth(t, 23., 28.)) + 0.06 * t.cos(),
        v: (van(t + 0.05) - van(t)) / 0.05,
        opposite: false,
        exit: false,
    });
    for (model, s, v, y) in [
        (0, 88., 21.5, 0.08),
        (4, 104., 17.7, 3.61),
        (6, 137., 18., 3.63),
        (2, 187., 18.8, 0.13),
        (7, 243., 16., 3.79),
        (8, 353., 17., -3.68),
        (1, 46., 17.6, 3.77),
        (5, 412., 16., -3.61),
        (2, 1178., 8.12, -0.2),
        (0, 1470., 3.98, 0.08),
        (6, 1640., 0., 3.64),
        (1, 1671., 0., -3.65),
        (8, 1755., 0., 0.),
        (4, 547., 15.4, 3.73),
        (6, 679., 15.4, 3.73),
    ] {
        list.push(Car {
            model,
            x: s + v * t,
            v,
            y: y + (0.44 * t + list.len() as f32 * 4.).sin() * 0.115,
            opposite: false,
            exit: list.len() >= 14,
        });
    }
    for i in 0..44 {
        let v = 19. + (i % 3) as f32 * 4.;
        list.push(Car {
            model: (i * 7 + 1) % 9,
            x: 46. + 57. * i as f32 - v * t,
            y: ((i * 5 % 3) as f32 - 1.) * 3.65,
            v: -v,
            opposite: true,
            exit: false,
        });
    }
    list
}
struct Game {
    r: Renderer,
    win: Window,
    assets: Assets,
    instances: Vec<Instance>,
    cam: Camera,
    t: f32,
    s: f32,
    y: f32,
    v: f32,
    heading: f32,
    steer: f32,
    view: u32,
    auto: bool,
    paused: bool,
    keys: HashSet<KeyCode>,
    pad: Option<sony::SonyPad>,
    last: Instant,
    measure: Instant,
    frames: u32,
    audio: Option<audio::Audio>,
    ui: Option<akari::Ui>,
    help: bool,
    exposure: f32,
    previous: Vec<Car>,
    lane: Option<f32>,
}
impl Game {
    fn new(el: &ActiveEventLoop, hidden: bool) -> Result<Self> {
        let base = env::current_exe()?
            .parent()
            .context("application directory")?
            .to_path_buf();
        let root = opt("--project")
            .or_else(|| env::var("ASTRA_PROJECT").ok())
            .map(PathBuf::from)
            .or_else(|| {
                base.ancestors()
                    .map(|d| d.join("scene"))
                    .find(|d| d.join("Content/Data/Route.csv").is_file())
            })
            .context("Keep the scene folder beside AstraDrive.exe")?;
        // Preserve normal drive paths for the native NGX library search.
        let root = std::path::absolute(root)?;
        let app_root = root.parent().context("scene folder")?;
        let dlls = env::var_os("AKARI_DLSS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| app_root.join("assets/dlss"));
        env::set_var("AKARI_DLSS_DIR", dlls);
        let cache = env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(env::temp_dir)
            .join("SmartImposters-AstraDrive");
        let local = cache.join("assets");
        std::fs::create_dir_all(local.join("cache"))?;
        // Akari's disk texture cache is relative to the working directory.
        env::set_current_dir(cache)?;
        if !flag("--micromaps") {
            env::set_var("AKARI_NO_OMM", "1");
        }
        env::set_var("CITY_CLOUDS", local.join("cache/cloud_noise.bin"));
        env::set_var("CITY_CACHE", local.join("cache/impostors"));
        env::set_var("AKARI_TEX_MAX", "8192");
        let win = el.create_window(
            Window::default_attributes()
                .with_title(
                    "Astra Drive    |    Loading the city    |    NVIDIA® DLSS Ray Reconstruction",
                )
                .with_visible(!hidden)
                .with_active(!hidden)
                .with_inner_size(PhysicalSize::new(1600, 900)),
        )?;
        let mut r = Renderer::new(
            &win,
            RendererOptions {
                vsync: !hidden,
                dlss: if flag("--taa") { None } else { Some(1) },
                bounces: 3,
                ..Default::default()
            },
        )?;
        let assets = Assets::load(&root, &mut r)?;
        r.set_object_motion(true);
        let instances = assets.fixed.clone();
        let mut g = Self {
            r,
            win,
            assets,
            instances,
            cam: Camera {
                far: 4000.,
                ..Default::default()
            },
            t: 0.,
            s: 0.,
            y: 0.,
            v: 0.,
            heading: 0.,
            steer: 0.,
            auto: true,
            paused: false,
            keys: HashSet::new(),
            pad: if hidden { None } else { sony::SonyPad::new() },
            last: Instant::now(),
            measure: Instant::now(),
            frames: 0,
            view: opt("--view").and_then(|s| s.parse().ok()).unwrap_or(0),
            exposure: opt("--ev").and_then(|s| s.parse().ok()).unwrap_or(0.),
            audio: if hidden || flag("--mute") {
                None
            } else {
                audio::Audio::open(&root)
                    .map_err(|e| eprintln!("Audio unavailable: {e}"))
                    .ok()
            },
            ui: if hidden {
                None
            } else {
                Some(akari::Ui::new()?)
            },
            help: false,
            previous: vec![],
            lane: None,
        };
        g.seek(opt("--time").and_then(|s| s.parse().ok()).unwrap_or(0.));
        if flag("--drive") {
            g.auto = false;
            g.v = 0.;
        }
        if !hidden {
            g.win.set_maximized(true);
        }
        Ok(g)
    }
    fn seek(&mut self, t: f32) {
        self.t = t;
        self.s = distance(t);
        self.y = drift(t);
        self.v = (distance(t + 0.05) - self.s) * 20.;
        self.heading = ((drift(t + 0.05) - self.y) * 20. / self.v.max(1.)).atan();
        self.steer = 0.;
        self.auto = true;
        self.previous = traffic(t);
        self.lane = None;
        self.r.reset_history();
    }
    fn track(&self, s: f32) -> [f32; 10] {
        let q = (s + 144.).clamp(0., 2193.99);
        let i = q as usize;
        let a = self.assets.route[i];
        let b = self.assets.route[i + 1];
        std::array::from_fn(|k| a[k] + (b[k] - a[k]) * q.fract())
    }
    fn road(&self, s: f32, y: f32, heading: f32, mode: i32) -> Affine3A {
        let center = |u: f32| {
            let a = self.track(u);
            let side = if mode < 0 {
                a[6] + y
            } else if mode > 0 {
                a[8]
            } else {
                y
            };
            let rise = if mode < 0 {
                a[7]
            } else if mode > 0 {
                a[9]
            } else {
                0.
            };
            point(
                a[1] - a[4].sin() * side,
                a[2] + a[4].cos() * side,
                a[3] + rise,
            )
        };
        let d = (center(s + 1.25) - center(s - 1.25)).normalize() * if mode < 0 { -1. } else { 1. };
        let rot =
            Quat::from_rotation_y(-d.x.atan2(-d.z) - heading) * Quat::from_rotation_x(d.y.asin());
        Affine3A::from_rotation_translation(rot, center(s))
    }
    fn allowed(&self, c: &Car) -> bool {
        c.x > -96.
            && c.x < 1960.
            && if c.opposite {
                c.x < 1196.
            } else if c.exit {
                c.x < 1170.
            } else {
                c.y.abs() < self.track(c.x)[5] - 1.04
            }
    }
    fn tick(&mut self, dt: f32) {
        if self.paused {
            return;
        }
        let down = |k| self.keys.contains(&k);
        let mut turn = (down(KeyD) || down(ArrowRight)) as u8 as f32
            - (down(KeyA) || down(ArrowLeft)) as u8 as f32;
        let mut gas = (down(KeyW) || down(ArrowUp)) as u8 as f32;
        let mut stop = (down(KeyS) || down(ArrowDown) || down(Space)) as u8 as f32;
        if let Some(p) = self.pad.as_mut().and_then(|p| p.read()) {
            if p.dpad_down() {
                self.seek(0.);
                return;
            }
            if p.axis(0).abs() > 0.04 {
                turn = p.stick(0).x
            }
            gas = gas.max(p.trigger(1));
            stop = stop.max(p.trigger(0));
        }
        if turn != 0. || stop > 0. || gas > 0. {
            self.auto = false;
            self.lane = None;
        }
        self.t += dt;
        let mut bots = traffic(self.t);
        let old = self.s;
        // Actors behind the driver can brake and queue instead of overtaking through the body.
        for i in 0..bots.len() {
            let c = &self.previous[i];
            if c.opposite || !self.allowed(c) {
                continue;
            }
            let limit = |x: f32, y: f32, v: f32| {
                if x > c.x && (y - c.y).abs() < 2.24 {
                    (v + ((x - c.x) - 7. - v * 0.5) * 0.75).max(0.)
                } else {
                    100.
                }
            };
            let mut safe = limit(self.s, self.y, self.v);
            for a in &self.previous {
                if !a.opposite && self.allowed(a) && (a.exit == c.exit || c.x < 880.) {
                    safe = safe.min(limit(a.x, a.y, a.v));
                }
            }
            let target = bots[i].v.min(safe);
            bots[i].v = target.clamp((c.v - 12. * dt).max(0.), c.v + 3. * dt);
            bots[i].x = c.x + dt * bots[i].v;
        }
        let relevant: Vec<_> = bots
            .iter()
            .filter(|c| !c.opposite && self.allowed(c))
            .collect();
        let ahead = |lane: f32| {
            relevant
                .iter()
                .copied()
                .filter(|c| (!c.exit || c.x < 885.) && c.x > old && (c.y - lane).abs() < 2.22)
                .min_by(|a, b| a.x.total_cmp(&b.x))
        };
        let limit = self.track(old)[5] - 1.09;
        let dy;
        if self.auto {
            let mut dest = drift(self.t);
            if let Some(lane) = self.lane {
                dest = lane;
                if (self.y - lane).abs() < 0.06 && self.track(old + self.v * 3.)[5] < 4.9 {
                    self.lane = None;
                    dest = 0.;
                }
            }
            if let Some(c) = ahead(self.y) {
                let closing = self.v - c.v;
                if closing > 0.6
                    && c.x - self.s < 14. + closing * 4.5
                    && (dest - self.y).abs() < 1.8
                {
                    for lane in [0., -3.62f32, 3.62] {
                        if (lane < 0. && old < 101.)
                            || (self.y - lane).abs() < 2.9
                            || (self.y - lane).abs() > 4.6
                            || self.track(old + 4. * self.v)[5] < lane.abs() + 1.12
                        {
                            continue;
                        }
                        if bots.iter().all(|a| {
                            a.opposite
                                || !self.allowed(a)
                                || (a.y - lane).abs() > 2.4
                                || ((a.x - self.s).abs() > 9.
                                    && (a.x - self.s + (a.v - self.v) * 3.6).abs() > 12.
                                    && (a.x - self.s) * (a.x - self.s + (a.v - self.v) * 3.6) > 0.)
                        }) {
                            dest = lane;
                            self.lane = Some(lane);
                            break;
                        }
                    }
                }
            }
            dest = dest.clamp(-limit, limit);
            dy = (dest - self.y).clamp(-dt * 1.76, dt * 1.76);
            let desired = (distance(self.t + 0.1) - distance(self.t)) * 10.;
            self.v = desired.clamp(self.v - 4.5 * dt, self.v + 6.5 * dt).max(0.);
            self.heading += ((dy / dt / self.v.max(5.)).atan() - self.heading) * (dt * 8.).min(1.);
            self.steer = self.heading * 2.7;
        } else {
            self.v = (self.v + dt * (8.45 * gas - 15.6 * stop - 0.46 - 0.0023 * self.v * self.v))
                .clamp(0., 66.);
            self.steer += (turn - self.steer) * (dt * 9.).min(1.);
            let a = self.steer * 0.435 / (1. + 0.0036 * self.v * self.v);
            self.heading = (self.heading + self.v * dt / 2.7 * a.tan())
                * (-dt * if turn == 0. { 4.6 } else { 2.25 }).exp();
            self.heading = self.heading.clamp(-0.55, 0.55);
            dy = dt * self.v * self.heading.sin();
        }
        if let Some(c) = ahead(self.y + dy) {
            let gap = c.x - self.s;
            let safe = (c.v * c.v + 2. * 9. * (gap - 7. - 0.39 * c.v).max(0.)).sqrt();
            if self.v > safe {
                self.v = safe.max(self.v - 13. * dt);
            }
            self.v = self.v.min(((gap - 5.85) / dt).max(0.));
        }
        let travel = self.v * dt * self.heading.cos();
        self.s += travel;
        let edge = self.track(self.s)[5] - 1.09;
        if !bots.iter().any(|c| {
            !c.opposite
                && self.allowed(c)
                && (c.x - self.s).abs() < 5.75
                && (c.y - self.y - dy).abs() < 2.22
                && (!c.exit || c.x < 885.)
        }) {
            // Keep clear of the lane closed by the maintenance trailer and drums.
            let work = smooth(self.s, 42., 74.) * (1. - smooth(self.s, 82., 105.));
            self.y = (self.y + dy).clamp((-edge).max(-5. + 3.78 * work), edge);
        }
        if (self.y.abs() - edge).abs() < 0.001 && self.heading.signum() == self.y.signum() {
            self.heading = 0.;
        }
        self.previous = bots;
        if self.s > 1830. {
            self.seek(0.);
        }
    }
    fn draw(&mut self, dt: f32, capture: bool) -> Result<Option<Vec<u8>>> {
        let s = self.s;
        let base = self.road(s, self.y, self.heading, 0);
        let loc = base.transform_point3(Vec3::ZERO);
        let turn = self.track(s + 4.)[4] - self.track(s - 4.)[4];
        let back = 6.57 + (turn.abs() * 9.).min(1.01) + 0.68 * smooth(s, 938., 1075.);
        let f = self.road(s - 2., 0., 0., 0).transform_vector3(Vec3::NEG_Z);
        let right = self.road(s, 0., 0., 0).transform_vector3(Vec3::X);
        let mut eye = loc - f * back
            + Vec3::Y * 1.984
            + right * ((turn * 3.13).clamp(-0.77, 0.77) - 0.29 * self.steer);
        let dir = match self.view {
            1 => {
                eye = base.transform_point3(point(0.9, 0., 1.25));
                base.transform_vector3(Vec3::NEG_Z) - Vec3::Y * 0.035
            }
            2 => {
                eye = base.transform_point3(point(6.13, 1.54, 1.66));
                loc + Vec3::Y * 0.72 - eye
            }
            3 => {
                eye = base.transform_point3(point(-8.84, 1.43, 3.47));
                base.transform_point3(point(6.42, 0., 0.93)) - eye
            }
            4 => {
                eye = base.transform_point3(point(1.58, 3.88, 1.43));
                loc + Vec3::Y * 0.83 - eye
            }
            _ => {
                Quat::from_rotation_y(-0.22 * self.heading - turn * 0.41) * f
                    + Vec3::Y * (-0.0637 - 0.26 * f.y)
            }
        }
        .normalize();
        self.cam.position = eye;
        self.cam.yaw = dir.x.atan2(-dir.z);
        self.cam.pitch = dir.y.asin();
        let (w, h) = self.r.extent();
        self.cam.fov_y =
            2. * ((38.9f32.to_radians()).tan() * (h as f32) / (w.max(1) as f32)).atan();
        self.instances.truncate(self.assets.fixed.len());
        let a = &self.assets;
        let nodes = &mut self.instances;
        for name in ["GT", "GT_Glass"] {
            a.place(nodes, name, base);
        }
        a.place(nodes, "Sky", Affine3A::from_translation(loc));
        a.place(
            nodes,
            "Shade",
            base * Affine3A::from_translation(Vec3::Y * 0.0265),
        );
        for i in 0..4 {
            let k = if i % 2 == 0 { 1. } else { -1. };
            let hub = if i < 2 {
                point(-1.36, k * 0.859, 0.355)
            } else {
                point(1.34, k * 0.847, 0.355)
            };
            let q = Quat::from_rotation_y(
                (if k < 0. { PI } else { 0. }) - if i >= 2 { self.steer * 0.3665 } else { 0. },
            ) * Quat::from_rotation_x(-k * s / 0.355);
            a.place(
                nodes,
                "Rim",
                base * Affine3A::from_rotation_translation(q, hub),
            );
        }
        let mut lamps = Vec::with_capacity(16);
        for k in [-1., 1.] {
            lamps.push(Light {
                position: base.transform_point3(point(2.33, 0.58 * k, 0.57)),
                radius: 0.075,
                spot: Some((
                    base.transform_vector3(point(1., 0.082 * k, -0.058))
                        .normalize(),
                    0.829,
                )),
                intensity: Vec3::new(0.79, 0.885, 1.) * 0.163,
                range: 59.,
            });
        }
        lamps.push(Light {
            position: base.transform_point3(point(-2.52, 0., 0.65)),
            radius: 0.11,
            spot: None,
            intensity: Vec3::new(1., 0.004, 0.002) * 0.000012,
            range: 2.45,
        });
        for c in &self.previous {
            // Stable slots retain exact previous transforms for DLSS motion vectors.
            let visible = self.allowed(c) && c.x > s - 100. && c.x < s + 565.;
            let tr = if visible {
                self.road(
                    c.x,
                    c.y,
                    0.,
                    if c.opposite {
                        -1
                    } else if c.exit {
                        1
                    } else {
                        0
                    },
                )
            } else {
                Affine3A::from_translation(Vec3::new(0., -30000., 0.))
            };
            let m = format!("Traffic{}", c.model);
            a.place(&mut self.instances, &m, tr);
            a.place(&mut self.instances, &(m + "_Glass"), tr);
            a.place(
                &mut self.instances,
                "Shade",
                tr * Affine3A::from_translation(Vec3::Y * 0.0281),
            );
            let dist = (c.x - s).abs();
            if visible && dist < 98. && lamps.len() < 16 {
                lamps.push(Light {
                    position: tr.transform_point3(point(2.55, 0., 0.67)),
                    radius: 0.15,
                    spot: Some((
                        tr.transform_vector3(point(1., 0., -0.072)).normalize(),
                        0.848,
                    )),
                    intensity: Vec3::new(0.72, 0.82, 1.) * (0.08 * (1. - smooth(dist, 50., 98.))),
                    range: 42.,
                });
            }
        }
        let moon = Vec3::new(-0.34, 0.81, -0.5).normalize();
        if let Some(ui) = self.ui.as_mut() {
            ui.begin(w, h);
            if self.help || self.paused {
                let k = ui.scale().min(w as f32 / 800.).max(0.20);
                let ink = akari::Rgba(235, 240, 245, 255);
                let mint = akari::Rgba(129, 226, 213, 255);
                ui.rect(
                    52. * k,
                    54. * k,
                    578. * k,
                    325. * k,
                    akari::Rgba(6, 14, 24, 230),
                );
                ui.rect(52. * k, 54. * k, 5. * k, 325. * k, mint);
                ui.text(
                    80. * k,
                    70. * k,
                    34. * k,
                    ink,
                    if self.paused { "Paused" } else { "Astra Drive" },
                );
                for (i, line) in [
                    "WASD or arrows     Drive and steer",
                    "Space     Brake                 Tab     Guided drive",
                    "C     Camera                       R     Restart",
                    "1–6     Jump to a view      F11     Fullscreen",
                    "P or Esc     Pause              F1     Controls",
                ]
                .iter()
                .enumerate()
                {
                    ui.text(80. * k, (126. + i as f32 * 34.) * k, 22. * k, ink, line);
                }
                ui.text(
                    80. * k,
                    317. * k,
                    19. * k,
                    mint,
                    if self.r.dlss_mode().is_some() {
                        "Akari   /   NVIDIA® DLSS Ray Reconstruction   /   Quality"
                    } else {
                        "Akari    /    Temporal AA    /    DLSS inactive"
                    },
                );
                ui.text(
                    80. * k,
                    344. * k,
                    16. * k,
                    ink,
                    "SmartImposters   /   SamG-Coder    +    TreeGen    +    BlenderCLI",
                );
            }
        }
        self.r.render(&FrameDesc {
            camera: &self.cam,
            sun_dir: -moon,
            sun_illuminance: 0.,
            moon_dir: moon,
            moon_illuminance: 0.000009,
            stars: 0.,
            altitude: eye.y + 250.,
            ground_albedo: 0.18,
            cloud_cover: 0.,
            latitude: -36.6,
            haze: 9.,
            instances: &self.instances,
            groups: &[],
            lights: &a.lights,
            vehicle_lights: &lamps,
            vehicle: [[0.; 4]; 10],
            overlay: &[],
            weather: [0.; 4],
            time: self.t,
            dt,
            exposure_ev: self.exposure,
            debug: 0,
            capture,
            ui: self.ui.as_ref(),
        })
    }
    fn check_drive(&mut self) -> Result<()> {
        ensure!(self.r.dlss_mode() == Some(1), "DLSS Quality unavailable");
        self.seek(0.);
        self.paused = true;
        self.tick(1. / 60.);
        ensure!(self.s == 0., "pause advanced the simulation");
        self.paused = false;
        for scenario in [0, 1, 2, 3] {
            self.seek(0.);
            let mut closest = f32::INFINITY;
            let mut max_step = 0f32;
            let mut left = 0f32;
            let mut right = 0f32;
            let mut contacts = 0;
            let mut last = None;
            if scenario != 0 {
                self.auto = false;
                self.v = 0.;
            }
            for i in 0..(120 * 60) {
                if scenario != 0 {
                    if i == 0 {
                        self.keys.insert(KeyW);
                    }
                    if scenario == 1 {
                        if i == 125 {
                            self.keys.insert(KeyD);
                        }
                        if i == 145 {
                            self.keys.remove(&KeyD);
                        }
                        if i == 172 {
                            self.keys.insert(KeyA);
                        }
                        if i == 197 {
                            self.keys.remove(&KeyA);
                        }
                    }
                    if i == if scenario == 1 {
                        300
                    } else if scenario == 2 {
                        1860
                    } else {
                        450
                    } {
                        self.keys.clear();
                        self.key(Tab);
                    }
                }
                let before = self.s;
                self.tick(1. / 60.);
                if self.s < before - 100. {
                    break;
                }
                max_step = max_step.max(self.s - before);
                left = left.min(self.y);
                right = right.max(self.y);
                ensure!(
                    self.s.is_finite() && self.y.abs() <= self.track(self.s)[5] - 1.082,
                    "invalid road position"
                );
                for (idx, c) in self.previous.iter().enumerate() {
                    if c.opposite || !self.allowed(c) || (c.exit && c.x > 900.) {
                        continue;
                    }
                    if (c.y - self.y).abs() < 2.18 {
                        closest = closest.min((c.x - self.s).abs());
                        if (c.x - self.s).abs() < 5.33 {
                            contacts += 1;
                            if last != Some(idx) {
                                println!(
                                    "Overlap id={idx} t={} [{},{}] vs [{},{}]",
                                    self.t, self.s, self.y, c.x, c.y
                                );
                                last = Some(idx);
                            }
                        }
                    }
                }
                if i % 360 == 0 && scenario == 0 {
                    println!(
                        "Route {:.1} s={:.2} y={:.2} v={:.2}",
                        self.t, self.s, self.y, self.v
                    );
                }
            }
            println!("DRIVE CHECK {scenario} end={:.2} max_step={max_step:.3} left={left:.2} right={right:.2} nearest={closest:.3} contacts={contacts}",self.s);
            ensure!(
                contacts == 0 && max_step < 1.2 && self.s < 1.,
                "route blocked or invalid contact"
            );
        }
        Ok(())
    }
    fn shot(&mut self, path: &Path) -> Result<()> {
        for _ in 0..65 {
            self.draw(1. / 60., false)?;
        }
        let p = self.draw(1. / 60., true)?.context("empty frame")?;
        let (w, h) = self.r.extent();
        let mut enc =
            png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(path)?), w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()?.write_image_data(&p)?;
        println!(
            "Still {}x{} at station {:.1} DLSS {:?} {} instances",
            w,
            h,
            self.s,
            self.r.dlss_mode(),
            self.instances.len()
        );
        Ok(())
    }
    fn live(&mut self) -> Result<()> {
        let now = Instant::now();
        let dt = now
            .duration_since(self.last)
            .as_secs_f32()
            .clamp(0.0001, 0.068);
        self.last = now;
        let steps = (dt * 90.).ceil() as usize;
        for _ in 0..steps {
            self.tick(dt / steps as f32);
        }
        if let Some(audio) = &self.audio {
            audio.send(self.t, self.v, self.auto, self.paused);
        }
        self.draw(dt, false)?;
        self.frames += 1;
        let elapsed = self.measure.elapsed().as_secs_f32();
        if elapsed > 0.6 {
            self.win.set_title(&format!("Astra Drive   |   {}   {:.0} km/h   |   WASD Drive    Tab Auto    C View    P Pause    R Reset    1–6 Jump    F1 Help   |   {:.0} fps",if self.paused{"Paused"}else if self.auto{"Auto"}else{"Manual"},self.v*3.6,self.frames as f32/elapsed));
            self.frames = 0;
            self.measure = now;
        }
        Ok(())
    }
    fn key(&mut self, k: KeyCode) {
        match k {
            F1 => self.help = !self.help,
            KeyP | Escape => {
                self.paused = !self.paused;
                self.keys.clear();
                self.win.set_cursor_visible(self.paused);
            }
            KeyC => {
                self.view = (self.view + 1) % 5;
                self.r.reset_history();
            }
            KeyR => {
                self.seek(0.);
                self.paused = false;
            }
            Tab => {
                self.auto = !self.auto;
                self.lane = None;
            }
            F11 | Enter => self.win.set_fullscreen(if self.win.fullscreen().is_some() {
                None
            } else {
                Some(Fullscreen::Borderless(None))
            }),
            _ => {
                if let Some(i) = [Digit1, Digit2, Digit3, Digit4, Digit5, Digit6]
                    .iter()
                    .position(|&a| a == k)
                {
                    self.seek(CHECKS[i]);
                }
            }
        }
    }
}
#[derive(Default)]
struct App {
    g: Option<Game>,
    err: Option<anyhow::Error>,
}
impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.g.is_some() {
            return;
        }
        let result = (|| -> Result<()> {
            let gallery = opt("--gallery").map(std::path::absolute).transpose()?;
            let out = opt("--shot").map(|p| std::path::absolute(p).unwrap());
            let mut g = Game::new(
                el,
                out.is_some() || flag("--gallery") || flag("--check-drive"),
            )?;
            if !flag("--taa") || flag("--require-dlss") || flag("--check-drive") {
                ensure!(g.r.dlss_mode()==Some(1),"NVIDIA DLSS Ray Reconstruction could not start. Use an RTX GPU and current driver. Extract the full Windows ZIP including assets/dlss/nvngx_dlssd.dll.");
            }
            if flag("--check-drive") {
                g.check_drive()?;
                el.exit();
            } else if let Some(dir) = gallery {
                std::fs::create_dir_all(&dir)?;
                for (i, t) in CHECKS.into_iter().enumerate() {
                    g.seek(t);
                    g.shot(&dir.join(format!("view{}.png", i + 1)))?;
                }
                for v in [2, 4] {
                    g.seek(CHECKS[0]);
                    g.view = v;
                    g.r.reset_history();
                    g.shot(&dir.join(format!("glass{v}.png")))?;
                }
                el.exit();
            } else if let Some(path) = out {
                g.shot(&path)?;
                el.exit();
            } else {
                g.win.request_redraw();
                self.g = Some(g);
            }
            Ok(())
        })();
        if let Err(e) = result {
            self.err = Some(e);
            el.exit();
        }
    }
    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(g) = &mut self.g else { return };
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(s) => g.r.resize(s.width, s.height),
            WindowEvent::Focused(false) => g.keys.clear(),
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(k) = event.physical_key {
                    if event.state == ElementState::Pressed {
                        if g.keys.insert(k) {
                            g.key(k)
                        }
                    } else {
                        g.keys.remove(&k);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = g.live() {
                    self.err = Some(e);
                    el.exit();
                } else {
                    g.win.request_redraw();
                }
            }
            _ => {}
        }
    }
}
fn run() -> Result<()> {
    let mut app = App::default();
    let el = EventLoop::new()?;
    el.set_control_flow(ControlFlow::Wait);
    el.run_app(&mut app)?;
    if let Some(error) = app.err {
        return Err(error);
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e:#}");
        #[cfg(windows)]
        if !flag("--shot") && !flag("--gallery") && !flag("--check-drive") {
            #[link(name = "user32")]
            extern "system" {
                fn MessageBoxW(
                    window: usize,
                    text: *const u16,
                    caption: *const u16,
                    kind: u32,
                ) -> i32;
            }
            let msg: Vec<u16> = format!("{e:#}").encode_utf16().chain(Some(0)).collect();
            let title: Vec<u16> = "Astra Drive".encode_utf16().chain(Some(0)).collect();
            // Both NUL-terminated UTF-16 buffers stay live until this call returns.
            unsafe {
                MessageBoxW(0, msg.as_ptr(), title.as_ptr(), 0x10);
            }
        }
        std::process::exit(1);
    }
}
