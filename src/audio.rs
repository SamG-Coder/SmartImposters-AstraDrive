//! The guided stereo mix and the speed-scaled engine loop share one stream.
use anyhow::{ensure, Context, Result};
use cpal::{
    traits::{DeviceTrait, HostTrait, StreamTrait},
    FromSample, SampleFormat, SizedSample, Stream, StreamConfig,
};
use std::{
    fs,
    path::Path,
    sync::{
        atomic::{AtomicU32, Ordering::Relaxed},
        Arc,
    },
};
#[derive(Default)]
struct Bus {
    speed: AtomicU32,
    time: AtomicU32,
    mode: AtomicU32,
}
pub struct Audio {
    bus: Arc<Bus>,
    _stream: Stream,
}
impl Audio {
    pub fn open(root: &Path) -> Result<Self> {
        let read = |name: &str| -> Result<Vec<f32>> {
            let data = fs::read(root.join("Content/Data").join(name))?;
            ensure!(
                !data.is_empty() && data.len() % 4 == 0,
                "invalid stereo PCM"
            );
            Ok(data
                .chunks_exact(2)
                .map(|s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.)
                .collect())
        };
        let clips = [read("Cruise.pcm")?, read("Drive.pcm")?];
        let dev = cpal::default_host()
            .default_output_device()
            .context("no audio device")?;
        let cfg = dev.default_output_config()?;
        let bus = Arc::new(Bus::default());
        let stream = match cfg.sample_format() {
            SampleFormat::F32 => open::<f32>(&dev, &cfg.config(), bus.clone(), clips)?,
            SampleFormat::I16 => open::<i16>(&dev, &cfg.config(), bus.clone(), clips)?,
            SampleFormat::U16 => open::<u16>(&dev, &cfg.config(), bus.clone(), clips)?,
            _ => anyhow::bail!("unsupported audio format"),
        };
        stream.play()?;
        Ok(Self {
            bus,
            _stream: stream,
        })
    }
    pub fn send(&self, t: f32, v: f32, auto: bool, paused: bool) {
        self.bus.time.store(t.to_bits(), Relaxed);
        self.bus.speed.store(v.to_bits(), Relaxed);
        self.bus.mode.store(
            if paused {
                0
            } else if auto && t < 60. {
                2
            } else {
                1
            },
            Relaxed,
        );
    }
}
fn open<T: FromSample<f32> + SizedSample>(
    dev: &cpal::Device,
    cfg: &StreamConfig,
    bus: Arc<Bus>,
    clips: [Vec<f32>; 2],
) -> Result<Stream> {
    let step = 48000. / f64::from(cfg.sample_rate.0);
    let channels = cfg.channels as usize;
    let mut cursor = 0f64;
    let mut last = 0;
    let mut gain = 0f32;
    Ok(dev.build_output_stream(
        cfg,
        move |samples: &mut [T], _| {
            let mode = bus.mode.load(Relaxed);
            let v = f32::from_bits(bus.speed.load(Relaxed));
            let pos = f32::from_bits(bus.time.load(Relaxed)) as f64 * 48000.;
            let guided = mode == 2;
            if guided && (mode != last || (cursor - pos).abs() > 11040.) {
                cursor = pos;
            }
            if mode == 1 && mode != last {
                cursor = 0.;
            }
            let clip = &clips[usize::from(guided)];
            let len = clip.len() / 2;
            let volume = if guided {
                0.71
            } else {
                0.09 + 0.63 * (v / 20.).clamp(0., 1.)
            };
            let speed = if guided {
                1.
            } else {
                (0.36 + 0.024 * v).clamp(0.36, 1.64) as f64
            };
            if last != mode {
                gain = 0.;
            }
            last = mode;
            for frame in samples.chunks_exact_mut(channels) {
                let idx = cursor as usize % len;
                let next = (idx + 1) % len;
                let f = cursor.fract() as f32;
                for (c, out) in frame.iter_mut().enumerate() {
                    let c = c % 2;
                    *out = T::from_sample(
                        gain * ((1. - f) * clip[idx * 2 + c] + f * clip[next * 2 + c]),
                    );
                }
                if mode != 0 {
                    cursor = (cursor + speed * step) % len as f64;
                    gain += (volume - gain) * 0.003;
                }
            }
        },
        |e| eprintln!("Audio: {e}"),
        None,
    )?)
}
