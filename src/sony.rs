//! A PlayStation controller, read directly. (From AussieOutback4x4 apps/viewer/src/sony.rs.)
//!
//! Windows shows the game a PlayStation controller only as a bare HID device: its own gamepad
//! API, which `gilrs` reads, lists none at all for a DualSense on many machines, unless some
//! other program is standing in for it as an Xbox pad. So this reads the controller's own
//! reports: a DualSense or a DualShock 4, by USB or by Bluetooth, with nothing else installed.
//!
//! Each report holds the two sticks, the two triggers as how far they are pulled, and a bit for
//! each button. They are handed to the game under the standard layout's names
//! (`solstice_game::input`): cross is `south`, circle `east`, square `west`, triangle `north`.

use hidapi::{BusType, HidApi, HidDevice};

const SONY: u16 = 0x054C;
/// The controllers read, by product: whether each is a DualSense, and what it is called.
const PADS: [(u16, bool, &str); 5] = [
    (0x0CE6, true, "DualSense"),
    (0x0DF2, true, "DualSense Edge"),
    (0x05C4, false, "DualShock 4"),
    (0x09CC, false, "DualShock 4"),
    (0x0BA0, false, "DualShock 4 (wireless adaptor)"),
];
/// Seconds between looks for a controller, while none is plugged in.
const LOOK_EVERY: f32 = 2.0;

/// Which bytes of a report hold what.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    /// A DualSense's full report: sticks, then the triggers, then a counter, then buttons.
    DualSense,
    /// A DualShock 4's, and a DualSense's short report over Bluetooth: sticks, buttons, then
    /// the triggers.
    Classic,
}

/// What a report says the controller is doing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Report {
    pub sticks: [f32; 4],
    pub triggers: [f32; 2],
    /// The d-pad's direction, 0 for up and round clockwise to 7, or 8 let go; then the two
    /// bytes of buttons.
    pad: u8,
    pub faces: u8,
    pub others: u8,
}

/// Reads a report's bytes, or `None` if it is not one of a controller's state.
fn parse(bytes: &[u8], dualsense: bool, bluetooth: bool) -> Option<Report> {
    let (&id, rest) = bytes.split_first()?;
    let (layout, body) = match (id, dualsense, bluetooth) {
        // Over Bluetooth a DualSense's full report, and a DualShock's, carry a byte or two
        // of their own first.
        (0x31, true, _) => (Layout::DualSense, rest.get(1..)?),
        (0x01, true, false) => (Layout::DualSense, rest),
        (0x01, true, true) => (Layout::Classic, rest),
        (0x01, false, _) => (Layout::Classic, rest),
        (0x11, false, _) => (Layout::Classic, rest.get(2..)?),
        _ => return None,
    };
    let axis = |byte: u8| (f32::from(byte) - 127.5) / 127.5;
    let pull = |byte: u8| f32::from(byte) / 255.0;
    let (buttons, triggers) = match layout {
        Layout::DualSense => (body.get(7..9)?, body.get(4..6)?),
        Layout::Classic => (body.get(4..6)?, body.get(7..9)?),
    };
    Some(Report {
        sticks: [axis(body[0]), axis(body[1]), axis(body[2]), axis(body[3])],
        triggers: [pull(triggers[0]), pull(triggers[1])],
        pad: buttons[0] & 0x0F,
        faces: buttons[0] >> 4,
        others: buttons[1],
    })
}

/// Looks for a controller, and opens the first found.
fn look(api: &mut HidApi) -> Option<(HidDevice, bool, bool)> {
    if api.refresh_devices().is_err() {
        return None;
    }
    for info in api.device_list() {
        let Some(&(_, dualsense, name)) = PADS
            .iter()
            .find(|pad| info.vendor_id() == SONY && info.product_id() == pad.0)
        else {
            continue;
        };
        match info.open_device(api) {
            Ok(device) => {
                let bluetooth = matches!(info.bus_type(), BusType::Bluetooth);
                let _ = device.set_blocking_mode(false);
                eprintln!(
                    "controller: {name}, by {}",
                    if bluetooth { "Bluetooth" } else { "USB" }
                );
                return Some((device, dualsense, bluetooth));
            }
            Err(error) => eprintln!("{name}: can't be opened: {error}"),
        }
    }
    None
}

/// A PlayStation controller, if one is plugged in.
///
/// (RealisticDrive: looking for one lists every HID device on the machine, which took 120 ms
/// on the main thread every two seconds while none was plugged in: a hitch while driving. It
/// is looked for on a thread of its own, which hands over the controller once one is opened.)
pub struct SonyPad {
    /// The controller, whether it is a DualSense, and whether it is on Bluetooth.
    device: Option<(HidDevice, bool, bool)>,
    /// From the looking thread: a controller it has opened.
    found: std::sync::mpsc::Receiver<(HidDevice, bool, bool)>,
    /// Asks the looking thread to look (set while there is no controller).
    wanted: std::sync::Arc<std::sync::atomic::AtomicBool>,
    last: Report,
}

impl SonyPad {
    /// Ready to read one (looked for in the background).
    pub fn new() -> Option<Self> {
        use std::sync::atomic::{AtomicBool, Ordering};
        let (send, found) = std::sync::mpsc::channel();
        let wanted = std::sync::Arc::new(AtomicBool::new(true));
        let want = wanted.clone();
        std::thread::Builder::new()
            .name("pad look".into())
            .spawn(move || {
                let mut api = match HidApi::new() {
                    Ok(api) => api,
                    Err(error) => {
                        eprintln!("PlayStation controllers can't be read: {error}");
                        return;
                    }
                };
                loop {
                    if want.load(Ordering::Relaxed) {
                        if let Some(device) = look(&mut api) {
                            want.store(false, Ordering::Relaxed);
                            if send.send(device).is_err() {
                                return;
                            }
                        }
                    }
                    std::thread::sleep(std::time::Duration::from_secs_f32(LOOK_EVERY));
                }
            })
            .ok()?;
        Some(Self {
            device: None,
            found,
            wanted,
            last: Report::default(),
        })
    }

    /// Return the newest controller report, if connected.

    pub fn read(&mut self) -> Option<Report> {
        if self.device.is_none() {
            if let Ok(device) = self.found.try_recv() {
                self.device = Some(device);
            }
        }
        let Some((device, dualsense, bluetooth)) = &self.device else {
            return None;
        };
        // Every report that has come since the last frame: the latest is how it is now.
        let mut bytes = [0_u8; 128];
        loop {
            match device.read_timeout(&mut bytes, 0) {
                Ok(0) => break,
                Ok(count) => {
                    if let Some(report) = parse(&bytes[..count], *dualsense, *bluetooth) {
                        self.last = report;
                    }
                }
                Err(_) => {
                    // Unplugged: everything is let go, and it is looked for again.
                    eprintln!("controller: unplugged");
                    self.device = None;
                    self.last = Report::default();
                    self.wanted
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                    return None;
                }
            }
        }
        Some(self.last)
    }
}
impl Report {
    pub fn axis(self, i: usize) -> f32 {
        let v = self.sticks[i];
        let dead = if i < 2 { 0.085 } else { 0.15 };
        v.signum() * ((v.abs() - dead) / (1. - dead)).clamp(0., 1.)
    }
    pub fn dpad_down(self) -> bool {
        self.pad == 4
    }
    /// Circular dead zone avoids snapping diagonals towards a cardinal direction.
    pub fn stick(self, first: usize) -> glam::Vec2 {
        let v = glam::Vec2::new(self.sticks[first], self.sticks[first + 1]);
        let dead = if first == 0 { 0.105 } else { 0.14 };
        v.normalize_or_zero() * ((v.length() - dead) / (0.985 - dead)).clamp(0., 1.)
    }
    pub fn trigger(self, i: usize) -> f32 {
        ((self.triggers[i] - 0.025) / 0.975).clamp(0., 1.)
    }
}
#[test]
fn dualsense_reports() {
    let data = [1, 255, 128, 127, 128, 0, 128, 0, 0x88, 0x10];
    let usb = parse(&data, true, false).unwrap();
    assert_eq!(usb.axis(0), 1.);
    assert_eq!(usb.axis(1), 0.);
    assert_eq!(usb.faces, 8);
    assert_eq!(usb.others, 16);
    assert!((usb.trigger(1) - 0.49).abs() < 0.02);
    let mut bt = vec![0x31, 0];
    bt.extend(&data[1..]);
    assert_eq!(parse(&bt, true, true), Some(usb));
    let short = [1, 255, 128, 127, 128, 0x88, 0x10, 0, 0, 128];
    assert_eq!(parse(&short, true, true), Some(usb));
    assert_eq!(parse(&short[..6], true, true), None);
}
