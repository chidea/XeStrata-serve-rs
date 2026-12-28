// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! `serve/telemetry.py`' Intel `_Xe` + `_Zes` + `_CpuRamFallback` + `Telemetry` sampler:
//! the Monitor tab's GPU (load, temperature, VRAM, power, PCIe), CPU and RAM readings and
//! their one-minute `history` rings.  The AMD/NVIDIA classes, psutil, the `_xe_vram`
//! ioctl fallback (the sysman reading is the one Linux's sysfs does not give) and the
//! multi-card merge stay unported: this box serves one Intel card.

use std::collections::{HashMap, VecDeque};
use std::ffi::CString;
use std::os::raw::{c_int, c_uint, c_void};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};

/// `HISTORY` (telemetry.py:34): the seconds kept per series.
const HISTORY: usize = 60;

/// `LINK_GEN` (telemetry.py:243): the `current_link_speed` string's first word to a generation.
fn link_gen(speed: &str) -> Option<i64> {
    match speed {
        "2.5" => Some(1),
        "5.0" => Some(2),
        "8.0" => Some(3),
        "16.0" => Some(4),
        "32.0" => Some(5),
        "64.0" => Some(6),
        _ => None,
    }
}

/// `_read(path)` (telemetry.py:132): the file's trimmed text, or None.
fn read_str(path: &str) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// `_read(path)` with `conv=int`: the file's integer, or None.
fn read_i64(path: &str) -> Option<i64> {
    read_str(path)?.parse().ok()
}

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

// ---------------------------------------------------------------- the Level Zero sysman VRAM reading

/// `_ZesPciAddress` (telemetry.py:40): the device's PCI address as sysman reports it.
#[repr(C)]
struct ZesPciAddress {
    domain: u32,
    bus: u32,
    device: u32,
    function: u32,
}

/// `_ZesPciSpeed` (telemetry.py:44).
#[repr(C)]
struct ZesPciSpeed {
    gen: i32,
    width: i32,
    max_bandwidth: i64,
}

/// `_ZesPciProps` (telemetry.py:48): `zes_pci_properties_t`.
#[repr(C)]
struct ZesPciProps {
    stype: u32,
    pnext: *mut c_void,
    address: ZesPciAddress,
    max_speed: ZesPciSpeed,
    bw: u8,
    pkt: u8,
    replay: u8,
}

/// `_ZesMemState` (telemetry.py:55): `zes_mem_state_t`.
#[repr(C)]
struct ZesMemState {
    stype: u32,
    pnext: *mut c_void,
    health: i32,
    free: u64,
    size: u64,
}

/// `_Zes` (telemetry.py:60): the device's memory modules through `libze_loader.so.1`
/// (sysman, which the GPU runtime installs) - the VRAM reading sysfs does not give for
/// xe and i915.  `dlopen`/`dlsym` failure or an error line leaves `mems` empty: the
/// reading stays None, like Python's `except (OSError, AttributeError)`.
type FnInit = unsafe extern "C" fn(c_uint) -> c_int;
type FnDriverGet = unsafe extern "C" fn(*mut c_uint, *mut *mut c_void) -> c_int;
type FnDeviceGet = unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut *mut c_void) -> c_int;
type FnPciGet = unsafe extern "C" fn(*mut c_void, *mut ZesPciProps) -> c_int;
type FnEnumMems = unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut *mut c_void) -> c_int;
type FnMemState = unsafe extern "C" fn(*mut c_void, *mut ZesMemState) -> c_int;

struct Zes {
    mems: Vec<*mut c_void>,
    mem_state: Option<FnMemState>,
}

impl Default for Zes {
    fn default() -> Self {
        Zes {
            mems: Vec::new(),
            mem_state: None,
        }
    }
}

impl Zes {
    /// `_Zes.__init__(pci)` (:64-96): open the loader, find the device whose sysman PCI
    /// address matches, enumerate its memory modules.
    fn new(pci: &str) -> Self {
        let mut out = Zes::default();
        let Ok(lib) = CString::new("libze_loader.so.1") else {
            return out;
        };
        // SAFETY: RTLD_LAZY|RTLD_LOCAL on a process-global handle; every call below checks
        // its return code before using an out-param.
        unsafe {
            let handle = libc::dlopen(lib.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL);
            if handle.is_null() {
                return out;
            }
            let sym = |name: &str| -> Option<unsafe extern "C" fn() -> c_int> {
                let c = CString::new(name).ok()?;
                let p = libc::dlsym(handle, c.as_ptr());
                if p.is_null() {
                    None
                } else {
                    Some(std::mem::transmute(p))
                }
            };
            let (Some(init), Some(driver_get)) = (sym("zesInit"), sym("zesDriverGet")) else {
                return out;
            };
            let (Some(device_get), Some(pci_get)) =
                (sym("zesDeviceGet"), sym("zesDevicePciGetProperties"))
            else {
                return out;
            };
            let (Some(enum_mems), Some(mem_state)) =
                (sym("zesDeviceEnumMemoryModules"), sym("zesMemoryGetState"))
            else {
                return out;
            };
            let init: FnInit = std::mem::transmute(init);
            let driver_get: FnDriverGet = std::mem::transmute(driver_get);
            let device_get: FnDeviceGet = std::mem::transmute(device_get);
            let pci_get: FnPciGet = std::mem::transmute(pci_get);
            let enum_mems: FnEnumMems = std::mem::transmute(enum_mems);
            let mem_state: FnMemState = std::mem::transmute(mem_state);
            let mut n: c_uint = 0;
            if init(0) != 0 || driver_get(&mut n, std::ptr::null_mut()) != 0 || n == 0 {
                return out;
            }
            let mut drivers = vec![std::ptr::null_mut::<c_void>(); n as usize];
            if driver_get(&mut n, drivers.as_mut_ptr()) != 0 {
                return out;
            }
            for drv in drivers {
                let mut m: c_uint = 0;
                if device_get(drv, &mut m, std::ptr::null_mut()) != 0 {
                    continue;
                }
                let mut devs = vec![std::ptr::null_mut::<c_void>(); m as usize];
                device_get(drv, &mut m, devs.as_mut_ptr());
                for dev in devs {
                    let mut props = ZesPciProps {
                        stype: 0x2, // STYPE_PCI_PROPERTIES
                        pnext: std::ptr::null_mut(),
                        address: ZesPciAddress {
                            domain: 0,
                            bus: 0,
                            device: 0,
                            function: 0,
                        },
                        max_speed: ZesPciSpeed {
                            gen: 0,
                            width: 0,
                            max_bandwidth: 0,
                        },
                        bw: 0,
                        pkt: 0,
                        replay: 0,
                    };
                    if pci_get(dev, &mut props) != 0 {
                        continue;
                    }
                    let a = &props.address;
                    let addr = format!(
                        "{:04x}:{:02x}:{:02x}.{:x}",
                        a.domain, a.bus, a.device, a.function
                    );
                    if addr != pci {
                        continue;
                    }
                    let mut k: c_uint = 0;
                    enum_mems(dev, &mut k, std::ptr::null_mut());
                    let mut mods = vec![std::ptr::null_mut::<c_void>(); k as usize];
                    enum_mems(dev, &mut k, mods.as_mut_ptr());
                    out.mems = mods;
                    out.mem_state = Some(mem_state);
                    return out;
                }
            }
        }
        out
    }

    /// `_Zes.read()` (:113-130): `(used, total)` bytes over the modules, or `(None, None)`.
    fn read(&self) -> (Option<i64>, Option<i64>) {
        let mut free = 0u64;
        let mut total = 0u64;
        for mem in &self.mems {
            let mut st = ZesMemState {
                stype: 0x1E, // STYPE_MEM_STATE
                pnext: std::ptr::null_mut(),
                health: 0,
                free: 0,
                size: 0,
            };
            // SAFETY: `mem` is a live sysman handle from `new()`; the call checks its code.
            let Some(f) = self.mem_state else {
                return (None, None);
            };
            if unsafe { f(*mem, &mut st) } != 0 {
                return (None, None);
            }
            free += st.free;
            total += st.size;
        }
        if total > 0 {
            (Some((total - free) as i64), Some(total as i64))
        } else {
            (None, None)
        }
    }
}

// ---------------------------------------------------------------- the Intel card

/// `_Xe` (telemetry.py:243-375): one Intel GPU on the `xe`/`i915` driver, read from sysfs.
/// The L0 module handles are process-global and every access runs under `TEL`'s lock.
pub struct Xe {
    dev: String,
    pci: String,
    driver: String,
    hwmon: Option<String>,
    zes: Zes,
    /// `_prev` (:262): `(time, energy uJ)` of the last `read()` for the power delta.
    energy_prev: Option<(f64, Option<i64>)>,
    /// `_cycles` (:263): DRM client id -> (engine cycles, total cycles) at the last sample.
    cycles_prev: HashMap<String, (i64, i64)>,
}

unsafe impl Send for Xe {}

impl Xe {
    /// `_Xe.__init__` (:245-263): the first `/sys/class/drm/card<N>...` whose `device`'s
    /// `driver` basename is `xe` or `i915`.
    fn discover() -> Option<Self> {
        let mut cards: Vec<String> = std::fs::read_dir("/sys/class/drm")
            .ok()?
            .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
            .filter(|n| n.starts_with("card") && n[4..].starts_with(|c: char| c.is_ascii_digit()))
            .collect();
        cards.sort();
        for card in cards {
            let Ok(dev) = std::fs::canonicalize(format!("/sys/class/drm/{card}/device")) else {
                continue;
            };
            let driver = std::fs::canonicalize(dev.join("driver"))
                .ok()
                .and_then(|d| d.file_name().map(|f| f.to_string_lossy().into_owned()))
                .unwrap_or_default();
            if driver != "xe" && driver != "i915" {
                continue;
            }
            let pci = dev
                .file_name()
                .map(|f| f.to_string_lossy().into_owned())
                .unwrap_or_default();
            let mut hwmon: Option<String> = None;
            if let Ok(rd) = std::fs::read_dir(dev.join("hwmon")) {
                let mut names: Vec<String> = rd
                    .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
                    .filter(|n| n.starts_with("hwmon"))
                    .collect();
                names.sort();
                hwmon = names
                    .first()
                    .map(|n| format!("{}/hwmon/{n}", dev.to_string_lossy()));
            }
            return Some(Xe {
                dev: dev.to_string_lossy().into_owned(),
                pci: pci.clone(),
                driver,
                hwmon,
                zes: Zes::new(&pci),
                energy_prev: None,
                cycles_prev: HashMap::new(),
            });
        }
        None
    }

    /// `_Xe.name()` (:267-275): the product in udev's PCI hwdb (`hardware.py:50`), else the
    /// name in the system's PCI ID list (`_pci_ids_name` :142), else `GPU <device>`.
    fn name(&self) -> String {
        let device = read_str(&format!("{}/device", self.dev))
            .unwrap_or_default()
            .replace("0x", "");
        let vendor = read_str(&format!("{}/vendor", self.dev)).unwrap_or_default();
        let product = (|| {
            let v = u32::from_str_radix(vendor.trim().trim_start_matches("0x"), 16).ok()?;
            let d = u32::from_str_radix(device.trim(), 16).ok()?;
            let key = format!("pci:v{v:08x}d{d:08x}");
            for path in [
                "/usr/lib/udev/hwdb.d/20-pci-vendor-model.hwdb",
                "/etc/udev/hwdb.d/20-pci-vendor-model.hwdb",
            ] {
                let Ok(text) = std::fs::read_to_string(path) else {
                    continue;
                };
                let lines: Vec<&str> = text.lines().collect();
                for (i, line) in lines.iter().enumerate() {
                    if !line.to_lowercase().starts_with(&key) {
                        continue;
                    }
                    for value in lines[i + 1..(i + 5).min(lines.len())].iter() {
                        if !value.trim().is_empty()
                            && !value.starts_with(' ')
                            && !value.starts_with('\t')
                        {
                            break; // the next device's entry
                        }
                        let Some(rest) = value.trim().strip_prefix("ID_MODEL_FROM_DATABASE=")
                        else {
                            continue;
                        };
                        let name = rest.trim();
                        // `re.search(r"\[([^]]+)]\s*$", name)`: the board in the brackets.
                        let Some(open) = name.rfind('[') else {
                            return None;
                        };
                        if !name.ends_with(']') {
                            return None;
                        }
                        let product = name[open + 1..name.len() - 1].trim();
                        let p = product.to_lowercase();
                        return if p.starts_with("intel graphics")
                            || p.starts_with("graphics")
                            || p.starts_with("gpu")
                        {
                            None
                        } else {
                            Some(product.to_string())
                        };
                    }
                }
            }
            None
        })();
        let ids = product.or_else(|| {
            let v = vendor.to_lowercase().replace("0x", "");
            let d = device.to_lowercase().replace("0x", "");
            if v.is_empty() || d.is_empty() {
                return None;
            }
            for path in ["/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids"] {
                let Ok(f) = std::fs::File::open(path) else {
                    continue;
                };
                let rd = std::io::BufReader::new(f);
                use std::io::BufRead;
                let mut in_vendor = false;
                for line in rd.lines().map_while(Result::ok) {
                    if line.starts_with('#') || line.trim().is_empty() {
                        continue; // comments sit inside a vendor's list too
                    }
                    if !line.starts_with('\t') {
                        in_vendor = line.starts_with(&format!("{v} "));
                    } else if in_vendor && line.starts_with(&format!("\t{d} ")) {
                        let tail = line.trim();
                        let name = tail[d.len()..].trim();
                        return (!name.is_empty()).then(|| name.to_string());
                    }
                }
            }
            None
        });
        format!(
            "Intel {} at {}",
            ids.as_deref().unwrap_or(&format!("GPU {device}")),
            self.pci
        )
    }

    /// `_Xe._busy()` (:296-333): the card-wide load from this user's DRM clients' engine
    /// cycles in `/proc/<pid>/fdinfo/*` (the xe driver counts cycles per engine class,
    /// i915 nanoseconds per engine).
    fn busy(&mut self) -> f64 {
        let t_ns = i64::try_from(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0),
        )
        .unwrap_or(i64::MAX);
        let mut now: HashMap<String, (i64, i64)> = HashMap::new();
        let Ok(procs) = std::fs::read_dir("/proc") else {
            return 0.0;
        };
        for proc in procs.flatten() {
            let pid = proc.file_name().to_string_lossy().into_owned();
            if !pid.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let Ok(fds) = std::fs::read_dir(format!("/proc/{pid}/fdinfo")) else {
                continue;
            };
            for fd in fds.flatten() {
                let path = format!("/proc/{pid}/fdinfo/{}", fd.file_name().to_string_lossy());
                let Ok(text) = std::fs::read_to_string(&path) else {
                    continue;
                };
                if !text.contains(&format!("drm-driver:\t{}\n", self.driver))
                    || !text.contains(&format!("drm-pdev:\t{}\n", self.pci))
                {
                    continue;
                }
                // `kv.setdefault(k, v.strip())`: the first line per key wins.
                let mut kv: HashMap<&str, &str> = HashMap::new();
                for line in text.lines() {
                    if let Some((k, v)) = line.split_once(':') {
                        kv.entry(k).or_insert(v.trim());
                    }
                }
                let cid = kv.get("drm-client-id").copied().unwrap_or_default();
                let parsed = |k: &str, dflt: i64| -> i64 {
                    kv.get(k)
                        .and_then(|v| v.split_whitespace().next().unwrap_or_default().parse().ok())
                        .unwrap_or(dflt)
                };
                let got: Result<(i64, i64), i64> = if self.driver == "i915" {
                    let busy = parsed("drm-engine-render", 0) + parsed("drm-engine-compute", 0);
                    Ok((busy, t_ns))
                } else {
                    // a class's cycles count all its engines; capacity 0 or missing counts 1
                    let cap = |k: &str| -> i64 {
                        let c = parsed(k, 1);
                        if c == 0 {
                            1
                        } else {
                            c
                        }
                    };
                    let busy = parsed("drm-cycles-rcs", 0) / cap("drm-engine-capacity-rcs")
                        + parsed("drm-cycles-ccs", 0) / cap("drm-engine-capacity-ccs");
                    let total = kv
                        .get("drm-total-cycles-ccs")
                        .and_then(|v| v.parse::<i64>().ok())
                        .or_else(|| {
                            kv.get("drm-total-cycles-rcs")
                                .and_then(|v| v.parse::<i64>().ok())
                        })
                        .unwrap_or(0);
                    Ok((busy, total))
                };
                let Ok((busy, total)) = got else { continue };
                if !cid.is_empty() && total != 0 {
                    now.insert(cid.to_string(), (busy, total));
                }
            }
        }
        let prev = std::mem::replace(&mut self.cycles_prev, now.clone());
        let mut spans: Vec<i64> = now
            .iter()
            .filter_map(|(c, (_b, t))| prev.get(c).map(|(_, pt)| t - pt))
            .filter(|d| *d > 0)
            .collect();
        if spans.is_empty() {
            // no client gained total cycles this second: 0 when no process holds the card
            // open, None (the reading stays blank) when one does
            return if now.is_empty() { 0.0 } else { -1.0 };
        }
        spans.sort_unstable();
        let span = spans[spans.len() - 1]; // max(spans)
        let used: i64 = now
            .iter()
            .filter_map(|(c, (b, _))| prev.get(c).map(|(pb, _)| (*b - pb).max(0)))
            .sum();
        (100.0 * used as f64 / span as f64).clamp(0.0, 100.0)
    }

    /// `_Xe._link()` (:276-295): the card's widest link up its PCI path: the generation,
    /// the width, and the highest generation the path above it allows.
    fn link(&self) -> (Option<i64>, Option<i64>, Option<i64>) {
        let mut best: Option<(i64, i64, usize)> = None;
        let mut tops: Vec<Option<i64>> = Vec::new();
        let mut p = self.dev.clone();
        while p.starts_with("/sys/devices/pci") {
            let speed = read_str(&format!("{p}/current_link_speed"));
            let width = read_i64(&format!("{p}/current_link_width"));
            let top = read_str(&format!("{p}/max_link_speed"));
            tops.push(
                top.as_deref()
                    .and_then(|t| link_gen(t.split_whitespace().next().unwrap_or(""))),
            );
            if let (Some(speed), Some(width)) = (speed, width) {
                if let Some(g) = link_gen(speed.split_whitespace().next().unwrap_or("")) {
                    if best.is_none_or(|(bg, bw, _)| g * width > bg * bw) {
                        best = Some((g, width, tops.len() - 1));
                    }
                }
            }
            p = p
                .rsplit_once('/')
                .map(|(parent, _)| parent.to_string())
                .unwrap_or_default();
        }
        let Some((g, width, idx)) = best else {
            return (None, None, None);
        };
        let above: Vec<i64> = tops[idx..].iter().filter_map(|t| *t).collect();
        let gen_max = above.iter().min().copied();
        (Some(g), Some(width), gen_max)
    }

    /// `_Xe.read()` (:334-375): one sample - load, power (the energy1 delta), temperatures
    /// by hwmon label, the power cap, the sysman VRAM and the PCIe link.
    fn read(&mut self) -> Map<String, Value> {
        let t = now_secs();
        let mut out = Map::new();
        let energy = self
            .hwmon
            .as_ref()
            .and_then(|h| read_i64(&format!("{h}/energy1_input")));
        let prev = std::mem::replace(&mut self.energy_prev, Some((t, energy)));
        let util = self.busy();
        if let Some((pt, pe)) = prev {
            if t > pt && energy.is_some() && pe.is_some() && energy.unwrap() >= pe.unwrap() {
                out.insert(
                    "power".into(),
                    json!((energy.unwrap() - pe.unwrap()) as f64 / 1e6 / (t - pt)),
                );
            }
        }
        if let Some(h) = &self.hwmon {
            // the GPU's own sensor (label "pkg") as the temperature, the vram sensors apart;
            // a hwmon without labels: the hottest
            let mut temps: HashMap<String, f64> = HashMap::new();
            if let Ok(rd) = std::fs::read_dir(h) {
                let mut inputs: Vec<String> = rd
                    .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
                    .filter(|n| n.starts_with("temp") && n.ends_with("_input"))
                    .collect();
                inputs.sort();
                for f in inputs {
                    if let Some(v) = read_i64(&format!("{h}/{f}")) {
                        if v != 0 {
                            // `_read(f.replace("_input", "_label"), str) or ""`
                            let label = read_str(&format!("{h}/{}", f.replace("_input", "_label")))
                                .unwrap_or_default();
                            temps.insert(label, v as f64 / 1000.0);
                        }
                    }
                }
            }
            let vram: Vec<f64> = temps
                .iter()
                .filter(|(k, _)| k.starts_with("vram"))
                .map(|(_, v)| *v)
                .collect();
            out.insert(
                "temp".into(),
                match temps.get("pkg") {
                    Some(v) => json!(v),
                    None if !temps.is_empty() => {
                        json!(temps.values().copied().fold(f64::MIN, f64::max))
                    }
                    _ => Value::Null,
                },
            );
            out.insert(
                "mem_temp".into(),
                if vram.is_empty() {
                    Value::Null
                } else {
                    json!(vram.iter().copied().fold(f64::MIN, f64::max))
                },
            );
            let cap = read_i64(&format!("{h}/power1_cap"))
                .or_else(|| read_i64(&format!("{h}/power1_max")));
            out.insert(
                "power_limit".into(),
                match cap {
                    Some(c) if c != 0 => json!(c as f64 / 1e6),
                    _ => Value::Null,
                },
            );
        }
        // the xe hwmon can keep a sleeping GT's last temperatures: mark the reading while
        // nothing runs (`util < 1.0`; -1 is the busy() "unknown" sentinel, like Python's None)
        out.insert(
            "temp_may_be_stale".into(),
            json!(self.driver == "xe" && util >= 0.0 && util < 1.0),
        );
        out.insert(
            "util".into(),
            if util < 0.0 { Value::Null } else { json!(util) },
        );
        let (used, total) = self.zes.read();
        out.insert(
            "mem_used".into(),
            match used {
                Some(v) => json!(v),
                None => Value::Null,
            },
        );
        out.insert(
            "mem_total".into(),
            match total {
                Some(v) => json!(v),
                None => Value::Null,
            },
        );
        let (gen, width, gen_max) = self.link();
        out.insert("pcie_gen".into(), json!(gen));
        out.insert("pcie_width".into(), json!(width));
        out.insert("pcie_gen_max".into(), json!(gen_max));
        out.insert("pcie_rx_mb".into(), Value::Null); // no counters for the link's traffic
        out.insert("pcie_tx_mb".into(), Value::Null);
        out
    }
}

// ---------------------------------------------------------------- CPU / RAM

/// `_CpuRamFallback` (telemetry.py:1195-1225): CPU load from `/proc/stat` deltas and RAM
/// from `/proc/meminfo`, without psutil.
#[derive(Default)]
struct CpuRam {
    prev: Option<(i64, i64)>, // (idle+iowait, total jiffies)
}

impl CpuRam {
    fn times() -> Option<(i64, i64)> {
        let line = std::fs::read_to_string("/proc/stat").ok()?;
        let f: Vec<i64> = line
            .lines()
            .next()?
            .split_whitespace()
            .skip(1)
            .map(|x| x.parse().ok())
            .collect::<Option<Vec<i64>>>()?;
        Some((f.get(3)?.checked_add(*f.get(4)?)?, f.iter().sum()))
    }

    fn cpu(&mut self) -> f64 {
        let cur = Self::times();
        let prev = std::mem::replace(&mut self.prev, cur);
        match (cur, prev) {
            (Some((cb, ct)), Some((pb, pt))) if ct != pt => {
                (100.0 * (1.0 - (cb - pb) as f64 / (ct - pt) as f64)).clamp(0.0, 100.0)
            }
            _ => -1.0, // None: the reading stays blank
        }
    }

    /// `ram()` (:1218-1225): `(used, total)` bytes, `(None, None)` unreadable.
    fn ram() -> (Option<i64>, Option<i64>) {
        let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let get = |key: &str| -> Option<i64> {
            text.lines()
                .find(|l| l.starts_with(key))?
                .split_whitespace()
                .nth(1)?
                .parse()
                .ok()
        };
        match (get("MemTotal:"), get("MemAvailable:")) {
            (Some(total), Some(avail)) => (Some((total - avail) * 1024), Some(total * 1024)),
            _ => (None, None),
        }
    }
}

// ---------------------------------------------------------------- the sampler

/// `Telemetry` (telemetry.py:1228-1400): the one-second sample kept as `now` plus the
/// per-series `hist` rings (`HISTORY` seconds).  Python runs it on a thread; this port runs
/// `loop_tick()` from a tokio interval in `main.rs`.
struct Telemetry {
    xe: Option<Xe>,
    cpu: CpuRam,
    now: Map<String, Value>,
    hist: HashMap<&'static str, VecDeque<Value>>,
    statics: Map<String, Value>,
}

/// `self.hist`' keys (:1384-1387): `tok_s`/`prefill_tok_s_mean`/`image_step_s` join from
/// the server's `extra()` - here the live atomics passed to `loop_tick()`.
const SERIES: [&str; 11] = [
    "gpu_util",
    "gpu_mem_used",
    "gpu_temp",
    "gpu_power",
    "gpu_pcie_rx_mb",
    "cpu",
    "ram_used",
    "disk_read_mb",
    "tok_s",
    "prefill_tok_s_mean",
    "image_step_s",
];

static TEL: Mutex<Option<Telemetry>> = Mutex::new(None);

/// `Telemetry.__init__` (:1249-1268): discover the card, name it, build `static`.
pub fn init() {
    let xe = Xe::discover();
    let name = xe.as_ref().map(|g| g.name());
    let cpu_name = std::fs::read_to_string("/proc/cpuinfo")
        .unwrap_or_default()
        .lines()
        .find(|l| l.starts_with("model name"))
        .and_then(|l| l.split_once(':'))
        .map(|(_, v)| v.trim().to_string());
    let mut statics = Map::new();
    statics.insert(
        "gpu_name".into(),
        match &name {
            Some(n) => json!(n),
            None => Value::Null,
        },
    );
    statics.insert("gpu_count".into(), json!(u64::from(xe.is_some())));
    statics.insert(
        "cpu_name".into(),
        cpu_name.map(Value::from).unwrap_or(Value::Null),
    );
    statics.insert("cores".into(), Value::Null); // psutil's physical count: unported
    statics.insert(
        "threads".into(),
        json!(std::thread::available_parallelism().map_or(0, |n| n.get() as i64)),
    );
    statics.insert("psutil".into(), json!(false));
    let mut hist = HashMap::new();
    for k in SERIES {
        hist.insert(k, VecDeque::new());
    }
    *TEL.lock().unwrap_or_else(|e| e.into_inner()) = Some(Telemetry {
        xe,
        cpu: CpuRam::default(),
        now: Map::new(),
        hist,
        statics,
    });
}

/// `Telemetry.sample()` (:1318-1362): the card's flat `gpu_*` readings (one card: its
/// `read()` map with the `gpu_` prefix) beside CPU and RAM.  `disk_read_mb`/`disk_write_mb`
/// stay None - Python's `_disk()` returns `(None, None)` without psutil (:1303-1316).
fn sample(t: &mut Telemetry) -> Map<String, Value> {
    let mut s = Map::new();
    if let Some(g) = &mut t.xe {
        let g_out = g.read();
        for (k, v) in &g_out {
            s.insert(format!("gpu_{k}"), v.clone());
        }
        let mut card = Map::new();
        for (k, v) in &g_out {
            if k != "pci" {
                card.insert(k.clone(), v.clone());
            }
        }
        card.insert("index".into(), json!(0));
        card.insert("pci".into(), json!(g.pci));
        card.insert("name".into(), json!(g.name()));
        s.insert("gpus".into(), json!([card]));
    }
    let cpu = t.cpu.cpu();
    s.insert(
        "cpu".into(),
        if cpu < 0.0 { Value::Null } else { json!(cpu) },
    );
    let (used, total) = CpuRam::ram();
    s.insert(
        "ram_used".into(),
        used.map(Value::from).unwrap_or(Value::Null),
    );
    s.insert(
        "ram_total".into(),
        total.map(Value::from).unwrap_or(Value::Null),
    );
    s.insert("disk_read_mb".into(), Value::Null);
    s.insert("disk_write_mb".into(), Value::Null);
    s
}

/// `Telemetry._loop()` (:1364-1389): one sample a second - store `now` and push the
/// `SERIES` values (floats rounded to 2 decimals) onto their rings.  `extra` carries the
/// server's `tok_s`/`prefill_tok_s_mean` (Python's `extra()` callable).
pub fn loop_tick(extra: &Map<String, Value>) {
    let mut guard = TEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(t) = guard.as_mut() else { return };
    let mut s = sample(t);
    for (k, v) in extra {
        s.insert(k.clone(), v.clone());
    }
    for k in SERIES {
        let v = s.get(k).cloned().unwrap_or(Value::Null);
        let v = match &v {
            Value::Number(n) if n.is_f64() => json!((n.as_f64().unwrap() * 100.0).round() / 100.0),
            other => other.clone(),
        };
        let hist = t.hist.entry(k).or_default();
        hist.push_back(v);
        if hist.len() > HISTORY {
            hist.pop_front();
        }
    }
    t.now = s;
}

/// `Telemetry.snapshot()` (:1391-1397): `(now, history, static)` for `GET /metrics`.
pub fn snapshot() -> (Map<String, Value>, Map<String, Value>, Map<String, Value>) {
    let guard = TEL.lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_ref() {
        Some(t) => (
            t.now.clone(),
            t.hist
                .iter()
                .map(|(k, v)| (k.to_string(), Value::Array(v.iter().cloned().collect())))
                .collect(),
            t.statics.clone(),
        ),
        None => (Map::new(), Map::new(), Map::new()),
    }
}
