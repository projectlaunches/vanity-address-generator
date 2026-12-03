//! OpenCL device discovery. Works with any vendor's driver (NVIDIA, AMD, Intel); no CUDA toolkit needed at runtime.

use ocl::enums::{DeviceInfo, DeviceInfoResult};
use ocl::{flags, Context, Device, Platform, Program, Queue};

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub index: usize,
    pub name: String,
    pub vendor: String,
    pub compute_units: u32,
    pub clock_mhz: u32,
    pub memory_mb: u64,
    platform: Platform,
    device: Device,
}

impl GpuInfo {
    pub fn label(&self) -> String {
        format!("{} ({} CUs, {} MB)", self.name.trim(), self.compute_units, self.memory_mb)
    }
    /// Rough ranking: discrete NVIDIA/AMD first, then by compute power.
    fn score(&self) -> u64 {
        let v = self.vendor.to_lowercase();
        let discrete = v.contains("nvidia") || v.contains("advanced micro") || v.contains("amd");
        (if discrete { 1_000_000_000 } else { 0 }) + self.compute_units as u64 * self.clock_mhz as u64
    }
}

/// Whether an OpenCL runtime (OpenCL.dll, installed by GPU drivers) is present.
///
/// The apps delay-load OpenCL.dll, so they start on PCs without it. Every OpenCL call goes
/// through `list_devices` (directly, or via `Gpu::open`), which checks this first.
#[cfg(windows)]
pub fn opencl_available() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryW(name: *const u16) -> *mut core::ffi::c_void;
        }
        let name: Vec<u16> = "OpenCL.dll".encode_utf16().chain(Some(0)).collect();
        // Kept loaded for the life of the process; the delay-load helper then reuses it.
        !unsafe { LoadLibraryW(name.as_ptr()) }.is_null()
    })
}

#[cfg(not(windows))]
pub fn opencl_available() -> bool {
    true
}

/// OpenCL platforms (installed drivers). Empty on any error, never panics and never waits.
///
/// Not `Platform::list()`: it panics when the loader has no working driver behind it (e.g. leftovers
/// of an uninstalled driver), and release builds abort on panic. Not `ocl::core::get_platform_ids()`
/// either: on "no platforms" it retries for 10 seconds. One direct query decides instead.
fn platforms() -> Vec<Platform> {
    let mut n: ocl::ffi::cl_uint = 0;
    let err = unsafe { ocl::ffi::clGetPlatformIDs(0, std::ptr::null_mut(), &mut n) };
    if err != 0 || n == 0 {
        return Vec::new();
    }
    ocl::core::get_platform_ids().map(|ids| ids.into_iter().map(Platform::new).collect()).unwrap_or_default()
}

/// Every GPU visible through OpenCL, across all installed drivers. Empty if there's no working
/// OpenCL driver. Discovered once per process, then served from memory.
pub fn list_devices() -> Vec<GpuInfo> {
    static DEVICES: std::sync::OnceLock<Vec<GpuInfo>> = std::sync::OnceLock::new();
    DEVICES.get_or_init(discover).clone()
}

fn discover() -> Vec<GpuInfo> {
    let mut out = Vec::new();
    if !opencl_available() {
        return out;
    }
    for platform in platforms() {
        let Ok(devices) = Device::list(platform, Some(flags::DeviceType::GPU)) else { continue };
        for device in devices {
            let name = device.name().unwrap_or_else(|_| "Unknown GPU".into());
            let vendor = device.vendor().unwrap_or_default();
            let compute_units = match device.info(DeviceInfo::MaxComputeUnits) {
                Ok(DeviceInfoResult::MaxComputeUnits(n)) => n,
                _ => 0,
            };
            let clock_mhz = match device.info(DeviceInfo::MaxClockFrequency) {
                Ok(DeviceInfoResult::MaxClockFrequency(n)) => n,
                _ => 0,
            };
            let memory_mb = match device.info(DeviceInfo::GlobalMemSize) {
                Ok(DeviceInfoResult::GlobalMemSize(n)) => n / (1024 * 1024),
                _ => 0,
            };
            out.push(GpuInfo { index: out.len(), name, vendor, compute_units, clock_mhz, memory_mb, platform, device });
        }
    }
    out
}

/// The fastest-looking GPU (a discrete NVIDIA/AMD card over integrated graphics).
pub fn best_device() -> Option<GpuInfo> {
    list_devices().into_iter().max_by_key(|g| g.score())
}

/// Device for GPU tests: `ADDRGEN_TEST_GPU=<index>` picks one, otherwise the best.
pub fn test_device() -> Option<GpuInfo> {
    match std::env::var("ADDRGEN_TEST_GPU").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(i) => list_devices().into_iter().find(|g| g.index == i),
        None => best_device(),
    }
}

/// A compiled program on one device.
pub struct Gpu {
    pub info: GpuInfo,
    pub context: Context,
    pub queue: Queue,
    pub program: Program,
}

impl Gpu {
    /// Compile `source` for GPU `index`. `defines` become `-D` options.
    pub fn open(index: usize, source: &str, defines: &[(&str, String)]) -> Result<Gpu, String> {
        let info = list_devices().into_iter().find(|g| g.index == index).ok_or_else(|| format!("GPU #{index} not found"))?;
        let context = Context::builder()
            .platform(info.platform)
            .devices(info.device)
            .build()
            .map_err(|e| format!("OpenCL context on {}: {e}", info.name))?;
        let queue = Queue::new(&context, info.device, None).map_err(|e| format!("OpenCL queue: {e}"))?;
        let mut opts = String::from("-cl-std=CL1.2 -cl-mad-enable");
        for (k, v) in defines {
            opts.push_str(&format!(" -D {k}={v}"));
        }
        let program = Program::builder()
            .src(source)
            .devices(info.device)
            .cmplr_opt(opts)
            .build(&context)
            .map_err(|e| format!("GPU kernel failed to compile on {}:\n{e}", info.name))?;
        Ok(Gpu { info, context, queue, program })
    }

    pub fn max_work_group(&self) -> usize {
        match self.info.device.info(DeviceInfo::MaxWorkGroupSize) {
            Ok(DeviceInfoResult::MaxWorkGroupSize(n)) => n,
            _ => 256,
        }
    }
}

/// OpenCL source for a fully unrolled Keccak-f[1600] round on 25 register variables `a0`..`a24`.
/// Use: declare `ulong a0..a24`, then `KECCAK_F;`. Generated here so the rho/pi tables can't be mistyped.
pub fn keccak_cl() -> String {
    // Rotation offsets r[x][y].
    const R: [[u32; 5]; 5] = [[0, 36, 3, 41, 18], [1, 44, 10, 45, 2], [62, 6, 43, 15, 61], [28, 55, 25, 21, 56], [27, 20, 39, 8, 14]];
    const RC: [u64; 24] = [
        0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000, 0x000000000000808B, 0x0000000080000001,
        0x8000000080008081, 0x8000000000008009, 0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
        0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003, 0x8000000000008002, 0x8000000000000080,
        0x000000000000800A, 0x800000008000000A, 0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
    ];
    let mut s = String::from("__constant ulong KECCAK_RC[24] = {");
    s += &RC.iter().map(|r| format!("0x{r:016x}UL")).collect::<Vec<_>>().join(",");
    s += "};\n#define KECCAK_ROUND(RCV) { \\\n";
    for x in 0..5 {
        s += &format!("  ulong c{x} = a{} ^ a{} ^ a{} ^ a{} ^ a{}; \\\n", x, x + 5, x + 10, x + 15, x + 20);
    }
    for x in 0..5 {
        s += &format!("  ulong d{x} = c{} ^ rotate(c{}, 1UL); \\\n", (x + 4) % 5, (x + 1) % 5);
    }
    for x in 0..5 {
        for y in 0..5 {
            let (bx, by) = (y, (2 * x + 3 * y) % 5);
            let r = R[x][y];
            let e = format!("(a{} ^ d{x})", x + 5 * y);
            let v = if r == 0 { e } else { format!("rotate({e}, {r}UL)") };
            s += &format!("  ulong b{} = {v}; \\\n", bx + 5 * by);
        }
    }
    for y in 0..5 {
        for x in 0..5 {
            s += &format!("  a{} = b{} ^ (~b{} & b{}); \\\n", x + 5 * y, x + 5 * y, (x + 1) % 5 + 5 * y, (x + 2) % 5 + 5 * y);
        }
    }
    s += "  a0 ^= (RCV); }\n";
    s += "#define KECCAK_F { for (int kr_ = 0; kr_ < 24; kr_++) KECCAK_ROUND(KECCAK_RC[kr_]) }\n";
    s += "#define KECCAK_F_UNROLLED { ";
    for r in RC {
        s += &format!("KECCAK_ROUND(0x{r:016x}UL) ");
    }
    s += "}\n";
    s
}
