use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

/// User/configuration preference for the ONNX Runtime execution provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DevicePreference {
    #[default]
    Auto,
    Cpu,
    Cuda,
    Rocm,
    DirectMl,
    CoreMl,
}

impl DevicePreference {
    /// Parse a device preference string (e.g. from `config.yaml` or CLI flags).
    pub fn from_config_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Self::Auto,
            "cpu" => Self::Cpu,
            "cuda" => Self::Cuda,
            "rocm" | "hip" => Self::Rocm,
            "dml" | "directml" => Self::DirectMl,
            "coreml" | "mps" => Self::CoreMl,
            _ => Self::Auto,
        }
    }
}

impl FromStr for DevicePreference {
    type Err = std::convert::Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self::from_config_str(s))
    }
}

impl fmt::Display for DevicePreference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Rocm => "rocm",
            Self::DirectMl => "directml",
            Self::CoreMl => "coreml",
        };
        f.write_str(name)
    }
}

/// Active ONNX Runtime execution provider bound to a session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionProvider {
    Cpu,
    DirectMl,
    Cuda,
    Rocm,
    CoreMl,
    MigraphX,
    Other(String),
}

impl ExecutionProvider {
    /// Returns the canonical ONNX Runtime provider name string.
    pub fn provider_name(&self) -> &str {
        match self {
            Self::Cpu => "CPUExecutionProvider",
            Self::DirectMl => "DmlExecutionProvider",
            Self::Cuda => "CUDAExecutionProvider",
            Self::Rocm => "ROCMExecutionProvider",
            Self::CoreMl => "CoreMLExecutionProvider",
            Self::MigraphX => "MIGraphXExecutionProvider",
            Self::Other(name) => name.as_str(),
        }
    }

    /// Map an ONNX Runtime provider string into an [`ExecutionProvider`].
    pub fn from_ort_name(name: &str) -> Self {
        match name {
            "CPUExecutionProvider" => Self::Cpu,
            "DmlExecutionProvider" => Self::DirectMl,
            "CUDAExecutionProvider" => Self::Cuda,
            "ROCMExecutionProvider" => Self::Rocm,
            "CoreMLExecutionProvider" => Self::CoreMl,
            "MIGraphXExecutionProvider" => Self::MigraphX,
            other => Self::Other(other.to_string()),
        }
    }

    /// Returns `true` when the active provider executes on GPU/accelerator hardware.
    ///
    /// GPU inference passes serialize internally via [`crate::OrtRuntime::lock_gpu()`] inside
    /// [`crate::OrtSession::run_f32`] / [`crate::OrtSession::run_f32_timed`], satisfying the
    /// thread-safe `OnnxRunner` contract without external caller locking.
    pub fn is_gpu_ep(&self) -> bool {
        !matches!(self, Self::Cpu)
    }
}

impl fmt::Display for ExecutionProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.provider_name())
    }
}

/// Configuration for creating an ONNX Runtime session.
#[derive(Debug, Clone)]
pub struct SessionConfig {
    /// Preferred device / execution provider (`Auto` by default).
    pub device: DevicePreference,
    /// Number of intra-op threads; `None` selects `max(1, physical_cpus / workers_hint)`.
    pub intra_op_threads: Option<usize>,
    /// Number of inter-op threads (`1` by default, matching `util/model_loader.py`).
    pub inter_op_threads: usize,
    /// Expected HTTP/DSP worker concurrency hint used to divide intra-op threads (`2` by default).
    pub workers_hint: usize,
    /// GPU device index (`0` by default).
    pub device_id: i32,
    /// When `device_id == 0`, automatically select the highest-performance hardware D3D12 GPU via
    /// Windows DXGI (`IDXGIFactory6::EnumAdapterByGpuPreference(HIGH_PERFORMANCE)` + LUID matching)
    /// so Optimus/dual-GPU laptops use the discrete GPU instead of power-saving iGPU adapter 0.
    pub prefer_high_performance_gpu: bool,
    /// Disable DirectML metacommands to prevent dynamic-shape shader recompilation stalls (`true` by default).
    pub disable_dml_metacommands: bool,
    /// Override memory pattern setting (`None` enables it on CPU/CUDA/ROCm and disables it on DirectML).
    pub enable_mem_pattern: Option<bool>,
    /// Enable CPU memory arena (`false` by default to prevent unbounded arena growth).
    pub enable_cpu_mem_arena: bool,
    /// Explicit ONNX Runtime shared library path override.
    pub ort_library_path: Option<PathBuf>,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            device: DevicePreference::Auto,
            intra_op_threads: None,
            inter_op_threads: 1,
            workers_hint: 2,
            device_id: 0,
            prefer_high_performance_gpu: true,
            disable_dml_metacommands: true,
            enable_mem_pattern: None,
            enable_cpu_mem_arena: false,
            ort_library_path: None,
        }
    }
}

impl SessionConfig {
    /// Create a [`SessionConfig`] with the given [`DevicePreference`].
    pub fn with_device(device: DevicePreference) -> Self {
        Self {
            device,
            ..Self::default()
        }
    }

    /// Compute the effective intra-op thread count:
    /// - On GPU EPs (serialized by `OrtRuntime::lock_gpu()`), grant up to `physical.clamp(1, 8)`
    ///   threads so CPU-bound fallback subgraphs are never starved by `workers_hint`.
    /// - On `CPUExecutionProvider`, divide `physical / workers_hint` so concurrent HTTP workers do
    ///   not oversubscribe CPU cores.
    pub fn effective_intra_op_threads(&self, provider: &ExecutionProvider) -> i32 {
        if let Some(explicit) = self.intra_op_threads {
            return explicit.max(1) as i32;
        }
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2);
        let physical = (logical / 2).max(1);
        if provider.is_gpu_ep() {
            physical.clamp(1, 8) as i32
        } else {
            let workers = self.workers_hint.max(1);
            (physical / workers).max(1) as i32
        }
    }

    /// Resolves the DirectML `EnumAdapters1` device index (`MELOS_DML_DEVICE_ID` override ->
    /// explicit `device_id != 0` -> DXGI High-Performance hardware D3D12 GPU auto-selection -> `0`).
    pub fn resolve_effective_dml_device_id(&self) -> i32 {
        if let Ok(raw) = std::env::var("MELOS_DML_DEVICE_ID") {
            if let Ok(parsed) = raw.trim().parse::<i32>() {
                if parsed >= 0 {
                    return parsed;
                }
            }
        }
        if self.device_id != 0 || !self.prefer_high_performance_gpu {
            return self.device_id.max(0);
        }
        detect_high_performance_dml_device_id().unwrap_or(0)
    }
}

/// Queries Windows DXGI once per process to find the `IDXGIFactory1::EnumAdapters1` ordinal
/// corresponding to the system's highest-performance D3D12-capable hardware GPU.
pub fn detect_high_performance_dml_device_id() -> Option<i32> {
    #[cfg(target_os = "windows")]
    {
        use once_cell::sync::OnceCell;
        static CACHED_DML_ADAPTER: OnceCell<Option<(i32, String)>> = OnceCell::new();
        CACHED_DML_ADAPTER
            .get_or_init(|| {
                let found = win_dxgi::probe_high_performance_d3d12_adapter();
                if let Some((idx, ref name)) = found {
                    log::info!(
                        "DXGI selected high-performance DirectML GPU adapter #{idx}: '{name}'"
                    );
                }
                found
            })
            .as_ref()
            .map(|(idx, _)| *idx)
    }
    #[cfg(not(target_os = "windows"))]
    {
        None
    }
}

#[cfg(target_os = "windows")]
mod win_dxgi {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE};
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32,
    };

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    #[repr(C)]
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Luid {
        low_part: u32,
        high_part: i32,
    }

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: Luid,
        flags: u32,
    }

    const IID_IDXGI_FACTORY1: Guid = Guid {
        data1: 0x770a_ae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };
    const IID_IDXGI_FACTORY6: Guid = Guid {
        data1: 0xc1b6_694f,
        data2: 0xff09,
        data3: 0x44a9,
        data4: [0xb0, 0x3c, 0x77, 0x90, 0x0a, 0x0a, 0x1d, 0x17],
    };
    const IID_IDXGI_ADAPTER1: Guid = Guid {
        data1: 0x2903_8f61,
        data2: 0x3839,
        data3: 0x4626,
        data4: [0x91, 0xfd, 0x08, 0x68, 0x79, 0x01, 0x1a, 0x05],
    };
    const IID_ID3D12_DEVICE: Guid = Guid {
        data1: 0x1898_19f1,
        data2: 0x1db6,
        data3: 0x4b57,
        data4: [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
    };

    const DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE: u32 = 2;
    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
    const D3D_FEATURE_LEVEL_11_0: u32 = 0xb000;

    type CreateDxgiFactory1Fn = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
    type D3d12CreateDeviceFn =
        unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> i32;
    type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;
    type EnumAdapters1Fn = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
    type EnumAdapterByGpuPreferenceFn =
        unsafe extern "system" fn(*mut c_void, u32, u32, *const Guid, *mut *mut c_void) -> i32;
    type GetDesc1Fn = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;

    struct SysDll(HMODULE);
    impl SysDll {
        fn load(name: &str) -> Option<Self> {
            let wide: Vec<u16> = std::ffi::OsStr::new(name)
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            let h = unsafe {
                LoadLibraryExW(
                    wide.as_ptr(),
                    std::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                )
            };
            (!h.is_null()).then_some(Self(h))
        }
        fn proc(&self, sym: &[u8]) -> Option<*const c_void> {
            let f = unsafe { GetProcAddress(self.0, sym.as_ptr()) }?;
            Some(f as *const c_void)
        }
    }
    impl Drop for SysDll {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = FreeLibrary(self.0);
                }
            }
        }
    }

    struct ComGuard(*mut c_void);
    impl Drop for ComGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let vtbl = *(self.0 as *const *const usize);
                    let release: ReleaseFn = std::mem::transmute(*vtbl.add(2));
                    release(self.0);
                }
            }
        }
    }

    unsafe fn adapter_desc1(adapter: *mut c_void) -> Option<DxgiAdapterDesc1> {
        let vtbl = *(adapter as *const *const usize);
        let get_desc1: GetDesc1Fn = std::mem::transmute(*vtbl.add(10));
        let mut desc: DxgiAdapterDesc1 = std::mem::zeroed();
        (get_desc1(adapter, &mut desc) >= 0).then_some(desc)
    }

    fn decode_utf16_desc(buf: &[u16; 128]) -> String {
        let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..end]).trim().to_string()
    }

    pub fn probe_high_performance_d3d12_adapter() -> Option<(i32, String)> {
        let dxgi = SysDll::load("dxgi.dll")?;
        let d3d12 = SysDll::load("d3d12.dll")?;
        let create_factory1: CreateDxgiFactory1Fn =
            unsafe { std::mem::transmute(dxgi.proc(b"CreateDXGIFactory1\0")?) };
        let d3d12_create_device: D3d12CreateDeviceFn =
            unsafe { std::mem::transmute(d3d12.proc(b"D3D12CreateDevice\0")?) };

        let mut factory1_ptr: *mut c_void = std::ptr::null_mut();
        if unsafe { create_factory1(&IID_IDXGI_FACTORY1, &mut factory1_ptr) } < 0
            || factory1_ptr.is_null()
        {
            return None;
        }
        let factory1 = ComGuard(factory1_ptr);

        // Enumerate all IDXGIFactory1::EnumAdapters1(j) slots (which DirectML `device_id` indexes).
        let mut standard_adapters: Vec<(i32, Luid, usize, String)> = Vec::new();
        unsafe {
            let f1_vtbl = *(factory1.0 as *const *const usize);
            let enum_adapters1: EnumAdapters1Fn = std::mem::transmute(*f1_vtbl.add(12));
            for j in 0..32u32 {
                let mut ad_ptr: *mut c_void = std::ptr::null_mut();
                if enum_adapters1(factory1.0, j, &mut ad_ptr) < 0 || ad_ptr.is_null() {
                    break;
                }
                let ad = ComGuard(ad_ptr);
                if let Some(desc) = adapter_desc1(ad.0) {
                    if (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0 {
                        continue;
                    }
                    let d3d12_ok = d3d12_create_device(
                        ad.0,
                        D3D_FEATURE_LEVEL_11_0,
                        &IID_ID3D12_DEVICE,
                        std::ptr::null_mut(),
                    ) >= 0;
                    if d3d12_ok {
                        standard_adapters.push((
                            j as i32,
                            desc.adapter_luid,
                            desc.dedicated_video_memory,
                            decode_utf16_desc(&desc.description),
                        ));
                    }
                }
            }
        }
        if standard_adapters.is_empty() {
            return None;
        }

        // First try IDXGIFactory6::EnumAdapterByGpuPreference(HIGH_PERFORMANCE) and match LUID back to `j`.
        let mut factory6_ptr: *mut c_void = std::ptr::null_mut();
        if unsafe { create_factory1(&IID_IDXGI_FACTORY6, &mut factory6_ptr) } >= 0
            && !factory6_ptr.is_null()
        {
            let factory6 = ComGuard(factory6_ptr);
            unsafe {
                let f6_vtbl = *(factory6.0 as *const *const usize);
                let enum_by_pref: EnumAdapterByGpuPreferenceFn =
                    std::mem::transmute(*f6_vtbl.add(29));
                for pref_idx in 0..16u32 {
                    let mut ad_ptr: *mut c_void = std::ptr::null_mut();
                    if enum_by_pref(
                        factory6.0,
                        pref_idx,
                        DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                        &IID_IDXGI_ADAPTER1,
                        &mut ad_ptr,
                    ) < 0
                        || ad_ptr.is_null()
                    {
                        break;
                    }
                    let ad = ComGuard(ad_ptr);
                    if let Some(desc) = adapter_desc1(ad.0) {
                        if (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0 {
                            continue;
                        }
                        if let Some((ordinal, _, _, name)) = standard_adapters
                            .iter()
                            .find(|(_, luid, _, _)| *luid == desc.adapter_luid)
                        {
                            return Some((*ordinal, name.clone()));
                        }
                    }
                }
            }
        }

        // Fallback: pick D3D12 hardware adapter with largest dedicated VRAM.
        standard_adapters
            .into_iter()
            .max_by_key(|(_, _, vram, _)| *vram)
            .map(|(ordinal, _, _, name)| (ordinal, name))
    }
}
