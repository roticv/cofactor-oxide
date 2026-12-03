//! The siever's bucket fill on the GPU, with Metal: the kernels of
//! `gpu.metal`, compiled when the GPU is first used, so that no Metal
//! compiler is needed to build.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;

use cofox_core::nfs::{BucketFill, BucketPlan, GROUP};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSProcessInfo, NSString};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLLibrary, MTLResourceOptions, MTLSize,
};

const SOURCE: &str = include_str!("gpu.metal");

/// The kernels, in the order a fill runs them.
const KERNELS: [&str; 6] = ["transform", "count", "scan", "starts", "marks", "place"];

/// Threads a threadgroup for the kernels that aren't by group.
const THREADS: usize = 256;

/// Threadgroup memory a slab takes in `place`, the most of the kernels.
const SLAB_BYTES: usize = 8;

/// Threadgroup memory there is at least, on any Metal GPU.
const THREADGROUP_MEMORY: usize = 16384;

#[repr(C)]
#[derive(Clone, Copy)]
struct Geo {
    n: u32,
    groups: u32,
    slabs: u32,
    slices: u32,
    log_i: u32,
    log_end: u32,
    slab_bits: u32,
    cap: u32,
}

#[repr(C)]
struct Basis {
    ua: i64,
    ub: i64,
    va: i64,
    vb: i64,
}

/// A buffer in memory the CPU and GPU share.
struct Buffer(Retained<ProtocolObject<dyn MTLBuffer>>);

// SAFETY: Metal's buffers may be used from any thread; the ones shared
// between threads are only read once filled, and each `Filler`'s own are
// used by one thread at a time.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    fn new(device: &ProtocolObject<dyn MTLDevice>, bytes: usize) -> Option<Self> {
        device
            .newBufferWithLength_options(bytes.max(4), MTLResourceOptions::StorageModeShared)
            .map(Self)
    }

    fn with(device: &ProtocolObject<dyn MTLDevice>, words: &[u32]) -> Option<Self> {
        let buffer = Self::new(device, size_of_val(words))?;
        buffer.words(words.len()).copy_from_slice(words);
        Some(buffer)
    }

    /// The first `len` words.
    #[allow(clippy::mut_from_ref)]
    fn words(&self, len: usize) -> &mut [u32] {
        assert!(len * 4 <= self.0.length());
        // SAFETY: shared storage, `len` words long, and not in use by the
        // GPU while the CPU reads or writes it.
        unsafe { std::slice::from_raw_parts_mut(self.0.contents().as_ptr().cast(), len) }
    }
}

/// One side's plan on the GPU.
struct Side {
    geo: Geo,
    p: Buffer,
    r: Buffer,
    tag: Buffer,
    groups: Buffer,
    /// Each slice's first group.
    first: Buffer,
}

/// The GPU, its kernels and the sides' plans, shared by the threads'
/// [`Filler`]s.
pub struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    kernels: Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    sides: [Option<Side>; 2],
}

impl Gpu {
    /// The system's GPU set up for `plans`, or `None` if there's none or
    /// it can't be used, saying why.
    pub fn new(plans: &[BucketPlan; 2]) -> Option<Arc<Self>> {
        let device = MTLCreateSystemDefaultDevice()?;
        let library =
            match device.newLibraryWithSource_options_error(&NSString::from_str(SOURCE), None) {
                Ok(library) => library,
                Err(e) => {
                    eprintln!("cofox: can't compile the GPU's kernels, sieving on the CPU: {e}");
                    return None;
                }
            };
        let mut kernels = Vec::new();
        for name in KERNELS {
            let function = library.newFunctionWithName(&NSString::from_str(name))?;
            let pipeline = device
                .newComputePipelineStateWithFunction_error(&function)
                .ok()?;
            if pipeline.maxTotalThreadsPerThreadgroup() < GROUP.max(THREADS) {
                return None;
            }
            kernels.push(pipeline);
        }
        let mut sides = [None, None];
        for (side, plan) in sides.iter_mut().zip(plans) {
            if plan.p.is_empty() {
                continue;
            }
            if plan.slabs() * SLAB_BYTES > THREADGROUP_MEMORY {
                return None;
            }
            let groups: Vec<u32> = plan
                .groups
                .iter()
                .flat_map(|&[first, end, slice]| [first, end, slice, 0])
                .collect();
            let mut first = vec![u32::MAX; plan.slices as usize];
            for (g, &[_, _, slice]) in plan.groups.iter().enumerate() {
                let f = &mut first[slice as usize];
                *f = (*f).min(g as u32);
            }
            *side = Some(Side {
                geo: Geo {
                    n: plan.p.len() as u32,
                    groups: plan.groups.len() as u32,
                    slabs: plan.slabs() as u32,
                    slices: plan.slices,
                    log_i: plan.log_i,
                    log_end: plan.log_i + plan.log_j,
                    slab_bits: plan.slab_bits,
                    cap: 0,
                },
                p: Buffer::with(&device, &plan.p)?,
                r: Buffer::with(&device, &plan.r)?,
                tag: Buffer::with(&device, &plan.tag)?,
                groups: Buffer::with(&device, &groups)?,
                first: Buffer::with(&device, &first)?,
            });
        }
        let queue = device.newCommandQueue()?;
        Some(Arc::new(Self {
            device,
            queue,
            kernels,
            sides,
        }))
    }

    /// The GPU's name.
    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    /// A filler for one thread's sieve.
    pub fn filler(self: &Arc<Self>) -> Box<dyn BucketFill> {
        let geos = self.sides.iter().flatten().map(|s| s.geo);
        let most = |f: fn(&Geo) -> usize| geos.clone().map(|g| f(&g)).max().unwrap_or(0);
        let device = &self.device;
        let buffer = |words: usize| Buffer::new(device, words * 4).expect("GPU memory");
        let side = |s: &Option<Side>| {
            s.as_ref().map(|s| {
                let slabs = s.geo.slabs as usize;
                (buffer(slabs + 1), buffer(s.geo.slices as usize * slabs))
            })
        };
        Box::new(Filler {
            gpu: Arc::clone(self),
            steps: buffer(most(|g| g.n as usize) * 4),
            counts: buffer(most(|g| g.groups as usize * g.slabs as usize)),
            totals: buffer(most(|g| g.slabs as usize)),
            out: [side(&self.sides[0]), side(&self.sides[1])],
            data: Vec::new(),
            running: None,
        })
    }
}

/// The bytes of RAM, which the GPU shares.
pub fn memory() -> u64 {
    NSProcessInfo::processInfo().physicalMemory()
}

/// A fill's commands, as the GPU runs them.
type Commands = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// One thread's buffers for filling its sieve's buckets.
struct Filler {
    gpu: Arc<Gpu>,
    steps: Buffer,
    counts: Buffer,
    totals: Buffer,
    /// Each side's `starts` and `marks`.
    out: [Option<(Buffer, Buffer)>; 2],
    /// The sieve's `data`, where each is, as buffers over them.
    data: Vec<(usize, usize, Buffer)>,
    /// The fill begun last, and the length of each side's `data` it was
    /// given.
    running: Option<(Commands, [Option<usize>; 2])>,
}

// SAFETY: the command buffer is only waited on and read by the thread
// that owns the filler.
unsafe impl Send for Filler {}

impl Filler {
    /// A buffer over `data`, which a sieve keeps for as long as it has
    /// this filler.
    fn data(&mut self, data: &mut [u32]) -> Option<Buffer> {
        let at = (data.as_mut_ptr() as usize, data.len());
        if let Some(d) = self.data.iter().find(|d| (d.0, d.1) == at) {
            return Some(Buffer(d.2.0.clone()));
        }
        let pointer = NonNull::new(data.as_mut_ptr().cast::<c_void>())?;
        // SAFETY: `data` is page-aligned and a whole number of pages, as
        // `BucketFill` promises, and outlives the buffer's use.
        let buffer = unsafe {
            self.gpu
                .device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    pointer,
                    size_of_val(data),
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }?;
        self.data.push((at.0, at.1, Buffer(buffer.clone())));
        Some(Buffer(buffer))
    }

    /// Encodes the kernels that fill side `side`'s buckets into `out`.
    fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        side: usize,
        basis: &Basis,
        out: &Buffer,
        cap: usize,
    ) -> bool {
        let gpu = &self.gpu;
        let (Some(plan), Some((starts, marks))) = (&gpu.sides[side], &self.out[side]) else {
            return false;
        };
        let geo = Geo {
            cap: cap.min(u32::MAX as usize) as u32,
            ..plan.geo
        };
        let slabs = geo.slabs as usize;
        let size = |n: usize| MTLSize {
            width: n,
            height: 1,
            depth: 1,
        };
        let k = &gpu.kernels;
        // SAFETY: each kernel's buffers and bytes are as `gpu.metal`
        // declares them, and large enough for `geo`. The kernels of one
        // encoder run in order, so the sides may share the buffers
        // between.
        unsafe {
            let bytes = |value: *const c_void, len: usize, index: usize| {
                encoder.setBytes_length_atIndex(
                    NonNull::new_unchecked(value.cast_mut()),
                    len,
                    index,
                );
            };
            let geo_at = |index| bytes((&raw const geo).cast(), size_of::<Geo>(), index);
            let buffers = |list: &[&Buffer]| {
                for (i, b) in list.iter().enumerate() {
                    encoder.setBuffer_offset_atIndex(Some(&b.0), 0, i);
                }
            };
            // Transform.
            encoder.setComputePipelineState(&k[0]);
            buffers(&[&plan.p, &plan.r, &self.steps]);
            bytes((&raw const *basis).cast(), size_of::<Basis>(), 3);
            geo_at(4);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                size((geo.n as usize).div_ceil(THREADS)),
                size(THREADS),
            );
            // Count.
            encoder.setComputePipelineState(&k[1]);
            buffers(&[&self.steps, &plan.groups, &self.counts]);
            geo_at(3);
            encoder.setThreadgroupMemoryLength_atIndex(slabs * 4, 0);
            encoder
                .dispatchThreadgroups_threadsPerThreadgroup(size(geo.groups as usize), size(GROUP));
            // Scan.
            encoder.setComputePipelineState(&k[2]);
            buffers(&[&self.counts, &self.totals]);
            geo_at(2);
            encoder.setThreadgroupMemoryLength_atIndex(THREADS * 4, 0);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(size(slabs), size(THREADS));
            // Starts.
            encoder.setComputePipelineState(&k[3]);
            buffers(&[&self.totals, starts]);
            geo_at(2);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(size(1), size(1));
            // Marks.
            encoder.setComputePipelineState(&k[4]);
            buffers(&[&self.counts, &plan.first, marks]);
            geo_at(3);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                size((geo.slices as usize * slabs).div_ceil(THREADS)),
                size(THREADS),
            );
            // Place.
            encoder.setComputePipelineState(&k[5]);
            buffers(&[
                &self.steps,
                &plan.groups,
                &self.counts,
                starts,
                &plan.tag,
                out,
            ]);
            geo_at(6);
            encoder.setThreadgroupMemoryLength_atIndex(slabs * 4, 0);
            encoder.setThreadgroupMemoryLength_atIndex(slabs * 4, 1);
            encoder
                .dispatchThreadgroups_threadsPerThreadgroup(size(geo.groups as usize), size(GROUP));
        }
        true
    }
}

impl BucketFill for Filler {
    fn begin(&mut self, u: (i64, i64), v: (i64, i64), data: [Option<&mut [u32]>; 2]) -> bool {
        assert!(
            self.running.is_none(),
            "a fill begun before the last finished"
        );
        let basis = Basis {
            ua: u.0,
            ub: u.1,
            va: v.0,
            vb: v.1,
        };
        let Some(commands) = self.gpu.queue.commandBuffer() else {
            return false;
        };
        let Some(encoder) = commands.computeCommandEncoder() else {
            return false;
        };
        let mut caps = [None; 2];
        for (side, data) in data.into_iter().enumerate() {
            let Some(data) = data else { continue };
            let cap = data.len();
            if let Some(out) = self.data(data)
                && self.encode(&encoder, side, &basis, &out, cap)
            {
                caps[side] = Some(cap);
            }
        }
        encoder.endEncoding();
        if caps == [None; 2] {
            return false;
        }
        commands.commit();
        self.running = Some((commands, caps));
        true
    }

    fn finish(&mut self, out: [Option<(&mut [u32], &mut [u32])>; 2]) -> [bool; 2] {
        let Some((commands, caps)) = self.running.take() else {
            return [false; 2];
        };
        commands.waitUntilCompleted();
        if commands.status() != MTLCommandBufferStatus::Completed {
            return [false; 2];
        }
        let mut filled = [false; 2];
        for (side, out) in out.into_iter().enumerate() {
            let (Some((starts, marks)), Some(cap), Some((gpu_starts, gpu_marks))) =
                (out, caps[side], &self.out[side])
            else {
                continue;
            };
            let slabs = starts.len() - 1;
            if gpu_starts.0.length() < starts.len() * 4 || gpu_marks.0.length() < marks.len() * 4 {
                continue;
            }
            starts.copy_from_slice(gpu_starts.words(slabs + 1));
            marks.copy_from_slice(gpu_marks.words(marks.len()));
            filled[side] = starts[slabs] as usize <= cap;
        }
        filled
    }
}
