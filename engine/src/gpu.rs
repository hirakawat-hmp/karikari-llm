//! Thin wgpu layer: buffers, kernels, and a recorded "plan" of dispatches that is built once and replayed every step.
use std::collections::HashMap;
use std::rc::Rc;

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    pipes: std::cell::RefCell<HashMap<&'static str, Rc<wgpu::ComputePipeline>>>,
    ubo_align: u64,
}

#[derive(Clone)]
pub struct Buf {
    pub buf: wgpu::Buffer,
    pub len: usize, // elements (4 bytes each)
}

const COMMON: &str = include_str!("shaders/common.wgsl");
fn kernel_src(name: &str) -> &'static str {
    match name {
        "matmul" => include_str!("shaders/matmul.wgsl"),
        "rmsnorm_fwd" => include_str!("shaders/rmsnorm_fwd.wgsl"),
        "rmsnorm_bwd" => include_str!("shaders/rmsnorm_bwd.wgsl"),
        "colsum" => include_str!("shaders/colsum.wgsl"),
        "rope_split" => include_str!("shaders/rope_split.wgsl"),
        "softmax" => include_str!("shaders/softmax.wgsl"),
        "elem" => include_str!("shaders/elem.wgsl"),
        "embed" => include_str!("shaders/embed.wgsl"),
        "kl" => include_str!("shaders/kl.wgsl"),
        "adamw" => include_str!("shaders/adamw.wgsl"),
        _ => panic!("unknown kernel {name}"),
    }
}

impl Gpu {
    pub fn new() -> anyhow::Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))?;
        let info = adapter.get_info();
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::empty(),
            required_limits: limits.clone(),
            ..Default::default()
        }))?;
        Ok(Gpu { device, queue, info, pipes: Default::default(), ubo_align: limits.min_uniform_buffer_offset_alignment as u64 })
    }

    pub fn pipe(&self, name: &'static str) -> Rc<wgpu::ComputePipeline> {
        if let Some(p) = self.pipes.borrow().get(name) {
            return p.clone();
        }
        let src = format!("{COMMON}\n{}", kernel_src(name));
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(name),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let p = Rc::new(self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        }));
        self.pipes.borrow_mut().insert(name, p.clone());
        p
    }

    pub fn alloc(&self, len: usize) -> Buf {
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (len.max(1) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Buf { buf, len }
    }
    pub fn upload_f32(&self, data: &[f32]) -> Buf {
        let b = self.alloc(data.len());
        self.queue.write_buffer(&b.buf, 0, bytemuck::cast_slice(data));
        b
    }
    pub fn upload_u32(&self, data: &[u32]) -> Buf {
        let b = self.alloc(data.len());
        self.queue.write_buffer(&b.buf, 0, bytemuck::cast_slice(data));
        b
    }
    pub fn write(&self, b: &Buf, data: &[f32]) {
        self.queue.write_buffer(&b.buf, 0, bytemuck::cast_slice(data));
    }
    pub fn read(&self, b: &Buf) -> Vec<f32> {
        let size = (b.len * 4) as u64;
        let stage = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&b.buf, 0, &stage, 0, size);
        self.queue.submit([enc.finish()]);
        stage.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
        self.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let v = bytemuck::cast_slice::<u8, f32>(&stage.get_mapped_range(..).unwrap()).to_vec();
        stage.unmap();
        v
    }
    pub fn sync(&self) {
        self.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }
}

struct Rec {
    pipe: Rc<wgpu::ComputePipeline>,
    uni: [u32; 32],
    bufs: Vec<wgpu::Buffer>,
    wg: [u32; 3],
}
struct Op {
    pipe: Rc<wgpu::ComputePipeline>,
    bg: wgpu::BindGroup,
    wg: [u32; 3],
}

/// A recorded list of dispatches. Record with `push`, then `finish` once; `run` replays it.
pub struct Plan {
    recs: Vec<Rec>,
    ops: Vec<Op>,
    _ubo: Option<wgpu::Buffer>,
}

/// Split a 1-D workgroup count over x/y to respect the 65535 limit.
pub fn grid1(groups: usize) -> [u32; 3] {
    if groups <= 65535 { [groups.max(1) as u32, 1, 1] } else { [65535, groups.div_ceil(65535) as u32, 1] }
}

impl Plan {
    pub fn new() -> Self {
        Plan { recs: vec![], ops: vec![], _ubo: None }
    }
    pub fn push(&mut self, gpu: &Gpu, kernel: &'static str, params: &[u32], bufs: &[&Buf], wg: [u32; 3]) {
        let mut uni = [0u32; 32];
        uni[..params.len()].copy_from_slice(params);
        self.recs.push(Rec { pipe: gpu.pipe(kernel), uni, bufs: bufs.iter().map(|b| b.buf.clone()).collect(), wg });
    }
    pub fn len(&self) -> usize {
        self.recs.len() + self.ops.len()
    }
    pub fn finish(&mut self, gpu: &Gpu) {
        let stride = 128u64.max(gpu.ubo_align).next_multiple_of(gpu.ubo_align);
        let mut data = vec![0u8; (stride as usize) * self.recs.len().max(1)];
        for (i, r) in self.recs.iter().enumerate() {
            let o = i * stride as usize;
            data[o..o + 128].copy_from_slice(bytemuck::cast_slice(&r.uni));
        }
        let ubo = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ubo"),
            size: data.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&ubo, 0, &data);
        for (i, r) in self.recs.drain(..).enumerate() {
            let layout = r.pipe.get_bind_group_layout(0);
            let mut entries = vec![wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &ubo,
                    offset: i as u64 * stride,
                    size: std::num::NonZeroU64::new(128),
                }),
            }];
            for (j, b) in r.bufs.iter().enumerate() {
                entries.push(wgpu::BindGroupEntry { binding: j as u32 + 1, resource: b.as_entire_binding() });
            }
            let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &entries });
            self.ops.push(Op { pipe: r.pipe, bg, wg: r.wg });
        }
        self._ubo = Some(ubo);
    }
    pub fn run(&self, gpu: &Gpu) {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for op in &self.ops {
                pass.set_pipeline(&op.pipe);
                pass.set_bind_group(0, &op.bg, &[]);
                pass.dispatch_workgroups(op.wg[0], op.wg[1], op.wg[2]);
            }
        }
        gpu.queue.submit([enc.finish()]);
    }
}
