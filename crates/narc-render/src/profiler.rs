use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Instant;

use narc_core::PassTimingsMs;

pub const QUERY_COUNT: u32 = 8;
const RING_LEN: usize = 3;

struct StagingSlot {
    buffer: wgpu::Buffer,
    pending_map: bool,
    mapped: Arc<AtomicBool>,
    has_second_radiance: bool,
}

/// GPU timestamp query profiler with asynchronous ring-buffer readback and clean CPU fallback.
pub struct GpuProfiler {
    enabled: bool,
    timestamp_period_ns: f64,
    query_set: Option<wgpu::QuerySet>,
    resolve_buffer: Option<wgpu::Buffer>,
    ring: Vec<StagingSlot>,
    write_idx: usize,
    last_timings: PassTimingsMs,
    cpu_frame_start: Instant,
}

impl GpuProfiler {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let enabled = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let timestamp_period_ns = queue.get_timestamp_period() as f64;

        if !enabled {
            return Self {
                enabled: false,
                timestamp_period_ns: 0.0,
                query_set: None,
                resolve_buffer: None,
                ring: Vec::new(),
                write_idx: 0,
                last_timings: PassTimingsMs::default(),
                cpu_frame_start: Instant::now(),
            };
        }

        let byte_size = (QUERY_COUNT as u64) * std::mem::size_of::<u64>() as u64;
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("narc_timestamp_queries"),
            ty: wgpu::QueryType::Timestamp,
            count: QUERY_COUNT,
        });
        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("narc_timestamp_resolve"),
            size: byte_size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let mut ring = Vec::with_capacity(RING_LEN);
        for i in 0..RING_LEN {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("narc_timestamp_staging_{}", i)),
                size: byte_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            ring.push(StagingSlot {
                buffer,
                pending_map: false,
                mapped: Arc::new(AtomicBool::new(false)),
                has_second_radiance: false,
            });
        }

        Self {
            enabled: true,
            timestamp_period_ns,
            query_set: Some(query_set),
            resolve_buffer: Some(resolve_buffer),
            ring,
            write_idx: 0,
            last_timings: PassTimingsMs {
                gpu_timestamps_used: true,
                ..Default::default()
            },
            cpu_frame_start: Instant::now(),
        }
    }

    pub fn is_gpu_enabled(&self) -> bool {
        self.enabled
    }

    pub fn timestamp_period_ns(&self) -> f64 {
        self.timestamp_period_ns
    }

    pub fn last_timings(&self) -> PassTimingsMs {
        self.last_timings
    }

    pub fn begin_frame(&mut self) {
        self.cpu_frame_start = Instant::now();
    }

    pub fn render_pass_timestamps(
        &self,
        begin_idx: u32,
        end_idx: u32,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.query_set
            .as_ref()
            .map(|qs| wgpu::RenderPassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(begin_idx),
                end_of_pass_write_index: Some(end_idx),
            })
    }

    pub fn compute_pass_timestamps(
        &self,
        begin_idx: u32,
        end_idx: u32,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.query_set
            .as_ref()
            .map(|qs| wgpu::ComputePassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(begin_idx),
                end_of_pass_write_index: Some(end_idx),
            })
    }

    /// Resolves queries into the current ring slot before queue submission.
    /// Returns the slot index that was written (if GPU timestamps are active and slot is free).
    pub fn resolve_into_encoder(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        has_second_radiance: bool,
    ) -> Option<usize> {
        if !self.enabled {
            return None;
        }
        let slot_idx = self.write_idx;
        if self.ring[slot_idx].pending_map {
            // Slot not yet ready; skip this frame's copy to avoid blocking.
            return None;
        }
        let qs = self.query_set.as_ref()?;
        let resolve = self.resolve_buffer.as_ref()?;
        let byte_size = (QUERY_COUNT as u64) * std::mem::size_of::<u64>() as u64;

        encoder.resolve_query_set(qs, 0..QUERY_COUNT, resolve, 0);
        encoder.copy_buffer_to_buffer(resolve, 0, &self.ring[slot_idx].buffer, 0, byte_size);
        self.ring[slot_idx].has_second_radiance = has_second_radiance;
        self.write_idx = (self.write_idx + 1) % self.ring.len();
        Some(slot_idx)
    }

    /// Triggers async map for a just-submitted slot and harvests any completed slots.
    pub fn post_submit_async(&mut self, device: &wgpu::Device, written_slot: Option<usize>) {
        if !self.enabled {
            let ms = self.cpu_frame_start.elapsed().as_secs_f64() * 1000.0;
            self.last_timings = PassTimingsMs {
                gbuffer_ms: ms * 0.25,
                radiance_ms: ms * 0.50,
                composite_ms: ms * 0.25,
                total_ms: ms,
                gpu_timestamps_used: false,
            };
            return;
        }

        if let Some(idx) = written_slot {
            let slot = &mut self.ring[idx];
            slot.pending_map = true;
            slot.mapped.store(false, Ordering::Release);
            let flag = Arc::clone(&slot.mapped);
            slot.buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    if res.is_ok() {
                        flag.store(true, Ordering::Release);
                    }
                });
        }

        device.poll(wgpu::Maintain::Poll);

        for slot in &mut self.ring {
            if slot.pending_map && slot.mapped.load(Ordering::Acquire) {
                let data = slot.buffer.slice(..).get_mapped_range();
                let ticks: &[u64] = bytemuck::cast_slice(&data);
                if ticks.len() >= QUERY_COUNT as usize {
                    self.last_timings = decode_ticks(
                        ticks,
                        self.timestamp_period_ns,
                        slot.has_second_radiance,
                    );
                }
                drop(data);
                slot.buffer.unmap();
                slot.pending_map = false;
                slot.mapped.store(false, Ordering::Release);
            }
        }
    }

    /// Synchronous readback for deterministic headless benchmarking.
    pub fn post_submit_sync(
        &mut self,
        device: &wgpu::Device,
        written_slot: Option<usize>,
    ) -> PassTimingsMs {
        if !self.enabled {
            device.poll(wgpu::Maintain::Wait);
            let ms = self.cpu_frame_start.elapsed().as_secs_f64() * 1000.0;
            let t = PassTimingsMs {
                gbuffer_ms: ms * 0.25,
                radiance_ms: ms * 0.50,
                composite_ms: ms * 0.25,
                total_ms: ms,
                gpu_timestamps_used: false,
            };
            self.last_timings = t;
            return t;
        }

        let Some(idx) = written_slot else {
            device.poll(wgpu::Maintain::Wait);
            return self.last_timings;
        };

        let slot = &mut self.ring[idx];
        let flag = Arc::clone(&slot.mapped);
        flag.store(false, Ordering::Release);
        slot.buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                if res.is_ok() {
                    flag.store(true, Ordering::Release);
                }
            });
        device.poll(wgpu::Maintain::Wait);

        if slot.mapped.load(Ordering::Acquire) {
            let data = slot.buffer.slice(..).get_mapped_range();
            let ticks: &[u64] = bytemuck::cast_slice(&data);
            if ticks.len() >= QUERY_COUNT as usize {
                self.last_timings =
                    decode_ticks(ticks, self.timestamp_period_ns, slot.has_second_radiance);
            }
            drop(data);
            slot.buffer.unmap();
        }
        slot.pending_map = false;
        slot.mapped.store(false, Ordering::Release);
        self.last_timings
    }
}

fn decode_ticks(ticks: &[u64], period_ns: f64, has_second_radiance: bool) -> PassTimingsMs {
    let to_ms = |a: u64, b: u64| -> f64 {
        if b >= a {
            ((b - a) as f64) * period_ns * 1e-6
        } else {
            0.0
        }
    };
    let gbuffer_ms = to_ms(ticks[0], ticks[1]);
    let rad1_ms = to_ms(ticks[2], ticks[3]);
    let rad2_ms = if has_second_radiance {
        to_ms(ticks[4], ticks[5])
    } else {
        0.0
    };
    let radiance_ms = rad1_ms + rad2_ms;
    let composite_ms = to_ms(ticks[6], ticks[7]);
    let total_ms = gbuffer_ms + radiance_ms + composite_ms;

    PassTimingsMs {
        gbuffer_ms,
        radiance_ms,
        composite_ms,
        total_ms,
        gpu_timestamps_used: true,
    }
}
