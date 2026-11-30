use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use narc_core::{
    BakedCacheBundle, CameraState, I18n, Locale, RenderMode, MAX_PILLARS, MIN_PILLARS,
};
use narc_render::{
    request_device_for_adapter, GpuProfiler, NarcRenderer, ReferenceBaselineMeasurement,
    RenderParams,
};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

struct InteractiveGpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: NarcRenderer,
    profiler: GpuProfiler,
    egui_ctx: egui::Context,
    egui_winit: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

struct InteractiveApp {
    bundle: BakedCacheBundle,
    i18n: I18n,
    init_width: u32,
    init_height: u32,
    params: RenderParams,
    gpu: Option<InteractiveGpuState>,
    baseline: ReferenceBaselineMeasurement,
    need_baseline_refresh: bool,

    // Smoothed live metrics
    last_frame_instant: Instant,
    smoothed_fps: f64,
    smoothed_frame_ms: f64,
    smoothed_ref_ms: f64,
    smoothed_narc_ms: f64,

    // Input state
    pressed_keys: HashSet<KeyCode>,
    dragging: bool,
    last_cursor: Option<(f64, f64)>,
}

impl InteractiveApp {
    fn new(
        bundle: BakedCacheBundle,
        i18n: I18n,
        width: u32,
        height: u32,
        pillar_count: u32,
    ) -> Self {
        let mut camera = CameraState::default();
        camera.set_from_trajectory(0.0);
        Self {
            bundle,
            i18n,
            init_width: width,
            init_height: height,
            params: RenderParams {
                mode: RenderMode::NarcCascades,
                pillar_count,
                demodulate: true,
                shadows_enabled: true,
                split_screen: false,
                split_x: 0.5,
                exposure: 1.15,
                heatmap_gain: 12.0,
                light_speed: 0.9,
                time_seconds: 0.0,
                camera,
            },
            gpu: None,
            baseline: ReferenceBaselineMeasurement {
                ref_total_ms: 0.0,
                narc_total_ms: 0.0,
                uniform_total_ms: 0.0,
                psnr_cascades_db: 0.0,
                psnr_uniform_db: 0.0,
            },
            need_baseline_refresh: true,
            last_frame_instant: Instant::now(),
            smoothed_fps: 60.0,
            smoothed_frame_ms: 16.6,
            smoothed_ref_ms: 0.0,
            smoothed_narc_ms: 0.0,
            pressed_keys: HashSet::new(),
            dragging: false,
            last_cursor: None,
        }
    }

    fn init_gpu(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        let attrs = WindowAttributes::default()
            .with_title(self.i18n.t("app.title"))
            .with_inner_size(LogicalSize::new(self.init_width, self.init_height))
            .with_min_inner_size(LogicalSize::new(640, 400));
        let window = Arc::new(event_loop.create_window(attrs)?);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let surface = instance.create_surface(Arc::clone(&window))?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| anyhow::anyhow!("{}", self.i18n.t("error.no_adapter")))?;

        let ctx = pollster::block_on(request_device_for_adapter(&adapter))?;
        println!(
            "{}",
            self.i18n.t_fmt(
                "log.adapter_selected",
                &[
                    ("name", ctx.adapter_info.name.clone()),
                    ("backend", format!("{:?}", ctx.adapter_info.backend)),
                ]
            )
        );

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let phys = window.inner_size();
        let w = phys.width.max(1);
        let h = phys.height.max(1);

        // Prefer Immediate/Mailbox for uncapped speedup visibility when available, fallback Fifo
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
            wgpu::PresentMode::Immediate
        } else {
            wgpu::PresentMode::Fifo
        };

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: w,
            height: h,
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&ctx.device, &surface_config);

        let profiler = GpuProfiler::new(&ctx.device, &ctx.queue);
        if profiler.is_gpu_enabled() {
            println!(
                "{}",
                self.i18n.t_fmt(
                    "log.timestamps_enabled",
                    &[("period", format!("{:.2}", profiler.timestamp_period_ns()))]
                )
            );
        } else {
            println!("{}", self.i18n.t("log.timestamps_fallback"));
        }

        let renderer = NarcRenderer::new(&ctx.device, &ctx.queue, format, w, h, &self.bundle);

        let egui_ctx = egui::Context::default();
        let egui_winit = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&ctx.device, format, None, 1, false);

        self.gpu = Some(InteractiveGpuState {
            window,
            surface,
            surface_config,
            device: ctx.device,
            queue: ctx.queue,
            renderer,
            profiler,
            egui_ctx,
            egui_winit,
            egui_renderer,
        });
        self.last_frame_instant = Instant::now();
        self.need_baseline_refresh = true;
        Ok(())
    }

    fn update_simulation(&mut self, dt: f32) {
        self.params.time_seconds += dt;

        // Free-fly camera movement (WASD + ZQSD + Q/E/Space/Shift)
        let mut fwd = 0.0_f32;
        let mut right = 0.0_f32;
        let mut up = 0.0_f32;
        if self.pressed_keys.contains(&KeyCode::KeyW) || self.pressed_keys.contains(&KeyCode::KeyZ) {
            fwd += 1.0;
        }
        if self.pressed_keys.contains(&KeyCode::KeyS) {
            fwd -= 1.0;
        }
        if self.pressed_keys.contains(&KeyCode::KeyD) {
            right += 1.0;
        }
        if self.pressed_keys.contains(&KeyCode::KeyA) || self.pressed_keys.contains(&KeyCode::KeyQ) {
            right -= 1.0;
        }
        if self.pressed_keys.contains(&KeyCode::KeyE) {
            up += 1.0;
        }
        if self.pressed_keys.contains(&KeyCode::ShiftLeft)
            || self.pressed_keys.contains(&KeyCode::ShiftRight)
        {
            up -= 1.0;
        }

        if fwd.abs() > 0.0 || right.abs() > 0.0 || up.abs() > 0.0 {
            self.params.camera.auto_orbit = false;
            self.params.camera.move_local(fwd, right, up, dt * 8.5);
        } else if self.params.camera.auto_orbit {
            self.params.camera.set_from_trajectory(self.params.time_seconds);
        }
    }

    fn render_frame(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame_instant).as_secs_f32().clamp(0.0001, 0.1);
        self.last_frame_instant = now;
        let inst_ms = dt as f64 * 1000.0;
        self.smoothed_frame_ms = self.smoothed_frame_ms * 0.90 + inst_ms * 0.10;
        self.smoothed_fps = if self.smoothed_frame_ms > 1e-4 {
            1000.0 / self.smoothed_frame_ms
        } else {
            0.0
        };

        self.update_simulation(dt);

        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        // Run synchronized 3-mode baseline & PSNR capture on startup or when requested
        if self.need_baseline_refresh {
            self.baseline = gpu.renderer.measure_reference_and_psnr(
                &gpu.device,
                &gpu.queue,
                &self.params,
                &mut gpu.profiler,
            );
            self.smoothed_ref_ms = self.baseline.ref_total_ms;
            self.smoothed_narc_ms = self.baseline.narc_total_ms;
            self.need_baseline_refresh = false;
        }

        let output = match gpu.surface.get_current_texture() {
            Ok(tex) => tex,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                gpu.surface.configure(&gpu.device, &gpu.surface_config);
                return;
            }
            Err(_) => return,
        };
        let target_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("interactive_frame_encoder"),
            });

        // 1. Encode NARC-RC 3-pass rendering pipeline
        let timestamp_slot = gpu.renderer.encode_frame(
            &gpu.queue,
            &mut encoder,
            &target_view,
            &self.params,
            &mut gpu.profiler,
        );

        // Update rolling Reference / NARC-RC ms when active mode matches
        let timings = gpu.profiler.last_timings();
        match self.params.mode {
            RenderMode::Reference if timings.total_ms > 0.0 => {
                self.smoothed_ref_ms = if self.smoothed_ref_ms <= 0.0 {
                    timings.total_ms
                } else {
                    self.smoothed_ref_ms * 0.90 + timings.total_ms * 0.10
                };
            }
            RenderMode::NarcCascades if timings.total_ms > 0.0 => {
                self.smoothed_narc_ms = if self.smoothed_narc_ms <= 0.0 {
                    timings.total_ms
                } else {
                    self.smoothed_narc_ms * 0.90 + timings.total_ms * 0.10
                };
            }
            _ => {}
        }

        // 2. Build responsive egui HUD overlay
        let raw_input = gpu.egui_winit.take_egui_input(gpu.window.as_ref());
        let cascades_mb = self.bundle.config.cascades_bytes() as f64 / (1024.0 * 1024.0);
        let uniform_mb = self.bundle.config.uniform_bytes() as f64 / (1024.0 * 1024.0);
        let textures_mb = self.bundle.config.textures_bytes() as f64 / (1024.0 * 1024.0);
        let vram_savings_pct = (1.0 - cascades_mb / uniform_mb.max(1e-6)) * 100.0;
        let speedup = if self.smoothed_narc_ms > 1e-4 && self.smoothed_ref_ms > 1e-4 {
            self.smoothed_ref_ms / self.smoothed_narc_ms
        } else {
            1.0
        };
        let (res_w, res_h) = gpu.renderer.resolution();

        let mut trigger_remeasure = false;
        let mut locale_changed: Option<Locale> = None;

        let full_output = gpu.egui_ctx.run(raw_input, |ctx| {
            let screen_w = ctx.screen_rect().width();
            let panel_max_w = (screen_w * 0.36).clamp(240.0, 350.0);

            egui::Window::new(self.i18n.t("hud.panel_title"))
                .default_pos(egui::pos2(12.0, 12.0))
                .default_width(panel_max_w)
                .max_width(panel_max_w)
                .resizable(true)
                .collapsible(true)
                .vscroll(true)
                .show(ctx, |ui| {
                    // Language selector
                    ui.horizontal(|ui| {
                        ui.label(self.i18n.t("hud.control.language"));
                        let cur = self.i18n.locale();
                        if ui.selectable_label(cur == Locale::Fr, Locale::Fr.label()).clicked() {
                            locale_changed = Some(Locale::Fr);
                        }
                        if ui.selectable_label(cur == Locale::En, Locale::En.label()).clicked() {
                            locale_changed = Some(Locale::En);
                        }
                    });
                    ui.separator();

                    // Render mode selector (1..4)
                    ui.heading(self.i18n.t("hud.section.mode"));
                    for mode in [
                        RenderMode::Reference,
                        RenderMode::NarcCascades,
                        RenderMode::NarcUniform,
                        RenderMode::ErrorHeatmap,
                    ] {
                        ui.radio_value(&mut self.params.mode, mode, self.i18n.t(mode.i18n_key()));
                    }
                    ui.separator();

                    // Performance & Quality metrics
                    ui.heading(self.i18n.t("hud.section.metrics"));
                    let timing_src = if timings.gpu_timestamps_used {
                        self.i18n.t("hud.metric.timing_source_gpu")
                    } else {
                        self.i18n.t("hud.metric.timing_source_cpu")
                    };
                    ui.small(timing_src);

                    egui::Grid::new("narc_metrics_grid")
                        .num_columns(2)
                        .striped(true)
                        .show(ui, |ui| {
                            ui.label(self.i18n.t("hud.metric.resolution"));
                            ui.monospace(format!("{}x{}", res_w, res_h));
                            ui.end_row();

                            ui.label(self.i18n.t("hud.metric.fps"));
                            ui.monospace(format!(
                                "{} ({} ms)",
                                self.i18n.format_float(self.smoothed_fps, 1),
                                self.i18n.format_float(self.smoothed_frame_ms, 2)
                            ));
                            ui.end_row();

                            ui.label(self.i18n.t("hud.metric.pass_gbuffer"));
                            ui.monospace(format!("{} ms", self.i18n.format_float(timings.gbuffer_ms, 3)));
                            ui.end_row();

                            ui.label(self.i18n.t("hud.metric.pass_radiance"));
                            ui.monospace(format!("{} ms", self.i18n.format_float(timings.radiance_ms, 3)));
                            ui.end_row();

                            ui.label(self.i18n.t("hud.metric.pass_composite"));
                            ui.monospace(format!("{} ms", self.i18n.format_float(timings.composite_ms, 3)));
                            ui.end_row();

                            ui.label(self.i18n.t("hud.metric.total_gpu"));
                            ui.monospace(format!("{} ms", self.i18n.format_float(timings.total_ms, 3)));
                            ui.end_row();

                            ui.label(self.i18n.t("hud.metric.speedup"));
                            ui.strong(format!("{}x", self.i18n.format_float(speedup, 2)));
                            ui.end_row();

                            ui.label(self.i18n.t("hud.metric.psnr_cascades"));
                            ui.strong(format!(
                                "{} dB",
                                self.i18n.format_float(self.baseline.psnr_cascades_db, 2)
                            ));
                            ui.end_row();

                            ui.label(self.i18n.t("hud.metric.psnr_uniform"));
                            ui.monospace(format!(
                                "{} dB",
                                self.i18n.format_float(self.baseline.psnr_uniform_db, 2)
                            ));
                            ui.end_row();
                        });

                    if ui.button(self.i18n.t("hud.control.remeasure")).clicked() {
                        trigger_remeasure = true;
                    }
                    ui.separator();

                    // Cache VRAM Footprint
                    ui.heading(self.i18n.t("hud.section.memory"));
                    egui::Grid::new("narc_memory_grid")
                        .num_columns(2)
                        .striped(true)
                        .show(ui, |ui| {
                            ui.label(self.i18n.t("hud.memory.cascades"));
                            ui.monospace(format!("{} MB", self.i18n.format_float(cascades_mb, 2)));
                            ui.end_row();

                            ui.label(self.i18n.t("hud.memory.uniform"));
                            ui.monospace(format!("{} MB", self.i18n.format_float(uniform_mb, 2)));
                            ui.end_row();

                            ui.label(self.i18n.t("hud.memory.savings"));
                            ui.strong(format!("-{}%", self.i18n.format_float(vram_savings_pct, 1)));
                            ui.end_row();

                            ui.label(self.i18n.t("hud.memory.textures"));
                            ui.monospace(format!("{} MB", self.i18n.format_float(textures_mb, 2)));
                            ui.end_row();

                            ui.label(self.i18n.t("hud.memory.uploads_per_frame"));
                            ui.monospace("0 B");
                            ui.end_row();
                        });
                    ui.separator();

                    // Scene Controls
                    ui.heading(self.i18n.t("hud.section.controls"));
                    ui.add(
                        egui::Slider::new(&mut self.params.light_speed, 0.0..=3.0)
                            .text(self.i18n.t("hud.control.light_speed")),
                    );

                    let prev_pillars = self.params.pillar_count;
                    let pillar_label = self
                        .i18n
                        .t_plural("hud.control.pillar_count", prev_pillars as usize);
                    ui.add(
                        egui::Slider::new(&mut self.params.pillar_count, MIN_PILLARS..=MAX_PILLARS)
                            .text(pillar_label),
                    );
                    if self.params.pillar_count != prev_pillars {
                        trigger_remeasure = true;
                    }

                    ui.add(
                        egui::Slider::new(&mut self.params.exposure, 0.4..=2.5)
                            .text(self.i18n.t("hud.control.exposure")),
                    );

                    ui.add(
                        egui::Slider::new(&mut self.params.heatmap_gain, 1.0..=30.0)
                            .text(self.i18n.t("hud.control.heatmap_gain")),
                    );

                    let prev_demod = self.params.demodulate;
                    ui.checkbox(
                        &mut self.params.demodulate,
                        self.i18n.t("hud.control.demodulation"),
                    );
                    if self.params.demodulate != prev_demod {
                        trigger_remeasure = true;
                    }

                    let prev_shadows = self.params.shadows_enabled;
                    ui.checkbox(
                        &mut self.params.shadows_enabled,
                        self.i18n.t("hud.control.dynamic_shadows"),
                    );
                    if self.params.shadows_enabled != prev_shadows {
                        trigger_remeasure = true;
                    }

                    ui.checkbox(
                        &mut self.params.split_screen,
                        self.i18n.t("hud.control.split_screen"),
                    );
                    if self.params.split_screen {
                        ui.add(
                            egui::Slider::new(&mut self.params.split_x, 0.05..=0.95)
                                .text(self.i18n.t("hud.control.split_pos")),
                        );
                    }

                    ui.checkbox(
                        &mut self.params.camera.auto_orbit,
                        self.i18n.t("hud.control.auto_camera"),
                    );

                    ui.separator();
                    ui.small(self.i18n.t("hud.hint.keys"));
                });
        });

        if let Some(loc) = locale_changed {
            self.i18n.set_locale(loc);
            gpu.window.set_title(&self.i18n.t("app.title"));
        }
        if trigger_remeasure {
            self.need_baseline_refresh = true;
        }

        gpu.egui_winit
            .handle_platform_output(gpu.window.as_ref(), full_output.platform_output);

        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [gpu.surface_config.width, gpu.surface_config.height],
            pixels_per_point: full_output.pixels_per_point,
        };
        let paint_jobs = gpu
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);

        for (id, image_delta) in &full_output.textures_delta.set {
            gpu.egui_renderer
                .update_texture(&gpu.device, &gpu.queue, *id, image_delta);
        }
        gpu.egui_renderer.update_buffers(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &paint_jobs,
            &screen_descriptor,
        );

        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui_overlay_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut rpass_static = rpass.forget_lifetime();
            gpu.egui_renderer
                .render(&mut rpass_static, &paint_jobs, &screen_descriptor);
        }

        for id in &full_output.textures_delta.free {
            gpu.egui_renderer.free_texture(id);
        }

        gpu.queue.submit(Some(encoder.finish()));
        output.present();
        gpu.profiler.post_submit_async(&gpu.device, timestamp_slot);
    }
}

impl ApplicationHandler for InteractiveApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_none() {
            if let Err(e) = self.init_gpu(event_loop) {
                eprintln!("Initialization error: {}", e);
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let mut consumed_by_ui = false;
        if let Some(gpu) = self.gpu.as_mut() {
            let resp = gpu.egui_winit.on_window_event(gpu.window.as_ref(), &event);
            consumed_by_ui = resp.consumed;
        }

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    let w = new_size.width.max(1);
                    let h = new_size.height.max(1);
                    gpu.surface_config.width = w;
                    gpu.surface_config.height = h;
                    gpu.surface.configure(&gpu.device, &gpu.surface_config);
                    gpu.renderer.resize(&gpu.device, w, h);
                    self.need_baseline_refresh = true;
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match event.state {
                        ElementState::Pressed => {
                            self.pressed_keys.insert(code);
                            if !consumed_by_ui {
                                match code {
                                    KeyCode::Digit1 => {
                                        self.params.split_screen = false;
                                        self.params.mode = RenderMode::Reference;
                                    }
                                    KeyCode::Digit2 => {
                                        self.params.split_screen = false;
                                        self.params.mode = RenderMode::NarcCascades;
                                    }
                                    KeyCode::Digit3 => {
                                        self.params.split_screen = false;
                                        self.params.mode = RenderMode::NarcUniform;
                                    }
                                    KeyCode::Digit4 => {
                                        self.params.split_screen = false;
                                        self.params.mode = RenderMode::ErrorHeatmap;
                                    }
                                    KeyCode::Digit5 => {
                                        self.params.split_screen = !self.params.split_screen;
                                    }
                                    KeyCode::Space => {
                                        self.params.camera.auto_orbit =
                                            !self.params.camera.auto_orbit;
                                    }
                                    KeyCode::Escape => event_loop.exit(),
                                    _ => {}
                                }
                            }
                        }
                        ElementState::Released => {
                            self.pressed_keys.remove(&code);
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if button == MouseButton::Left {
                    if state == ElementState::Pressed && !consumed_by_ui {
                        self.dragging = true;
                        self.params.camera.auto_orbit = false;
                    } else if state == ElementState::Released {
                        self.dragging = false;
                        self.last_cursor = None;
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.dragging && !consumed_by_ui {
                    if let Some((lx, ly)) = self.last_cursor {
                        let dx = (position.x - lx) as f32;
                        let dy = (position.y - ly) as f32;
                        self.params.camera.orbit_delta(dx, dy);
                    }
                    self.last_cursor = Some((position.x, position.y));
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if !consumed_by_ui {
                    let scroll_y = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(p) => (p.y as f32) * 0.04,
                    };
                    self.params.camera.auto_orbit = false;
                    self.params.camera.move_local(scroll_y, 0.0, 0.0, 1.2);
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
                if let Some(gpu) = self.gpu.as_ref() {
                    gpu.window.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(gpu) = self.gpu.as_ref() {
            gpu.window.request_redraw();
        }
    }
}

pub fn run_interactive(
    bundle: BakedCacheBundle,
    i18n: I18n,
    width: u32,
    height: u32,
    pillar_count: u32,
) -> Result<()> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = InteractiveApp::new(bundle, i18n, width, height, pillar_count);
    event_loop.run_app(&mut app)?;
    Ok(())
}
