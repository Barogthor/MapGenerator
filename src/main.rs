use egui::ViewportId;
use egui_glium::EguiGlium;
use glium::backend::glutin::SimpleWindowBuilder;
use glium::glutin::surface::WindowSurface;
use glium::uniforms::AsUniformValue;
use glium::winit::application::ApplicationHandler;
use glium::winit::dpi::{PhysicalSize, Size};
use glium::winit::event::{StartCause, WindowEvent};
use glium::winit::event_loop::{ActiveEventLoop, EventLoop, EventLoopProxy};
use glium::winit::window::WindowId;
use glium::{glutin, winit, DrawParameters, Frame, Surface};

use math::glm::Vec2;
use math::map::{new_map, Map, MapShape};
use math::{float_eq, Boundary, Transform};
use std::sync::Arc;
use std::time::Instant;
use ui::{Binding, Gesture, Input};
use MapGenerator::background::{Built, Drawing, Job, Work, Worker};
use MapGenerator::camera::{MapCamera, OrbitCamera, PlanetCamera};
use MapGenerator::daylight::{add_daylight, Star};
use MapGenerator::mesh::MapMesh;
use MapGenerator::pipeline::MapPipelines;
use MapGenerator::tick::{
    TickSystem, TICK_DRAW_ID, TICK_FRAME_ID, TICK_RENDER_EGUI_ID, TICK_RENDER_ID,
};
use MapGenerator::view::Look;
use MapGenerator::{
    draw_params, outlines_fit, relief_ground_params, relief_layer_params, show_compass,
    show_window, InterfaceFocus, State, UniformStorage,
};

const WIDTH: f32 = 1920f32;
const HEIGHT: f32 = 1080f32;

/// Slowest and fastest moves of the camera, in units per second for a held key.
const CAMERA_SPEEDS: (f32, f32) = (10., 200.);

/// Longest time a frame moves the camera for, in seconds: a frame held back, as by the
/// vertices of a large map sent to the graphics card, does not throw the camera away.
const LONGEST_STEP: f64 = 0.1;

fn main() {
    let state = State::default();
    let boundary = Boundary::from_top_left(Vec2::new(-32.0, 32.0), 64., 64.);
    let map = Arc::new(new_map(boundary, state.settings));
    let look = state.look(map.settings().shape);
    let mesh = MapMesh::new(&map, look);
    let camera_speed = 50.0f32;
    let mut tick_system = TickSystem::default();
    tick_system.register_listener(TICK_FRAME_ID);
    tick_system.register_listener(TICK_DRAW_ID);
    tick_system.register_listener(TICK_RENDER_ID);
    let event_loop = EventLoop::builder().build().unwrap();
    let window_attributes = winit::window::Window::default_attributes()
        .with_title("Map generation")
        .with_inner_size(Size::Physical(PhysicalSize::new(
            WIDTH as u32,
            HEIGHT as u32,
        )));
    let _config_template_builder = glutin::config::ConfigTemplateBuilder::new();
    let (window, display) = SimpleWindowBuilder::new()
        .set_window_builder(window_attributes)
        .build(&event_loop);

    let egui = EguiGlium::new(ViewportId::ROOT, &display, &window, &event_loop);
    let input = Input::create();
    let binding = Binding::create();

    let mut pipelines = MapPipelines::new(&display);
    pipelines.upload(&display, &mesh);

    let camera = MapCamera::default();
    let planet = PlanetCamera::default();
    // let (mut w, mut h) = (
    //     display.get_framebuffer_dimensions().0,
    //     display.get_framebuffer_dimensions().1,
    // );

    // Initialize App with all the context
    let context = AppContext {
        input,
        camera,
        orbit: OrbitCamera::default(),
        star: Star::beside(&planet),
        star_moved: Instant::now(),
        planet,
        turning: None,
        drawn: look,
        ui_state: state,
        frame_diagnostic: tick_system,
        bindings: binding,
        map,
        worker: Worker::default(),
        pipelines,
        camera_speed,
    };

    let mut app = App {
        proxy: event_loop.create_proxy(),
        egui_glium: egui,
        window,
        display,
        context,
    };

    event_loop.run_app(&mut app).unwrap();
}

struct AppContext {
    input: Input,
    /// Camera of the 2D display.
    camera: MapCamera,
    /// Camera of the 3D display.
    orbit: OrbitCamera,
    /// Camera of a planet, always shown as a globe.
    planet: PlanetCamera,
    /// Star of a planet, which follows its camera.
    star: Star,
    /// When the star last followed the camera.
    star_moved: Instant,
    /// While the button turning the 3D view is held: whether it was pressed over the map.
    turning: Option<bool>,
    ui_state: State,
    /// What the vertices on display were built for.
    drawn: Look,
    frame_diagnostic: TickSystem,
    bindings: Binding,
    /// The map on display, shared with the worker while it draws it again.
    map: Arc<Map>,
    /// Generates the next map and builds the vertices, away from the window.
    worker: Worker,
    pipelines: MapPipelines,
    camera_speed: f32,
}

impl AppContext {
    /// Tells whether the map on display is a planet, shown as a globe whatever the display
    /// asked for.
    fn on_globe(&self) -> bool {
        self.map.settings().shape == MapShape::Planet
    }
}

struct App {
    /// Wakes the event loop from the worker thread.
    proxy: EventLoopProxy<()>,
    egui_glium: egui_glium::EguiGlium,
    window: winit::window::Window,
    display: glium::Display<WindowSurface>,
    context: AppContext,
}

impl App {
    fn redraw_window(&mut self) {
        self.context.frame_diagnostic.start_tick(TICK_RENDER_ID);

        self.egui_glium.run(&self.window, |egui_ctx| {
            let free = show_window(egui_ctx, &mut self.context.ui_state);
            let map = self.context.map.get_boundary();
            let screen = egui_ctx.screen_rect();
            self.context.camera.follow(map, free, screen);
            self.context.orbit.follow(map, free, screen);
            self.context.planet.follow(free, screen);
            // The map still shows the previous display until the worker has drawn the next one.
            let heading = match self.context.drawn.in_relief {
                true => self.context.orbit.heading(),
                false => 0.,
            };
            let (drawn, next) = (self.context.map.settings(), &self.context.ui_state.settings);
            show_compass(egui_ctx, free, heading, drawn, next);
        });

        self.move_star();

        let mut frame = self.display.draw();
        let bgc = {
            let c = &self.context.ui_state.background_color;
            (c[0], c[1], c[2], c[3])
        };
        frame.clear_color_and_depth(bgc, 1.);
        // The vertices are those of the previous display until the worker has built the next ones.
        let in_relief = self.context.drawn.in_relief || self.context.on_globe();
        let (vp, model) = if self.context.on_globe() {
            (self.context.planet.view_projection(), Transform::new())
        } else if in_relief {
            (self.context.orbit.view_projection(), Transform::new())
        } else {
            let camera = &self.context.camera;
            (camera.view_projection(), camera.model())
        };
        let model = model.get_raw();
        let mut uniforms = UniformStorage::default();
        uniforms.add("vp", vp.as_uniform_value());
        uniforms.add("model", model.as_uniform_value());
        let context = &self.context;
        let state = &context.ui_state;
        let tilt = context.map.settings().tilt;
        let night_falls = state.night_falls(context.drawn.view);
        let star = night_falls.then(|| context.star.direction(state.date, tilt));
        add_daylight(star, &mut uniforms);

        if in_relief {
            self.draw_relief(&mut frame, &uniforms);
        } else {
            self.draw_flat(&mut frame, &uniforms);
        }

        self.context
            .frame_diagnostic
            .start_tick(TICK_RENDER_EGUI_ID);
        self.egui_glium.paint(&self.display, &mut frame);
        self.context.frame_diagnostic.end_tick(TICK_RENDER_EGUI_ID);

        frame.finish().unwrap();
        self.context.frame_diagnostic.end_tick(TICK_RENDER_ID);
        // The sign that the worker is busy keeps turning.
        if self.context.ui_state.work != Work::Idle {
            self.window.request_redraw();
        }
    }

    /// Brings the star of the planet back beside the camera, by the time elapsed since it last did.
    fn move_star(&mut self) {
        let context = &mut self.context;
        // That of a whole frame, the wait for the screen included.
        let elapsed = context.star_moved.elapsed().as_secs_f64();
        context.star_moved = Instant::now();
        let elapsed = elapsed.min(LONGEST_STEP) as f32;
        let late = context.star.follow(&context.planet, elapsed);
        if late && context.on_globe() {
            self.window.request_redraw();
        }
    }

    /// Shows what the worker has finished, then gives it what the interface asks for:
    /// another map, or the one on display in another view or display. While it is busy,
    /// the requests wait: only the last one of each kind is kept.
    fn advance_work(&mut self) {
        if let Some(built) = self.context.worker.poll() {
            // Not a view the user has left while it was drawn.
            if built.is_wanted(&self.context.ui_state, &self.context.map) {
                self.show(built);
            }
        }
        let context = &mut self.context;
        let state = &mut context.ui_state;
        if context.worker.work() == Work::Idle {
            if let Some(job) = Job::next(state, &context.map, context.drawn) {
                let proxy = self.proxy.clone();
                context.worker.start(job, move || {
                    // The event loop is gone when the window closes during a generation.
                    let _ = proxy.send_event(());
                });
            }
        }
        // A generation waiting for the worker to be free has already been asked for.
        let work = if state.regenerate {
            Work::Generating
        } else {
            context.worker.work()
        };
        if work != state.work {
            state.work = work;
            self.window.request_redraw();
        }
    }

    /// Puts a map and its vertices on display.
    fn show(&mut self, built: Built) {
        let context = &mut self.context;
        match &built.drawing {
            Drawing::Whole(mesh) => context.pipelines.upload(&self.display, mesh),
            Drawing::Colors(colors) => context.pipelines.upload_colors(&self.display, colors),
        }
        context.map = built.map;
        context.ui_state.show(&context.map);
        context.drawn = built.look;
        self.window.request_redraw();
    }

    /// Draws the map from above: the height of the vertices sorts them.
    fn draw_flat(&self, frame: &mut Frame, uniforms: &UniformStorage) {
        let context = &self.context;
        let params = draw_params();
        for pipeline in [&context.pipelines.ground, &context.pipelines.layers] {
            pipeline.draw(frame, uniforms, &params).unwrap();
        }
        self.draw_marks(frame, uniforms, &params);
    }

    /// Draws the map in relief, or a globe: what lies on the ground is painted over it, in
    /// order, and hidden by the ground before it.
    fn draw_relief(&self, frame: &mut Frame, uniforms: &UniformStorage) {
        let context = &self.context;
        let shape = context.map.settings().shape;
        let seen = (context.drawn.view, context.ui_state.date);
        let params = relief_ground_params();
        let pipelines = &context.pipelines;
        pipelines
            .draw_ground(shape, seen, frame, uniforms, &params)
            .unwrap();
        let params = relief_layer_params();
        self.draw_marks(frame, uniforms, &params);
        pipelines
            .draw_layers(shape, seen, frame, uniforms, &params)
            .unwrap();
        if context.ui_state.show_winds {
            pipelines
                .winds
                .draw(seen, frame, uniforms, &params)
                .unwrap();
        }
    }

    /// Draws the sites and the outlines, if the user wants them.
    fn draw_marks(&self, frame: &mut Frame, uniforms: &UniformStorage, params: &DrawParameters) {
        let context = &self.context;
        if context.ui_state.show_sites {
            let sites = &context.pipelines.sites;
            sites.draw(frame, uniforms, params).unwrap();
        }
        // Smaller than a few pixels, the cells would disappear under their outlines.
        let height = frame.get_dimensions().1 as f32;
        let pixels_per_unit = match (context.on_globe(), context.drawn.in_relief) {
            (true, _) => context.planet.pixels_per_unit(height),
            (false, true) => context.orbit.pixels_per_unit(height),
            (false, false) => context.camera.pixels_per_unit(height),
        };
        if context.ui_state.show_outlines && outlines_fit(context.map.cell_side(), pixels_per_unit)
        {
            let outlines = &context.pipelines.outlines;
            outlines.draw(frame, uniforms, params).unwrap();
        }
    }

    /// Turns the 3D view or the planet and changes its distance, except from a gesture made
    /// on the interface (`over_interface: bool`). A drag belongs to the place it started
    /// from.
    fn handle_orbit_gestures(&mut self, scroll: f32, over_interface: bool) {
        /// Zoom per unit of the wheel: a notch brings the camera about 11 % closer.
        const ZOOM_SPEED: f32 = 4.;

        let context = &mut self.context;
        let on_globe = context.on_globe();
        let in_relief = context.ui_state.in_relief;
        if context.input.poll_gesture(&context.bindings.toggle_mouse) {
            let turning = *context.turning.get_or_insert(!over_interface);
            let look = context.input.poll_analog2d(&context.bindings.look);
            if turning && look != Vec2::zeros() {
                if on_globe {
                    context.planet.turn(look);
                } else if in_relief {
                    context.orbit.turn(look);
                }
            }
        } else {
            context.turning = None;
        }
        if scroll != 0. && !over_interface {
            if on_globe {
                context.planet.approach(ZOOM_SPEED * scroll);
            } else if in_relief {
                context.orbit.approach(ZOOM_SPEED * scroll);
            }
        }
    }

    /// Handles the gestures of an event, except those the interface keeps for itself:
    /// Escape then closes a list or cancels a value instead of leaving. Returns
    /// `Some(())` when the user leaves.
    fn handle_input_events_window(&mut self) -> Option<()> {
        let focus = InterfaceFocus::of(self.egui_glium.egui_ctx());
        let exit = &self.context.bindings.exit;
        if (!focus.keyboard && self.context.input.poll_gesture(exit))
            || self.context.input.poll_gesture(&Gesture::QuitTrigger)
            || self.context.ui_state.quit
        {
            return Some(());
        }

        let step = self
            .context
            .input
            .poll_analog2d(&self.context.bindings.scroll);
        self.handle_orbit_gestures(step.y, focus.pointer);
        let flat = !self.context.ui_state.in_relief && !self.context.on_globe();
        if flat && !focus.pointer && !float_eq(step.y, 0.0, 1e-3) {
            self.context.camera.zoom(-step.y * 10.);
        }

        let context = &mut self.context;
        if !focus.keyboard {
            if context.input.poll_gesture(&context.bindings.speedup) {
                context.camera_speed += 5.;
            }
            if context.input.poll_gesture(&context.bindings.speeddown) {
                context.camera_speed -= 5.;
            }
            let (slowest, fastest) = CAMERA_SPEEDS;
            context.camera_speed = context.camera_speed.clamp(slowest, fastest);
        }

        self.context.input.tick_reset();
        None
    }

    /// Moves the camera and the year by the time elapsed since the previous frame, then counts
    /// this one. Runs once per drawn frame, whatever the number of window events.
    fn finish_frame(&mut self) {
        /// Move of the 3D camera for one unit of the 2D one: as fast across the screen.
        const WALK_SPEED: f32 = 0.035;
        /// Turn of a planet for one unit of the 2D camera, in radians when it is whole.
        const TURN_SPEED: f32 = 0.15;

        if let Some(duration) = self.context.frame_diagnostic.duration_since_frame_start() {
            // Nothing to draw in a minimized window: the year goes on once it is back.
            let seen = self.window.is_minimized() != Some(true);
            let elapsed = duration.min(LONGEST_STEP) as f32;
            if seen && self.context.ui_state.play(elapsed) {
                self.window.request_redraw();
            }
            let step = self
                .context
                .input
                .poll_analog2d(&self.context.bindings.movement);

            // The keys read by the interface do not move the map.
            let focus = InterfaceFocus::of(self.egui_glium.egui_ctx());
            if (step.y != 0. || step.x != 0.) && !focus.keyboard {
                let duration = duration.min(LONGEST_STEP) as f32;
                let offset = step * self.context.camera_speed * duration;
                if self.context.on_globe() {
                    // The view goes where the keys point: the surface goes the other way.
                    let drag = Vec2::new(-offset.x, offset.y);
                    self.context.planet.turn(drag * TURN_SPEED);
                } else if !self.context.ui_state.in_relief {
                    self.context.camera.pan(offset);
                } else {
                    self.context.orbit.walk(offset * WALK_SPEED);
                }
            }
        }

        self.context.frame_diagnostic.end_tick(TICK_FRAME_ID);
        self.context.frame_diagnostic.update_time();
        if self.context.frame_diagnostic.should_reset() {
            self.context.frame_diagnostic.debug_tick_iteration();
            self.context.frame_diagnostic.reset();
        }
        self.context.frame_diagnostic.start_tick(TICK_FRAME_ID);
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, _event_loop: &ActiveEventLoop) {}

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        use winit::event::WindowEvent;
        match &event {
            WindowEvent::CloseRequested | WindowEvent::Destroyed => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                self.display.resize((*new_size).into());
            }
            WindowEvent::RedrawRequested => {
                self.redraw_window();
                self.finish_frame();
            }
            _ => {}
        }
        self.context.input.update_window_event(&event);

        let event_response = self.egui_glium.on_event(&self.window, &event);

        if event_response.repaint {
            self.window.request_redraw();
        }

        if self.handle_input_events_window().is_some() {
            event_loop.exit();
        }

        self.advance_work();
    }

    fn new_events(&mut self, _event_loop: &ActiveEventLoop, cause: StartCause) {
        match cause {
            StartCause::ResumeTimeReached { .. } => {}
            StartCause::WaitCancelled { .. } => {}
            StartCause::Poll => {}
            StartCause::Init => {
                self.context.frame_diagnostic.start_tick(TICK_FRAME_ID);
            }
        }
    }

    /// The worker has finished.
    fn user_event(&mut self, _event_loop: &ActiveEventLoop, _event: ()) {
        self.advance_work();
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: winit::event::DeviceEvent,
    ) {
        self.context.input.update_device_event(&event);
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {}

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {}

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {}

    fn memory_warning(&mut self, _event_loop: &ActiveEventLoop) {}
}
