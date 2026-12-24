use egui::ViewportId;
use egui_glium::EguiGlium;
use glium::backend::glutin::SimpleWindowBuilder;
use glium::glutin::surface::WindowSurface;
use glium::uniforms::AsUniformValue;
use glium::winit::application::ApplicationHandler;
use glium::winit::dpi::{PhysicalSize, Size};
use glium::winit::event::{StartCause, WindowEvent};
use glium::winit::event_loop::{ActiveEventLoop, EventLoop};
use glium::winit::window::WindowId;
use glium::{glutin, winit, Surface};

use math::color::PresetColors;
use math::glm::Vec2;
use math::map::{new_map, Map};
use math::{float_eq, Boundary};
use ui::{Binding, Gesture, Input};
use MapGenerator::camera::MapCamera;
use MapGenerator::mesh::{
    boundary_strips, plate_arrows, plate_boundaries, region_outlines, region_sites,
    region_triangles, river_triangles,
};
use MapGenerator::pipeline::{RegionPipeline, SitePipeline, WirePipeline};
use MapGenerator::tick::{
    TickSystem, TICK_DRAW_ID, TICK_FRAME_ID, TICK_RENDER_EGUI_ID, TICK_RENDER_ID,
};
use MapGenerator::view::View;
use MapGenerator::{draw_params, show_window, State, UniformStorage, VertexColor};

const WIDTH: f32 = 1920f32;
const HEIGHT: f32 = 1080f32;

fn main() {
    let state = State::default();
    let boundary = Boundary::from_top_left(Vec2::new(-32.0, 32.0), 64., 64.);
    let map = new_map(boundary, state.settings);
    let (voronoi_sites, voronoi_wires) = setup_wires_and_sites_vertexes(&map);
    let region_vertexes = setup_filled_vertexes(&map, state.view);
    let camera_speed = 50.0f32;
    let draw_params = draw_params();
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

    let region_pipeline = RegionPipeline::new(region_vertexes, &display);
    let site_pipeline = SitePipeline::new(voronoi_sites, &display);
    let wire_pipeline = WirePipeline::new(voronoi_wires, &display);

    let camera = MapCamera::default();
    // let (mut w, mut h) = (
    //     display.get_framebuffer_dimensions().0,
    //     display.get_framebuffer_dimensions().1,
    // );

    // Initialize App with all the context
    let context = AppContext {
        input,
        camera,
        drawn_view: state.view,
        ui_state: state,
        frame_diagnostic: tick_system,
        bindings: binding,
        map,
        region_pipeline,
        site_pipeline,
        wire_pipeline,
        camera_speed,
        draw_params,
    };

    let mut app = App {
        egui_glium: egui,
        window,
        display,
        context,
    };

    event_loop.run_app(&mut app).unwrap();
}

struct AppContext {
    input: Input,
    camera: MapCamera,
    ui_state: State,
    /// View the vertices of the regions were built for.
    drawn_view: View,
    frame_diagnostic: TickSystem,
    bindings: Binding,
    map: Map,
    region_pipeline: RegionPipeline,
    site_pipeline: SitePipeline,
    wire_pipeline: WirePipeline,
    camera_speed: f32,
    draw_params: glium::DrawParameters<'static>,
}

struct App {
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
            self.context
                .camera
                .follow(map, free, egui_ctx.screen_rect());
        });

        let mut frame = self.display.draw();
        let bgc = {
            let c = &self.context.ui_state.background_color;
            (c[0], c[1], c[2], c[3])
        };
        frame.clear_color_and_depth(bgc, 1.);
        let vp = self.context.camera.view_projection();
        let model = self.context.camera.model().get_raw();
        let mut uniforms = UniformStorage::default();
        uniforms.add("vp", vp.as_uniform_value());
        uniforms.add("model", model.as_uniform_value());

        self.context
            .region_pipeline
            .draw(&mut frame, &uniforms, &self.context.draw_params)
            .unwrap();
        if self.context.ui_state.show_sites {
            self.context
                .site_pipeline
                .draw(&mut frame, &uniforms, &self.context.draw_params)
                .unwrap();
        }
        if self.context.ui_state.show_outlines {
            self.context
                .wire_pipeline
                .draw(&mut frame, &uniforms, &self.context.draw_params)
                .unwrap();
        }

        self.context
            .frame_diagnostic
            .start_tick(TICK_RENDER_EGUI_ID);
        self.egui_glium.paint(&self.display, &mut frame);
        self.context.frame_diagnostic.end_tick(TICK_RENDER_EGUI_ID);

        frame.finish().unwrap();
        self.context.frame_diagnostic.end_tick(TICK_RENDER_ID);
    }

    fn handle_input_events_window(&mut self) -> Option<()> {
        if self.context.input.poll_gesture(&self.context.bindings.exit)
            || self.context.input.poll_gesture(&Gesture::QuitTrigger)
            || self.context.ui_state.quit
        {
            return Some(());
        }

        let step = self
            .context
            .input
            .poll_analog2d(&self.context.bindings.scroll);
        if !float_eq(step.y, 0.0, 1e-3) {
            self.context.camera.zoom(-step.y * 10.);
        }

        if self
            .context
            .input
            .poll_gesture(&self.context.bindings.speedup)
        {
            self.context.camera_speed += 5.;
        }
        if self
            .context
            .input
            .poll_gesture(&self.context.bindings.speeddown)
            && self.context.camera_speed > 10.
        {
            self.context.camera_speed -= 5.;
        }

        self.context.input.tick_reset();
        None
    }

    /// Moves the camera by the time elapsed since the previous frame, then counts
    /// this one. Runs once per drawn frame, whatever the number of window events.
    fn finish_frame(&mut self) {
        if let Some(duration) = self.context.frame_diagnostic.duration_since_frame_start() {
            let step = self
                .context
                .input
                .poll_analog2d(&self.context.bindings.movement);

            if step.y != 0. || step.x != 0. {
                let offset = step * self.context.camera_speed * duration as f32;
                self.context.camera.pan(offset);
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

        let regenerate = std::mem::take(&mut self.context.ui_state.regenerate);
        if regenerate {
            self.context.map = self.context.map.regenerate(self.context.ui_state.settings);
            let (sites_vertexes, wires_vertexes) =
                setup_wires_and_sites_vertexes(&self.context.map);
            self.context
                .site_pipeline
                .update_vertexes(&self.display, sites_vertexes);
            self.context
                .wire_pipeline
                .update_vertexes(&self.display, wires_vertexes);
        }
        let view = self.context.ui_state.view;
        if regenerate || view != self.context.drawn_view {
            self.context.drawn_view = view;
            let regions_vertexes = setup_filled_vertexes(&self.context.map, view);
            self.context
                .region_pipeline
                .update_vertexes(&self.display, regions_vertexes);
            self.window.request_redraw();
        }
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

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, _event: ()) {}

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

/// Triangles of the regions in the colors of the `View`, then what runs over them:
/// the boundaries and movements of the plates, or the rivers.
fn setup_filled_vertexes(map: &Map, view: View) -> Vec<VertexColor> {
    let mut vertexes = region_triangles(map.graph(), |region| view.color(region, map.settings()));
    vertexes.extend(match view {
        View::Plates => [
            boundary_strips(map.graph()),
            plate_boundaries(map.graph()),
            plate_arrows(map.graph()),
        ]
        .concat(),
        View::Biomes | View::Elevation => river_triangles(map.graph(), map.cell_side()),
    });
    vertexes
}

fn setup_wires_and_sites_vertexes(map: &Map) -> (Vec<VertexColor>, Vec<VertexColor>) {
    let mut voronoi_wires = vec![];
    let voronoi_sites = region_sites(map.graph());
    let boundary = map.get_boundary();
    voronoi_wires.push(VertexColor::new(
        boundary.top_left().x,
        boundary.top_left().y,
        1.0,
        PresetColors::TEAL.into(),
    ));
    voronoi_wires.push(VertexColor::new(
        boundary.top_right().x,
        boundary.top_right().y,
        1.0,
        PresetColors::TEAL.into(),
    ));
    voronoi_wires.push(VertexColor::new(
        boundary.top_right().x,
        boundary.top_right().y,
        1.0,
        PresetColors::TEAL.into(),
    ));
    voronoi_wires.push(VertexColor::new(
        boundary.bottom_right().x,
        boundary.bottom_right().y,
        1.0,
        PresetColors::TEAL.into(),
    ));
    voronoi_wires.push(VertexColor::new(
        boundary.bottom_right().x,
        boundary.bottom_right().y,
        1.0,
        PresetColors::TEAL.into(),
    ));
    voronoi_wires.push(VertexColor::new(
        boundary.bottom_left().x,
        boundary.bottom_left().y,
        1.0,
        PresetColors::TEAL.into(),
    ));
    voronoi_wires.push(VertexColor::new(
        boundary.bottom_left().x,
        boundary.bottom_left().y,
        1.0,
        PresetColors::TEAL.into(),
    ));
    voronoi_wires.push(VertexColor::new(
        boundary.top_left().x,
        boundary.top_left().y,
        1.0,
        PresetColors::TEAL.into(),
    ));
    voronoi_wires.extend(region_outlines(map.graph()));
    (voronoi_sites, voronoi_wires)
}
