//! Measures the generation of a map and what its display costs, in a hidden window:
//! `cargo run --release --example measure -- 512`.
//!
//! The frames only count the time of the graphics card for the map, without the
//! interface, and the uploads vary a lot from a run to the next: orders of magnitude.

use std::sync::Arc;
use std::time::Instant;

use glium::backend::glutin::SimpleWindowBuilder;
use glium::uniforms::AsUniformValue;
use glium::winit::event_loop::EventLoop;
use glium::winit::window::Window;
use glium::Surface;

use math::glm::Vec2;
use math::map::new_map;
use math::Boundary;
use MapGenerator::background::{Drawing, Job, Worker};
use MapGenerator::mesh::{MapColors, MapMesh};
use MapGenerator::pipeline::MapPipelines;
use MapGenerator::view::View;
use MapGenerator::{draw_params, State, UniformStorage, VertexColor};

fn main() {
    let size = std::env::args().nth(1).map_or(512, |s| s.parse().unwrap());
    let mut settings = State::default().settings;
    settings.size = size;
    let boundary = Boundary::from_top_left(Vec2::new(-32.0, 32.0), 64., 64.);

    let start = Instant::now();
    let map = Arc::new(new_map(boundary, settings));
    println!("size {size}: generated in {:.0?}", start.elapsed());

    let event_loop = EventLoop::builder().build().unwrap();
    #[allow(deprecated)]
    let (_window, display) = SimpleWindowBuilder::new()
        .set_window_builder(Window::default_attributes().with_visible(false))
        .build(&event_loop);
    let mut pipelines = MapPipelines::new(&display);

    let identity = [
        [1f32, 0., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 1., 0.],
        [0., 0., 0., 1.],
    ];
    let scale = [
        [1f32 / 32., 0., 0., 0.],
        [0., 1. / 32., 0., 0.],
        [0., 0., 0.01, 0.],
        [0., 0., 0., 1.],
    ];
    let mut uniforms = UniformStorage::default();
    uniforms.add("vp", scale.as_uniform_value());
    uniforms.add("model", identity.as_uniform_value());

    for in_relief in [false, true] {
        for view in View::ALL {
            let start = Instant::now();
            let mesh = MapMesh::new(&map, view, in_relief);
            let built = start.elapsed();
            let vertices = [
                mesh.ground.vertices.len(),
                mesh.layers.len(),
                mesh.sites.len(),
                mesh.outlines.vertices.len(),
            ];
            let indices = [mesh.ground.indices.len(), mesh.outlines.indices.len()];
            let bytes = vertices.iter().sum::<usize>() * size_of::<VertexColor>()
                + indices.iter().sum::<usize>() * size_of::<u32>();
            let start = Instant::now();
            pipelines.upload(&display, &mesh);
            display.finish();
            let uploaded = start.elapsed();
            // What a switch from another view of the same display costs instead.
            let start = Instant::now();
            let colors = MapColors::new(&map, view, in_relief);
            let colors_built = start.elapsed();
            let start = Instant::now();
            pipelines.upload_colors(&display, &colors);
            display.finish();
            let colors_uploaded = start.elapsed();
            let mut frames = vec![];
            for _ in 0..20 {
                let start = Instant::now();
                let mut frame = display.draw();
                frame.clear_color_and_depth((0., 0., 0., 1.), 1.);
                let params = draw_params();
                pipelines
                    .ground
                    .draw(&mut frame, &uniforms, &params)
                    .unwrap();
                pipelines
                    .layers
                    .draw(&mut frame, &uniforms, &params)
                    .unwrap();
                pipelines
                    .outlines
                    .draw(&mut frame, &uniforms, &params)
                    .unwrap();
                display.finish();
                frames.push(start.elapsed());
                frame.finish().unwrap();
            }
            frames.sort();
            println!(
                "{} {view:?}: mesh {built:.0?}, upload {uploaded:.0?} (view only: {colors_built:.0?} \
                 and {colors_uploaded:.0?}), frame {:.1?}; vertices: \
                 ground {} (+{} indices), layers {}, sites {}, outlines {} (+{} indices): {} MB",
                if in_relief { "3D" } else { "2D" },
                frames[frames.len() / 2],
                vertices[0],
                indices[0],
                vertices[1],
                vertices[2],
                vertices[3],
                indices[1],
                bytes / 1_000_000,
            );
        }
    }

    // What the window does while the worker generates the same map again.
    let mut worker = Worker::default();
    let job = Job {
        map,
        settings: Some(settings),
        view: View::Biomes,
        in_relief: false,
        colors_only: false,
    };
    let start = Instant::now();
    worker.start(job, || ());
    let mut frames = vec![];
    let built = loop {
        let frame_start = Instant::now();
        let mut frame = display.draw();
        frame.clear_color_and_depth((0., 0., 0., 1.), 1.);
        let params = draw_params();
        pipelines
            .ground
            .draw(&mut frame, &uniforms, &params)
            .unwrap();
        // Waits for the graphics card, as the frames of a window wait for the screen.
        display.finish();
        frames.push(frame_start.elapsed());
        frame.finish().unwrap();
        if let Some(built) = worker.poll() {
            break built;
        }
    };
    let ready = start.elapsed();
    let upload = Instant::now();
    let Drawing::Whole(mesh) = &built.drawing else {
        unreachable!("a generated map is built whole");
    };
    pipelines.upload(&display, mesh);
    display.finish();
    println!(
        "on the worker: map and vertices ready in {ready:.0?}, {} frames drawn meanwhile, \
         the longest in {:.1?}; then the window waits {:.0?} for the upload",
        frames.len(),
        frames.iter().max().unwrap(),
        upload.elapsed(),
    );
}
