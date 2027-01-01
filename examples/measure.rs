//! Measures the generation of a map and what its display costs, in a hidden window:
//! `cargo run --release --example measure -- 512 both 5`.
//!
//! The arguments are the size, the shape (`flat`, `planet` or `both`, the default) and the
//! number of passes timing the generation and the vertices of the view of the biomes. With
//! both shapes, each pass times the planet and the flat map one after the other, as the
//! times of a machine vary from a pass to the next: only their ratios mean something. A
//! planet is then timed with and without its wind in the same way, to tell what its rain costs,
//! and its currents on their own, with the warmth they carry.
//!
//! The frames only count the time of the graphics card for the map, without the
//! interface, and the uploads vary a lot from a run to the next: orders of magnitude.

use std::sync::Arc;
use std::time::{Duration, Instant};

use glium::backend::glutin::SimpleWindowBuilder;
use glium::glutin::surface::WindowSurface;
use glium::uniforms::AsUniformValue;
use glium::winit::event_loop::EventLoop;
use glium::winit::window::Window;
use glium::{Display, Surface};

use math::currents::assign_currents;
use math::glm::Vec2;
use math::map::{new_map, Map, MapSettings, MapShape};
use math::Boundary;
use MapGenerator::background::{Drawing, Job, Part, Worker};
use MapGenerator::mesh::{MapColors, MapMesh};
use MapGenerator::pipeline::MapPipelines;
use MapGenerator::view::{Look, View};
use MapGenerator::{
    draw_params, State, UniformStorage, VertexColor, VertexRiver, VertexSeason, VertexWind,
};

fn boundary() -> Boundary {
    Boundary::from_top_left(Vec2::new(-32.0, 32.0), 64., 64.)
}

fn milliseconds(time: Duration) -> f64 {
    time.as_secs_f64() * 1000.
}

/// Middle value of the times, in milliseconds.
fn median(times: &[f64]) -> f64 {
    let mut times = times.to_vec();
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// Ratios of two series of times, pass by pass, as both were timed one after the other.
fn ratios(times: &[f64], base: &[f64]) -> Vec<f64> {
    times
        .iter()
        .zip(base)
        .map(|(time, base)| time / base)
        .collect()
}

/// Times of a shape over the passes, in milliseconds: the generation of the map, then the
/// vertices of the view of the biomes, in relief for a flat map.
#[derive(Default)]
struct Times {
    generation: Vec<f64>,
    mesh: Vec<f64>,
}

impl Times {
    /// Generates a map and builds its vertices once more, and returns the map.
    fn pass(&mut self, settings: MapSettings) -> Map {
        let start = Instant::now();
        let map = new_map(boundary(), settings);
        self.generation.push(milliseconds(start.elapsed()));
        let start = Instant::now();
        let mesh = MapMesh::new(&map, Look::new(View::Biomes, true));
        self.mesh.push(milliseconds(start.elapsed()));
        std::hint::black_box(mesh);
        map
    }

    fn print(&self, name: &str) {
        println!(
            "{name}: generation {:.0?} ms, median {:.0}; vertices of the biomes in relief \
             {:.0?} ms, median {:.0}",
            self.generation,
            median(&self.generation),
            self.mesh,
            median(&self.mesh),
        );
    }
}

/// Prints what the wind of the settings adds to the generation of a map: each pass times
/// the map with it and without any, one after the other, each one first in turn.
fn measure_wind(settings: MapSettings, passes: usize) {
    let mut times = [vec![], vec![]];
    for pass in 0..passes {
        for i in [pass % 2, 1 - pass % 2] {
            let wind = if i == 0 { settings.wind } else { 0. };
            let start = Instant::now();
            std::hint::black_box(new_map(boundary(), MapSettings { wind, ..settings }));
            times[i].push(milliseconds(start.elapsed()));
        }
    }
    let [windy, calm] = &times;
    let ratios = ratios(windy, calm);
    println!(
        "size {}, {:?} with a wind of {} and {} local ones over none: generation {ratios:.2?}, median {:.2}, \
         of the medians {:.2} ({:.0} ms over {:.0} ms)",
        settings.size,
        settings.shape,
        settings.wind,
        settings.local_wind_count,
        median(&ratios),
        median(windy) / median(calm),
        median(windy),
        median(calm),
    );
}

/// Prints what the currents of the ocean and their warmth add to the generation of a planet:
/// they are computed again from its final relief.
fn measure_currents(map: &Map, passes: usize) {
    let mut graph = map.graph().clone();
    let times = (0..passes).map(|_| {
        let start = Instant::now();
        assign_currents(&mut graph, map.settings());
        milliseconds(start.elapsed())
    });
    let times: Vec<_> = times.collect();
    std::hint::black_box(graph);
    println!(
        "size {}: currents and their warmth {times:.1?} ms, median {:.1}",
        map.settings().size,
        median(&times),
    );
}

fn main() {
    let mut arguments = std::env::args().skip(1);
    let size = arguments.next().map_or(512, |s| s.parse().unwrap());
    let shapes = match arguments.next().as_deref() {
        Some("flat") => vec![MapShape::Flat],
        Some("planet") => vec![MapShape::Planet],
        Some("both") | None => vec![MapShape::Planet, MapShape::Flat],
        Some(other) => panic!("{other}: neither flat, planet nor both"),
    };
    let passes: usize = arguments.next().map_or(3, |s| s.parse().unwrap());
    assert!(passes > 0, "at least one pass");
    let settings = |shape| MapSettings {
        size,
        shape,
        ..State::default().settings
    };

    // Each shape first in turn: neither always runs on a warm machine.
    let mut times: Vec<Times> = shapes.iter().map(|_| Times::default()).collect();
    let mut maps: Vec<Option<Map>> = shapes.iter().map(|_| None).collect();
    for pass in 0..passes {
        let mut order: Vec<usize> = (0..shapes.len()).collect();
        if pass % 2 == 1 {
            order.reverse();
        }
        for i in order {
            maps[i] = Some(times[i].pass(settings(shapes[i])));
        }
    }
    if shapes.contains(&MapShape::Planet) {
        measure_wind(settings(MapShape::Planet), passes);
    }
    let mut maps_made = maps.iter().flatten();
    if let Some(planet) = maps_made.find(|map| map.settings().shape == MapShape::Planet) {
        measure_currents(planet, passes);
    }
    for (shape, times) in shapes.iter().zip(&times) {
        times.print(&format!("size {size}, {shape:?}"));
    }
    if let [planet, flat] = &times[..] {
        let generation = ratios(&planet.generation, &flat.generation);
        let mesh = ratios(&planet.mesh, &flat.mesh);
        println!(
            "size {size}, planet over flat map: generation {generation:.2?}, median {:.2}, \
             of the medians {:.2}; globe over relief {mesh:.2?}, median {:.2}, of the medians {:.2}",
            median(&generation),
            median(&planet.generation) / median(&flat.generation),
            median(&mesh),
            median(&planet.mesh) / median(&flat.mesh),
        );
    }

    let event_loop = EventLoop::builder().build().unwrap();
    #[allow(deprecated)]
    let (_window, display) = SimpleWindowBuilder::new()
        .set_window_builder(Window::default_attributes().with_visible(false))
        .build(&event_loop);
    let mut pipelines = MapPipelines::new(&display);
    for map in maps.into_iter().flatten() {
        measure_display(Arc::new(map), &display, &mut pipelines);
    }
}

/// Prints what each view and display of a map costs, then what the worker takes to
/// generate the same map again.
fn measure_display(map: Arc<Map>, display: &Display<WindowSurface>, pipelines: &mut MapPipelines) {
    let settings = *map.settings();
    let shape = settings.shape;
    println!("{shape:?}, size {}:", settings.size);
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

    // A planet is a globe in every display.
    let displays: &[bool] = match shape {
        MapShape::Flat => &[false, true],
        MapShape::Planet => &[true],
    };
    for &in_relief in displays {
        for view in View::offered(shape) {
            let start = Instant::now();
            let mesh = MapMesh::new(&map, Look::new(view, in_relief));
            let built = start.elapsed();
            let vertices = [
                mesh.ground.vertices.len(),
                mesh.layers.len(),
                mesh.sites.len(),
                mesh.outlines.vertices.len(),
            ];
            let indices = [mesh.ground.indices.len(), mesh.outlines.indices.len()];
            let bytes = vertices.iter().sum::<usize>() * size_of::<VertexColor>()
                + indices.iter().sum::<usize>() * size_of::<u32>()
                + mesh.winds.vertices.len() * size_of::<VertexWind>()
                + mesh.winds.indices.len() * size_of::<u32>()
                + mesh.seasons.len() * size_of::<VertexSeason>()
                + mesh.rivers.len() * size_of::<VertexRiver>();
            let start = Instant::now();
            pipelines.upload(display, &mesh);
            display.finish();
            let uploaded = start.elapsed();
            // What a switch from another view of the same display costs instead.
            let start = Instant::now();
            let colors = MapColors::new(&map, Look::new(view, in_relief));
            let colors_built = start.elapsed();
            let start = Instant::now();
            pipelines.upload_colors(display, &colors);
            display.finish();
            let colors_uploaded = start.elapsed();
            let mut frames = vec![];
            // Another date at each frame, as while the year is played.
            for step in 0..20 {
                let start = Instant::now();
                let mut frame = display.draw();
                frame.clear_color_and_depth((0., 0., 0., 1.), 1.);
                let params = draw_params();
                let seen = (view, step as f32 / 20.);
                pipelines
                    .draw_ground(shape, seen, &mut frame, &uniforms, &params)
                    .unwrap();
                pipelines
                    .draw_layers(shape, seen, &mut frame, &uniforms, &params)
                    .unwrap();
                pipelines
                    .outlines
                    .draw(&mut frame, &uniforms, &params)
                    .unwrap();
                if shape == MapShape::Planet {
                    pipelines
                        .winds
                        .draw(seen, &mut frame, &uniforms, &params)
                        .unwrap();
                }
                display.finish();
                frames.push(start.elapsed());
                frame.finish().unwrap();
            }
            frames.sort();
            let name = match (shape, in_relief) {
                (MapShape::Planet, _) => "globe",
                (MapShape::Flat, true) => "3D",
                (MapShape::Flat, false) => "2D",
            };
            println!(
                "{name} {view:?}: mesh {built:.0?}, upload {uploaded:.0?} (view only: {colors_built:.0?} \
                 and {colors_uploaded:.0?}), frame {:.1?}; vertices: \
                 ground {} (+{} indices), layers {}, sites {}, outlines {} (+{} indices), winds {} (+{} indices): {} MB",
                frames[frames.len() / 2],
                vertices[0],
                indices[0],
                vertices[1],
                vertices[2],
                vertices[3],
                indices[1],
                mesh.winds.vertices.len(),
                mesh.winds.indices.len(),
                bytes / 1_000_000,
            );
        }
    }

    // What the worker takes for the same map, from above: while the window draws as fast
    // as it can, as it did not before, then while it only waits.
    for drawing in [true, false] {
        let mut worker = Worker::default();
        let job = Job {
            map: map.clone(),
            settings: Some(settings),
            look: Look::default(),
            part: Part::Whole,
        };
        let start = Instant::now();
        worker.start(job, || ());
        let mut frames = vec![];
        let built = loop {
            if drawing {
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
            } else {
                std::thread::sleep(Duration::from_millis(1));
            }
            if let Some(built) = worker.poll() {
                break built;
            }
        };
        let ready = start.elapsed();
        let upload = Instant::now();
        let Drawing::Whole(mesh) = &built.drawing else {
            unreachable!("a generated map is built whole");
        };
        pipelines.upload(display, mesh);
        display.finish();
        let uploaded = upload.elapsed();
        // The same work on this thread, right after: what the worker adds to it.
        let start = Instant::now();
        let again = new_map(boundary(), settings);
        let generated = start.elapsed();
        let start = Instant::now();
        std::hint::black_box(MapMesh::new(&again, Look::new(View::Biomes, false)));
        let alone = generated + start.elapsed();
        println!(
            "on the worker, the window {}: map and vertices ready in {:.0} ms ({:.0} ms alone \
             right after, {:.0} of them for the map), {} frames drawn meanwhile, the longest \
             in {:.1?}; then the window waits {:.0?} for the upload",
            if drawing { "drawing" } else { "waiting" },
            milliseconds(ready),
            milliseconds(alone),
            milliseconds(generated),
            frames.len(),
            frames.iter().max().copied().unwrap_or_default(),
            uploaded,
        );
    }
}
