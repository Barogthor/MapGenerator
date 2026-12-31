//! Checks that the shader of the seasons gives the colors worked out here, in a hidden window: it
//! needs a graphics card. They are drawn as in the application, by `MapPipelines`.

use glium::backend::glutin::SimpleWindowBuilder;
use glium::glutin::surface::WindowSurface;
use glium::uniforms::AsUniformValue;
use glium::winit::dpi::PhysicalSize;
use glium::winit::event_loop::EventLoop;
use glium::winit::window::Window;
use glium::{Display, Surface};

use math::climate::{FREEZING, MELTING};
use math::graph::Region;
use math::map::MapShape;
use MapGenerator::mesh::{IndexedMesh, MapColors, MapMesh};
use MapGenerator::pipeline::MapPipelines;
use MapGenerator::view::{temperature_color, View};
use MapGenerator::{draw_params, UniformStorage, VertexColor, VertexSeason, VertexWind};

/// Number of cells on each side of the window, and side of a cell in pixels.
const CELLS: usize = 32;
const PIXELS: usize = 8;

/// How far the middle of the pixel read in a cell is from its left side to its right one.
const MIDDLE: f32 = (PIXELS as f32 / 2. + 0.5) / PIXELS as f32;

/// What a cell of the window is drawn from: what its left side then its right one follow, and
/// whether the limit of the frost crosses it.
struct Cell {
    sides: [Side; 2],
    crossed: bool,
}

/// What a side of a cell follows.
struct Side {
    region: Region,
    light: f32,
    frozen: [f32; 3],
    thawed: [f32; 3],
    /// Those of the thawed one on the summer solstice of the north, then on its winter one.
    rains: [[f32; 3]; 2],
}

impl Side {
    /// Any side: around the freezing point or all over the scale, and even beyond.
    fn new(id: usize) -> Self {
        // Evenly spread, and different for each number.
        let share = |step: f32| (id as f32 * step).fract();
        let color = |step: f32| [1., 2., 3.].map(|i| (255. * share(step * i)).round() / 255.);
        let around = if id.is_multiple_of(2) { 0.02 } else { 1.4 };
        Self {
            region: Region {
                temperature: FREEZING + around * (share(0.618_034) - 0.5),
                seasonal_gap: around * (share(0.414_214) - 0.5) / 2.,
                seasonal_lag: share(0.732_051) * std::f32::consts::FRAC_PI_2,
                ..Region::default()
            },
            light: 0.35 + share(0.236_068),
            frozen: color(0.302_776),
            thawed: color(0.316_625),
            rains: [color(0.162_278), color(0.854_102)],
        }
    }

    /// Its color once thawed, at a date.
    fn ground(&self, date: f32) -> [f32; 3] {
        // The whole color of a solstice on that day, none of it at the equinoxes.
        let sun = -(std::f32::consts::TAU * date).cos();
        let [summer, winter] = self.rains;
        let rain = if sun > 0. { summer } else { winter };
        mixed(self.thawed, rain, sun.abs())
    }
}

/// Numbers between two others, `ratio` going from 0 to 1.
fn mixed<const N: usize>(from: [f32; N], to: [f32; N], ratio: f32) -> [f32; N] {
    std::array::from_fn(|i| from[i] + ratio * (to[i] - from[i]))
}

/// Color of a place at a temperature, from those it has frozen then thawed.
fn melted(temperature: f32, frozen: [f32; 3], ground: [f32; 3]) -> [f32; 3] {
    let thaw = ((temperature - FREEZING + MELTING) / (2. * MELTING)).clamp(0., 1.);
    mixed(frozen, ground, thaw * thaw * (3. - 2. * thaw))
}

impl Cell {
    /// Any cell: both sides of a third of them follow the same thing, and the limit of the frost
    /// crosses three quarters of them.
    fn new(id: usize) -> Self {
        let other = if id.is_multiple_of(3) {
            0
        } else {
            CELLS * CELLS
        };
        Self {
            sides: [id, id + other].map(Side::new),
            crossed: !id.is_multiple_of(4),
        }
    }

    /// Its color in the middle, in a view at a date.
    fn color(&self, view: View, date: f32) -> [f32; 3] {
        let [left, right] = &self.sides;
        let temperatures = [left, right].map(|side| side.region.temperature_at(date));
        let [temperature] = mixed([temperatures[0]], [temperatures[1]], MIDDLE);
        let color = if view == View::Temperature {
            temperature_color(temperature)
        } else if self.crossed {
            // The place itself freezes, whatever its sides do.
            let frozen = mixed(left.frozen, right.frozen, MIDDLE);
            let ground = mixed(left.ground(date), right.ground(date), MIDDLE);
            melted(temperature, frozen, ground)
        } else {
            // The colors of both sides only fade into each other.
            let [from, to] = [0, 1].map(|i| {
                let side = &self.sides[i];
                melted(temperatures[i], side.frozen, side.ground(date))
            });
            mixed(from, to, MIDDLE)
        };
        let [light] = mixed([left.light], [right.light], MIDDLE);
        color.map(|channel| (channel * light).min(1.))
    }
}

/// The squares of the cells, each in the color given by `color`.
fn ground(cells: &[Cell], color: impl Fn(&Cell) -> [f32; 3]) -> IndexedMesh {
    let mut mesh = IndexedMesh::default();
    for (id, cell) in cells.iter().enumerate() {
        let at = |place: usize| 2. * place as f32 / CELLS as f32 - 1.;
        let (x, y) = (id % CELLS, id / CELLS);
        let first = mesh.vertices.len() as u32;
        for (x, y) in [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)] {
            let vertex = VertexColor::new(at(x), at(y), 0., color(cell));
            mesh.vertices.push(vertex);
        }
        mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
    }
    mesh
}

/// Color of the middle of every cell once `draw` has filled a frame.
fn drawn(display: &Display<WindowSurface>, draw: impl Fn(&mut glium::Frame)) -> Vec<[u8; 3]> {
    let mut frame = display.draw();
    frame.clear_color_and_depth((0., 0., 0., 1.), 1.);
    draw(&mut frame);
    frame.finish().unwrap();
    let image: glium::texture::RawImage2d<u8> = display.read_front_buffer().unwrap();
    let side = CELLS * PIXELS;
    assert_eq!((image.width, image.height), (side as u32, side as u32));
    let middle = |place: usize| place * PIXELS + PIXELS / 2;
    let cells = (0..CELLS * CELLS).map(|id| {
        let pixel = 4 * (middle(id / CELLS) * side + middle(id % CELLS));
        [0, 1, 2].map(|channel| image.data[pixel + channel])
    });
    cells.collect()
}

/// Checks that the arrows of the wind are only there during their span: here, one per cell.
fn check_winds(
    display: &Display<WindowSurface>,
    pipelines: &mut MapPipelines,
    cells: &[Cell],
    uniforms: &UniformStorage,
) {
    let span = |id: usize| {
        // Right before and right after the year: the end of a span is out of it.
        if id < 2 {
            return [[-0.5, 0.], [0., 0.5]][id];
        }
        let from = 3. * (id as f32 * 0.618_034).fract() - 1.5;
        [from, from + 0.8]
    };
    let vertices = ground(cells, |cell| cell.sides[0].thawed);
    let winds = vertices.indices.iter().map(|&index| {
        let index = index as usize;
        VertexWind::new(vertices.vertices[index], span(index / 4))
    });
    pipelines
        .winds
        .update_vertexes(display, &winds.collect::<Vec<_>>());
    // The winds of the year where the ground has no season, whatever the date.
    for (view, date, sun) in [
        (View::Biomes, 0., -1.),
        (View::Biomes, 0.25, 0.),
        (View::Temperature, 0.5, 1.),
        (View::Elevation, 0.5, 0.),
        (View::Plates, 0., 0.),
    ] {
        let seen = drawn(display, |frame| {
            let winds = &pipelines.winds;
            winds
                .draw((view, date), frame, uniforms, &draw_params())
                .unwrap();
        });
        let mut there = 0;
        for (id, (cell, seen)) in cells.iter().zip(&seen).enumerate() {
            let [from, to] = span(id);
            // The sun of the year is null without any rounding, that of a date is not.
            let exact = !view.follows_seasons(MapShape::Planet);
            if !exact && (from - sun).abs().min((to - sun).abs()) < 1e-3 {
                continue;
            }
            let shown = from <= sun && sun < to;
            let color = cell.sides[0]
                .thawed
                .map(|channel| (255. * channel).round() as u8);
            let expected = if shown { color } else { [0; 3] };
            let close = seen.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 1);
            assert!(close, "{view:?}, {date}, cell {id}: {seen:?}, {expected:?}");
            there += usize::from(shown);
        }
        assert!((100..cells.len() - 100).contains(&there), "{there} arrows");
    }
    println!("the arrows of the wind come and go with the seasons");
}

fn main() {
    let event_loop = EventLoop::builder().build().unwrap();
    let side = (CELLS * PIXELS) as u32;
    let window = Window::default_attributes()
        .with_visible(false)
        .with_decorations(false)
        .with_inner_size(PhysicalSize::new(side, side));
    #[allow(deprecated)]
    let (_window, display) = SimpleWindowBuilder::new()
        .set_window_builder(window)
        .build(&event_loop);
    let identity = [0, 1, 2, 3].map(|i| [0, 1, 2, 3].map(|j| if i == j { 1f32 } else { 0. }));
    let mut uniforms = UniformStorage::default();
    uniforms.add("vp", identity.as_uniform_value());
    uniforms.add("model", identity.as_uniform_value());

    let cells: Vec<_> = (1..=CELLS * CELLS).map(Cell::new).collect();
    let seasons = cells.iter().flat_map(|cell| {
        let [left, right] = cell.sides.each_ref().map(|side| {
            let waves = side.region.seasonal_waves();
            let season = VertexSeason::new(waves, side.light, side.frozen, side.thawed, side.rains);
            match cell.crossed {
                true => season,
                false => season.uncrossed(),
            }
        });
        // In the order of the vertices of `ground`.
        [left, right, right, left]
    });
    let mut pipelines = MapPipelines::new(&display);
    // The colors of the ground come later, as those of another view.
    let mesh = MapMesh {
        ground: ground(&cells, |_| [0.; 3]),
        layers: vec![],
        sites: vec![],
        outlines: IndexedMesh::default(),
        winds: vec![],
        breezes: Default::default(),
        seasons: seasons.collect(),
    };
    pipelines.upload(&display, &mesh);

    let mut previous = vec![];
    for view in [View::Biomes, View::Temperature] {
        for date in [0., 0.15, 0.25, 0.5, 0.65, 0.9] {
            // The colors worked out here, for the views and the maps without any season.
            let colors = MapColors {
                ground: ground(&cells, |cell| cell.color(view, date)).vertices,
                layers: vec![],
            };
            pipelines.upload_colors(&display, &colors);
            let seen = |shape, view| {
                drawn(&display, |frame| {
                    pipelines
                        .draw_ground(shape, (view, date), frame, &uniforms, &draw_params())
                        .unwrap();
                })
            };
            let expected = seen(MapShape::Flat, view);
            assert!(seen(MapShape::Planet, View::Elevation) == expected);
            // Those of the shader, whatever the colors of the ground.
            pipelines.upload_colors(
                &display,
                &MapColors {
                    ground: ground(&cells, |_| [0.; 3]).vertices,
                    layers: vec![],
                },
            );
            let actual = drawn(&display, |frame| {
                pipelines
                    .draw_ground(
                        MapShape::Planet,
                        (view, date),
                        frame,
                        &uniforms,
                        &draw_params(),
                    )
                    .unwrap();
            });
            let mut widest = 0;
            for (id, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                for (a, b) in actual.iter().zip(expected) {
                    let gap = a.abs_diff(*b);
                    assert!(
                        gap <= 2,
                        "{view:?}, {date}, cell {id}: {actual:?}, {expected:?}"
                    );
                    widest = widest.max(gap);
                }
            }
            let changed = actual.iter().zip(&previous).filter(|(a, b)| a != b).count();
            println!("{view:?}, {date}: {widest} levels apart at most, {changed} cells changed");
            assert!(
                previous.is_empty() || changed > 200,
                "{changed} cells changed"
            );
            previous = actual;
        }
    }
    println!("the shader has the colors of the seasons");
    check_winds(&display, &mut pipelines, &cells, &uniforms);
}
