//! Checks that the shaders of the seasons, of the night, of the rivers and of the wind give the colors
//! worked out here, in a hidden window: it needs a graphics card. They are drawn as in the
//! application, by `MapPipelines`.

use glium::backend::glutin::SimpleWindowBuilder;
use glium::glutin::surface::WindowSurface;
use glium::uniforms::AsUniformValue;
use glium::winit::dpi::PhysicalSize;
use glium::winit::event_loop::EventLoop;
use glium::winit::window::Window;
use glium::{Display, Surface};

use math::biomes::FRESH_WATER_COLOR;
use math::climate::{FREEZING, MELTING};
use math::glm::{vec2, vec3, Vec2, Vec3};
use math::graph::Region;
use math::map::{MapSettings, MapShape};
use math::sphere::PLANET_RADIUS;
use math::wind::PlanetWinds;
use MapGenerator::daylight::add_daylight;
use MapGenerator::mesh::{IndexedMesh, MapColors, MapMesh, WindMesh};
use MapGenerator::pipeline::MapPipelines;
use MapGenerator::view::{temperature_color, View};
use MapGenerator::{
    draw_params, UniformStorage, VertexColor, VertexRiver, VertexSeason, VertexWind,
};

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

/// Colors of the pixels once `draw` has filled a frame, row after row from the bottom left.
fn pixels(display: &Display<WindowSurface>, draw: impl Fn(&mut glium::Frame)) -> Vec<[u8; 3]> {
    let mut frame = display.draw();
    frame.clear_color_and_depth((0., 0., 0., 1.), 1.);
    draw(&mut frame);
    frame.finish().unwrap();
    let image: glium::texture::RawImage2d<u8> = display.read_front_buffer().unwrap();
    let side = CELLS * PIXELS;
    assert_eq!((image.width, image.height), (side as u32, side as u32));
    let pixels = image.data.chunks(4);
    pixels.map(|pixel| [pixel[0], pixel[1], pixel[2]]).collect()
}

/// Color of the middle of every cell once `draw` has filled a frame.
fn drawn(display: &Display<WindowSurface>, draw: impl Fn(&mut glium::Frame)) -> Vec<[u8; 3]> {
    let pixels = pixels(display, draw);
    let middle = |place: usize| place * PIXELS + PIXELS / 2;
    let cells = (0..CELLS * CELLS)
        .map(|id| pixels[middle(id / CELLS) * CELLS * PIXELS + middle(id % CELLS)]);
    cells.collect()
}

/// Two directions touching the planet at a place, at a right angle: the second one is to the left
/// of the first one, seen from the sky.
fn tangents(up: Vec3) -> [Vec3; 2] {
    let side = up.cross(&vec3(0.3, -0.5, 0.2)).normalize();
    [side, up.cross(&side)]
}

/// Arrows of a planet with local winds, at a few places from the south to the north, the limits
/// of the bands included: each one on a steep triangle wider than what is looked at. Another
/// `turn` around the planet, in degrees, gives other places and other winds.
fn wind_mesh(turn: f32) -> WindMesh {
    let settings = MapSettings {
        seed: turn as u64,
        shape: MapShape::Planet,
        tilt: 23.,
        local_wind_count: 6,
        ..MapSettings::default()
    };
    let places = (-11..=11).map(|i| {
        let (latitude, longitude) = (7.5 * i as f32, 137.5 * i as f32 + turn);
        let (sin, cos) = latitude.to_radians().sin_cos();
        let (y, x) = longitude.to_radians().sin_cos();
        vec3(cos * x, cos * y, sin)
    });
    let mut mesh = WindMesh {
        winds: PlanetWinds::new(&settings),
        places: places.collect(),
        ..WindMesh::default()
    };
    for (place, &up) in mesh.places.iter().enumerate() {
        let [right, left] = tangents(up);
        for (corner, height) in [1., 1.09, 1.03].into_iter().enumerate() {
            let (sin, cos) = (std::f32::consts::TAU * corner as f32 / 3.).sin_cos();
            let seen = up * PLANET_RADIUS + 5. * (cos * right + sin * left);
            mesh.indices.push(mesh.vertices.len() as u32);
            mesh.vertices.push(VertexWind::new(height * seen, place));
        }
    }
    mesh
}

/// Color of a point of the plane touching the planet at the place of an arrow, given what it
/// shows: white, dark around, or none. The sizes are those of the design.
fn arrow_color(shown: Vec2, at: Vec2) -> [u8; 3] {
    let size = shown.norm();
    if size < 0.01 {
        return [0; 3];
    }
    // From its tail, on its way then on its left, in its own size.
    let along = shown / size;
    let x = at.dot(&along) / size + 0.9;
    let y = (at.y * along.x - at.x * along.y) / size;
    let shaft = (0. ..1.05).contains(&x) && y.abs() < 0.09;
    // As far from both sides of the head as from its base, which is 0.66 wide.
    let head = |margin: f32| {
        let lean = f32::atan2(0.33, 0.75);
        x > 1.05 - margin && y.abs() * lean.cos() - (1.8 - x) * lean.sin() < margin
    };
    if shaft || head(0.) {
        [255; 3]
    } else if head(0.1) || (-0.1..1.05).contains(&x) && y.abs() < 0.19 {
        [20, 20, 30]
    } else {
        [0; 3]
    }
}

/// Checks the arrows of a `WindMesh` in every kind of view, each one seen from the center of the
/// planet, where the relief hides nothing of its shape.
fn check_winds(display: &Display<WindowSurface>, pipelines: &MapPipelines, mesh: &WindMesh) {
    /// Half the side of what is looked at, in map units: more than an arrow reaches.
    const HALF_SIDE: f32 = 1.3;

    let side = CELLS * PIXELS;
    let point = |x: usize, y: usize| {
        let along = |pixel: usize| HALF_SIDE * (2. * (pixel as f32 + 0.5) / side as f32 - 1.);
        vec2(along(x), along(y))
    };
    let identity = [0, 1, 2, 3].map(|i| [0, 1, 2, 3].map(|j| if i == j { 1f32 } else { 0. }));
    let seen = |view, date, up: Vec3| {
        let [right, left] = tangents(up);
        let scale = PLANET_RADIUS / HALF_SIDE;
        let column = |i: usize| [scale * right[i], scale * left[i], 0., up[i]];
        let vp = [column(0), column(1), column(2), [0.; 4]];
        let mut uniforms = UniformStorage::default();
        uniforms.add("vp", vp.as_uniform_value());
        uniforms.add("model", identity.as_uniform_value());
        pixels(display, |frame| {
            pipelines
                .winds
                .draw((view, date), frame, &uniforms, &draw_params())
                .unwrap();
        })
    };
    // The wind of the year where the ground has no season, whatever the date.
    for (view, date, seasonal) in [
        (View::Biomes, 0., true),
        (View::Biomes, 0.25, true),
        (View::Temperature, 0.37, true),
        (View::Temperature, 0.5, true),
        (View::Elevation, 0.5, false),
        (View::Plates, 0.25, false),
    ] {
        // From -1 on the winter solstice of the north to 1 on its summer one.
        let sun = seasonal.then(|| -(std::f32::consts::TAU * date).cos());
        let (mut whole, mut smaller, mut gone) = (0, 0, 0);
        for &up in &mesh.places {
            let wind = match sun {
                Some(sun) => mesh.winds.shown(up, sun),
                None => mesh.winds.at(up),
            };
            match wind.norm() {
                size if size > 0.999 => whole += 1,
                size if size > 0.01 => smaller += 1,
                _ => gone += 1,
            }
            let [right, left] = tangents(up);
            let shown = vec2(wind.dot(&right), wind.dot(&left));
            let image = seen(view, date, up);
            let mut checked = 0;
            for (id, actual) in image.iter().enumerate() {
                let at = point(id % side, id / side);
                let expected = arrow_color(shown, at);
                // No telling the color of a pixel on an edge.
                let around = [vec2(1., 0.), vec2(-1., 0.), vec2(0., 1.), vec2(0., -1.)];
                let step = 2. * HALF_SIDE / side as f32;
                if around
                    .iter()
                    .any(|way| arrow_color(shown, at + way * step) != expected)
                {
                    continue;
                }
                assert!(
                    actual.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 1),
                    "{view:?}, {date}, at {up:?}: {actual:?} at {at:?}, not {expected:?}"
                );
                checked += 1;
            }
            assert!(checked > image.len() * 9 / 10, "{checked} pixels checked");
        }
        println!("{view:?}, {date}: {whole} whole arrows, {smaller} smaller ones, {gone} gone");
        match sun {
            // Around the limits of the bands.
            Some(_) => assert!(whole > 5 && smaller > 0, "{whole}, {smaller}"),
            None => assert_eq!(whole, mesh.places.len()),
        }
    }
    println!("the shader has the arrows of the wind");
}

/// Checks a river in every cell, from its left side: how wide it is, and its color, at any date. In
/// the views without its seasons, it stays as its layer has it.
fn check_rivers(
    display: &Display<WindowSurface>,
    pipelines: &mut MapPipelines,
    uniforms: &UniformStorage,
) {
    /// Share of a cell that a river takes over the year.
    const WIDTH: f32 = 0.4;

    let sides: Vec<_> = (1..=CELLS * CELLS).map(Side::new).collect();
    // From a half to one and a half, both solstices apart.
    let widths = |id: usize| [0.618_034, 0.414_214].map(|step| 0.5 + (id as f32 * step).fract());
    let layers = |width: &dyn Fn(usize) -> f32, color: &dyn Fn(usize) -> [f32; 3]| -> Vec<_> {
        let cells = (0..sides.len()).flat_map(|id| {
            let at = |place: f32| 2. * place / CELLS as f32 - 1.;
            let (x, y) = ((id % CELLS) as f32, (id / CELLS) as f32);
            let (far, color) = (x + WIDTH * width(id), color(id));
            let corners = [
                (x, y),
                (far, y),
                (far, y + 1.),
                (x, y),
                (far, y + 1.),
                (x, y + 1.),
            ];
            corners.map(|(x, y)| VertexColor::new(at(x), at(y), 0., color))
        });
        cells.collect()
    };
    let rivers = sides.iter().enumerate().flat_map(|(id, side)| {
        let at = |place: usize| 2. * place as f32 / CELLS as f32 - 1.;
        let (x, y) = (at(id % CELLS), id / CELLS);
        [y, y, y + 1, y, y + 1, y + 1].map(|y| {
            let waves = side.region.seasonal_waves();
            VertexRiver::new(waves, side.frozen, vec3(x, at(y), 0.), widths(id))
        })
    });
    pipelines
        .rivers
        .update_vertexes(display, &rivers.collect::<Vec<_>>());
    let seen = |pipelines: &MapPipelines, shape, view, date| {
        pixels(display, |frame| {
            pipelines
                .draw_layers(shape, (view, date), frame, uniforms, &draw_params())
                .unwrap();
        })
    };
    let plain = layers(&|_| 1., &|id| sides[id].thawed);
    let water: [f32; 3] = FRESH_WATER_COLOR.into();
    let mut previous = vec![];
    for date in [0., 0.15, 0.25, 0.5, 0.65, 0.9] {
        let sun = -(std::f32::consts::TAU * date).cos();
        let width = |id: usize| {
            let [summer, winter] = widths(id);
            1. + sun.abs() * (if sun > 0. { summer } else { winter } - 1.)
        };
        let color = |id: usize| {
            let side = &sides[id];
            melted(side.region.temperature_at(date), side.frozen, water)
        };
        let expected = layers(&width, &color);
        pipelines.layers.update_vertexes(display, &expected);
        let expected = seen(pipelines, MapShape::Flat, View::Biomes, date);
        pipelines.layers.update_vertexes(display, &plain);
        let actual = seen(pipelines, MapShape::Planet, View::Biomes, date);
        for (id, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            let near = actual
                .iter()
                .zip(expected)
                .all(|(a, b)| a.abs_diff(*b) <= 2);
            assert!(near, "{date}, pixel {id}: {actual:?}, {expected:?}");
        }
        let changed = actual.iter().zip(&previous).filter(|(a, b)| a != b).count();
        println!("rivers, {date}: {changed} pixels changed");
        assert!(previous.is_empty() || changed > 1000, "{changed} changed");
        previous = actual;

        let still = seen(pipelines, MapShape::Flat, View::Biomes, date);
        for view in [View::Temperature, View::Elevation] {
            assert!(
                seen(pipelines, MapShape::Planet, view, date) == still,
                "{view:?}"
            );
        }
    }
    println!("the shader has the rivers of the seasons");
}

/// Checks the night over what `draw` draws from the uniforms in a view and on a date, the center of the
/// planet being in the middle of the window: each pixel from its color in the day.
fn check_night(
    display: &Display<WindowSurface>,
    drawn: &str,
    draw: impl Fn(&mut glium::Frame, &UniformStorage, MapShape, (View, f32)),
) {
    let side = CELLS * PIXELS;
    let identity = [0, 1, 2, 3].map(|i| [0, 1, 2, 3].map(|j| if i == j { 1f32 } else { 0. }));
    let image = |star: Option<Vec3>, shape, seen| {
        let mut uniforms = UniformStorage::default();
        uniforms.add("vp", identity.as_uniform_value());
        uniforms.add("model", identity.as_uniform_value());
        add_daylight(star, &mut uniforms);
        pixels(display, |frame| draw(frame, &uniforms, shape, seen))
    };
    let stars = [
        // Over the window, then aside from it: all the twilight, and the whole day and night.
        vec3(0.8, 0.6, 0.),
        vec3(-0.28, 0.96, 0.),
        // Over a pole: the same twilight everywhere.
        vec3(0., 0., 1.),
        vec3(0.48, -0.36, -0.8),
    ];
    for date in [0., 0.25, 0.65] {
        let seen = (View::Biomes, date);
        let day = image(None, MapShape::Planet, seen);
        for star in stars {
            let night = image(Some(star), MapShape::Planet, seen);
            let (mut whole, mut twilight, mut dark) = (0, 0, 0);
            for (id, (actual, day)) in night.iter().zip(&day).enumerate() {
                let at = |pixel: usize| 2. * (pixel as f32 + 0.5) / side as f32 - 1.;
                let (x, y) = (at(id % side), at(id / side));
                // From -1 right under the ground to 1 right over it: the sizes are those of the design.
                let height = (x * star.x + y * star.y) / x.hypot(y);
                let risen = ((height + 0.22) / 0.44).clamp(0., 1.);
                let light = risen * risen * (3. - 2. * risen);
                // What is left where nothing is drawn says nothing of the light.
                if *day != [0; 3] {
                    match light {
                        1. => whole += 1,
                        0. => dark += 1,
                        _ => twilight += 1,
                    }
                }
                for (i, left) in [0.38, 0.43, 0.56].into_iter().enumerate() {
                    let expected = f32::from(day[i]) * (left + light * (1. - left));
                    let gap = (f32::from(actual[i]) - expected).abs();
                    assert!(
                        gap <= 1.1,
                        "{drawn}, {date}, {star:?}, pixel {id}: {actual:?} from {day:?}"
                    );
                }
            }
            println!("{drawn}, {date}: {whole} pixels in the day, {twilight} in the twilight, {dark} dark");
            let everything = star.z == 0.;
            assert!(twilight > 1000 && (!everything || whole.min(dark) > 1000));
        }
        // No night is left once the box is unticked.
        assert!(image(None, MapShape::Planet, seen) == day, "{drawn}");
        // The maps and the views without any season know nothing of the star.
        for (shape, view) in [
            (MapShape::Flat, View::Biomes),
            (MapShape::Planet, View::Elevation),
            (MapShape::Planet, View::Plates),
        ] {
            let seen = (view, date);
            let same = image(Some(stars[0]), shape, seen) == image(None, shape, seen);
            assert!(same, "{drawn}: a night over {shape:?}, {view:?}");
        }
    }
    println!("the shader has the night over the {drawn}");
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
    // The shaders keep the last star they were given.
    add_daylight(None, &mut uniforms);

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
        winds: Box::new(wind_mesh(50.)),
        seasons: seasons.collect(),
        rivers: vec![],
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
    check_night(&display, "ground", |frame, uniforms, shape, seen| {
        pipelines
            .draw_ground(shape, seen, frame, uniforms, &draw_params())
            .unwrap();
    });
    check_rivers(&display, &mut pipelines, &uniforms);
    // Those of `check_rivers`, as wide as on each date.
    check_night(&display, "rivers", |frame, uniforms, shape, seen| {
        pipelines
            .draw_layers(shape, seen, frame, uniforms, &draw_params())
            .unwrap();
    });
    check_winds(&display, &pipelines, &mesh.winds);
    // Another planet takes the place of the first one.
    let other = wind_mesh(0.);
    pipelines.winds.update(&display, &other);
    check_winds(&display, &pipelines, &other);
    // None is left once a map without any wind comes.
    pipelines.winds.update(&display, &WindMesh::default());
    let blank = drawn(&display, |frame| {
        let seen = (View::Biomes, 0.);
        pipelines
            .winds
            .draw(seen, frame, &uniforms, &draw_params())
            .unwrap();
    });
    assert!(blank.iter().all(|color| *color == [0; 3]));
}
