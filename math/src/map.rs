//! Generation of a map: sites, graph, plates and their boundaries, then elevation, water, rivers, biomes and colors.

use std::f32::consts::FRAC_PI_2;

use crate::spade::{InsertionError, Triangulation};
use crate::{
    biomes::{assign_biomes, assign_moisture, Biome},
    boundaries::assign_boundaries,
    color::RGB,
    delaunay::{NormalTriangulation, VertexType},
    erosion::{erode, EROSIONS},
    graph::{MapGraph, Region},
    plates::{assign_plates, PLATE_COUNTS},
    rivers::assign_rivers,
    tectonics::{assign_tectonic_elevation, to_height, EPOCHS, ITERATIONS},
    volcanoes::{assign_volcanoes, raise_volcanoes, HOTSPOT_COUNTS, VOLCANO_SHARES},
    water::assign_water,
    wind::{WINDS, WIND_ANGLES},
    Boundary,
};
use bracket_noise::prelude::*;
use nalgebra_glm::Vec2;
use rand::{rngs::StdRng, RngExt, SeedableRng};
use spade::handles::VoronoiVertex::{Inner, Outer};

type CsTriangulation = NormalTriangulation;

/// Half the map side: dividing a site by it maps the map area to `[-1, 1]`,
/// the domain expected by `DistanceFn`.
pub(crate) const MAP_HALF_EXTENT: f32 = 32.0;

/// Rings of ghost cells around the map: they close the cells of its border.
const GHOST_RINGS: i32 = 2;

/// Sizes offered to the user, see `MapSettings::size`.
pub const MAP_SIZES: [u32; 6] = [64, 128, 192, 256, 384, 512];

/// Sizes the tests generate: the larger ones take them too long.
pub const TESTED_SIZES: [u32; 3] = [64, 128, 192];

/// What the elevation comes from, chosen by the user.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReliefSource {
    /// The crust and the boundaries of the plates.
    Tectonic,
    /// A noise, lowered away from the center by a `DistanceFn` and a `ReshapingFn`.
    Noise,
}

/// Every parameter of a generation, set by the user.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MapSettings {
    pub seed: u64,
    /// Number of cells along each side of the map, whose area never changes. Even.
    pub size: u32,
    pub relief: ReliefSource,
    /// Only used by `ReliefSource::Noise`, like `reshape_fn`.
    pub distance_fn: DistanceFn,
    pub reshape_fn: ReshapingFn,
    /// Elevation under which a corner is below water, usually in `[0, 1]`.
    pub sea_level: f32,
    /// Number of river sources, fewer when the highlands are too small.
    pub river_count: usize,
    /// Number of tectonic plates, in `PLATE_COUNTS`.
    pub plate_count: usize,
    /// Share of the cells of the map with a continental crust, in `[0, 1]`.
    pub continent_share: f32,
    /// Steps of growth of the crust, shared between the epochs, in `ITERATIONS`. Only
    /// used by `ReliefSource::Tectonic`, like `epochs`.
    pub iterations: u32,
    /// Number of times the plates changed their movements, in `EPOCHS`. Those of the
    /// last one are in `MapGraph::plates`.
    pub epochs: u32,
    /// Strength of the erosion, in `EROSIONS`: null, it leaves the relief as it is. Only
    /// used by `ReliefSource::Tectonic`.
    pub erosion: f32,
    /// Share of the places where the plates may raise a volcano that hold one, in
    /// `VOLCANO_SHARES`; a higher share only adds volcanoes. Only used by
    /// `ReliefSource::Tectonic`.
    pub volcano_share: f32,
    /// Number of hotspots, each leaving a chain of volcanoes on the plate passing over it,
    /// in `HOTSPOT_COUNTS`; fewer when there is no room, and one more keeps the others. Only
    /// used by `ReliefSource::Tectonic`.
    pub hotspot_count: usize,
    /// Share of the moisture brought by the rain of the prevailing wind, in `WINDS`; the
    /// rest spreads from the lakes and the rivers. Null, there is no wind.
    pub wind: f32,
    /// Direction the wind blows towards, in `WIND_ANGLES`: degrees counterclockwise from
    /// the east.
    pub wind_angle: f32,
}

impl MapSettings {
    /// Side of a cell in map units, as a `f32`: 1 at size 64.
    pub(crate) fn cell_side(&self) -> f32 {
        2. * MAP_HALF_EXTENT / self.size as f32
    }
}

impl Default for MapSettings {
    fn default() -> Self {
        Self {
            seed: 12345,
            size: MAP_SIZES[0],
            relief: ReliefSource::Noise,
            distance_fn: DistanceFn::Diagonal,
            reshape_fn: ReshapingFn::Linear,
            sea_level: 0.5,
            river_count: 10,
            plate_count: 12,
            continent_share: 0.35,
            iterations: 120,
            epochs: 3,
            erosion: 0.,
            volcano_share: 0.,
            hotspot_count: 0,
            wind: 0.,
            wind_angle: 0.,
        }
    }
}

pub struct Map {
    boundary: Boundary,
    graph: MapGraph,
    settings: MapSettings,
}
impl Map {
    /// Returns the `MapGraph` linking the regions and corners of the map.
    pub fn graph(&self) -> &MapGraph {
        &self.graph
    }

    pub fn get_boundary(&self) -> &Boundary {
        &self.boundary
    }

    /// Returns the side of a cell in map units, as a `f32`.
    pub fn cell_side(&self) -> f32 {
        self.settings.cell_side()
    }

    /// Returns the `MapSettings` the map was generated from.
    pub fn settings(&self) -> &MapSettings {
        &self.settings
    }

    /// Generates another `Map` in the same `Boundary`, from new `MapSettings`.
    pub fn regenerate(&self, settings: MapSettings) -> Self {
        new_map(self.boundary.clone(), settings)
    }
}

/// Generates a `Map` from its `MapSettings`. The `Boundary` must stay within
/// `MAP_HALF_EXTENT` of the origin, the only area surrounded by ghost cells.
pub fn new_map(boundary: Boundary, settings: MapSettings) -> Map {
    debug_assert!(
        [boundary.top_left(), boundary.bottom_right()]
            .iter()
            .all(|corner| corner.amax() <= MAP_HALF_EXTENT),
        "the boundary exceeds the generated area"
    );
    debug_assert!(
        settings.size > 0 && settings.size.is_multiple_of(2),
        "the size must be even"
    );
    debug_assert!(
        PLATE_COUNTS.contains(&settings.plate_count),
        "the number of plates is out of range"
    );
    debug_assert!(
        ITERATIONS.contains(&settings.iterations) && EPOCHS.contains(&settings.epochs),
        "the history of the plates is out of range"
    );
    debug_assert!(
        EROSIONS.contains(&settings.erosion),
        "the erosion is out of range"
    );
    debug_assert!(
        VOLCANO_SHARES.contains(&settings.volcano_share),
        "the share of volcanoes is out of range"
    );
    debug_assert!(
        HOTSPOT_COUNTS.contains(&settings.hotspot_count),
        "the number of hotspots is out of range"
    );
    debug_assert!(
        WINDS.contains(&settings.wind) && WIND_ANGLES.contains(&settings.wind_angle),
        "the wind is out of range"
    );
    let cell_side = settings.cell_side();
    let points = generate_random_points(&settings);
    let triangulation = init_triangulation_points(points).unwrap();
    let relaxed_sites = relax_sites(triangulation, cell_side);
    let triangulation = init_triangulation_points(relaxed_sites).unwrap();
    let mut graph = MapGraph::from_triangulation(&triangulation, &boundary);

    assign_plates(&mut graph, &settings);
    assign_boundaries(&mut graph);
    match settings.relief {
        ReliefSource::Tectonic => {
            assign_volcanoes(&mut graph, &settings);
            assign_plate_relief(&mut graph, &settings);
        }
        ReliefSource::Noise => {
            assign_elevation(&mut graph, &settings);
            assign_water(&mut graph, settings.sea_level);
        }
    }
    assign_rivers(&mut graph, settings.seed, settings.river_count);
    assign_moisture(&mut graph, &settings);
    assign_biomes(&mut graph);
    for region in &mut graph.regions {
        region.color = region_color(region, settings.sea_level).into();
    }

    Map {
        boundary,
        graph,
        settings,
    }
}

/// Sets the elevation and the water of a `MapGraph` whose boundaries and volcanoes are
/// assigned. The erosion wears the extinct volcanoes with the rest of the relief, then the
/// active ones rise: they may leave new islands.
pub(crate) fn assign_plate_relief(graph: &mut MapGraph, settings: &MapSettings) {
    let cell_side = settings.cell_side();
    let mut heights = assign_tectonic_elevation(graph, settings);
    raise_volcanoes(graph, &mut heights, false, cell_side);
    assign_water(graph, settings.sea_level);
    erode(graph, heights, settings);
    let corners = graph.corners.iter();
    let mut heights: Vec<_> = corners.map(|corner| to_height(corner.elevation)).collect();
    raise_volcanoes(graph, &mut heights, true, cell_side);
    assign_water(graph, settings.sea_level);
}

/// Returns one jittered `Vec2` per cell of the map and of its ghost rings.
fn generate_random_points(settings: &MapSettings) -> Vec<Vec2> {
    const JITTER: f32 = 0.5;
    let half_grid = settings.size as i32 / 2 + GHOST_RINGS;

    let mut rng = StdRng::seed_from_u64(settings.seed);
    let mut points = vec![];

    for x in -half_grid..half_grid {
        for y in -half_grid..half_grid {
            let x = x as f32 + 0.5;
            let y = y as f32 + 0.5;
            let x_displace = JITTER * (rng.random::<f32>() - rng.random::<f32>());
            let y_displace = JITTER * (rng.random::<f32>() - rng.random::<f32>());
            points.push(Vec2::new(x + x_displace, y + y_displace) * settings.cell_side());
        }
    }
    points
}

fn init_triangulation_points(points: Vec<Vec2>) -> Result<CsTriangulation, InsertionError> {
    let mut result = CsTriangulation::new();
    for pt in points {
        result.insert(VertexType::new(pt.x, pt.y))?;
    }
    Ok(result)
}

/// Moves every site to the mean of the corners of its cell. A cell with an edge
/// over two `cell_side: f32` long, on the rim of the ghosts, keeps its site.
fn relax_sites(triangulation: CsTriangulation, cell_side: f32) -> Vec<Vec2> {
    let max_edge_squared = (2. * cell_side).powi(2);
    let mut relaxed_sites = vec![];
    for site in triangulation.vertices() {
        let region = site.as_voronoi_face();
        let mut region_vertices = vec![];
        let mut skip_relax = false;
        for edge in region.adjacent_edges() {
            match [edge.from(), edge.to()] {
                [Inner(from), Inner(to)] => {
                    let from = from.circumcenter();
                    let from = Vec2::new(from.x, from.y);
                    let to = to.circumcenter();
                    let to = Vec2::new(to.x, to.y);
                    let dir = from - to;
                    if dir.norm_squared() > max_edge_squared {
                        skip_relax = true;
                    }

                    region_vertices.push(to);
                    region_vertices.push(from);
                }
                [Inner(from), Outer(edge)] | [Outer(edge), Inner(from)] => {
                    let from = from.circumcenter();
                    let from = Vec2::new(from.x, from.y);
                    let dir = edge.direction_vector();
                    let dir = Vec2::new(dir.x, dir.y);
                    if dir.norm_squared() > max_edge_squared {
                        skip_relax = true;
                    }

                    let outerv = from + dir;
                    region_vertices.push(outerv);
                    region_vertices.push(from);
                }
                [_, _] => {}
            };
        }
        if !skip_relax {
            let mut sum_x = 0.;
            let mut sum_y = 0.;
            let vertice_count = region_vertices.len() as f32;
            for i in 0..region_vertices.len() {
                sum_x += region_vertices[i].x;
                sum_y += region_vertices[i].y;
            }
            relaxed_sites.push(Vec2::new(sum_x / vertice_count, sum_y / vertice_count));
        } else {
            relaxed_sites.push(Vec2::new(site.position().x, site.position().y));
        }
    }
    relaxed_sites
}

/// Builds the fractal noise of the elevation, also used for the plates.
pub(crate) fn fractal_noise(seed: u64) -> FastNoise {
    let mut noise = FastNoise::seeded(seed);
    noise.set_noise_type(NoiseType::SimplexFractal);
    noise.set_fractal_type(FractalType::FBM);
    noise.set_fractal_octaves(5);
    noise.set_fractal_gain(0.5);
    noise.set_fractal_lacunarity(2.0);
    noise.set_frequency(1.0);
    noise
}

/// Sets the elevation of every corner from the noise, then of every region.
pub(crate) fn assign_elevation(graph: &mut MapGraph, settings: &MapSettings) {
    let noise = fractal_noise(settings.seed);
    for corner in &mut graph.corners {
        let pos = corner.pos / MAP_HALF_EXTENT;
        let noise = (1. + noise.get_noise(pos.x, pos.y)) / 2.;
        // Ghost corners lie beyond the map, where the distance may exceed 1.
        let closeness = (1. - settings.distance_fn.apply(pos.x, pos.y)).clamp(0., 1.);
        corner.elevation = settings.reshape_fn.apply(closeness, noise);
    }
    average_elevation(graph);
}

/// Sets the elevation of every region: the mean of its corners.
pub(crate) fn average_elevation(graph: &mut MapGraph) {
    for region in &mut graph.regions {
        let corners = region.corners.iter().map(|&c| graph.corners[c].elevation);
        region.elevation = corners.sum::<f32>() / region.corners.len().max(1) as f32;
    }
}

/// Color of a region: that of its biome, the ocean darkening with its depth
/// below the sea level.
fn region_color(region: &Region, sea_level: f32) -> RGB {
    let RGB { r, g, b } = region.biome.color();
    if region.biome != Biome::Ocean {
        return RGB { r, g, b };
    }
    // Avoids 0 / 0 when the sea level is null.
    let shade = (region.elevation / sea_level.max(f32::EPSILON)).clamp(0., 1.);
    RGB::new_f32(r * shade, g * shade, b * shade)
}

#[derive(PartialEq, Eq, PartialOrd, Ord, Clone, Copy, Debug)]
pub enum DistanceFn {
    Euclidean,
    Euclidean2,
    Hyperboloid,
    Squircle,
    SquareBump,
    TrigProduct,
    Diagonal,
    Manhattan,
}
impl DistanceFn {
    pub fn apply(&self, x: f32, y: f32) -> f32 {
        match self {
            DistanceFn::Euclidean => x.hypot(y) / (2f32).sqrt(),
            DistanceFn::Euclidean2 => (x * x + y * y) / (2f32).sqrt(),
            DistanceFn::Hyperboloid => {
                (x.hypot(y).hypot(0.2) - 0.2) / ((1f32).hypot(1.0).hypot(0.2) - 0.2)
            }
            DistanceFn::Squircle => (x.powi(4) + y.powi(4)).sqrt() / (2f32).sqrt(),
            DistanceFn::SquareBump => 1.0 - (1.0 - x * x) * (1.0 - y * y),
            DistanceFn::TrigProduct => 1.0 - (x * FRAC_PI_2).cos() * (y * FRAC_PI_2).cos(),
            DistanceFn::Diagonal => x.abs().max(y.abs()),
            DistanceFn::Manhattan => (x.abs() + y.abs()) / 2.0,
        }
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord, Clone, Copy, Debug)]
pub enum ReshapingFn {
    Input,
    Flat,
    Linear,
    LinearSteep,
    Clamped,
    Smooth,
    Smooth2,
    Smooth3,
    ClampedLess,
    SmoothLow,
    Smooth3Low,
    Archipelago,
}
impl ReshapingFn {
    /// Final elevation of a point, both arguments being in `[0, 1]`: `d: f32` is
    /// its closeness to the center of the map (1 at the center, 0 at the edge)
    /// and `e: f32` its noise.
    pub fn apply(&self, d: f32, e: f32) -> f32 {
        match self {
            ReshapingFn::Input => e,
            ReshapingFn::Flat => d,
            ReshapingFn::Linear => (e + d) / 2.0,
            ReshapingFn::LinearSteep => {
                let low = (d - 0.5).clamp(0.0, 1.0);
                let high = (d + 0.5).clamp(0.0, 1.0);
                (1.0 - e) * low + e * high
            }
            ReshapingFn::Clamped => e.clamp(d - 0.49, d + 0.49),
            ReshapingFn::Smooth => bezier3((d - 0.5).max(0.0), 0.5, (d + 0.5).min(1.0), e),
            ReshapingFn::Smooth2 => bezier3(
                (d.powi(2) - 0.5).max(0.0),
                0.5,
                ((1.0 - (1.0 - d).powi(2)) + 0.5).min(1.0),
                e,
            ),
            ReshapingFn::Smooth3 => bezier3(
                (d.powi(3) - 0.5).max(0.0),
                0.5,
                ((1.0 - (1.0 - d).powi(3)) + 0.5).min(1.0),
                e,
            ),
            //  clamp(e, d**2 - 0.45, (1-(1-d)**2)+0.45)],
            ReshapingFn::ClampedLess => e.clamp(d.powi(2) - 0.45, (1.0 - (1.0 - d).powi(2)) + 0.45),
            ReshapingFn::SmoothLow => bezier3(0.0, 0.5, (d + 0.5).min(1.0), e),
            ReshapingFn::Smooth3Low => {
                bezier3(0.0, 0.5, ((1.0 - (1.0 - d).powi(3)) + 0.5).min(1.0), e)
            }
            ReshapingFn::Archipelago => {
                let d = 1.0 - 2.0 * (d - 0.5).abs();
                bezier3((d - 0.75).max(0.0), 5.0 / 12.0, (d + 0.5).min(1.0), e)
            }
        }
    }
}

pub fn bezier3(p0: f32, p1: f32, p2: f32, t: f32) -> f32 {
    p1 + (1.0 - t).powi(2) * (p0 - p1) + t.powi(2) * (p2 - p1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn generate(seed: u64, reshape_fn: ReshapingFn) -> MapGraph {
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        let settings = MapSettings {
            seed,
            size: 64,
            reshape_fn,
            ..MapSettings::default()
        };
        new_map(boundary, settings).graph
    }

    fn mean(values: &[f32]) -> f32 {
        values.iter().sum::<f32>() / values.len() as f32
    }

    #[test]
    fn test_same_seed_gives_same_map() {
        let [map, again, other] = [42, 42, 43].map(|seed| generate(seed, ReshapingFn::Flat));
        assert!(map == again);
        // Both the cells and their colors depend on the seed.
        let sites = |graph: &MapGraph| graph.regions.iter().map(|r| r.site).collect::<Vec<_>>();
        let colors = |graph: &MapGraph| graph.regions.iter().map(|r| r.color).collect::<Vec<_>>();
        assert!(sites(&map) != sites(&other));
        assert!(colors(&map) != colors(&other));
    }

    /// FNV-1a hash of every field of a graph, floats being compared bit by bit.
    fn fingerprint(graph: &MapGraph) -> u64 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mut add = |value: u64| {
            for byte in value.to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        };
        for region in &graph.regions {
            let [r, g, b] = region.color;
            let (site, elevation, moisture) = (region.site, region.elevation, region.moisture);
            for float in [site.x, site.y, elevation, moisture, r, g, b] {
                add(u64::from(float.to_bits()));
            }
            for flag in [region.in_map, region.water, region.ocean, region.coast] {
                add(u64::from(flag));
            }
            add(region.biome as u64);
            for ids in [&region.neighbors, &region.corners] {
                add(ids.len() as u64);
                ids.iter().for_each(|&id| add(id as u64));
            }
        }
        for corner in &graph.corners {
            for float in [
                corner.pos.x,
                corner.pos.y,
                corner.elevation,
                corner.moisture,
            ] {
                add(u64::from(float.to_bits()));
            }
            add(corner.adjacent.len() as u64);
            corner.adjacent.iter().for_each(|&id| add(id as u64));
            corner.touches.iter().for_each(|&id| add(id as u64));
            add(corner.downhill.map_or(u64::MAX, |id| id as u64));
            add(u64::from(corner.river_flow));
        }
        for volcano in &graph.volcanoes {
            add(volcano.region as u64);
            add(u64::from(volcano.radius.to_bits()));
            add(u64::from(volcano.height.to_bits()));
            add(u64::from(volcano.active));
        }
        hash
    }

    /// The expected maps were generated by commit `b00f275`, before the size could be set.
    #[test]
    fn size_64_keeps_the_maps() {
        // `Input` leaves lakes anywhere, `Linear` is an island.
        for (seed, reshape_fn, expected) in [
            (1, ReshapingFn::Linear, 0xc799_6bcb_31f2_023b),
            (42, ReshapingFn::Linear, 0xe629_2928_89ae_43a5),
            (12345, ReshapingFn::Linear, 0x032c_a633_eeef_f283),
            (1, ReshapingFn::Input, 0xaf3f_d158_d130_bd16),
            (42, ReshapingFn::Input, 0xd8ea_c719_f8e0_0c56),
        ] {
            let actual = fingerprint(&generate(seed, reshape_fn));
            assert_eq!(actual, expected, "seed {seed}, {reshape_fn:?}: {actual:#x}");
        }
    }

    /// The expected maps were generated by commit `0b55ea6`, before the relief could
    /// come from the plates.
    #[test]
    fn noise_mode_is_unchanged() {
        let base = MapSettings {
            relief: ReliefSource::Noise,
            ..MapSettings::default()
        };
        let island = |seed, size| MapSettings { seed, size, ..base };
        let bay = MapSettings {
            distance_fn: DistanceFn::Manhattan,
            // The powers of the smooth ones are not rounded the same in release.
            reshape_fn: ReshapingFn::LinearSteep,
            sea_level: 0.4,
            river_count: 25,
            ..island(4000, 128)
        };
        let lakes = MapSettings {
            distance_fn: DistanceFn::Euclidean,
            reshape_fn: ReshapingFn::Input,
            plate_count: 24,
            continent_share: 0.6,
            ..island(7, 64)
        };
        for (settings, expected) in [
            (island(12345, 64), 0x032c_a633_eeef_f283),
            (island(15, 128), 0x42af_effa_86e3_cbeb),
            (island(12345, 192), 0x40d7_009a_3e3b_b7e9),
            (bay, 0x5942_71d7_cc51_08fa),
            (lakes, 0x5351_503d_ed94_4d54),
        ] {
            let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
            let tectonic = MapSettings {
                relief: ReliefSource::Tectonic,
                ..settings
            };
            let map = new_map(boundary, tectonic);
            assert_ne!(fingerprint(map.graph()), expected, "{tectonic:?}");
            // As the user does: the source changes, then the map is generated again.
            let actual = fingerprint(map.regenerate(settings).graph());
            assert_eq!(actual, expected, "{settings:?}: {actual:#x}");
        }
    }

    /// The expected maps were generated by commit `d439fa6`, before the erosion.
    #[test]
    fn no_erosion_keeps_the_maps() {
        assert_eq!(MapSettings::default().erosion, 0.);
        let base = MapSettings {
            relief: ReliefSource::Tectonic,
            ..MapSettings::default()
        };
        let plates = |seed, size| MapSettings { seed, size, ..base };
        let flooded = MapSettings {
            sea_level: 0.65,
            river_count: 30,
            epochs: 5,
            ..plates(7, 64)
        };
        let dried = MapSettings {
            sea_level: 0.4,
            plate_count: 24,
            ..plates(42, 64)
        };
        let check = |settings: MapSettings, expected| {
            let map = new_map(
                Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.),
                settings,
            );
            let actual = fingerprint(map.graph());
            assert_eq!(actual, expected, "{settings:?}: {actual:#x}");
            if settings.size > 64 {
                return;
            }
            let strong = MapSettings {
                erosion: 2.,
                ..settings
            };
            let eroded = map.regenerate(strong);
            assert_ne!(fingerprint(eroded.graph()), expected, "{strong:?}");
            // The relief of the noise knows nothing of the erosion.
            let [noise, strong] = [settings, strong].map(|settings| {
                let relief = ReliefSource::Noise;
                map.regenerate(MapSettings { relief, ..settings })
            });
            assert!(noise.graph() == strong.graph(), "{settings:?}");
        };
        // One thread per map: the large ones are slow.
        std::thread::scope(|scope| {
            for (settings, expected) in [
                (plates(12345, 64), 0xfdf0_7107_a37c_7fb9),
                (plates(4000, 128), 0xb323_8ab5_b8e5_6675),
                (plates(15, 192), 0xa2f3_03e9_4575_c027),
                (flooded, 0xdad9_27f8_0e8c_fc66),
                (dried, 0xf167_a366_44b1_be8d),
            ] {
                scope.spawn(move || check(settings, expected));
            }
        });
    }

    /// The expected maps were generated by commit `9d28215`, before the volcanoes.
    #[test]
    fn no_volcano_keeps_the_maps() {
        assert_eq!(MapSettings::default().volcano_share, 0.);
        let base = MapSettings {
            relief: ReliefSource::Tectonic,
            erosion: 1.,
            ..MapSettings::default()
        };
        let plates = |seed, size| MapSettings { seed, size, ..base };
        let flooded = MapSettings {
            sea_level: 0.65,
            river_count: 30,
            epochs: 5,
            erosion: 2.,
            ..plates(7, 64)
        };
        let check = |settings: MapSettings, expected| {
            let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
            let map = new_map(boundary, settings);
            let actual = fingerprint(map.graph());
            assert_eq!(actual, expected, "{settings:?}: {actual:#x}");
            assert!(map.graph().volcanoes.is_empty(), "{settings:?}");
            let volcanic = MapSettings {
                volcano_share: 1.,
                ..settings
            };
            let raised = map.regenerate(volcanic);
            assert_ne!(fingerprint(raised.graph()), expected, "{volcanic:?}");
            // The relief of the noise knows nothing of the volcanoes.
            let [noise, volcanic] = [settings, volcanic].map(|settings| {
                let relief = ReliefSource::Noise;
                map.regenerate(MapSettings { relief, ..settings })
            });
            assert!(noise.graph() == volcanic.graph(), "{settings:?}");
        };
        // One thread per map: the large ones are slow.
        std::thread::scope(|scope| {
            for (settings, expected) in [
                (plates(12345, 64), 0x44d8_9e6e_eb7d_1077),
                (plates(4000, 128), 0x4866_0a86_4d79_d64b),
                (plates(15, 192), 0x27ea_06cd_c4cc_1e76),
                (flooded, 0xe490_950d_db8b_6b4e),
            ] {
                scope.spawn(move || check(settings, expected));
            }
        });
    }

    /// The expected maps were generated by commit `1e8c276`, before the hotspots, once its
    /// volcanoes were covered with as little rock as now: `ROCK` in `cover_volcanoes`.
    #[test]
    fn no_hotspot_keeps_the_maps() {
        assert_eq!(MapSettings::default().hotspot_count, 0);
        let base = MapSettings {
            relief: ReliefSource::Tectonic,
            erosion: 1.,
            volcano_share: 0.5,
            ..MapSettings::default()
        };
        let plates = |seed, size| MapSettings { seed, size, ..base };
        let flooded = MapSettings {
            sea_level: 0.65,
            river_count: 30,
            epochs: 5,
            erosion: 2.,
            volcano_share: 1.,
            ..plates(7, 64)
        };
        let check = |settings: MapSettings, expected| {
            let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
            let map = new_map(boundary, settings);
            let actual = fingerprint(map.graph());
            assert_eq!(actual, expected, "{settings:?}: {actual:#x}");
            let with_hotspots = MapSettings {
                hotspot_count: 3,
                ..settings
            };
            let raised = map.regenerate(with_hotspots);
            assert_ne!(fingerprint(raised.graph()), expected, "{with_hotspots:?}");
            // The relief of the noise knows nothing of the hotspots.
            let [noise, with_hotspots] = [settings, with_hotspots].map(|settings| {
                let relief = ReliefSource::Noise;
                map.regenerate(MapSettings { relief, ..settings })
            });
            assert!(noise.graph() == with_hotspots.graph(), "{settings:?}");
        };
        // One thread per map: the large ones are slow.
        std::thread::scope(|scope| {
            for (settings, expected) in [
                (plates(12345, 64), 0x18f1_76d5_6e63_b182),
                (plates(4000, 128), 0xa945_c20c_e9fc_91b5),
                (plates(15, 192), 0x1fc8_a92e_14ab_47fc),
                (flooded, 0x9aed_e214_9ffd_7dbb),
            ] {
                scope.spawn(move || check(settings, expected));
            }
        });
    }

    #[test]
    fn the_relaxation_scales_with_the_cells() {
        // Halving is exact on floats: the smaller sites must be the same ones, halved.
        let points = generate_random_points(&MapSettings::default());
        let relax = |scale: f32| {
            let scaled = points.iter().map(|&point| point * scale).collect();
            relax_sites(init_triangulation_points(scaled).unwrap(), scale)
        };
        let halved: Vec<_> = relax(1.).into_iter().map(|site| site * 0.5).collect();
        assert!(relax(0.5) == halved);
    }

    #[test]
    fn every_octave_shapes_the_noise() {
        let sample = |octaves| {
            let mut noise = fractal_noise(42);
            noise.set_fractal_octaves(octaves);
            let at = |i: i32| noise.get_noise(i as f32 / 50., 0.3);
            (-50..=50).map(at).collect::<Vec<_>>()
        };
        for octaves in 1..5 {
            assert!(sample(octaves) != sample(octaves + 1), "octave {octaves}");
        }
    }

    fn ocean_color(elevation: f32, sea_level: f32) -> [f32; 3] {
        let region = Region {
            elevation,
            biome: Biome::Ocean,
            ..Region::default()
        };
        region_color(&region, sea_level).into()
    }

    #[test]
    fn the_ocean_darkens_with_its_depth_below_the_sea_level() {
        assert_eq!(ocean_color(0.25, 0.5), ocean_color(0.375, 0.75));
        let (deep, shallow) = (ocean_color(0.1, 0.5), ocean_color(0.4, 0.5));
        assert!(deep
            .iter()
            .zip(&shallow)
            .all(|(deep, shallow)| deep < shallow));
        // The mean elevation may rise above the sea, and the sea level be null.
        let lightest: [f32; 3] = Biome::Ocean.color().into();
        assert_eq!(ocean_color(0.7, 0.5), lightest);
        for sea_level in [0., 1.] {
            let color = ocean_color(sea_level, sea_level);
            assert!(color.iter().all(|c| (0.0..=1.0).contains(c)), "{color:?}");
        }
    }

    #[test]
    fn test_flat_reshaping_lowers_the_edges() {
        let regions = generate(42, ReshapingFn::Flat).regions;
        let mean_where = |keep: fn(f32) -> bool| {
            let kept = regions.iter();
            let kept = kept.filter(|r| keep(r.site.x.abs().max(r.site.y.abs())));
            mean(&kept.map(|r| r.elevation).collect::<Vec<_>>())
        };
        assert!(mean_where(|d| d < 8.) - mean_where(|d| d > 28.) > 0.4);
    }
}
