//! Tectonic plates: their cells, their crust and their movements.

use std::{collections::VecDeque, f32::consts::TAU, ops::RangeInclusive};

use bracket_noise::prelude::FastNoise;
use nalgebra_glm::{vec3, Vec3};
use rand::{rngs::StdRng, RngExt, SeedableRng};

use crate::{
    graph::{MapGraph, Region},
    map::{fractal_noise, MapSettings, MapShape, MAP_HALF_EXTENT},
    sphere::PLANET_RADIUS,
};

/// Numbers of plates offered to the user, see `MapSettings::plate_count`.
pub const PLATE_COUNTS: RangeInclusive<usize> = 4..=24;

/// Shares of continent offered to the user, see `MapSettings::continent_share`.
pub const CONTINENT_SHARES: RangeInclusive<f32> = 0.1..=0.6;

/// Distance to the frame of the map, in map units, under which the crust is oceanic.
const OCEAN_MARGIN: f32 = 3.;

/// Derives the seed of the plates from that of the map.
const SEED_MASK: u64 = 0x7EC7_0A1C;

/// Derives the seed of the past movements from that of the map.
const PAST_SEED_MASK: u64 = 0x01D0_FA57;

/// A piece of crust moving as a whole.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Plate {
    /// Point the plate turns around, in map units: a position in space, of null height
    /// on a flat map, on the sphere of a planet.
    pub center: Vec3,
    /// Velocity of the center, within the plane of a flat map or the one touching a planet
    /// there: only the relative speeds matter, 1 being the fastest.
    pub velocity: Vec3,
    /// Angular velocity, counterclockwise seen from the sky: it adds this speed per unit
    /// away from the center.
    pub rotation: f32,
    /// Density of its oceanic crust, in `[0, 1)`: where two oceans meet, the denser one sinks.
    pub density: f32,
    /// What the plate moves on: it slides on a flat map, and turns around a planet.
    pub shape: MapShape,
}

impl Plate {
    /// Velocity of the plate at a `point: Vec3` of the map, as a `Vec3`. On a planet, the
    /// plate turns around an axis through the center of the planet: its velocity touches
    /// the sphere everywhere.
    pub(crate) fn velocity_at(&self, point: Vec3) -> Vec3 {
        match self.shape {
            MapShape::Flat => {
                let arm = point - self.center;
                self.velocity + self.rotation * vec3(-arm.y, arm.x, 0.)
            }
            MapShape::Planet => self.spin().cross(&point),
        }
    }

    /// Axis the plate of a planet turns around, as a `Vec3` as long as its angular velocity.
    fn spin(&self) -> Vec3 {
        let drift = self.center.cross(&self.velocity) / self.center.norm_squared();
        drift + self.rotation * self.center.normalize()
    }

    /// Where the plate carries a `point: Vec3` once it has moved by `length: f32` map units,
    /// as a `Vec3`: straight ahead on a flat map, along the circle the point turns on around
    /// the axis of the plate on a planet. A point that does not move stays.
    pub(crate) fn carried(&self, point: Vec3, length: f32) -> Vec3 {
        match self.shape {
            MapShape::Flat => {
                let movement = self.velocity_at(point);
                point + length * movement.try_normalize(f32::EPSILON).unwrap_or_default()
            }
            MapShape::Planet => {
                let Some(axis) = self.spin().try_normalize(f32::EPSILON) else {
                    return point;
                };
                // As long as the point is far from the axis.
                let around = axis.cross(&point);
                let radius = around.norm();
                if radius <= f32::EPSILON {
                    return point;
                }
                let (sin, cos) = (length / radius).sin_cos();
                let along = axis * axis.dot(&point);
                along + (point - along) * cos + around * sin
            }
        }
    }

    /// Returns the same plate with another movement, drawn from `rng: &mut StdRng`.
    fn moved(self, rng: &mut StdRng) -> Self {
        const MIN_SPEED: f32 = 0.4;
        const MAX_ROTATION: f32 = 0.03;

        let direction = rng.random_range(0.0..TAU);
        let speed = rng.random_range(MIN_SPEED..1.0);
        let heading = match self.shape {
            MapShape::Flat => vec3(direction.cos(), direction.sin(), 0.),
            MapShape::Planet => {
                // Towards the east and the north of the center; any east will do at a pole.
                let up = self.center.normalize();
                let east = vec3(0., 0., 1.).cross(&up).try_normalize(f32::EPSILON);
                let east = east.unwrap_or_else(Vec3::x);
                east * direction.cos() + up.cross(&east) * direction.sin()
            }
        };
        Self {
            velocity: speed * heading,
            rotation: rng.random_range(-MAX_ROTATION..MAX_ROTATION),
            ..self
        }
    }
}

/// The same `plates: &[Plate]` with the movements of `count: usize` epochs of the past,
/// the oldest first. `seed: u64` is that of the map. One more epoch only adds an older
/// one: the recent past stays.
pub(crate) fn past_plates(plates: &[Plate], seed: u64, count: usize) -> Vec<Vec<Plate>> {
    let mut rng = StdRng::seed_from_u64(seed ^ PAST_SEED_MASK);
    let mut draw = || plates.iter().map(|plate| plate.moved(&mut rng)).collect();
    let mut past: Vec<_> = (0..count).map(|_| draw()).collect();
    past.reverse();
    past
}

/// Splits the regions into plates, then chooses which ones are continental.
/// Every distance is in map units: a seed gives the same world at every size.
pub(crate) fn assign_plates(graph: &mut MapGraph, settings: &MapSettings) {
    // Another stream than that of the sites, which must not depend on the plates.
    let mut rng = StdRng::seed_from_u64(settings.seed ^ SEED_MASK);
    let warp = Warp::on(settings.shape, &mut rng);
    let crust_noise = noise(&mut rng, 1.3);

    graph.plates = draw_balanced_plates(settings.plate_count, &warp, &mut rng);
    let sites = warp.apply_to_sites(graph);
    assign_nearest_plate(graph, &sites, &warp);
    keep_one_piece(graph);
    // Drawn last: the plates of a seed do not depend on it.
    let mut shore_noise = noise(&mut rng, 3.5);
    // Finer details would riddle the continents with holes.
    shore_noise.set_fractal_octaves(2);
    assign_crust(graph, &crust_noise, &shore_noise, settings.continent_share);
    for plate in &mut graph.plates {
        plate.density = rng.random();
    }
}

/// Fractal noise of its own seed, `frequency: f32` being relative to half the map.
fn noise(rng: &mut StdRng, frequency: f32) -> FastNoise {
    let mut noise = fractal_noise(rng.random());
    noise.set_frequency(frequency);
    noise
}

/// Deformation of the map, which bends the boundaries of the plates. Gentle and wide:
/// a stronger one would give them necks and peninsulas.
struct Warp {
    plane: [FastNoise; 2],
    /// Move along the third axis, on a planet only: a flat map stays in its plane.
    height: Option<FastNoise>,
}

impl Warp {
    /// Largest move along each axis, in map units.
    const STRENGTH: f32 = 3.5;

    /// Deformation of a flat map.
    #[cfg(test)]
    fn new(rng: &mut StdRng) -> Self {
        Self::on(MapShape::Flat, rng)
    }

    /// Deformation of a map of a given `MapShape`.
    fn on(shape: MapShape, rng: &mut StdRng) -> Self {
        Self {
            plane: [noise(rng, 1.), noise(rng, 1.)],
            height: (shape == MapShape::Planet).then(|| noise(rng, 1.)),
        }
    }

    /// The `MapShape` it bends: only a planet has a third axis to bend.
    fn shape(&self) -> MapShape {
        match self.height {
            Some(_) => MapShape::Planet,
            None => MapShape::Flat,
        }
    }

    fn apply(&self, point: Vec3) -> Vec3 {
        let pos = point / MAP_HALF_EXTENT;
        let shape = self.shape();
        let [x, y] = self.plane.each_ref().map(|n| shape.noise(n, pos));
        let z = self.height.as_ref().map_or(0., |n| shape.noise(n, pos));
        point + Self::STRENGTH * vec3(x, y, z)
    }

    fn apply_to_sites(&self, graph: &MapGraph) -> Vec<Vec3> {
        graph.regions.iter().map(|r| self.apply(r.site)).collect()
    }
}

/// Returns `true` when the size of every plate, relative to their mean on the map,
/// lies in `range: RangeInclusive<f32>`.
fn sizes_within(graph: &MapGraph, range: RangeInclusive<f32>) -> bool {
    let mut sizes = vec![0.; graph.plates.len()];
    for region in graph.regions.iter().filter(|region| region.in_map) {
        sizes[region.plate] += 1.;
    }
    let mean = sizes.iter().sum::<f32>() / sizes.len() as f32;
    sizes.iter().all(|size| range.contains(&(size / mean)))
}

/// Draws plates until none is too small nor too large on a sample of the map: from
/// 25 % to 250 % of the mean size on the map itself.
fn draw_balanced_plates(count: usize, warp: &Warp, rng: &mut StdRng) -> Vec<Plate> {
    /// Tighter than on the map, whose cells differ from the sample.
    const SAMPLE_SIZES: RangeInclusive<f32> = 0.35..=2.3;

    let mut sample = match warp.shape() {
        MapShape::Flat => sampling_grid(),
        MapShape::Planet => sampling_sphere(),
    };
    let sites = warp.apply_to_sites(&sample);
    loop {
        sample.plates = draw_plates(count, warp, rng);
        assign_nearest_plate(&mut sample, &sites, warp);
        if sizes_within(&sample, SAMPLE_SIZES) {
            return sample.plates;
        }
    }
}

/// Square cells covering the map. Judging the plates on them, whatever the size of
/// the map, keeps the same plates at every size.
fn sampling_grid() -> MapGraph {
    const SIDE: usize = 64;
    let cell_side = 2. * MAP_HALF_EXTENT / SIDE as f32;
    let coordinate = |i: usize| (i as f32 + 0.5) * cell_side - MAP_HALF_EXTENT;
    let regions = (0..SIDE * SIDE).map(|i| {
        let (x, y) = (i % SIDE, i / SIDE);
        let sides = [
            (x > 0).then(|| i - 1),
            (x + 1 < SIDE).then(|| i + 1),
            (y > 0).then(|| i - SIDE),
            (y + 1 < SIDE).then(|| i + SIDE),
        ];
        Region {
            site: vec3(coordinate(x), coordinate(y), 0.),
            in_map: true,
            neighbors: sides.into_iter().flatten().collect(),
            ..Region::default()
        }
    });
    MapGraph {
        regions: regions.collect(),
        ..MapGraph::default()
    }
}

/// Point of a planet, as a `Vec3`, from its height `z: f32` in `[-1, 1]` and its longitude
/// `angle: f32` in radians. Its rings between two heights all have the same area: a height
/// and a longitude drawn evenly give a point drawn evenly on the planet.
pub(crate) fn on_planet(z: f32, angle: f32) -> Vec3 {
    let (sin, cos) = angle.sin_cos();
    let radius = (1. - z * z).sqrt();
    PLANET_RADIUS * vec3(radius * cos, radius * sin, z)
}

/// Points spread evenly over a planet, which judge its plates as `sampling_grid` does
/// those of a flat map: cells without neighbors, as nothing here needs them.
fn sampling_sphere() -> MapGraph {
    const COUNT: usize = 4096;
    /// Turn between two points in a row, which never line up: the golden angle.
    const TURN: f32 = 2.399_963_2;
    let regions = (0..COUNT).map(|i| {
        let z = 1. - (2 * i + 1) as f32 / COUNT as f32;
        Region {
            site: on_planet(z, TURN * i as f32),
            in_map: true,
            ..Region::default()
        }
    });
    MapGraph {
        regions: regions.collect(),
        ..MapGraph::default()
    }
}

/// Draws `count: usize` plates, whose centers stay apart once deformed: each one
/// is thus the nearest to the area around it. There is room for `PLATE_COUNTS`,
/// not for hundreds.
fn draw_plates(count: usize, warp: &Warp, rng: &mut StdRng) -> Vec<Plate> {
    /// Relative to the side of a square plate of the mean size.
    const MIN_SPACING: f32 = 0.6;

    // A planet is as large as a flat map: its plates are as far apart.
    let min_spacing = MIN_SPACING * 2. * MAP_HALF_EXTENT / (count as f32).sqrt();
    let shape = warp.shape();
    let mut plates: Vec<Plate> = vec![];
    while plates.len() < count {
        let center = match shape {
            MapShape::Flat => {
                let mut coordinate = || MAP_HALF_EXTENT * rng.random_range(-1.0..1.0);
                vec3(coordinate(), coordinate(), 0.)
            }
            // Anywhere on the sphere, whose rings between two heights all have the same area.
            MapShape::Planet => {
                let z: f32 = rng.random_range(-1.0..1.0);
                on_planet(z, rng.random_range(0.0..TAU))
            }
        };
        let spacing = |p: &Plate| (warp.apply(p.center) - warp.apply(center)).norm();
        if plates.iter().any(|plate| spacing(plate) < min_spacing) {
            continue;
        }
        let plate = Plate {
            center,
            shape,
            ..Plate::default()
        };
        plates.push(plate.moved(rng));
    }
    plates
}

/// Gives every region to the plate with the nearest center, on the deformed map
/// where the regions lie at `sites: &[Vec3]`.
fn assign_nearest_plate(graph: &mut MapGraph, sites: &[Vec3], warp: &Warp) {
    let centers: Vec<_> = graph.plates.iter().map(|p| warp.apply(p.center)).collect();
    for (region, site) in graph.regions.iter_mut().zip(sites) {
        let distance = |&plate: &usize| (centers[plate] - site).norm_squared();
        let nearest = (0..centers.len()).min_by(|a, b| distance(a).total_cmp(&distance(b)));
        region.plate = nearest.unwrap_or_default();
    }
}

/// Keeps the largest piece of every plate: the other ones join the plates around
/// them. Only the map counts: its ghost cells then follow it.
fn keep_one_piece(graph: &mut MapGraph) {
    let regions = &mut graph.regions;
    let mut largest = vec![vec![]; graph.plates.len()];
    let mut seen = vec![false; regions.len()];
    for start in 0..regions.len() {
        if regions[start].in_map && !seen[start] {
            let piece = piece_around(regions, start, &mut seen);
            let largest = &mut largest[regions[start].plate];
            if piece.len() > largest.len() {
                *largest = piece;
            }
        }
    }

    // The kept pieces grow over everything else, cell by cell.
    let mut queue = VecDeque::from(largest.concat());
    let mut settled = vec![false; regions.len()];
    queue.iter().for_each(|&i| settled[i] = true);
    while let Some(i) = queue.pop_front() {
        for j in regions[i].neighbors.clone() {
            // A plate must not reach another part of the map through its ghosts.
            let leaves_ghosts = regions[j].in_map && !regions[i].in_map;
            if !settled[j] && !leaves_ghosts {
                settled[j] = true;
                regions[j].plate = regions[i].plate;
                queue.push_back(j);
            }
        }
    }
}

/// Ids of the cells of the map linked to `start: usize` within its plate, all
/// flagged as `seen`.
fn piece_around(regions: &[Region], start: usize, seen: &mut [bool]) -> Vec<usize> {
    let mut piece = vec![start];
    seen[start] = true;
    let mut next = 0;
    while let Some(&i) = piece.get(next) {
        next += 1;
        for &j in &regions[i].neighbors {
            if regions[j].in_map && regions[j].plate == regions[i].plate && !seen[j] {
                seen[j] = true;
                piece.push(j);
            }
        }
    }
    piece
}

/// Makes a `share: f32` of the cells of the map continental: those with the best
/// score, away from the frame. A planet has no frame: its noise and the leaning of its
/// plates alone choose them.
fn assign_crust(graph: &mut MapGraph, noise: &FastNoise, shore_noise: &FastNoise, share: f32) {
    /// Leaning of the plates: a third is oceanic, a third mixed and a third continental.
    const LEANINGS: [f32; 3] = [-3., 0.05, 0.38];
    /// Weight of the distance to the center of the map.
    const EDGE_WEIGHT: f32 = 1.3;

    let on_planet = graph.shape() == MapShape::Planet;
    let score = |region: &Region| {
        let pos = region.site / MAP_HALF_EXTENT;
        let leaning = LEANINGS[region.plate % LEANINGS.len()];
        if on_planet {
            return noise.get_noise3d(pos.x, pos.y, pos.z) + leaning;
        }
        noise.get_noise(pos.x, pos.y) + leaning
            - EDGE_WEIGHT * remoteness(pos)
            - shore_penalty(pos, shore_noise)
    };
    let away_from_frame = |region: &Region| {
        let mut corners = region.corners.iter().map(|&c| graph.corners[c].pos);
        on_planet || corners.all(|pos| pos.amax() <= MAP_HALF_EXTENT - OCEAN_MARGIN)
    };
    let regions = graph.regions.iter().enumerate();
    let in_map = regions.filter(|(_, region)| region.in_map);
    let count = (in_map.clone().count() as f32 * share).round() as usize;
    let candidates = in_map.filter(|(_, region)| away_from_frame(region));
    let mut ranking: Vec<_> = candidates.map(|(i, region)| (score(region), i)).collect();
    ranking.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, i) in ranking.into_iter().take(count) {
        graph.regions[i].continental = true;
    }
}

/// How far from the center of the map a position in `[-1, 1]` is: 0 around it, 1
/// by the frame.
fn remoteness(pos: Vec3) -> f32 {
    const START: f32 = 0.5;
    const END: f32 = 0.95;
    let ratio = ((rounded_distance(pos) - START) / (END - START)).clamp(0., 1.);
    ratio * ratio * (3. - 2. * ratio)
}

/// Penalty of a position in `[-1, 1]` too close to the frame, at an irregular
/// distance: the continents would otherwise fill the map up to `OCEAN_MARGIN`, a
/// straight line. Not a strict limit, for the largest shares need this room.
fn shore_penalty(pos: Vec3, noise: &FastNoise) -> f32 {
    /// Mean width of the strip, beyond `OCEAN_MARGIN`, in map units.
    const WIDTH: f32 = 5.;
    /// Change of this width along the frame, in map units per unit of noise.
    const IRREGULARITY: f32 = 7.;
    /// Penalty per map unit.
    const SLOPE: f32 = 1.;

    let shore = OCEAN_MARGIN + WIDTH + IRREGULARITY * noise.get_noise(pos.x, pos.y);
    let distance_to_frame = MAP_HALF_EXTENT * (1. - rounded_distance(pos));
    SLOPE * (shore - distance_to_frame).max(0.)
}

/// Distance to the center of a position in `[-1, 1]`, equal on rounded squares:
/// plain squares would make the coasts follow the frame.
fn rounded_distance(pos: Vec3) -> f32 {
    (pos.x.abs().powi(3) + pos.y.abs().powi(3)).cbrt()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::map::{new_map, MapShape, ReliefSource, TESTED_SIZES};
    use crate::Boundary;
    use nalgebra_glm::Vec2;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Distance to the frame of the map under which there is no continent.
    const MARGIN: f32 = 3.;

    pub(crate) fn generate(settings: MapSettings) -> MapGraph {
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        new_map(boundary, settings).graph().clone()
    }

    /// Default settings at size 64, where a map is quick to generate.
    pub(crate) fn small(seed: u64) -> MapSettings {
        MapSettings {
            seed,
            size: 64,
            ..MapSettings::default()
        }
    }

    /// Default settings of a planet at size 64.
    pub(crate) fn planet(seed: u64) -> MapSettings {
        MapSettings {
            shape: MapShape::Planet,
            ..small(seed)
        }
    }

    /// Settings a planet is generated from when the app starts, at a given size: see
    /// `State::default` in the main crate.
    pub(crate) fn app_planet(seed: u64, size: u32) -> MapSettings {
        MapSettings {
            size,
            relief: ReliefSource::Tectonic,
            erosion: 1.,
            volcano_share: 0.5,
            hotspot_count: 3,
            wind: 0.7,
            ..planet(seed)
        }
    }

    /// Generates every map and applies `check` to it, on as many threads as the
    /// machine has. The results are in the order of `settings`.
    pub(crate) fn check_all<T: Send>(
        settings: &[MapSettings],
        check: impl Fn(&MapSettings, &MapGraph) -> T + Sync,
    ) -> Vec<T> {
        let next = AtomicUsize::new(0);
        let work = || {
            let mut results = vec![];
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(settings) = settings.get(i) else {
                    return results;
                };
                results.push((i, check(settings, &generate(*settings))));
            }
        };
        let threads = std::thread::available_parallelism().map_or(4, usize::from);
        let mut results: Vec<_> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
            let results = workers.into_iter().flat_map(|w| w.join().unwrap());
            results.collect()
        });
        results.sort_by_key(|&(i, _)| i);
        results.into_iter().map(|(_, result)| result).collect()
    }

    /// Number of regions reached from the first one of `plate` without leaving
    /// it, and total number of its regions, among those kept by `keep`.
    fn reached_and_total(
        graph: &MapGraph,
        plate: usize,
        keep: fn(&Region) -> bool,
    ) -> (usize, usize) {
        let inside = |i: usize| graph.regions[i].plate == plate && keep(&graph.regions[i]);
        let cells: Vec<_> = (0..graph.regions.len()).filter(|&i| inside(i)).collect();
        let mut seen = vec![false; graph.regions.len()];
        let mut stack: Vec<_> = cells.first().copied().into_iter().collect();
        let mut reached = 0;
        while let Some(i) = stack.pop() {
            if std::mem::replace(&mut seen[i], true) {
                continue;
            }
            reached += 1;
            let next = graph.regions[i].neighbors.iter().copied();
            stack.extend(next.filter(|&j| inside(j) && !seen[j]));
        }
        (reached, cells.len())
    }

    #[test]
    fn plates_are_in_one_piece() {
        assert_eq!(MapSettings::default().plate_count, 12);
        assert_eq!(PLATE_COUNTS, 4..=24);
        let mut cases = vec![];
        for seed in 1..=20 {
            for plate_count in [4, 12, 24] {
                cases.push(MapSettings {
                    plate_count,
                    ..small(seed)
                });
            }
        }
        for size in [128, 192] {
            cases.extend((1..=3).map(|seed| MapSettings {
                size,
                plate_count: 24,
                ..small(seed)
            }));
        }
        // A few cells of this map are cut from their plate, and join its neighbors.
        cases.push(MapSettings {
            plate_count: 14,
            ..small(582)
        });
        check_all(&cases, |settings, graph| {
            let count = settings.plate_count;
            assert_eq!(graph.plates.len(), count, "{settings:?}");
            assert!(
                graph.regions.iter().all(|r| r.plate < count),
                "{settings:?}: a region has no plate"
            );
            for plate in 0..count {
                // On the map alone, as it is seen, then with its ghost cells.
                let (reached, total) = reached_and_total(graph, plate, |r| r.in_map);
                assert!(total > 0, "{settings:?}: plate {plate} has no cell");
                assert_eq!(reached, total, "{settings:?}: plate {plate} is split");
                let (reached, total) = reached_and_total(graph, plate, |_| true);
                assert_eq!(reached, total, "{settings:?}: plate {plate}, with ghosts");
            }
        });
    }

    #[test]
    fn plates_cover_the_planet() {
        let mut cases = vec![];
        for seed in 1..=20 {
            for plate_count in [4, 12, 24] {
                cases.push(MapSettings {
                    plate_count,
                    ..planet(seed)
                });
            }
        }
        cases.extend((1..=3).map(|seed| MapSettings {
            size: 128,
            plate_count: 24,
            ..planet(seed)
        }));
        check_all(&cases, |settings, graph| {
            let count = settings.plate_count;
            assert_eq!(graph.plates.len(), count, "{settings:?}");
            assert!(
                graph.regions.iter().all(|r| r.in_map && r.plate < count),
                "{settings:?}: a region has no plate"
            );
            let mean = graph.regions.len() as f32 / count as f32;
            for plate in 0..count {
                let (reached, total) = reached_and_total(graph, plate, |_| true);
                assert_eq!(reached, total, "{settings:?}: plate {plate} is split");
                // As on a flat map: neither a crumb nor half a world.
                let size = total as f32 / mean;
                assert!(
                    (0.25..=2.5).contains(&size),
                    "{settings:?}: plate {plate} is {size} times the mean size"
                );
            }
            // The continents fill their share of a planet without any frame to keep away from.
            let continental = graph.regions.iter().filter(|r| r.continental).count();
            let share = continental as f32 / graph.regions.len() as f32;
            assert!(
                (share - settings.continent_share).abs() <= 0.01,
                "{settings:?}: {share} of continent"
            );
        });

        // As the app generates them: from 20 to 45 % of land out of the water.
        for size in [64, 128] {
            let cases: Vec<_> = (1..=20).map(|seed| app_planet(seed, size)).collect();
            let lands = check_all(&cases, |_, graph| {
                let land = graph.regions.iter().filter(|r| !r.water).count();
                land as f32 / graph.regions.len() as f32
            });
            let (low, high) = lands
                .iter()
                .fold((f32::MAX, f32::MIN), |(low, high), &land| {
                    (low.min(land), high.max(land))
                });
            let mean = lands.iter().sum::<f32>() / lands.len() as f32;
            println!("size {size}: land from {low:.3} to {high:.3}, {mean:.3} on average");
            for (seed, land) in (1..).zip(lands) {
                assert!(
                    (0.2..=0.45).contains(&land),
                    "seed {seed}, size {size}: {land} of land"
                );
            }
        }
    }

    #[test]
    fn the_crust_of_a_planet_is_read_in_space() {
        let mut graph = generate(planet(1));
        for region in &mut graph.regions {
            region.plate = 0;
            region.continental = false;
        }
        // A single plate: its noise alone tells the continents.
        let mut rng = StdRng::seed_from_u64(1);
        let [crust, shore] = [1.3, 3.5].map(|frequency| noise(&mut rng, frequency));
        assign_crust(&mut graph, &crust, &shore, 0.35);
        let continents = graph
            .regions
            .iter()
            .filter(|r| r.continental && r.site.z > 4.);
        let (mut mirrored, mut count) = (0, 0);
        for region in continents {
            let mirror = vec3(region.site.x, region.site.y, -region.site.z);
            let distance = |r: &&Region| (r.site - mirror).norm_squared();
            let south = graph.regions.iter();
            let south = south.min_by(|a, b| distance(a).total_cmp(&distance(b)));
            mirrored += usize::from(south.unwrap().continental);
            count += 1;
        }
        assert!(count > 100, "{count} cells of continent in the north");
        assert!(
            4 * mirrored < 3 * count,
            "{mirrored} of {count} mirrored in the south"
        );
    }

    #[test]
    fn plate_sizes_are_bounded() {
        let mut cases = vec![];
        for plate_count in [4, 12, 24] {
            for (size, seeds) in [(64, 1..=40), (128, 1..=4), (192, 1..=4)] {
                cases.extend(seeds.map(|seed| MapSettings {
                    size,
                    plate_count,
                    ..small(seed)
                }));
            }
        }
        // A stronger deformation cut plates of the first two maps in two. Without a
        // maximum, a plate of the last one is 4 times the mean size.
        cases.extend(
            [(116, 15), (881, 24), (36, 19)].map(|(seed, plate_count)| MapSettings {
                plate_count,
                ..small(seed)
            }),
        );
        let largest = check_all(&cases, |settings, graph| {
            let mut sizes = vec![0.; settings.plate_count];
            let cells = graph.regions.iter().filter(|r| r.in_map);
            cells.for_each(|r| sizes[r.plate] += 1.);
            let mean = sizes.iter().sum::<f32>() / sizes.len() as f32;
            let ratios = sizes.iter().map(|size| size / mean);
            for (plate, ratio) in ratios.clone().enumerate() {
                assert!(
                    (0.25..=2.5).contains(&ratio),
                    "{settings:?}: plate {plate} is {ratio} times the mean size"
                );
            }
            ratios.fold(0., f32::max)
        });
        // They still differ: real plates are not regular tiles.
        let mean = largest.iter().sum::<f32>() / largest.len() as f32;
        assert!(
            mean > 1.4,
            "the largest plates are only {mean} times the mean"
        );
    }

    /// Area of a set of points over that of their convex hull, each point standing
    /// for an area of `cell_area: f32`.
    fn hull_filling(mut points: Vec<Vec2>, cell_area: f32) -> f32 {
        let filled = points.len() as f32 * cell_area;
        points.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
        let half = |points: Vec<Vec2>| {
            let mut hull: Vec<Vec2> = vec![];
            for point in points {
                while let [.., a, b] = hull[..] {
                    if (b - a).perp(&(point - b)) > 0. {
                        break;
                    }
                    hull.pop();
                }
                hull.push(point);
            }
            hull.pop();
            hull
        };
        let mut hull = half(points.clone());
        points.reverse();
        hull.extend(half(points));
        let next = hull.iter().cycle().skip(1);
        let area = hull.iter().zip(next).map(|(a, b)| a.perp(b)).sum::<f32>() / 2.;
        filled / area
    }

    #[test]
    fn hull_filling_drops_with_a_hollow() {
        let grid = |keep: fn(i32, i32) -> bool| {
            let cells = (0..400).map(|i| (i % 20, i / 20));
            let kept = cells.filter(|&(x, y)| keep(x, y));
            hull_filling(
                kept.map(|(x, y)| Vec2::new(x as f32, y as f32)).collect(),
                1.,
            )
        };
        assert!((grid(|_, _| true) - 400. / 361.).abs() < 1e-3);
        // A U whose hollow is half as wide.
        assert!((grid(|x, y| y < 5 || !(5..15).contains(&x)) - 250. / 361.).abs() < 1e-3);
    }

    #[test]
    fn plates_have_regular_shapes() {
        /// Half the smallest width of a plate, in map units.
        const HALF_NECK: f32 = 1.5;

        let mut cases = vec![];
        for plate_count in [4, 12, 24] {
            cases.extend((1..=40).chain([4000]).map(|seed| MapSettings {
                plate_count,
                ..small(seed)
            }));
        }
        check_all(&cases, |settings, graph| {
            let regions = &graph.regions;
            let cells: Vec<_> = (0..regions.len()).filter(|&i| regions[i].in_map).collect();
            let cell_area = 64. * 64. / cells.len() as f32;
            let on_border = |i: usize| {
                let mut neighbors = regions[i].neighbors.iter().map(|&j| &regions[j]);
                neighbors.any(|r| r.in_map && r.plate != regions[i].plate)
            };
            let border: Vec<_> = cells.iter().copied().filter(|&i| on_border(i)).collect();
            // Cells that no other plate comes close to.
            let mut eroded = graph.clone();
            for &i in &cells {
                let mut others = border.iter().map(|&j| &regions[j]);
                eroded.regions[i].in_map = !others.any(|other| {
                    other.plate != regions[i].plate
                        && (other.site - regions[i].site).norm() < HALF_NECK
                });
            }
            for plate in 0..settings.plate_count {
                let own = cells.iter().map(|&i| &regions[i]);
                let own: Vec<_> = own
                    .filter(|r| r.plate == plate)
                    .map(|r| r.site.xy())
                    .collect();
                let filling = hull_filling(own.clone(), cell_area);
                assert!(
                    filling >= 0.75,
                    "{settings:?}: plate {plate} fills {filling} of its hull"
                );
                // A neck would leave two pieces, the smaller one being more than crumbs.
                let mut seen = vec![false; regions.len()];
                let starts = cells.iter().filter(|&&i| eroded.regions[i].in_map);
                let mut pieces = vec![];
                for &start in starts.filter(|&&i| regions[i].plate == plate) {
                    if !seen[start] {
                        pieces.push(piece_around(&eroded.regions, start, &mut seen).len());
                    }
                }
                let large = pieces
                    .iter()
                    .filter(|&&n| n as f32 > 0.03 * own.len() as f32);
                assert_eq!(
                    large.count(),
                    1,
                    "{settings:?}: plate {plate} has a neck, {pieces:?}"
                );
            }
        });
    }

    #[test]
    fn continents_fill_their_share() {
        assert_eq!(MapSettings::default().continent_share, 0.35);
        let mut cases: Vec<_> = (1..=20).map(small).collect();
        for seed in 1..=3 {
            for continent_share in [*CONTINENT_SHARES.start(), *CONTINENT_SHARES.end()] {
                cases.push(MapSettings {
                    continent_share,
                    ..small(seed)
                });
            }
            cases.extend([128, 192].map(|size| MapSettings {
                size,
                ..small(seed)
            }));
        }
        check_all(&cases, |settings, graph| {
            let cells = graph.regions.iter().filter(|r| r.in_map);
            let continental = cells.clone().filter(|r| r.continental).count();
            let share = continental as f32 / cells.count() as f32;
            assert!(
                (share - settings.continent_share).abs() <= 0.01,
                "{settings:?}: {share} of continent"
            );
            // The whole cell stays away from the frame, not only its site.
            for region in graph.regions.iter().filter(|r| r.continental) {
                assert!(region.in_map, "{settings:?}: continental ghost {region:?}");
                let mut corners = region.corners.iter().map(|&c| graph.corners[c].pos);
                assert!(
                    corners.all(|pos| pos.amax() <= 32. - MARGIN),
                    "{settings:?}: continent by the frame at {:?}",
                    region.site
                );
            }
        });
    }

    /// Length of the longest coast running parallel to the frame, in map units: seen
    /// from a side of the map, it stays as far from it, give or take half a unit.
    fn longest_straight_coast(graph: &MapGraph) -> usize {
        const SIDE: usize = 64;
        /// Beyond, a straight coast owes nothing to the frame.
        const MAX_DEPTH: f32 = 12.;

        let land = graph.regions.iter().filter(|r| r.continental);
        let land: Vec<_> = land.map(|r| r.site.xy() + Vec2::repeat(32.)).collect();
        let swapped = land.iter().map(|p| Vec2::new(p.y, p.x)).collect();
        let mut longest = 0;
        for land in [land, swapped] {
            for from_far_side in [false, true] {
                // Distance from the side to the nearest land, for each unit along it.
                let mut depths = [f32::MAX; SIDE];
                for site in &land {
                    let depth = if from_far_side { 64. - site.y } else { site.y };
                    let nearest = &mut depths[site.x as usize];
                    *nearest = nearest.min(depth);
                }
                for start in 0..SIDE {
                    let (mut min, mut max) = (f32::MAX, f32::MIN);
                    let straight = depths[start..].iter().take_while(|&&depth| {
                        (min, max) = (min.min(depth), max.max(depth));
                        max <= MAX_DEPTH && max - min <= 1.
                    });
                    longest = longest.max(straight.count());
                }
            }
        }
        longest
    }

    #[test]
    fn coasts_do_not_follow_the_frame() {
        let mut cases = vec![];
        let largest = *CONTINENT_SHARES.end();
        for (plate_count, continent_share) in [(4, 0.35), (12, 0.35), (24, 0.35), (12, largest)] {
            cases.extend(
                (1..=40)
                    .chain([99, 101, 161, 4000])
                    .map(|seed| MapSettings {
                        plate_count,
                        continent_share,
                        ..small(seed)
                    }),
            );
        }
        let coasts = check_all(&cases, |_, graph| longest_straight_coast(graph));
        // A quarter of the side of the map.
        let straight = cases.iter().zip(&coasts).filter(|(_, &coast)| coast > 16);
        let straight: Vec<_> = straight
            .map(|(s, coast)| (s.seed, s.plate_count, s.continent_share, coast))
            .collect();
        assert!(
            straight.is_empty(),
            "(seed, plates, continent, length): {straight:?}"
        );
    }

    #[test]
    fn continents_are_not_riddled_with_holes() {
        let cases: Vec<_> = (1..=40).map(small).collect();
        let pieces = check_all(&cases, |_, graph| {
            // Pieces of one crust, whatever the plates.
            let mut regions = graph.regions.clone();
            regions
                .iter_mut()
                .for_each(|r| r.plate = usize::from(r.continental));
            let mut seen = vec![false; regions.len()];
            let mut pieces = 0;
            for start in 0..regions.len() {
                if regions[start].in_map && !seen[start] {
                    piece_around(&regions, start, &mut seen);
                    pieces += 1;
                }
            }
            pieces as f32
        });
        let mean = pieces.iter().sum::<f32>() / pieces.len() as f32;
        assert!(mean < 9., "{mean} continents, islands, oceans and lakes");
    }

    #[test]
    fn the_crust_belongs_to_the_cells_not_to_the_plates() {
        let cases: Vec<_> = (1..=20).map(small).collect();
        let shares = check_all(&cases, |_, graph| {
            // The oceanic frame would make any plate that touches it look mixed.
            let share = |plate| {
                let cells = graph.regions.iter().filter(|r| r.site.amax() < 27.);
                let cells = cells.filter(|r| r.plate == plate);
                let continental = cells.clone().filter(|r| r.continental).count();
                continental as f32 / cells.count().max(1) as f32
            };
            (0..graph.plates.len()).map(share).collect::<Vec<_>>()
        });
        let shares = shares.into_iter().flatten();
        let continental = shares.clone().filter(|&share| share > 0.8).count();
        let oceanic = shares.clone().filter(|&share| share == 0.).count();
        // A few cells of the other crust do not make a plate mixed.
        let mixed = shares.filter(|share| (0.2..=0.8).contains(share)).count();
        // Out of 240 plates, of which 80 lean each way. If whole plates were
        // continental, only the last one to fill the share could be mixed: 20.
        assert!(oceanic >= 60, "{oceanic} plates without continent");
        assert!(mixed >= 40, "{mixed} mixed plates");
        assert!(continental >= 10, "{continental} continental plates");
    }

    #[test]
    fn a_plate_does_not_cross_the_ghosts_to_the_other_side_of_the_map() {
        let region = |plate, in_map, neighbors: &[usize]| Region {
            plate,
            in_map,
            neighbors: neighbors.to_vec(),
            ..Region::default()
        };
        // A row of cells, whose ends are linked by the ghost 7: plate 0 is on both
        // sides of plate 1, and its smaller piece is 5 and 6.
        let mut graph = MapGraph {
            regions: vec![
                region(0, true, &[1, 7]),
                region(0, true, &[0, 2]),
                region(0, true, &[1, 3]),
                region(1, true, &[2, 4]),
                region(1, true, &[3, 5]),
                region(0, true, &[4, 6]),
                region(0, true, &[5, 7]),
                region(1, false, &[0, 6]),
            ],
            plates: vec![Plate::default(); 2],
            ..MapGraph::default()
        };
        keep_one_piece(&mut graph);
        let plates: Vec<_> = graph.regions.iter().map(|r| r.plate).collect();
        assert_eq!(plates, [0, 0, 0, 1, 1, 1, 1, 0]);
    }

    #[test]
    fn the_centers_stay_apart_on_the_deformed_map() {
        for seed in 1..=20 {
            let mut rng = StdRng::seed_from_u64(seed);
            let warp = Warp::new(&mut rng);
            let plates = draw_plates(*PLATE_COUNTS.end(), &warp, &mut rng);
            let centers: Vec<_> = plates.iter().map(|p| warp.apply(p.center)).collect();
            for (i, a) in centers.iter().enumerate() {
                assert!(plates[i].center.amax() <= 32., "seed {seed}: {a:?}");
                // More than the diagonal of a cell at the smallest size, deformed.
                assert!(centers[..i].iter().all(|b| (a - b).norm() >= 4.));
            }
        }
    }

    /// Plate and crust of a region.
    type Cell = (usize, bool);

    /// Shares of the cells with the same plate, then with the same crust.
    fn agreement(a: &[Cell], b: &[Cell]) -> (f32, f32) {
        assert_eq!(a.len(), b.len());
        let share = |same: usize| same as f32 / a.len() as f32;
        let pairs = a.iter().zip(b);
        let plates = pairs.clone().filter(|(a, b)| a.0 == b.0).count();
        (
            share(plates),
            share(pairs.filter(|(a, b)| a.1 == b.1).count()),
        )
    }

    /// What the plates of a graph are: plate and crust of every region, movements.
    fn plates_of(graph: &MapGraph) -> (Vec<Cell>, &[Plate]) {
        let regions = graph.regions.iter().map(|r| (r.plate, r.continental));
        (regions.collect(), &graph.plates)
    }

    #[test]
    fn same_seed_gives_same_plates() {
        let [graph, again, other] = [42, 42, 43].map(|seed| generate(small(seed)));
        assert!(plates_of(&graph) == plates_of(&again));
        let ((regions, plates), (other_regions, other_plates)) =
            (plates_of(&graph), plates_of(&other));
        let (plate, crust) = agreement(&regions, &other_regions);
        assert!(plate < 0.5, "same plates: {plate}");
        assert!(crust < 0.95, "same crust: {crust}");
        for (a, b) in plates.iter().zip(other_plates) {
            assert!(a.center != b.center && a.velocity != b.velocity && a.rotation != b.rotation);
        }
    }

    #[test]
    fn the_past_only_changes_the_movements() {
        let plates = generate(small(1)).plates;
        let past = past_plates(&plates, 1, 4);
        assert_eq!(past.len(), 4);
        for (i, epoch) in past.iter().enumerate() {
            for later in past[i + 1..].iter().chain([&plates]) {
                assert_eq!(epoch.len(), plates.len());
                for (a, b) in epoch.iter().zip(later) {
                    assert_eq!((a.center, a.density), (b.center, b.density));
                    assert!(a.velocity != b.velocity && a.rotation != b.rotation);
                }
            }
        }
        // One more epoch is older than the others; another seed has another past.
        assert!(past_plates(&plates, 1, 3) == past[1..]);
        assert!(past_plates(&plates, 2, 4)[3] != past[3]);
    }

    #[test]
    fn every_plate_moves_its_own_way() {
        let mut turning = [0, 0];
        for seed in 1..=5 {
            let plates = generate(small(seed)).plates;
            assert_eq!(plates.len(), 12);
            for (i, a) in plates.iter().enumerate() {
                let speed = a.velocity.norm();
                assert!(
                    (0.1..=1.0001).contains(&speed),
                    "seed {seed}: speed {speed}"
                );
                // Turning never outruns the translation by far: 0.05 x 32 = 1.6.
                assert!(a.rotation.abs() <= 0.05, "seed {seed}: {a:?}");
                turning[usize::from(a.rotation > 0.)] += 1;
                for b in &plates[..i] {
                    assert!(a.velocity != b.velocity && a.rotation != b.rotation);
                }
            }
            // They do not all drift the same way.
            for axis in 0..2 {
                assert!(plates.iter().any(|p| p.velocity[axis] > 0.));
                assert!(plates.iter().any(|p| p.velocity[axis] < 0.));
            }
        }
        assert!(turning.iter().all(|&n| n >= 10), "{turning:?}");
    }

    #[test]
    fn plates_look_alike_at_every_size() {
        let cases: Vec<_> = (1..=3)
            .flat_map(|seed| {
                TESTED_SIZES.map(|size| MapSettings {
                    size,
                    ..small(seed)
                })
            })
            .collect();
        // Plate and crust under a grid of points, one every 2 units.
        let samples = check_all(&cases, |_, graph| {
            let at = |i: i32| i as f32 * 2. - 31.;
            let points = (0..32 * 32).map(|i| vec3(at(i % 32), at(i / 32), 0.));
            let nearest = |point: Vec3| {
                let near = |r: &&Region| (r.site - point).amax() < 2.;
                let distance = |r: &&Region| (r.site - point).norm_squared();
                let near = graph.regions.iter().filter(near);
                let region = near.min_by(|a, b| distance(a).total_cmp(&distance(b)));
                region.map(|r| (r.plate, r.continental)).unwrap()
            };
            points.map(nearest).collect::<Vec<_>>()
        });
        for (seed, samples) in (1..).zip(samples.chunks(TESTED_SIZES.len())) {
            let (small, larger) = samples.split_first().unwrap();
            let plates: std::collections::HashSet<_> = small.iter().map(|s| s.0).collect();
            assert!(
                plates.len() > 8,
                "seed {seed}: {} plates seen",
                plates.len()
            );
            assert!(small.iter().any(|s| s.1), "seed {seed}: no continent");
            for larger in larger {
                let (plate, crust) = agreement(small, larger);
                assert!(plate > 0.9, "seed {seed}: same plate on {plate}");
                assert!(crust > 0.9, "seed {seed}: same crust on {crust}");
            }
        }
    }
}
