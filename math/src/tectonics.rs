//! Relief of the plates: growth of their crust over the epochs, then elevation.

use std::{collections::BTreeMap, iter, ops::RangeInclusive, sync::Mutex, thread};

use bracket_noise::prelude::FastNoise;
use nalgebra_glm::{vec3, Vec3};
use rand::{rngs::StdRng, RngExt, SeedableRng};

use crate::boundaries::{
    boundaries_between,
    BoundaryKind::{self, *},
    PlateBoundary,
};
use crate::graph::{MapGraph, Region};
use crate::map::{average_elevation, fractal_noise, MapSettings, MapShape, MAP_HALF_EXTENT};
use crate::plates::past_plates;

/// Numbers of iterations offered to the user, see `MapSettings::iterations`.
pub const ITERATIONS: RangeInclusive<u32> = 0..=160;

/// Numbers of epochs offered to the user, see `MapSettings::epochs`.
pub const EPOCHS: RangeInclusive<u32> = 1..=5;

/// Derives the seed of the relief from that of the map.
const SEED_MASK: u64 = 0x0E1E_7A7E;

/// Normal thickness of the crust of the continents, in km.
const CONTINENT_THICKNESS: f32 = 35.;

/// Normal thickness of the crust of the oceans, in km.
const OCEAN_THICKNESS: f32 = 7.;

/// Thickness no crust ever exceeds, in km.
const MAX_THICKNESS: f32 = 70.;

/// Share of the thickness above the normal one that each iteration wears away.
const WEAR: f32 = 0.02;

/// Boundary of every region during an epoch.
type Boundaries = Vec<Option<PlateBoundary>>;

/// Sets the elevation of every corner and region of a `MapGraph` whose boundaries are
/// assigned, the sea lying at 0.5. These are the boundaries of the last epoch: they
/// alone leave ridges and trenches, while the crust remembers all of them.
///
/// Returns the height of every corner above that sea, in km: a `Vec<f32>` free from the
/// bounds of the elevations.
pub(crate) fn assign_tectonic_elevation(graph: &mut MapGraph, settings: &MapSettings) -> Vec<f32> {
    let noise = ReliefNoise::on(graph.shape(), settings.seed);
    let history = history(graph, settings);
    let thicknesses = crust_thicknesses(graph, &history, settings.iterations, &noise, WEAR);
    let present = history.last().map_or(&[][..], Vec::as_slice);
    let heights = near_fronts(graph, present, |id, region, fronts| {
        region_height(region, thicknesses[id], fronts, &noise)
    });
    let heights = graph.corners.iter_mut().map(|corner| {
        let height = corner.touches.iter().map(|&id| heights[id]).sum::<f32>() / 3.;
        corner.elevation = to_elevation(height);
        height
    });
    let heights = heights.collect();
    average_elevation(graph);
    heights
}

/// Heights of the elevations 1 and 0, in km.
const SUMMIT: f32 = 6.5;
const ABYSS: f32 = -12.;

/// Elevation, in `[0, 1]`, of a `height: f32` above the sea, in km.
pub(crate) fn to_elevation(height: f32) -> f32 {
    let ratio = height / if height > 0. { SUMMIT } else { -ABYSS };
    (0.5 + ratio / 2.).clamp(0., 1.)
}

/// Height above the sea, in km, of an `elevation: f32`: the inverse of `to_elevation`.
pub(crate) fn to_height(elevation: f32) -> f32 {
    let ratio = 2. * elevation - 1.;
    ratio * if ratio > 0. { SUMMIT } else { -ABYSS }
}

/// Boundaries of every epoch, the last one being that of the regions.
fn history(graph: &MapGraph, settings: &MapSettings) -> Vec<Boundaries> {
    let past = past_plates(&graph.plates, settings.seed, settings.epochs as usize - 1);
    let past = past.iter().map(|plates| boundaries_between(graph, plates));
    let present = graph.regions.iter().map(|region| region.boundary).collect();
    past.chain([present]).collect()
}

/// Thickness of the crust of every region, in km, at the end of a `history` whose epochs
/// share the `iterations: u32`. `wear: f32` is `WEAR`, except in the tests.
fn crust_thicknesses(
    graph: &MapGraph,
    history: &[Boundaries],
    iterations: u32,
    noise: &ReliefNoise,
    wear: f32,
) -> Vec<f32> {
    let normal: Vec<_> = graph.regions.iter().map(normal_thickness).collect();
    let mut thicknesses = normal.clone();
    let shares = epoch_iterations(iterations, history.len() as u32);
    for (boundaries, iterations) in history.iter().zip(shares) {
        // Sediments fill the old rifts: a range may now rise there.
        for (thickness, normal) in thicknesses.iter_mut().zip(&normal) {
            *thickness = thickness.max(*normal);
        }
        let growths = near_fronts(graph, boundaries, |_, region, fronts| {
            region_growth(region, fronts, noise)
        });
        for _ in 0..iterations {
            grow(graph, &mut thicknesses, &normal, &growths, wear);
        }
    }
    thicknesses
}

/// Thickness of a crust that no boundary ever changed, in km.
fn normal_thickness(region: &Region) -> f32 {
    if region.continental {
        CONTINENT_THICKNESS
    } else {
        OCEAN_THICKNESS
    }
}

/// Iterations of every epoch, the oldest first: as many for each, give or take one,
/// and never fewer for the last one.
fn epoch_iterations(iterations: u32, epochs: u32) -> impl Iterator<Item = u32> {
    (0..epochs).map(move |i| iterations * (i + 1) / epochs - iterations * i / epochs)
}

/// One iteration: every crust thickens or thins by its growth, in km, the `wear: f32`
/// lowers what stands above the `normal: &[f32]` thickness, then what exceeds the cap spreads.
fn grow(graph: &MapGraph, thicknesses: &mut [f32], normal: &[f32], growths: &[f32], wear: f32) {
    /// Thickness of the continents that a rift tends to, in km.
    const MIN_THICKNESS: f32 = 18.;

    for ((thickness, normal), growth) in thicknesses.iter_mut().zip(normal).zip(growths) {
        let grown = if *growth < 0. {
            let left = (*thickness - MIN_THICKNESS) / (CONTINENT_THICKNESS - MIN_THICKNESS);
            // An old range collapses in a rift: each km above the normal adds to the thinning.
            let collapse = (*thickness - normal).max(0.);
            (*thickness + growth * (left + collapse)).max(MIN_THICKNESS)
        } else {
            *thickness + growth
        };
        *thickness = grown - wear * (grown - normal).max(0.);
    }
    while spread_excess(graph, thicknesses) {}
}

/// Hands what the continents have over the cap to the nearest continental cells with
/// room left, through the full ones. Returns `true` when these may now exceed it too.
/// Lost where the whole continent is full, and on the arcs, whose lava ends in the sea.
fn spread_excess(graph: &MapGraph, thicknesses: &mut [f32]) -> bool {
    let is_full = |&id: &usize| thicknesses[id] >= MAX_THICKNESS;
    let full: Vec<_> = (0..thicknesses.len()).filter(is_full).collect();
    if full.iter().all(|&id| thicknesses[id] == MAX_THICKNESS) {
        return false;
    }
    let land = |id: usize| graph.regions[id].neighbors.iter().copied();
    let land = |id| land(id).filter(|&j| graph.regions[j].continental);
    // Steps to the nearest room, the cells being queued from the nearest to the farthest.
    let mut steps = vec![None; thicknesses.len()];
    let mut queue = vec![];
    for &id in full.iter().filter(|&&id| graph.regions[id].continental) {
        for j in land(id).filter(|&j| thicknesses[j] < MAX_THICKNESS) {
            if steps[j].replace(0).is_none() {
                queue.push(j);
            }
        }
    }
    let mut next = 0;
    while let Some(&id) = queue.get(next) {
        next += 1;
        for j in land(id).filter(|&j| thicknesses[j] >= MAX_THICKNESS) {
            if steps[j].is_none() {
                steps[j] = steps[id].map(|steps: u32| steps + 1);
                queue.push(j);
            }
        }
    }
    for &id in queue.iter().rev().filter(|&&id| steps[id] > Some(0)) {
        let closer = |&j: &usize| steps[j].is_some() && steps[j] < steps[id];
        let share = (thicknesses[id] - MAX_THICKNESS) / land(id).filter(closer).count() as f32;
        thicknesses[id] = MAX_THICKNESS;
        land(id)
            .filter(closer)
            .for_each(|j| thicknesses[j] += share);
    }
    for id in full {
        thicknesses[id] = MAX_THICKNESS;
    }
    true
}

/// Calls `compute` on the id of every region, the region and the fronts around it, and
/// returns the results in the order of the regions. Shared between the threads of the
/// machine: this is most of the time spent on the relief.
fn near_fronts(
    graph: &MapGraph,
    boundaries: &[Option<PlateBoundary>],
    compute: impl Fn(usize, &Region, &[Front]) -> f32 + Sync,
) -> Vec<f32> {
    /// Side of the squares whose regions look for the boundaries together, in map units.
    const TILE: f32 = 4.;
    /// Distance to the center of a tile, in map units, beyond which no boundary matters:
    /// reach of the widest profile, `SMOOTHING`, largest `BEND` and half a tile.
    const RANGE: f32 = 20.;
    /// The same on a planet, whose tiles and bends have one more axis.
    const PLANET_RANGE: f32 = 22.;

    let fronts: Vec<_> = fronts(graph, boundaries).collect();
    // Cubes on a planet: the tiles of a flat map all lie at the same height.
    let on_planet = graph.shape() == MapShape::Planet;
    let depth = |z: f32| on_planet.then(|| (z / TILE).floor() as i32);
    let range = if on_planet { PLANET_RANGE } else { RANGE };
    let mut tiles: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for (id, region) in graph.regions.iter().enumerate() {
        let [x, y] = [region.site.x, region.site.y].map(|v| (v / TILE).floor() as i32);
        let tile = (x, y, depth(region.site.z));
        tiles.entry(tile).or_default().push(id);
    }
    let compute_tile = |(&(x, y, z), ids): (&(i32, i32, Option<i32>), &Vec<usize>)| {
        let z = z.map_or(0., |z| z as f32 + 0.5);
        let center = TILE * vec3(x as f32 + 0.5, y as f32 + 0.5, z);
        let is_near = |front: &&Front| (front.middle - center).norm() < range;
        let nearby: Vec<_> = fronts.iter().filter(is_near).copied().collect();
        let result = |&id: &usize| (id, compute(id, &graph.regions[id], &nearby));
        ids.iter().map(result).collect::<Vec<_>>()
    };
    let threads = thread::available_parallelism().map_or(1, usize::from);
    // Each thread takes the next tile once done with its own: neither the tiles nor the cores
    // of a machine are alike.
    let tiles = Mutex::new(tiles.iter());
    let work = || {
        let next = || tiles.lock().unwrap().next();
        iter::from_fn(next)
            .flat_map(compute_tile)
            .collect::<Vec<_>>()
    };
    let mut results = vec![0.; graph.regions.len()];
    thread::scope(|scope| {
        let work = &work;
        let workers = (0..threads).map(|_| scope.spawn(work));
        let workers: Vec<_> = workers.collect();
        for (id, result) in workers.into_iter().flat_map(|w| w.join().unwrap()) {
            results[id] = result;
        }
    });
    results
}

/// An edge between two plates.
#[derive(Clone, Copy)]
struct Front {
    middle: Vec3,
    /// Id of the plate and boundary of each side.
    sides: [(usize, PlateBoundary); 2],
}

impl Front {
    /// Intensity of a `BoundaryKind` for the cells of a plate, null when they do not
    /// undergo it. Both sides of a collision, a rift or a ridge undergo the same: these
    /// kinds also reach the other plates nearby, rather than stopping at a cliff.
    fn intensity(&self, kind: BoundaryKind, plate: usize) -> f32 {
        let shared = matches!(kind, Collision | Rift | Ridge);
        let sides = self.sides.iter();
        let concerned = sides.filter(|(id, side)| side.kind == kind && (shared || *id == plate));
        concerned.map(|(_, side)| side.intensity).fold(0., f32::max)
    }
}

/// Distance from a `point: Vec3` of a plate to the nearest front where it undergoes a
/// `BoundaryKind`, in map units. Infinite without any.
fn distance_to(kind: BoundaryKind, point: Vec3, plate: usize, fronts: &[Front]) -> f32 {
    let concerned = fronts.iter();
    let concerned = concerned.filter(|front| front.intensity(kind, plate) > 0.);
    let squares = concerned.map(|front| (front.middle - point).norm_squared());
    squares.fold(f32::INFINITY, f32::min).sqrt()
}

/// Every edge between two plates of the map: an iterator of `Front`.
fn fronts<'a>(
    graph: &'a MapGraph,
    boundaries: &'a [Option<PlateBoundary>],
) -> impl Iterator<Item = Front> + 'a {
    graph.plate_edges().filter_map(|edge| {
        let [from, to] = edge.corners.map(|id| graph.corners[id].pos);
        let [first, second] = edge.regions.map(|id| &graph.regions[id]);
        let middle = (from + to) / 2.;
        let sides = [
            (first.plate, boundaries[edge.regions[0]]?),
            (second.plate, boundaries[edge.regions[1]]?),
        ];
        Some(Front { middle, sides })
    })
}

/// Shape of what a `BoundaryKind` does across a boundary: a bump, or a hollow.
struct Profile {
    kind: BoundaryKind,
    /// Distance from the boundary to the middle of the bump, in map units.
    offset: f32,
    /// Distance from there to where a third of its height is left, in map units.
    width: f32,
}

const COLLISION: Profile = Profile::new(Collision, 0., 2.8);
const CORDILLERA: Profile = Profile::new(Cordillera, 1.8, 1.6);
const ARC: Profile = Profile::new(Arc, 1.6, 0.8);
const RIFT: Profile = Profile::new(Rift, 0., 0.9);
const TRENCH: Profile = Profile::new(Trench, 0.5, 0.9);

impl Profile {
    const fn new(kind: BoundaryKind, offset: f32, width: f32) -> Self {
        Self {
            kind,
            offset,
            width,
        }
    }

    /// Strength at a `point: Vec3` of a plate, in the unit of the intensities. These are
    /// averaged over the boundaries around, whatever their kind: a few odd cells hardly
    /// count, and a range tapers off at its ends.
    fn strength(&self, point: Vec3, plate: usize, fronts: &[Front]) -> f32 {
        /// How much farther than the nearest edge the others count, in map units.
        const SMOOTHING: f32 = 5.5;

        let distance = distance_to(self.kind, point, plate, fronts);
        // Beyond, less than 1 % of the bump is left.
        if distance > self.offset + 2.5 * self.width {
            return 0.;
        }
        let (mut sum, mut total) = (0., 0.);
        for front in fronts {
            let ratio = (front.middle - point).norm() / (distance + SMOOTHING);
            let weight = (1. - ratio).max(0.);
            sum += weight * front.intensity(self.kind, plate);
            total += weight;
        }
        sum / total * (-((distance - self.offset) / self.width).powi(2)).exp()
    }
}

/// Irregularities of the relief, drawn from the seed.
struct ReliefNoise {
    terrain: FastNoise,
    growth: FastNoise,
    islands: FastNoise,
    bend: [FastNoise; 2],
    /// Bend along the third axis, on a planet only: a flat map stays in its plane.
    bend_height: Option<FastNoise>,
    shape: MapShape,
}

impl ReliefNoise {
    /// Irregularities of a flat map.
    #[cfg(test)]
    fn new(seed: u64) -> Self {
        Self::on(MapShape::Flat, seed)
    }

    /// Irregularities of a map of a given `MapShape`, read in space on a planet.
    fn on(shape: MapShape, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed ^ SEED_MASK);
        let mut noise = |frequency| {
            let mut noise = fractal_noise(rng.random());
            noise.set_frequency(frequency);
            noise
        };
        Self {
            terrain: noise(3.),
            growth: noise(4.),
            islands: noise(10.),
            bend: [noise(3.), noise(3.)],
            bend_height: (shape == MapShape::Planet).then(|| noise(3.)),
            shape,
        }
    }

    /// Move of the ranges at a `site: Vec3`, as a `Vec3` in map units.
    fn bend_at(&self, site: Vec3) -> Vec3 {
        /// Largest move along each axis, in map units.
        const BEND: f32 = 3.;

        let pos = site / MAP_HALF_EXTENT;
        let [x, y] = self.bend.each_ref().map(|n| self.read(n, pos));
        let z = self.bend_height.as_ref().map_or(0., |n| self.read(n, pos));
        let bend = BEND * vec3(x, y, z);
        match self.shape {
            MapShape::Flat => bend,
            // Along the surface: away from it, no boundary would be near any more.
            MapShape::Planet => {
                let up = site.normalize();
                bend - up * bend.dot(&up)
            }
        }
    }

    /// Reads one of its noises at a `pos: Vec3`, as a `f32`.
    fn read(&self, noise: &FastNoise, pos: Vec3) -> f32 {
        self.shape.noise(noise, pos)
    }
}

/// Thickness that an iteration adds to the crust of a region, in km. Negative in a rift.
fn region_growth(region: &Region, fronts: &[Front], noise: &ReliefNoise) -> f32 {
    /// Growths of a range and an arc at an intensity of 1, in km.
    const MOUNTAIN_GROWTH: f32 = 1.5;
    const ARC_GROWTH: f32 = 3.;
    /// Thickness lost in a rift at an intensity of 1 by a normal crust, in km.
    const RIFT_THINNING: f32 = 1.25;

    let site = region.site;
    let pos = site / MAP_HALF_EXTENT;
    if !region.continental {
        // The noise breaks the arcs into islands; none by the frame of the map.
        let islands = (0.9 + 4. * noise.read(&noise.islands, pos)).clamp(0., 1.6);
        let from_frame = match noise.shape {
            MapShape::Flat => ((MAP_HALF_EXTENT - site.amax()) / 4. - 0.5).clamp(0., 1.),
            MapShape::Planet => 1.,
        };
        return ARC_GROWTH * islands * from_frame * ARC.strength(site, region.plate, fronts);
    }
    let bend = noise.bend_at(site);
    // The boundaries are rather straight: the ranges would look like walls.
    let mountain = |profile: Profile| profile.strength(site + bend, region.plate, fronts);
    let variation = (0.8 + 1.2 * noise.read(&noise.growth, pos)).max(0.);
    // Bent less, to stay between the ridges at its ends.
    let rift = RIFT.strength(site + bend / 2., region.plate, fronts);
    // Where three plates meet, a rift stops before a collision rather than lower it.
    let to_collision = distance_to(Collision, site, region.plate, fronts);
    let rift = rift * (to_collision - 1.).clamp(0., 1.);
    MOUNTAIN_GROWTH * variation * (mountain(COLLISION) + mountain(CORDILLERA))
        - RIFT_THINNING * rift
}

/// Height of a region above the sea, in km: its crust floats, the thicker the higher.
/// The floor of the ocean also sinks away from the ridges, and trenches cut it.
fn region_height(region: &Region, thickness: f32, fronts: &[Front], noise: &ReliefNoise) -> f32 {
    /// Height of a continent of the normal thickness, in km.
    const PLAIN: f32 = 0.6;
    /// Height of the ridges, and depth lost far from them, in km.
    const RIDGE: f32 = -2.5;
    const SINKING: f32 = 3.3;
    /// Distance to a ridge at which the floor stops sinking, in map units.
    const OLD_FLOOR: f32 = 10.;
    /// Depth of the deepest trenches below the floor, in km, and lowest intensity they need.
    const TRENCH_DEPTH: f32 = 5.;
    const FULL_TRENCH: f32 = 0.5;

    let site = region.site;
    let pos = site / MAP_HALF_EXTENT;
    let terrain = noise.read(&noise.terrain, pos);
    let floating = buoyancy(thickness - normal_thickness(region));
    if region.continental {
        return PLAIN + floating + 1.1 * terrain;
    }
    let to_ridge = distance_to(Ridge, site, region.plate, fronts).min(OLD_FLOOR);
    let floor = RIDGE - SINKING * (to_ridge / OLD_FLOOR).sqrt();
    let trench = TRENCH.strength(site, region.plate, fronts) / FULL_TRENCH;
    floor + floating - TRENCH_DEPTH * trench.min(1.) + 0.6 * terrain
}

/// Height gained by a crust `extra: f32` km thicker than normal, in km.
fn buoyancy(extra: f32) -> f32 {
    0.15 * extra
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundaries::{assign_boundaries, tests::two_plates};
    use crate::graph::Region;
    use crate::map::{MapSettings, ReliefSource, TESTED_SIZES};
    use crate::plates::tests::{check_all, generate, planet, small};
    use crate::plates::Plate;

    fn tectonic(seed: u64) -> MapSettings {
        MapSettings {
            relief: ReliefSource::Tectonic,
            ..small(seed)
        }
    }

    /// Settings of a map whose boundaries are set by hand: it has no other past.
    fn one_epoch(seed: u64) -> MapSettings {
        MapSettings {
            epochs: 1,
            ..tectonic(seed)
        }
    }

    fn mean(values: impl Iterator<Item = f32>) -> f32 {
        let (sum, count) = values.fold((0., 0), |(sum, count), v| (sum + v, count + 1));
        assert!(count > 100, "{count} cells only");
        sum / count as f32
    }

    /// Nearest cell of its own plate with a boundary: its kind, and how far it is.
    fn nearest_boundary(graph: &MapGraph, region: &Region) -> Option<(BoundaryKind, f32)> {
        let plate = graph.regions.iter().filter(|r| r.plate == region.plate);
        let cells = plate.filter_map(|r| Some((r.boundary?.kind, (r.site - region.site).norm())));
        cells.min_by(|a, b| a.1.total_cmp(&b.1))
    }

    #[test]
    fn every_boundary_shapes_the_relief() {
        /// Distance to the boundaries, in map units, from which a cell is inside its plate.
        const INSIDE: f32 = 6.;
        /// Least gap between two mean elevations: about 0.7 km.
        const GAP: f32 = 0.05;

        let cases: Vec<_> = (1..=20).map(tectonic).collect();
        // Crust, nearest boundary and elevation of every cell of the map.
        let maps = check_all(&cases, |settings, graph| {
            let (mut cells, mut crashes) = (vec![], [0; 2]);
            for region in graph.regions.iter().filter(|r| r.in_map) {
                let Some((kind, distance)) = nearest_boundary(graph, region) else {
                    continue;
                };
                cells.push((region.continental, kind, distance, region.elevation));
                let boundary_kind = |r: &Region| r.boundary.map(|b| b.kind);
                let mut around = region.neighbors.iter().map(|&j| &graph.regions[j]);
                // Where three plates meet, a rift may open next to a collision.
                let near_rift = || {
                    let rifts = graph.regions.iter();
                    let mut rifts = rifts.filter(|r| boundary_kind(r) == Some(Rift));
                    rifts.any(|r| (r.site - region.site).norm() < 3.)
                };
                if boundary_kind(region) == Some(Collision) && around.all(|r| r.continental) {
                    crashes[0] += 1;
                    if region.elevation < 0.52 {
                        let case = format!("seed {}: {:?}", settings.seed, region.site);
                        assert!(near_rift(), "{case}: a trench along a collision");
                        crashes[1] += 1;
                    }
                }
            }
            (cells, crashes)
        });
        let [crashes, low] = [0, 1].map(|i| maps.iter().map(|map| map.1[i]).sum::<usize>());
        assert!(
            crashes > 500 && low * 100 < crashes,
            "{low} low cells of {crashes}"
        );
        let cells: Vec<_> = maps.into_iter().flat_map(|map| map.0).collect();
        let inside = |land| {
            let cells = cells.iter().filter(|c| c.0 == land && c.2 > INSIDE);
            mean(cells.map(|c| c.3))
        };
        let (continent, sea_floor) = (inside(true), inside(false));
        assert!(
            continent > 0.5 && sea_floor < 0.5 - 2. * GAP,
            "{continent}, {sea_floor}"
        );

        // Mean elevation of the cells of the same crust within `reach` of a kind.
        let along = |kind: BoundaryKind, reach: f32| {
            let land = matches!(kind, Collision | Cordillera | Rift);
            let near = cells
                .iter()
                .filter(|c| c.0 == land && c.1 == kind && c.2 <= reach);
            mean(near.map(|c| c.3))
        };
        // The ranges and the arcs stand a little away from the trench.
        let higher = [
            (Collision, 2., continent),
            (Cordillera, 3., continent),
            (Arc, 2.5, sea_floor),
            (Ridge, 0., sea_floor),
        ];
        for (kind, reach, reference) in higher {
            let elevation = along(kind, reach);
            assert!(
                elevation > reference + GAP,
                "{kind:?}: {elevation}, {reference} inside"
            );
        }
        for (kind, reference) in [(Rift, continent), (Trench, sea_floor)] {
            let elevation = along(kind, 0.);
            assert!(
                elevation < reference - GAP,
                "{kind:?}: {elevation}, {reference} inside"
            );
        }
    }

    #[test]
    fn tectonic_world_is_surrounded_by_ocean() {
        let cases: Vec<_> = (1..=20).map(tectonic).collect();
        let shares = check_all(&cases, |_, graph| {
            let share = |keep: &dyn Fn(&Region) -> bool, of: &dyn Fn(&Region) -> bool| {
                let cells: Vec<_> = graph.regions.iter().filter(|r| r.in_map && of(r)).collect();
                assert!(cells.len() > 200, "{} cells", cells.len());
                cells.iter().filter(|r| keep(r)).count() as f32 / cells.len() as f32
            };
            let on_border = |r: &Region| r.neighbors.iter().any(|&j| !graph.regions[j].in_map);
            (
                share(&|r| r.ocean, &on_border),
                share(&|r| !r.water, &|_| true),
            )
        });
        for (seed, (sea_border, land)) in (1..).zip(shares) {
            assert!(
                sea_border >= 0.98,
                "seed {seed}: {sea_border} of the border at sea"
            );
            assert!((0.2..=0.4).contains(&land), "seed {seed}: {land} of land");
        }
    }

    /// Continent on the left, ocean on the right, both going together at a speed of 1.
    fn coast(map: &MapGraph) -> MapGraph {
        let left = Plate {
            velocity: vec3(1., 0., 0.),
            ..Plate::default()
        };
        two_plates(
            map,
            vec3(1., 0., 0.),
            |plate, _| plate == 0,
            [left, Plate::default()],
        )
    }

    /// Mean elevation of the cells whose distance to the vertical axis is in `range`,
    /// negative on the left, away from the frame of the map.
    fn slice(graph: &MapGraph, range: std::ops::Range<f32>) -> f32 {
        let cells = graph.regions.iter();
        let cells = cells.filter(|r| r.site.y.abs() < 24. && range.contains(&r.site.x));
        let elevations: Vec<_> = cells.map(|r| r.elevation).collect();
        assert!(elevations.len() > 15, "{} cells", elevations.len());
        elevations.iter().sum::<f32>() / elevations.len() as f32
    }

    #[test]
    fn a_range_and_its_trench_lie_at_the_same_distance_at_every_size() {
        let slices = [-20.0..-12., -4.0..-1., 0.5..2.0, 6.0..12.];
        let sizes = TESTED_SIZES.map(|size| {
            // The noises even out over a few seeds.
            let mut means = [0.; 4];
            for seed in 1..=4 {
                let mut graph = coast(&generate(MapSettings {
                    size,
                    ..small(seed)
                }));
                assign_tectonic_elevation(&mut graph, &one_epoch(seed));
                for (mean, range) in means.iter_mut().zip(slices.clone()) {
                    *mean += slice(&graph, range) / 4.;
                }
            }
            let [plain, range, trench, floor] = means;
            assert!(range > plain + 0.15, "size {size}: {means:?}");
            assert!((0.5..0.6).contains(&plain), "size {size}: {means:?}");
            assert!(trench < floor - 0.05, "size {size}: {means:?}");
            assert!(floor < 0.3, "size {size}: {means:?}");
            means
        });
        for means in &sizes[1..] {
            for (mean, reference) in means.iter().zip(sizes[0]) {
                assert!((mean - reference).abs() < 0.06, "{sizes:?}");
            }
        }
    }

    /// A planet cut in two along the meridian where x is null: a continent on the side of
    /// the negative x, going over the ocean of the other side at a speed of 1.
    fn planet_coast(seed: u64, size: u32) -> MapGraph {
        let mut graph = generate(MapSettings {
            size,
            ..planet(seed)
        });
        for region in &mut graph.regions {
            region.plate = usize::from(region.site.x > 0.);
            region.continental = region.plate == 0;
        }
        for id in 0..graph.regions.len() {
            let region = &graph.regions[id];
            let mut around = region.neighbors.iter().map(|&j| &graph.regions[j]);
            let kind = [Cordillera, Trench][region.plate];
            graph.regions[id].boundary =
                around
                    .any(|other| other.plate != region.plate)
                    .then_some(PlateBoundary {
                        kind,
                        intensity: 1.,
                    });
        }
        graph
    }

    #[test]
    fn no_front_is_missed_on_a_planet() {
        /// Distance at which a front may still matter: that of the widest profile, bent.
        const REACH: f32 = 2.5 * COLLISION.width + 5.5 + 5.2;

        for size in [64, 128] {
            let graph = generate(MapSettings { size, ..planet(1) });
            let boundaries: Vec<_> = graph.regions.iter().map(|r| r.boundary).collect();
            let all: Vec<_> = fronts(&graph, &boundaries).collect();
            assert!(all.len() > 300, "{} fronts", all.len());
            let within = |region: &Region, fronts: &[Front]| {
                let near = |front: &&Front| (front.middle - region.site).norm() < REACH;
                fronts.iter().filter(near).count() as f32
            };
            let found = near_fronts(&graph, &boundaries, |_, region, near| within(region, near));
            for (region, found) in graph.regions.iter().zip(found) {
                let expected = within(region, &all);
                assert_eq!(found, expected, "size {size}: fronts of {:?}", region.site);
            }
        }
    }

    #[test]
    fn the_ranges_of_a_planet_bend_along_its_surface() {
        let graph = generate(planet(1));
        let noise = ReliefNoise::on(MapShape::Planet, 1);
        let (mut longest, mut polewards) = (0f32, 0f32);
        for region in &graph.regions {
            let bend = noise.bend_at(region.site);
            // Any move towards the sky takes the ranges away from every boundary.
            let rising = bend.dot(&region.site.normalize());
            assert!(rising.abs() < 1e-4, "{rising} at {:?}", region.site);
            longest = longest.max(bend.norm());
            // By the equator, only the third noise bends towards the poles.
            if region.site.z.abs() < 0.5 {
                polewards = polewards.max(bend.z.abs());
            }
        }
        assert!(longest > 1., "nothing bends: {longest}");
        assert!(polewards > 0.5, "nothing bends to the poles: {polewards}");
    }

    #[test]
    fn ranges_and_trenches_follow_the_boundaries_of_a_planet() {
        let on_planet = |settings: MapSettings| MapSettings {
            shape: crate::map::MapShape::Planet,
            ..settings
        };
        // The noise is read in space: the relief of the north is not that of the south
        // seen in a mirror, as it is when the height of a place is left out.
        let mut quiet = generate(planet(1));
        for region in &mut quiet.regions {
            region.plate = 0;
            region.continental = true;
            region.boundary = None;
        }
        assign_tectonic_elevation(&mut quiet, &on_planet(one_epoch(1)));
        let north = quiet.regions.iter().filter(|r| r.site.z > 4.);
        let pairs: Vec<_> = north
            .map(|region| {
                let mirror = vec3(region.site.x, region.site.y, -region.site.z);
                let distance = |r: &&Region| (r.site - mirror).norm_squared();
                let south = quiet.regions.iter();
                let south = south.min_by(|a, b| distance(a).total_cmp(&distance(b)));
                (region.elevation, south.unwrap().elevation)
            })
            .collect();
        let count = pairs.len() as f32;
        assert!(count > 1000., "{count} cells in the north");
        let means = pairs.iter().fold((0., 0.), |m, p| (m.0 + p.0, m.1 + p.1));
        let means = (means.0 / count, means.1 / count);
        let moment = |of: fn((f32, f32)) -> f32| {
            let centered = pairs.iter().map(|p| of((p.0 - means.0, p.1 - means.1)));
            centered.sum::<f32>() / count
        };
        let (north, south) = (moment(|p| p.0 * p.0), moment(|p| p.1 * p.1));
        assert!(north.sqrt() > 0.005, "the plains are flat: {north}");
        let likeness = moment(|p| p.0 * p.1) / (north * south).sqrt();
        assert!(likeness < 0.5, "the south mirrors the north: {likeness}");

        // A range along the coast and a trench before it, as far from it at both sizes.
        let slices = [-14.0..-8., -4.0..-1., 0.5..2.0, 6.0..12.];
        let sizes = [64, 128].map(|size| {
            // The noises even out over a few seeds.
            let mut means = [0.; 4];
            for seed in 1..=4 {
                let mut graph = planet_coast(seed, size);
                assign_tectonic_elevation(&mut graph, &on_planet(one_epoch(seed)));
                for (mean, range) in means.iter_mut().zip(slices.clone()) {
                    let cells = graph.regions.iter().filter(|r| range.contains(&r.site.x));
                    let elevations: Vec<_> = cells.map(|r| r.elevation).collect();
                    assert!(elevations.len() > 100, "{} cells", elevations.len());
                    *mean += elevations.iter().sum::<f32>() / elevations.len() as f32 / 4.;
                }
            }
            println!("size {size}: plain, range, trench, floor {means:?}");
            let [plain, range, trench, floor] = means;
            assert!(range > plain + 0.15, "size {size}: {means:?}");
            assert!((0.5..0.6).contains(&plain), "size {size}: {means:?}");
            assert!(trench < floor - 0.05, "size {size}: {means:?}");
            assert!(floor < 0.3, "size {size}: {means:?}");
            means
        });
        for (mean, reference) in sizes[1].iter().zip(sizes[0]) {
            assert!((mean - reference).abs() < 0.06, "{sizes:?}");
        }

        // On the planets as they are generated: the same relief along the same boundaries
        // as on the flat maps, between the bounds of the elevations.
        const INSIDE: f32 = 6.;
        const GAP: f32 = 0.05;
        let cases: Vec<_> = (1..=20).map(|seed| on_planet(tectonic(seed))).collect();
        let maps = check_all(&cases, |settings, graph| {
            let seed = settings.seed;
            for corner in &graph.corners {
                let elevation = corner.elevation;
                assert!((0. ..=1.).contains(&elevation), "seed {seed}: {elevation}");
            }
            let mut cells = vec![];
            for region in &graph.regions {
                let elevation = region.elevation;
                assert!((0. ..=1.).contains(&elevation), "seed {seed}: {elevation}");
                if let Some((kind, distance)) = nearest_boundary(graph, region) {
                    cells.push((region.continental, kind, distance, elevation));
                }
            }
            cells
        });
        let cells: Vec<_> = maps.into_iter().flatten().collect();
        let inside = |land| {
            let cells = cells.iter().filter(|c| c.0 == land && c.2 > INSIDE);
            mean(cells.map(|c| c.3))
        };
        let (continent, sea_floor) = (inside(true), inside(false));
        assert!(
            continent > 0.5 && sea_floor < 0.5 - 2. * GAP,
            "{continent}, {sea_floor}"
        );
        let along = |kind: BoundaryKind, reach: f32| {
            let land = matches!(kind, Collision | Cordillera | Rift);
            let near = cells
                .iter()
                .filter(|c| c.0 == land && c.1 == kind && c.2 <= reach);
            mean(near.map(|c| c.3))
        };
        let (collision, cordillera) = (along(Collision, 2.), along(Cordillera, 3.));
        let trench = along(Trench, 0.);
        println!(
            "continent {continent}, collision {collision}, cordillera {cordillera}, \
             sea floor {sea_floor}, trench {trench}"
        );
        assert!(collision > continent + GAP, "{collision}, {continent}");
        assert!(cordillera > continent + GAP, "{cordillera}, {continent}");
        // The plates of a planet turn: away from their centers they meet more slowly than
        // those of a flat map (0.66 on average against 0.74), and their trenches are not as
        // deep (0.039 under the floor over these seeds, against 0.054 on the flat maps). The
        // coast above, set by hand at a speed of 1, keeps the whole gap.
        assert!(trench < sea_floor - 0.6 * GAP, "{trench}, {sea_floor}");
    }

    /// Elevation of the middle of a vertical boundary between two continents, where the
    /// cells within `half_length` of it undergo `odd` and the others `usual`.
    fn mixed_boundary(usual: BoundaryKind, odd: BoundaryKind, half_length: f32) -> f32 {
        let across = vec3(1., 0., 0.);
        let still = [Plate::default(); 2];
        let elevations = (1..=6).map(|seed| {
            let mut graph = two_plates(&generate(small(seed)), across, |_, _| true, still);
            for region in &mut graph.regions {
                if let Some(boundary) = &mut region.boundary {
                    let is_odd = region.site.y.abs() < half_length;
                    boundary.kind = if is_odd { odd } else { usual };
                    boundary.intensity = 1.;
                }
            }
            assign_tectonic_elevation(&mut graph, &one_epoch(seed));
            let middle = graph.regions.iter().filter(|r| r.site.norm() < 1.5);
            let elevations: Vec<_> = middle.map(|r| r.elevation).collect();
            elevations.iter().sum::<f32>() / elevations.len() as f32
        });
        elevations.sum::<f32>() / 6.
    }

    #[test]
    fn a_few_odd_cells_leave_neither_a_peak_nor_a_hole() {
        let plain = mixed_boundary(Transform, Transform, 0.);
        let range = mixed_boundary(Collision, Collision, 0.);
        let rift = mixed_boundary(Rift, Rift, 0.);
        assert!(
            range > plain + 0.2 && rift < plain - 0.05,
            "{rift}, {plain}, {range}"
        );
        // About two cells on each side.
        let peak = mixed_boundary(Transform, Collision, 1.);
        assert!(
            peak < plain + 0.5 * (range - plain),
            "{plain}, {peak}, {range}"
        );
        let hole = mixed_boundary(Collision, Rift, 1.);
        assert!(hole > plain, "{plain}, {hole}, {range}");
        // A longer stretch keeps its own relief.
        let long = mixed_boundary(Transform, Collision, 8.);
        assert!(
            long > plain + 0.8 * (range - plain),
            "{plain}, {long}, {range}"
        );
    }

    #[test]
    fn a_range_is_not_a_wall() {
        // Along a straight boundary, by strips of 4 units: distance from the boundary to
        // the highest cell, and its elevation.
        let still = [Plate::default(); 2];
        let mut crest = vec![];
        for seed in 1..=4 {
            let map = generate(small(seed));
            let mut graph = two_plates(&map, vec3(1., 0., 0.), |_, _| true, still);
            for region in &mut graph.regions {
                if let Some(boundary) = &mut region.boundary {
                    boundary.kind = Collision;
                    boundary.intensity = 0.7;
                }
            }
            assign_tectonic_elevation(&mut graph, &one_epoch(seed));
            for strip in -6..6 {
                let cells = graph.regions.iter();
                let cells = cells.filter(|r| (r.site.y / 4.).floor() as i32 == strip);
                let highest = cells.max_by(|a, b| a.elevation.total_cmp(&b.elevation));
                crest.push(highest.map(|r| (r.site.x, r.elevation)).unwrap());
            }
        }
        let deviation = |value: fn(&(f32, f32)) -> f32| {
            let mean = crest.iter().map(value).sum::<f32>() / crest.len() as f32;
            let squares = crest.iter().map(|c| (value(c) - mean).powi(2));
            (squares.sum::<f32>() / crest.len() as f32).sqrt()
        };
        let (aside, height) = (deviation(|c| c.0), deviation(|c| c.1));
        assert!(aside > 0.8, "the crest is straight: {aside}");
        assert!(height > 0.02, "the crest is flat: {height}");
        assert!(
            crest.iter().all(|c| c.1 > 0.6),
            "the range is broken: {crest:?}"
        );
    }

    #[test]
    fn the_plates_do_not_meet_at_cliffs() {
        // Cells of the same crust, where neither side sinks under the other.
        let cases: Vec<_> = (1..=20).map(tectonic).collect();
        let gaps = check_all(&cases, |_, graph| {
            let mut gaps = [vec![], vec![]];
            for region in graph.regions.iter().filter(|r| r.in_map) {
                for other in region.neighbors.iter().map(|&j| &graph.regions[j]) {
                    let sinks = [region, other].iter().any(|r| {
                        let kind = r.boundary.map(|b| b.kind);
                        matches!(kind, Some(Trench | Arc | Cordillera))
                    });
                    if other.in_map && other.continental == region.continental && !sinks {
                        let across = usize::from(other.plate != region.plate);
                        gaps[across].push((other.elevation - region.elevation).abs());
                    }
                }
            }
            gaps
        });
        let [inside, across] = [0, 1].map(|i| {
            let gaps = gaps.iter().flat_map(|gaps| gaps[i].iter().copied());
            (mean(gaps.clone()), gaps.fold(0., f32::max))
        });
        assert!(
            across.0 < 2. * inside.0,
            "mean: {across:?}, {inside:?} inside"
        );
        assert!(
            across.1 < 1.2 * inside.1,
            "largest: {across:?}, {inside:?} inside"
        );
    }

    #[test]
    fn the_ocean_surrounds_the_world_whatever_the_settings() {
        let mut cases = vec![];
        for seed in 1..=10 {
            for plate_count in [4, 24] {
                for continent_share in [0.1, 0.6] {
                    cases.push(MapSettings {
                        plate_count,
                        continent_share,
                        ..tectonic(seed)
                    });
                }
            }
        }
        cases.extend([128, 192].map(|size| MapSettings {
            size,
            ..tectonic(1)
        }));
        check_all(&cases, |settings, graph| {
            let border = graph
                .regions
                .iter()
                .filter(|r| r.in_map && r.neighbors.iter().any(|&j| !graph.regions[j].in_map));
            let (sea, land): (Vec<_>, Vec<_>) = border.partition(|r| r.ocean);
            assert!(
                sea.len() > 200 && land.is_empty(),
                "{settings:?}: {}",
                land.len()
            );
            let elevations = graph.corners.iter().map(|c| c.elevation);
            assert!(
                elevations.clone().all(|e| (0.0..=1.0).contains(&e)),
                "{settings:?}"
            );
        });
    }

    #[test]
    fn the_relief_depends_on_the_seed_only() {
        let relief = |seed| {
            let graph = generate(tectonic(seed));
            graph
                .corners
                .iter()
                .map(|c| c.elevation)
                .collect::<Vec<_>>()
        };
        assert!(relief(7) == relief(7));
        // On the same plates, another seed gives other irregularities.
        let mut graph = generate(one_epoch(7));
        let before = graph.clone();
        assign_tectonic_elevation(&mut graph, &one_epoch(8));
        assert!(graph != before);
    }

    /// Round continent of the given radius, in map units, cut in two by a vertical
    /// boundary, and its boundaries when both halves crash into each other, then slide.
    fn crash(map: &MapGraph, radius: f32) -> (MapGraph, [Boundaries; 2]) {
        let plate = |x, y| Plate {
            velocity: vec3(x, y, 0.),
            ..Plate::default()
        };
        let still = Plate::default();
        let across = vec3(1., 0., 0.);
        let land = |_, site: Vec3| site.norm() < radius;
        let graph = two_plates(map, across, land, [plate(1., 0.), still]);
        let boundaries = [plate(1., 0.), plate(0., 1.)]
            .map(|moving| boundaries_between(&graph, &[moving, still]));
        (graph, boundaries)
    }

    /// Sum of the thicknesses of the continents, or of the oceans.
    fn volume(graph: &MapGraph, thicknesses: &[f32], land: bool) -> f64 {
        let cells = graph.regions.iter().zip(thicknesses);
        let cells = cells.filter(|(region, _)| region.continental == land);
        cells.map(|(_, &thickness)| f64::from(thickness)).sum()
    }

    #[test]
    fn mountains_grow_up_to_the_cap() {
        let noise = ReliefNoise::new(1);
        let (graph, [crash, _]) = crash(&generate(small(1)), 14.);
        let history = [crash];
        let growths = near_fronts(&graph, &history[0], |_, region, fronts| {
            region_growth(region, fronts, &noise)
        });
        let added = volume(&graph, &growths, true);
        let after = |iterations| crust_thicknesses(&graph, &history, iterations, &noise, 0.);
        let start = after(0);
        let mut previous = start.clone();
        for iterations in (10..=160).step_by(10) {
            let thicknesses = after(iterations);
            let mut collisions = 0;
            for (id, region) in graph.regions.iter().enumerate() {
                let case = format!("{iterations} iterations, {:?}", region.site);
                let (thickness, before) = (thicknesses[id], previous[id]);
                assert!(thickness <= 70., "{case}: {thickness} km");
                if region.boundary.is_some_and(|b| b.kind == Collision) {
                    collisions += 1;
                    assert!(thickness >= before, "{case}: {before} to {thickness} km");
                    assert!(
                        thickness > start[id] || growths[id] == 0.,
                        "{case}: no growth"
                    );
                }
            }
            assert!(collisions > 40, "{collisions} cells");
            // Nothing is lost nor created: the continent has room for everything.
            let expected = volume(&graph, &start, true) + f64::from(iterations) * added;
            let volume = volume(&graph, &thicknesses, true);
            assert!(
                (volume / expected - 1.).abs() < 1e-4,
                "{iterations} iterations: {volume} km in place of {expected}"
            );
            previous = thicknesses;
        }
        let cells = graph.regions.iter().zip(&previous);
        let capped = cells.filter(|(r, &t)| r.continental && t > 69.99).count();
        assert!(capped > 100, "{capped} cells at the cap");
        // The sea only holds its own arcs: the continents did not overflow into it.
        for (id, region) in graph.regions.iter().enumerate() {
            if !region.continental {
                let expected = (start[id] + 160. * growths[id]).min(70.);
                assert!((previous[id] - expected).abs() < 0.01, "{:?}", region.site);
            }
        }
    }

    #[test]
    fn more_iterations_never_lower_a_collision_on_the_maps() {
        let cases: Vec<_> = (1..=20).map(one_epoch).collect();
        let collisions = check_all(&cases, |settings, graph| {
            let noise = ReliefNoise::new(settings.seed);
            let history = history(graph, settings);
            let ages = [0, 40, 80, 160]
                .map(|iterations| crust_thicknesses(graph, &history, iterations, &noise, 0.));
            let mut collisions = 0;
            for (id, region) in graph.regions.iter().enumerate() {
                let ages = ages.each_ref().map(|thicknesses| thicknesses[id]);
                let case = format!("seed {}, {:?}: {ages:?}", settings.seed, region.site);
                assert!(ages.iter().all(|&t| t <= 70.), "{case}");
                if region.boundary.is_some_and(|b| b.kind == Collision) {
                    collisions += 1;
                    assert!(ages.is_sorted(), "{case}");
                }
            }
            collisions
        });
        assert!(collisions.iter().sum::<usize>() > 500, "{collisions:?}");
    }

    #[test]
    fn a_full_continent_stops_growing() {
        let (graph, _) = crash(&generate(small(1)), 6.);
        let growths: Vec<_> = graph.regions.iter().map(|_| 3.).collect();
        let normal: Vec<_> = graph.regions.iter().map(normal_thickness).collect();
        let mut thicknesses = normal.clone();
        (0..30).for_each(|_| grow(&graph, &mut thicknesses, &normal, &growths, 0.));
        assert!(graph.regions.iter().filter(|r| r.continental).count() > 80);
        // Neither do the arcs grow any more, nor flow over the continents.
        assert!(thicknesses.iter().all(|&t| t == 70.));
    }

    #[test]
    fn the_excess_spreads_as_far_at_every_size() {
        // Area over 60 km, in square map units, without and with wear.
        let areas = TESTED_SIZES.map(|size| {
            [0., WEAR].map(|wear| {
                let areas = (1..=2).map(|seed| {
                    let settings = MapSettings {
                        size,
                        ..small(seed)
                    };
                    let (graph, [crash, _]) = crash(&generate(settings), 20.);
                    let noise = ReliefNoise::new(seed);
                    let history = [crash];
                    let thicknesses = crust_thicknesses(&graph, &history, 160, &noise, wear);
                    if wear == 0. {
                        let normal: Vec<_> = graph.regions.iter().map(normal_thickness).collect();
                        let growths = near_fronts(&graph, &history[0], |_, region, fronts| {
                            region_growth(region, fronts, &noise)
                        });
                        let added = 160. * volume(&graph, &growths, true);
                        let expected = volume(&graph, &normal, true) + added;
                        let ratio = volume(&graph, &thicknesses, true) / expected;
                        assert!((ratio - 1.).abs() < 1e-4, "size {size}: {ratio}");
                    }
                    let thick = thicknesses.iter().filter(|&&t| t > 60.).count();
                    thick as f32 * (64. / size as f32).powi(2)
                });
                areas.sum::<f32>()
            })
        });
        for area in &areas[1..] {
            for (area, reference) in area.iter().zip(areas[0]) {
                assert!(reference > 100., "{areas:?}");
                assert!((area / reference - 1.).abs() < 0.1, "{areas:?}");
            }
        }
    }

    #[test]
    fn old_chains_are_lower() {
        let noise = ReliefNoise::new(1);
        let (graph, [crash, slide]) = crash(&generate(small(1)), 20.);
        let after = |history: &[&Boundaries]| {
            let history: Vec<_> = history.iter().map(|&b| b.clone()).collect();
            let iterations = 40 * history.len() as u32;
            crust_thicknesses(&graph, &history, iterations, &noise, WEAR)
        };
        // The same cells are pushed as much, only the date changes.
        let recent = after(&[&slide, &crash]);
        let old = after(&[&crash, &slide]);
        let older = after(&[&crash, &slide, &slide, &slide, &slide]);
        let mut chain = 0;
        for (id, region) in graph.regions.iter().enumerate() {
            let ages = [older[id], old[id], recent[id]];
            let case = format!("{:?}: {ages:?}", region.site);
            assert!(
                ages.iter().all(|&t| t >= normal_thickness(region)),
                "{case}"
            );
            if recent[id] > normal_thickness(region) + 5. {
                chain += 1;
                assert!(ages.is_sorted_by(|a, b| a < b), "{case}");
                // Still a chain, but a clearly lower one.
                let extra = ages.map(|t| t - normal_thickness(region));
                assert!((0.2..0.6).contains(&(extra[1] / extra[2])), "{case}");
            }
        }
        assert!(chain > 100, "{chain} cells");
    }

    #[test]
    fn rifts_fill_up_but_break_the_old_chains() {
        let noise = ReliefNoise::new(1);
        let (graph, [crash, slide]) = crash(&generate(small(1)), 20.);
        let rift: Boundaries = crash
            .iter()
            .map(|side| side.map(|side| PlateBoundary { kind: Rift, ..side }))
            .collect();
        let after = |history: &[&Boundaries]| {
            let history: Vec<_> = history.iter().map(|&b| b.clone()).collect();
            let iterations = 40 * history.len() as u32;
            crust_thicknesses(&graph, &history, iterations, &noise, WEAR)
        };
        let land = |thicknesses: &[f32]| {
            let cells = graph.regions.iter().zip(thicknesses);
            let cells = cells.filter(|(region, _)| region.continental && region.site.x.abs() < 2.);
            cells.map(|(_, &t)| t).collect::<Vec<_>>()
        };
        // Along the boundary, a rift thins the crust down to a limit, then leaves nothing.
        let alone = after(&[&rift]);
        assert!(alone
            .iter()
            .zip(&graph.regions)
            .all(|(&t, r)| !r.continental || t >= 18.));
        assert!(mean(land(&alone).into_iter()) < 28.);
        assert!(after(&[&rift, &slide]) == after(&[&slide, &slide]));
        assert!(after(&[&rift, &crash]) == after(&[&slide, &crash]));
        // A chain it opens in ends as low, or nearly.
        let [broken, never] = [&crash, &slide].map(|past| land(&after(&[past, &rift])));
        let [broken, never] = [broken, never].map(|cells| mean(cells.into_iter()));
        assert!((broken - never).abs() < 3., "{broken}, {never}");
    }

    #[test]
    fn old_chains_are_lower_on_the_maps() {
        let cases: Vec<_> = (1..=20)
            .map(|seed| MapSettings {
                epochs: 2,
                ..tectonic(seed)
            })
            .collect();
        // Elevations of the chains of the past, then of the present: cells pushed as
        // much during one epoch and left alone during the other.
        let chains = check_all(&cases, |settings, graph| {
            let noise = ReliefNoise::new(settings.seed);
            let growths: Vec<_> = history(graph, settings)
                .iter()
                .map(|boundaries| {
                    near_fronts(graph, boundaries, |_, region, fronts| {
                        region_growth(region, fronts, &noise)
                    })
                })
                .collect();
            [[0, 1], [1, 0]].map(|[pushed, quiet]| {
                let cells = graph.regions.iter().enumerate();
                let cells = cells.filter(|(id, region)| {
                    region.continental
                        && (0.4..0.8).contains(&growths[pushed][*id])
                        && growths[quiet][*id].abs() < 0.02
                });
                cells
                    .map(|(_, region)| region.elevation)
                    .collect::<Vec<_>>()
            })
        });
        let [old, recent] = [0, 1].map(|i| mean(chains.iter().flat_map(|c| c[i].iter().copied())));
        // About 0.7 km apart, the plains being around 0.54.
        assert!(old + 0.05 < recent, "{old}, {recent}");
        assert!(old > 0.56, "{old}: nothing is left of the old chains");
    }

    #[test]
    fn no_iteration_means_no_mountain() {
        let settings = MapSettings::default();
        assert_eq!((settings.iterations, settings.epochs), (120, 3));
        assert_eq!((ITERATIONS, EPOCHS), (0..=160, 1..=5));
        let mut cases = vec![];
        for epochs in [1, 3, 5] {
            cases.extend((1..=8).map(|seed| MapSettings {
                epochs,
                iterations: 0,
                ..tectonic(seed)
            }));
        }
        let ranges = check_all(&cases, |settings, graph| {
            // The same map, had its plates never met.
            let mut quiet = graph.clone();
            quiet.regions.iter_mut().for_each(|r| r.boundary = None);
            assign_tectonic_elevation(&mut quiet, &one_epoch(settings.seed));
            let mut ranges = 0;
            for (region, quiet) in graph.regions.iter().zip(&quiet.regions) {
                let case = format!("{settings:?}: {:?}", region.site);
                let kind = region.boundary.map(|b| b.kind);
                if kind == Some(Arc) {
                    assert!(region.elevation < 0.45, "{case}: an island");
                }
                // The corners of the coast also depend on the floor of the ocean.
                let mut around = region.neighbors.iter().map(|&j| &graph.regions[j]);
                if region.continental && around.all(|r| r.continental) {
                    assert_eq!(region.elevation, quiet.elevation, "{case}");
                    ranges += usize::from(matches!(kind, Some(Collision | Cordillera)));
                }
            }
            ranges
        });
        assert!(ranges.iter().sum::<usize>() > 300, "{ranges:?}");
        // Without growth the past leaves nothing: neither its ridges nor its trenches show.
        for seed in 1..=3 {
            let [one, five] = [1, 5].map(|epochs| {
                generate(MapSettings {
                    epochs,
                    iterations: 0,
                    ..tectonic(seed)
                })
            });
            assert!(one == five, "seed {seed}");
        }
        // The first iteration already shows, whatever the number of epochs.
        for epochs in [1, 5] {
            let [none, one] = [0, 1].map(|iterations| {
                generate(MapSettings {
                    epochs,
                    iterations,
                    ..tectonic(1)
                })
            });
            assert!(none != one, "{epochs} epochs");
        }
    }

    #[test]
    fn the_epochs_share_every_iteration() {
        for (iterations, expected) in [
            (0, [0, 0, 0]),
            (1, [0, 0, 1]),
            (2, [0, 1, 1]),
            (120, [40, 40, 40]),
            (160, [53, 53, 54]),
        ] {
            let shares: Vec<_> = epoch_iterations(iterations, 3).collect();
            assert_eq!(shares, expected);
        }
        // Without wear, epochs that repeat the same movements amount to a single one.
        let noise = ReliefNoise::new(1);
        let (graph, [crash, _]) = crash(&generate(small(1)), 14.);
        let after = |epochs: usize, iterations| {
            crust_thicknesses(&graph, &vec![crash.clone(); epochs], iterations, &noise, 0.)
        };
        for iterations in [1, 7, 40] {
            let expected = after(1, iterations);
            for epochs in 2..=5 {
                let case = format!("{iterations} iterations, {epochs} epochs");
                assert!(after(epochs, iterations) == expected, "{case}");
            }
        }
    }

    #[test]
    fn the_past_only_shows_in_the_crust() {
        let [one, five] = [1, 5].map(|epochs| {
            generate(MapSettings {
                epochs,
                ..tectonic(1)
            })
        });
        assert!(one.plates == five.plates);
        // What the view of the plates shows is the last epoch.
        let mut last = five.clone();
        assign_boundaries(&mut last);
        let mut differences = 0;
        for ((region, other), last) in one.regions.iter().zip(&five.regions).zip(&last.regions) {
            assert_eq!(region.boundary, other.boundary);
            assert_eq!(region.boundary, last.boundary);
            differences += usize::from(region.elevation != other.elevation);
        }
        assert!(differences > 100, "{differences} cells");
    }
}
