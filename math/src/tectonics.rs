//! Relief of the plates: thickness of their crust, then elevation.

use std::collections::BTreeMap;

use bracket_noise::prelude::FastNoise;
use nalgebra_glm::Vec2;
use rand::{rngs::StdRng, RngExt, SeedableRng};

use crate::boundaries::{
    BoundaryKind::{self, *},
    PlateBoundary,
};
use crate::graph::{MapGraph, Region};
use crate::map::{average_elevation, fractal_noise, MAP_HALF_EXTENT};

/// Derives the seed of the relief from that of the map.
const SEED_MASK: u64 = 0x0E1E_7A7E;

/// Normal thickness of the crust of the continents, in km.
const CONTINENT_THICKNESS: f32 = 35.;

/// Normal thickness of the crust of the oceans, in km.
const OCEAN_THICKNESS: f32 = 7.;

/// Sets the elevation of every corner and region of a `MapGraph` whose boundaries are
/// assigned, the sea lying at 0.5. `seed: u64` is that of the map.
pub(crate) fn assign_tectonic_elevation(graph: &mut MapGraph, seed: u64) {
    let heights = region_heights(graph, seed);
    for corner in &mut graph.corners {
        let height = corner.touches.iter().map(|&id| heights[id]).sum::<f32>() / 3.;
        corner.elevation = to_elevation(height);
    }
    average_elevation(graph);
}

/// Elevation, in `[0, 1]`, of a `height: f32` above the sea, in km.
fn to_elevation(height: f32) -> f32 {
    /// Heights of the elevations 1 and 0, in km.
    const SUMMIT: f32 = 6.5;
    const ABYSS: f32 = -12.;

    let ratio = height / if height > 0. { SUMMIT } else { -ABYSS };
    (0.5 + ratio / 2.).clamp(0., 1.)
}

/// Height of every region above the sea, in km.
fn region_heights(graph: &MapGraph, seed: u64) -> Vec<f32> {
    /// Side of the squares whose regions look for the boundaries together, in map units.
    const TILE: f32 = 4.;
    /// Distance to the center of a tile, in map units, beyond which no boundary matters:
    /// reach of the widest profile, `SMOOTHING`, largest `BEND` and half a tile.
    const RANGE: f32 = 20.;

    let noise = ReliefNoise::new(seed);
    let fronts: Vec<_> = fronts(graph).collect();
    let mut tiles: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for (id, region) in graph.regions.iter().enumerate() {
        let [x, y] = [region.site.x, region.site.y].map(|v| (v / TILE).floor() as i32);
        tiles.entry((x, y)).or_default().push(id);
    }
    let mut heights = vec![0.; graph.regions.len()];
    for ((x, y), ids) in tiles {
        let center = TILE * Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
        let is_near = |front: &&Front| (front.middle - center).norm() < RANGE;
        let nearby: Vec<_> = fronts.iter().filter(is_near).copied().collect();
        for id in ids {
            let region = &graph.regions[id];
            heights[id] = if region.continental {
                continent_height(region, &nearby, &noise)
            } else {
                ocean_height(region, &nearby, &noise)
            };
        }
    }
    heights
}

/// An edge between two plates.
#[derive(Clone, Copy)]
struct Front {
    middle: Vec2,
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

/// Every edge between two plates of the map: an iterator of `Front`.
fn fronts(graph: &MapGraph) -> impl Iterator<Item = Front> + '_ {
    graph.plate_edges().filter_map(|edge| {
        let [from, to] = edge.corners.map(|id| graph.corners[id].pos);
        let [first, second] = edge.regions.map(|id| &graph.regions[id]);
        let middle = (from + to) / 2.;
        let sides = [
            (first.plate, first.boundary?),
            (second.plate, second.boundary?),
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

    /// Strength at a `point: Vec2` of a plate, in the unit of the intensities. These are
    /// averaged over the boundaries around, whatever their kind: a few odd cells hardly
    /// count, and a range tapers off at its ends.
    fn strength(&self, point: Vec2, plate: usize, fronts: &[Front]) -> f32 {
        /// How much farther than the nearest edge the others count, in map units.
        const SMOOTHING: f32 = 5.5;

        let intensity = |front: &Front| front.intensity(self.kind, plate);
        let concerned = fronts.iter().filter(|front| intensity(front) > 0.);
        let squares = concerned.map(|front| (front.middle - point).norm_squared());
        let distance = squares.fold(f32::INFINITY, f32::min).sqrt();
        // Beyond, less than 1 % of the bump is left.
        if distance > self.offset + 2.5 * self.width {
            return 0.;
        }
        let (mut sum, mut total) = (0., 0.);
        for front in fronts {
            let ratio = (front.middle - point).norm() / (distance + SMOOTHING);
            let weight = (1. - ratio).max(0.);
            sum += weight * intensity(front);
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
}

impl ReliefNoise {
    fn new(seed: u64) -> Self {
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
        }
    }
}

/// Height of a continental region above the sea, in km: its crust floats, the thicker
/// the higher.
fn continent_height(region: &Region, fronts: &[Front], noise: &ReliefNoise) -> f32 {
    /// Height of a crust of the normal thickness, in km.
    const PLAIN: f32 = 0.6;
    /// Push at an intensity of 1, in km, see `thicken`.
    const MOUNTAIN_PUSH: f32 = 60.;
    /// Thickness lost at an intensity of 1, in km.
    const RIFT_THINNING: f32 = 20.;
    /// Thickness a rift leaves at least, in km.
    const MIN_THICKNESS: f32 = 18.;
    /// Largest move of the ranges along each axis, in map units.
    const BEND: f32 = 3.;

    let site = region.site;
    let pos = site / MAP_HALF_EXTENT;
    let [x, y] = noise.bend.each_ref().map(|n| n.get_noise(pos.x, pos.y));
    let bend = BEND * Vec2::new(x, y);
    // The boundaries are rather straight: the ranges would look like walls.
    let mountain = |profile: Profile| profile.strength(site + bend, region.plate, fronts);
    let growth = MOUNTAIN_PUSH * (0.8 + 1.2 * noise.growth.get_noise(pos.x, pos.y)).max(0.);
    let push = growth * (mountain(COLLISION) + mountain(CORDILLERA));
    // Bent less, to stay between the ridges at its ends.
    let rift = RIFT.strength(site + bend / 2., region.plate, fronts);
    let thickness = thicken(CONTINENT_THICKNESS, push) - RIFT_THINNING * rift;
    let terrain = 1.1 * noise.terrain.get_noise(pos.x, pos.y);
    PLAIN + buoyancy(thickness.max(MIN_THICKNESS) - CONTINENT_THICKNESS) + terrain
}

/// Height of an oceanic region above the sea, in km: its floor sinks away from the
/// ridges, arcs rise from it and trenches cut it.
fn ocean_height(region: &Region, fronts: &[Front], noise: &ReliefNoise) -> f32 {
    /// Height of the ridges, and depth lost far from them, in km.
    const RIDGE: f32 = -2.5;
    const SINKING: f32 = 3.3;
    /// Distance to a ridge at which the floor stops sinking, in map units.
    const OLD_FLOOR: f32 = 10.;
    /// Push of an arc at an intensity of 1, in km, see `thicken`.
    const ARC_PUSH: f32 = 120.;
    /// Depth of the deepest trenches below the floor, in km, and lowest intensity they need.
    const TRENCH_DEPTH: f32 = 5.;
    const FULL_TRENCH: f32 = 0.5;

    let site = region.site;
    let pos = site / MAP_HALF_EXTENT;
    let ridges = fronts.iter();
    let ridges = ridges.filter(|front| front.intensity(Ridge, region.plate) > 0.);
    let to_ridge = ridges.map(|front| (front.middle - site).norm());
    let to_ridge = to_ridge.fold(OLD_FLOOR, f32::min);
    let floor = RIDGE - SINKING * (to_ridge / OLD_FLOOR).sqrt();

    // The noise breaks the arcs into islands; none by the frame of the map.
    let islands = (0.9 + 4. * noise.islands.get_noise(pos.x, pos.y)).clamp(0., 1.6);
    let from_frame = ((MAP_HALF_EXTENT - site.amax()) / 4. - 0.5).clamp(0., 1.);
    let push = ARC_PUSH * islands * from_frame * ARC.strength(site, region.plate, fronts);
    let arc = buoyancy(thicken(OCEAN_THICKNESS, push) - OCEAN_THICKNESS);

    let trench = TRENCH.strength(site, region.plate, fronts) / FULL_TRENCH;
    let terrain = 0.6 * noise.terrain.get_noise(pos.x, pos.y);
    floor + arc - TRENCH_DEPTH * trench.min(1.) + terrain
}

/// Thickness of a crust pushed by `push: f32`, from its `normal: f32` one, all in km:
/// the thicker it gets, the less it grows.
fn thicken(normal: f32, push: f32) -> f32 {
    /// Thickness never exceeded, in km.
    const MAX_THICKNESS: f32 = 70.;

    let room = MAX_THICKNESS - normal;
    normal + room * (1. - (-push / room).exp())
}

/// Height gained by a crust `extra: f32` km thicker than normal, in km.
fn buoyancy(extra: f32) -> f32 {
    0.15 * extra
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundaries::tests::two_plates;
    use crate::graph::Region;
    use crate::map::{MapSettings, ReliefSource, MAP_SIZES};
    use crate::plates::tests::{check_all, generate, small};
    use crate::plates::Plate;

    fn tectonic(seed: u64) -> MapSettings {
        MapSettings {
            relief: ReliefSource::Tectonic,
            ..small(seed)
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
            velocity: Vec2::new(1., 0.),
            ..Plate::default()
        };
        two_plates(
            map,
            Vec2::new(1., 0.),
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
        let sizes = MAP_SIZES.map(|size| {
            // The noises even out over a few seeds.
            let mut means = [0.; 4];
            for seed in 1..=4 {
                let mut graph = coast(&generate(MapSettings {
                    size,
                    ..small(seed)
                }));
                assign_tectonic_elevation(&mut graph, seed);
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

    /// Elevation of the middle of a vertical boundary between two continents, where the
    /// cells within `half_length` of it undergo `odd` and the others `usual`.
    fn mixed_boundary(usual: BoundaryKind, odd: BoundaryKind, half_length: f32) -> f32 {
        let across = Vec2::new(1., 0.);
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
            assign_tectonic_elevation(&mut graph, seed);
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
            let mut graph = two_plates(&map, Vec2::new(1., 0.), |_, _| true, still);
            for region in &mut graph.regions {
                if let Some(boundary) = &mut region.boundary {
                    boundary.kind = Collision;
                    boundary.intensity = 0.7;
                }
            }
            assign_tectonic_elevation(&mut graph, seed);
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
        let mut graph = generate(tectonic(7));
        let before = graph.clone();
        assign_tectonic_elevation(&mut graph, 8);
        assert!(graph != before);
    }
}
