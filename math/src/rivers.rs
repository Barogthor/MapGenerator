//! River pass: routes every corner to the ocean, then lets rivers flow from the highlands.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};

use crate::graph::MapGraph;

/// Sets the `downhill` and `river_flow` of every corner of a `MapGraph` whose
/// elevation and water are assigned. `seed: u64` draws the sources of the
/// `count: usize` rivers; a higher count only adds rivers to the previous ones. None starts
/// close to the ocean, see `long_ways`.
pub fn assign_rivers(graph: &mut MapGraph, seed: u64, count: usize) {
    let elevations: Vec<_> = graph.corners.iter().map(|c| c.elevation).collect();
    let drainage = Basin::new(graph).drain(&elevations);
    let lengths = drainage.lengths();
    for (corner, downhill) in graph.corners.iter_mut().zip(drainage.downhill) {
        corner.downhill = downhill.map(|(next, _)| next);
        corner.river_flow = 0;
    }
    let mut sources = long_ways(highlands(graph), &lengths);
    sources.shuffle(&mut StdRng::seed_from_u64(seed));
    for source in sources.into_iter().take(count) {
        let mut next = Some(source);
        while let Some(c) = next {
            graph.corners[c].river_flow += 1;
            next = graph.corners[c].downhill;
        }
    }
}

/// Sets the `flow_gap` of every corner of a planet whose rivers are assigned, from the rain on
/// the regions at both solstices, the summer one of the north first, and the share of the `wind:
/// f32` in the moisture. All the land whose water goes through a corner counts: a river crossing a
/// desert follows the rain of its mountains, and changes little by little on its way down. Without
/// solstices, they are all null.
pub(crate) fn assign_flow_gaps(graph: &mut MapGraph, solstices: Option<&[Vec<f32>; 2]>, wind: f32) {
    for corner in &mut graph.corners {
        corner.flow_gap = 0.;
    }
    let Some(solstices) = solstices else {
        return;
    };
    let count = graph.corners.len();
    // Water of both solstices from upstream, and number of corners still to flow into each one.
    let (mut water, mut missing) = (vec![[0f32; 2]; count], vec![0u8; count]);
    for (c, corner) in graph.corners.iter().enumerate() {
        water[c] = [0, 1].map(|i| corner.touches.iter().map(|&r| solstices[i][r]).sum());
        if let Some(next) = corner.downhill {
            missing[next] += 1;
        }
    }
    let mut ready: Vec<_> = (0..count).filter(|&c| missing[c] == 0).collect();
    while let Some(c) = ready.pop() {
        let Some(next) = graph.corners[c].downhill else {
            continue;
        };
        for i in [0, 1] {
            water[next][i] += water[c][i];
        }
        missing[next] -= 1;
        if missing[next] == 0 {
            ready.push(next);
        }
    }
    for (corner, [summer, winter]) in graph.corners.iter_mut().zip(water) {
        let both = summer + winter;
        if both > 0. {
            corner.flow_gap = wind * (summer - winter) / both;
        }
    }
}

/// How the water of every corner flows to the ocean.
pub(crate) struct Drainage {
    /// Next corner on the way to the ocean, see `Corner::downhill`, and how far it is.
    pub(crate) downhill: Vec<Option<(usize, f32)>>,
    /// Ids of the corners with a `downhill`, each one after it, and of those of the ocean
    /// they flow to.
    pub(crate) order: Vec<usize>,
}

/// What the water finds in a `MapGraph` whatever the heights of its corners, side by side in
/// memory: the erosion goes over the same corners many times.
pub(crate) struct Basin {
    /// Links of all the corners, one corner after the other: the id of the other end, and how
    /// far it is, in map units.
    links: Vec<(u32, f32)>,
    /// Place in `links` of the first link of every corner, then the end of the last ones.
    starts: Vec<u32>,
    /// Corners that the flood never enters: those of the ghosts and of the ocean.
    outside: Vec<bool>,
    /// Corners of the ocean it starts from.
    mouths: Vec<usize>,
}

impl Basin {
    /// Reads a `MapGraph` whose water is assigned.
    pub(crate) fn new(graph: &MapGraph) -> Self {
        let corners = 0..graph.corners.len();
        let (mut links, mut starts) = (vec![], vec![0]);
        for corner in &graph.corners {
            links.extend(corner.adjacent.iter().map(|&next| {
                let length = (corner.pos - graph.corners[next].pos).norm();
                (next as u32, length)
            }));
            starts.push(links.len() as u32);
        }
        let in_ghosts = |&c: &usize| graph.touches(c, |r| !r.in_map);
        let is_outside = |c| in_ghosts(&c) || graph.touches(c, |r| r.ocean);
        let outside: Vec<_> = corners.clone().map(is_outside).collect();
        // Most of the ocean is far from the land: nothing flows there.
        let by_land = |&c: &usize| graph.corners[c].adjacent.iter().any(|&next| !outside[next]);
        let mouths = corners.filter(|c| outside[*c] && !in_ghosts(c) && by_land(c));
        let mouths = mouths.collect();
        Self {
            links,
            starts,
            outside,
            mouths,
        }
    }

    /// Ids of the corners linked to a `corner: usize`, and how far they are, in map units.
    pub(crate) fn around(&self, corner: usize) -> &[(u32, f32)] {
        &self.links[self.starts[corner] as usize..self.starts[corner + 1] as usize]
    }

    /// Priority flood over the `heights: &[f32]` of the corners: starting from the ocean, the
    /// lowest corner reached so far always spreads first. Each corner then drains into the
    /// neighbor that reached it first: the lowest one, unless that one lies in a pit flooded
    /// later. A pit is left by its lowest pass, so a river may climb out of it. Ghost
    /// cells are never crossed.
    pub(crate) fn drain(&self, heights: &[f32]) -> Drainage {
        let mut downhill = vec![None; heights.len()];
        let mut order = Vec::with_capacity(heights.len());
        let mut reached = self.outside.clone();
        let at = |corner: usize| Reached::new(heights[corner], corner);
        let mut queue: BinaryHeap<_> = self.mouths.iter().copied().map(at).collect();
        while let Some(lowest) = queue.pop() {
            let c = lowest.corner();
            order.push(c);
            for &(next, length) in self.around(c) {
                let next = next as usize;
                if !reached[next] {
                    reached[next] = true;
                    downhill[next] = Some((c, length));
                    queue.push(at(next));
                }
            }
        }
        Drainage { downhill, order }
    }
}

impl Drainage {
    /// Length of the way of the water from every corner down to the ocean, in map units: a
    /// `f32` each.
    fn lengths(&self) -> Vec<f32> {
        let mut lengths = vec![0.; self.downhill.len()];
        for &c in &self.order {
            if let Some((next, step)) = self.downhill[c] {
                lengths[c] = lengths[next] + step;
            }
        }
        lengths
    }
}

/// Keeps the `sources: Vec<usize>` far enough from the ocean along the way of the water,
/// given the `lengths: &[f32]` of these ways.
fn long_ways(mut sources: Vec<usize>, lengths: &[f32]) -> Vec<usize> {
    /// Length of the shortest river, in map units: an eighth of the side of the map.
    const SHORTEST: f32 = 8.;

    // On small islands, the longest rivers there can be.
    let longest = sources.iter().map(|&c| lengths[c]).fold(0., f32::max);
    let shortest = SHORTEST.min(longest / 2.);
    sources.retain(|&c| lengths[c] >= shortest);
    sources
}

/// Ids of the corners where a river may start: the highest third of the dry
/// corners linked to the ocean.
fn highlands(graph: &MapGraph) -> Vec<usize> {
    let mut land: Vec<_> = (0..graph.corners.len())
        .filter(|&c| graph.corners[c].downhill.is_some())
        .filter(|&c| !graph.touches(c, |r| r.water))
        .collect();
    land.sort_by(|&a, &b| {
        let [a, b] = [a, b].map(|c| graph.corners[c].elevation);
        b.total_cmp(&a)
    });
    land.truncate(land.len().div_ceil(3));
    land
}

/// A corner reached by the flood; the lowest is the greatest, then the one with the lowest id,
/// as `BinaryHeap` pops the greatest first. A single number, a third quicker to sort than two:
/// the rank of its elevation in the upper 32 bits, its id in the lower ones.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Reached(Reverse<i64>);

impl Reached {
    /// The `corner: usize` reached at an `elevation: f32`, whatever its unit.
    pub(crate) fn new(elevation: f32, corner: usize) -> Self {
        let rank = rank(elevation.to_bits() as i32);
        Self(Reverse(i64::from(rank) << 32 | corner as i64))
    }

    /// Elevation of the corner, the same `f32` to the bit.
    pub(crate) fn elevation(&self) -> f32 {
        f32::from_bits(rank((self.0 .0 >> 32) as i32) as u32)
    }

    /// Id of the corner, as a `usize`.
    pub(crate) fn corner(&self) -> usize {
        self.0 .0 as u32 as usize
    }
}

/// Turns the `bits: i32` of a `f32` into an `i32` sorted as `f32::total_cmp` does, and back: a
/// second call gives the bits again. The negative numbers have all their bits turned over, but
/// that of the sign.
fn rank(bits: i32) -> i32 {
    bits ^ ((bits >> 31) & i32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::biomes::Biome;
    use crate::graph::{Corner, Region};
    use crate::map::{
        assign_elevation, new_map, DistanceFn, MapSettings, ReliefSource, ReshapingFn,
    };
    use crate::water::assign_water;
    use crate::Boundary;
    use nalgebra_glm::Vec2;

    const SEEDS: std::ops::RangeInclusive<u64> = 1..=20;

    /// Regions of the graphs made by `network`.
    const LAND: usize = 0;
    const OCEAN: usize = 1;
    const GHOST: usize = 2;
    const LAKE: usize = 3;

    fn graph(settings: MapSettings) -> MapGraph {
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        new_map(boundary, settings).graph().clone()
    }

    fn seeded(seed: u64) -> MapSettings {
        MapSettings {
            seed,
            ..MapSettings::default()
        }
    }

    /// Corners given by their elevation and one of the regions they touch, the
    /// two others being land, linked by `edges`.
    fn network(corners: &[(f32, usize)], edges: &[[usize; 2]]) -> MapGraph {
        let region = |in_map, water, ocean| Region {
            in_map,
            water,
            ocean,
            ..Region::default()
        };
        let mut graph = MapGraph {
            plates: vec![],
            volcanoes: vec![],
            currents: vec![],
            regions: vec![
                region(true, false, false),
                region(true, true, true),
                region(false, false, false),
                region(true, true, false),
            ],
            corners: vec![],
        };
        graph
            .corners
            .extend(corners.iter().map(|&(elevation, region)| Corner {
                elevation,
                touches: [LAND, region, LAND],
                ..Corner::default()
            }));
        for &[a, b] in edges {
            graph.corners[a].adjacent.push(b);
            graph.corners[b].adjacent.push(a);
        }
        graph
    }

    fn touches(graph: &MapGraph, corner: usize, predicate: fn(&Region) -> bool) -> bool {
        let touched = graph.corners[corner].touches;
        touched.iter().any(|&i| predicate(&graph.regions[i]))
    }

    fn downhill(graph: &MapGraph) -> Vec<Option<usize>> {
        graph.corners.iter().map(|c| c.downhill).collect()
    }

    fn flows(graph: &MapGraph) -> Vec<u32> {
        graph.corners.iter().map(|c| c.river_flow).collect()
    }

    /// Number of rivers starting at each corner: its flow minus what it receives.
    fn springs(graph: &MapGraph) -> Vec<i64> {
        let mut springs: Vec<_> = flows(graph).into_iter().map(i64::from).collect();
        for corner in &graph.corners {
            if let Some(next) = corner.downhill {
                springs[next] -= i64::from(corner.river_flow);
            }
        }
        springs
    }

    /// Checks that every river of a `map: &str` flows down to the ocean. Returns how many
    /// reach it, and how many times they climb out of a pit.
    fn follow_rivers(graph: &MapGraph, map: &str) -> (u32, usize) {
        let (mut arrived, mut climbs) = (0, 0);
        for start in 0..graph.corners.len() {
            if graph.corners[start].river_flow == 0 {
                continue;
            }
            let mut at = start;
            let mut steps = 0;
            while let Some(next) = graph.corners[at].downhill {
                let corner = &graph.corners[at];
                assert!(corner.adjacent.contains(&next), "{map}: {at} -> {next}");
                assert!(
                    graph.corners[next].river_flow > 0,
                    "{map}: dries up at {next}"
                );
                assert!(
                    !touches(graph, at, |r| r.ocean),
                    "{map}: goes on at sea from {at}"
                );
                climbs += usize::from(graph.corners[next].elevation > corner.elevation);
                at = next;
                steps += 1;
                assert!(steps < graph.corners.len(), "{map}: cycle from {start}");
            }
            assert!(
                touches(graph, at, |r| r.ocean),
                "{map}: the river of {start} is stuck at {at}"
            );
            assert!(
                !touches(graph, start, |r| !r.in_map),
                "{map}: river among the ghosts at {start}"
            );
            if start == at {
                arrived += graph.corners[at].river_flow;
            }
        }
        (arrived, climbs)
    }

    #[test]
    fn rivers_reach_the_ocean() {
        let mut climbs = 0;
        for seed in SEEDS {
            let mut graph = graph(seeded(seed));
            // The last two raise ghost corners far beyond the map.
            for (distance_fn, reshape_fn) in [
                (DistanceFn::Diagonal, ReshapingFn::Linear),
                (DistanceFn::Diagonal, ReshapingFn::Input),
                (DistanceFn::TrigProduct, ReshapingFn::Linear),
                (DistanceFn::SquareBump, ReshapingFn::Linear),
            ] {
                let settings = MapSettings {
                    distance_fn,
                    reshape_fn,
                    ..seeded(seed)
                };
                assign_elevation(&mut graph, &settings);
                assign_water(&mut graph, settings.sea_level);
                assign_rivers(&mut graph, seed, settings.river_count);

                let map = format!("seed {seed}, {distance_fn:?}, {reshape_fn:?}");
                let (arrived, climbed) = follow_rivers(&graph, &map);
                climbs += climbed;
                assert_eq!(arrived, 10, "{map}: rivers reaching the ocean");
            }
        }
        assert!(climbs > 0, "no river met a pit: nothing was checked");
    }

    #[test]
    fn tectonic_rivers_reach_the_ocean() {
        for seed in SEEDS {
            for river_count in [MapSettings::default().river_count, 50] {
                let graph = graph(MapSettings {
                    relief: ReliefSource::Tectonic,
                    river_count,
                    ..seeded(seed)
                });
                let (arrived, _) = follow_rivers(&graph, &format!("seed {seed}"));
                assert_eq!(arrived as usize, river_count, "seed {seed}");
            }
        }
    }

    #[test]
    fn the_lowest_corner_spreads_first() {
        // In this order, the id only telling apart the corners as high as each other.
        let corners = [
            (f32::NEG_INFINITY, 9),
            (f32::MIN, 1),
            (-2.5, 8),
            (-2., 3),
            (-f32::MIN_POSITIVE, 7),
            (-0., 6),
            (0., 2),
            (0., 5),
            (0.1, 4),
            (1., 0),
            (1., 1_000_000),
            (f32::MAX, 10),
        ];
        let reached = corners.iter().rev().map(|&(e, c)| Reached::new(e, c));
        let mut queue: BinaryHeap<_> = reached.collect();
        for (elevation, corner) in corners {
            let lowest = queue.pop().unwrap();
            assert_eq!(lowest.corner(), corner);
            assert_eq!(lowest.elevation().to_bits(), elevation.to_bits());
        }
    }

    #[test]
    fn a_river_leaves_a_pit_by_its_lowest_pass() {
        // 0 sea, 1 low pass, 2 pit, 3 summit, 4 high pass, 5 sea, 6 deeper dead end.
        let mut graph = network(
            &[
                (0.2, OCEAN),
                (0.6, LAND),
                (0.3, LAND),
                (0.9, LAND),
                (0.7, LAND),
                (0.1, OCEAN),
                (0.25, LAND),
            ],
            &[[0, 1], [1, 2], [2, 3], [2, 4], [4, 5], [2, 6]],
        );
        assign_rivers(&mut graph, 1, 10);
        let expected = [None, Some(0), Some(1), Some(2), Some(5), None, Some(2)];
        assert_eq!(downhill(&graph), expected);
    }

    #[test]
    fn a_river_follows_the_steepest_slope() {
        // From the summit 3, corner 2 is lower than corner 1.
        let mut graph = network(
            &[(0.1, OCEAN), (0.6, LAND), (0.4, LAND), (0.9, LAND)],
            &[[0, 1], [0, 2], [1, 3], [2, 3]],
        );
        assign_rivers(&mut graph, 1, 10);
        assert_eq!(downhill(&graph), [None, Some(0), Some(0), Some(2)]);
        assert_eq!(flows(&graph), [1, 0, 1, 1]);
    }

    #[test]
    fn rivers_avoid_the_ghost_cells() {
        // The ghost 1 is the shortest way to the sea, and the ghost 4 the highest corner.
        let mut graph = network(
            &[
                (0.1, OCEAN),
                (0.2, GHOST),
                (0.6, LAND),
                (0.8, LAND),
                (0.9, GHOST),
            ],
            &[[0, 1], [1, 3], [0, 2], [2, 3], [3, 4]],
        );
        assign_rivers(&mut graph, 1, 10);
        assert_eq!(downhill(&graph), [None, None, Some(0), Some(2), None]);
        assert_eq!(flows(&graph), [1, 0, 1, 1, 0]);
    }

    #[test]
    fn flow_grows_downstream() {
        // Two summits, 3 and 4, meeting at 2: every candidate is a source.
        let mut graph = network(
            &[
                (0.1, OCEAN),
                (0.3, LAND),
                (0.4, LAND),
                (0.8, LAND),
                (0.9, LAND),
            ],
            &[[0, 1], [1, 2], [2, 3], [2, 4]],
        );
        assign_rivers(&mut graph, 1, 10);
        assert_eq!(flows(&graph), [2, 2, 2, 1, 1]);

        let mut confluences = 0;
        for seed in SEEDS {
            let graph = self::graph(seeded(seed));
            let mut tributaries = vec![0; graph.corners.len()];
            for corner in graph.corners.iter().filter(|c| c.river_flow > 0) {
                if let Some(next) = corner.downhill {
                    assert!(
                        graph.corners[next].river_flow >= corner.river_flow,
                        "seed {seed}"
                    );
                    tributaries[next] += 1;
                }
            }
            confluences += tributaries.iter().filter(|&&n| n > 1).count();
            // Flow only comes from upstream and from the ten sources.
            let springs = springs(&graph);
            assert!(
                springs.iter().all(|s| [0, 1].contains(s)),
                "seed {seed}: flow lost or invented"
            );
            assert_eq!(springs.iter().sum::<i64>(), 10, "seed {seed}");
        }
        assert!(confluences > 0, "no confluence: nothing was checked");
    }

    #[test]
    fn no_ocean_means_no_river() {
        // Without ocean, without land, then without any river wanted.
        for (sea_level, river_count) in [(0., 10), (1., 10), (0.5, 0)] {
            let graph = graph(MapSettings {
                sea_level,
                river_count,
                ..seeded(1)
            });
            let context = format!("sea level {sea_level}, {river_count} rivers");
            let ocean = graph.regions.iter().filter(|r| r.ocean).count();
            assert_eq!(ocean > 0, sea_level > 0., "{context}");
            assert!(graph.corners.iter().all(|c| c.river_flow == 0), "{context}");
        }

        // Inland water is not a destination.
        let mut graph = network(&[(0.1, LAKE), (0.5, LAND), (0.9, LAND)], &[[0, 1], [1, 2]]);
        assign_rivers(&mut graph, 1, 10);
        assert_eq!(downhill(&graph), [None; 3]);
        assert_eq!(flows(&graph), [0; 3]);

        // Nor is an ocean out of reach.
        let mut graph = network(&[(0.1, OCEAN), (0.5, LAND), (0.9, LAND)], &[[1, 2]]);
        assign_rivers(&mut graph, 1, 10);
        assert_eq!(flows(&graph), [0; 3]);

        assign_rivers(&mut MapGraph::default(), 1, 10);
        assert_eq!(MapSettings::default().river_count, 10);
    }

    #[test]
    fn sources_are_dry_highlands() {
        for seed in SEEDS {
            let graph = graph(seeded(seed));
            let dry = |c: usize| !touches(&graph, c, |r| r.water || !r.in_map);
            let mut land: Vec<_> = (0..graph.corners.len())
                .filter(|&c| dry(c) && graph.corners[c].downhill.is_some())
                .map(|c| graph.corners[c].elevation)
                .collect();
            land.sort_by(f32::total_cmp);
            // The highest third, rounded up.
            let lowest = land[land.len() - land.len().div_ceil(3)];
            let springs = springs(&graph);
            let sources: Vec<_> = (0..springs.len()).filter(|&c| springs[c] > 0).collect();
            assert_eq!(sources.len(), 10, "seed {seed}");
            for c in sources {
                assert!(dry(c), "seed {seed}: wet source");
                let elevation = graph.corners[c].elevation;
                assert!(elevation >= lowest, "seed {seed}: source at {elevation}");
            }
        }
    }

    #[test]
    fn rivers_do_not_run_straight_into_the_sea() {
        for relief in [ReliefSource::Tectonic, ReliefSource::Noise] {
            for seed in SEEDS {
                let graph = graph(MapSettings {
                    relief,
                    ..seeded(seed)
                });
                let length = |source: usize| {
                    let (mut at, mut length) = (source, 0.);
                    while let Some(next) = graph.corners[at].downhill {
                        length += (graph.corners[at].pos - graph.corners[next].pos).norm();
                        at = next;
                    }
                    length
                };
                let longest = highlands(&graph).into_iter().map(length).fold(0., f32::max);
                let springs = springs(&graph);
                let sources = (0..springs.len()).filter(|&c| springs[c] > 0);
                let shortest = sources.map(length).fold(f32::MAX, f32::min);
                assert!(
                    shortest >= 7.99_f32.min(0.49 * longest),
                    "{relief:?}, seed {seed}: {shortest} long, up to {longest}"
                );
            }
        }
    }

    #[test]
    fn a_river_never_starts_in_a_lake() {
        // The lake 2 is the highest corner.
        let mut graph = network(&[(0.1, OCEAN), (0.5, LAND), (0.9, LAKE)], &[[0, 1], [1, 2]]);
        assign_rivers(&mut graph, 1, 10);
        assert_eq!(flows(&graph), [1, 1, 0]);
    }

    #[test]
    fn the_seed_chooses_the_sources() {
        let mut graph = graph(seeded(1));
        let mut flows_of = |seed, count| {
            assign_rivers(&mut graph, seed, count);
            flows(&graph)
        };
        let ten = flows_of(1, 10);
        assert_eq!(ten, flows_of(1, 10));
        assert_ne!(ten, flows_of(2, 10));
    }

    #[test]
    fn more_rivers_keep_the_terrain_and_the_first_rivers() {
        let [few, many] = [3, 10].map(|river_count| {
            graph(MapSettings {
                river_count,
                ..seeded(1)
            })
        });
        // The rivers only bring moisture: everything else about the regions is kept.
        let terrain = |graph: &MapGraph| {
            let regions = graph.regions.iter().cloned();
            let dried = regions.map(|region| Region {
                moisture: 0.,
                biome: Biome::default(),
                color: [0.; 3],
                ..region
            });
            dried.collect::<Vec<_>>()
        };
        assert!(terrain(&few) == terrain(&many), "the terrain has changed");
        for (few, many) in few.corners.iter().zip(&many.corners) {
            assert_eq!(few.elevation, many.elevation);
            assert!(few.river_flow <= many.river_flow);
        }
        let (few, many) = (springs(&few), springs(&many));
        assert!(few.iter().zip(&many).all(|(few, many)| few <= many));
        let count = |springs: &[i64]| springs.iter().sum::<i64>();
        assert_eq!((count(&few), count(&many)), (3, 10));
    }

    #[test]
    fn new_rivers_replace_the_previous_ones() {
        let mut graph = network(&[(0.1, OCEAN), (0.5, LAND), (0.9, LAND)], &[[0, 1], [1, 2]]);
        assign_rivers(&mut graph, 1, 10);
        assign_rivers(&mut graph, 1, 10);
        assert_eq!(flows(&graph), [1; 3]);

        graph.regions[OCEAN].ocean = false;
        assign_rivers(&mut graph, 1, 10);
        assert_eq!(flows(&graph), [0; 3]);
        assert_eq!(downhill(&graph), [None; 3]);
    }
}
