//! River pass: routes every corner to the ocean, then lets rivers flow from the highlands.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};

use crate::graph::MapGraph;

/// Sets the `downhill` and `river_flow` of every corner of a `MapGraph` whose
/// elevation and water are assigned. `seed: u64` draws the sources of the
/// `count: usize` rivers; a higher count only adds rivers to the previous ones. None starts
/// close to the ocean, see `long_ways`.
pub fn assign_rivers(graph: &mut MapGraph, seed: u64, count: usize) {
    let elevations: Vec<_> = graph.corners.iter().map(|c| c.elevation).collect();
    let drainage = Drainage::new(graph, &elevations);
    let lengths = drainage.lengths(graph);
    for (corner, downhill) in graph.corners.iter_mut().zip(drainage.downhill) {
        corner.downhill = downhill;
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

/// How the water of every corner flows to the ocean.
pub(crate) struct Drainage {
    /// Next corner on the way to the ocean, see `Corner::downhill`.
    pub(crate) downhill: Vec<Option<usize>>,
    /// Ids of the corners with a `downhill`, each one after it, and of those of the ocean
    /// they flow to.
    pub(crate) order: Vec<usize>,
}

impl Drainage {
    /// Priority flood of a `MapGraph` whose water is assigned, over the
    /// `heights: &[f32]` of its corners: starting from the ocean, the lowest corner
    /// reached so far always spreads first. Each corner then drains into the neighbor
    /// that reached it first: the lowest one, unless that one lies in a pit flooded
    /// later. A pit is left by its lowest pass, so a river may climb out of it. Ghost
    /// cells are never crossed.
    pub(crate) fn new(graph: &MapGraph, heights: &[f32]) -> Self {
        let mut downhill = vec![None; heights.len()];
        let mut order = Vec::with_capacity(heights.len());
        // Marking the ghosts as reached keeps the flood out of them.
        let mut reached: Vec<_> = (0..heights.len())
            .map(|c| graph.touches(c, |r| !r.in_map))
            .collect();
        let at = |corner: usize| Reached {
            elevation: heights[corner],
            corner,
        };
        let mouths = (0..heights.len()).filter(|&c| !reached[c] && graph.touches(c, |r| r.ocean));
        let mut mouths: Vec<_> = mouths.collect();
        mouths.iter().for_each(|&c| reached[c] = true);
        // Most of the ocean is far from the land: nothing flows there.
        mouths.retain(|&c| graph.corners[c].adjacent.iter().any(|&next| !reached[next]));
        let mut queue: BinaryHeap<_> = mouths.into_iter().map(at).collect();
        while let Some(Reached { corner: c, .. }) = queue.pop() {
            order.push(c);
            for &next in &graph.corners[c].adjacent {
                if !reached[next] {
                    reached[next] = true;
                    downhill[next] = Some(c);
                    queue.push(at(next));
                }
            }
        }
        Self { downhill, order }
    }

    /// Length of the way of the water from every corner of the `MapGraph` down to the
    /// ocean, in map units: a `f32` each.
    fn lengths(&self, graph: &MapGraph) -> Vec<f32> {
        let mut lengths = vec![0.; self.downhill.len()];
        for &c in &self.order {
            if let Some(next) = self.downhill[c] {
                let step = graph.corners[c].pos - graph.corners[next].pos;
                lengths[c] = lengths[next] + step.norm();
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

/// A corner reached by the flood; the lowest is the greatest, as `BinaryHeap`
/// pops the greatest first.
pub(crate) struct Reached {
    pub(crate) elevation: f32,
    pub(crate) corner: usize,
}

impl Ord for Reached {
    fn cmp(&self, other: &Self) -> Ordering {
        let by_elevation = other.elevation.total_cmp(&self.elevation);
        by_elevation.then(other.corner.cmp(&self.corner))
    }
}

impl PartialOrd for Reached {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Reached {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Reached {}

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
