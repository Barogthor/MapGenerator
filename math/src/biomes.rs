//! Biome pass: spreads moisture from the fresh water, then gives every region a biome.

use std::collections::VecDeque;

use crate::color::RGB;
use crate::graph::{MapGraph, Region};
use crate::map::{MapSettings, MapShape};
use crate::wind::rainfall;

/// Kind of terrain of a region.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Biome {
    #[default]
    Ocean,
    Lake,
    Beach,
    Snow,
    Tundra,
    Bare,
    Scorched,
    Taiga,
    Shrubland,
    TemperateDesert,
    TemperateRainForest,
    TemperateDeciduousForest,
    Grassland,
    TropicalRainForest,
    TropicalSeasonalForest,
    SubtropicalDesert,
    /// Crater of an active volcano.
    Lava,
}

impl Biome {
    /// Every biome: the water, then the land from low to high, and what the volcanoes leave.
    pub const ALL: [Self; 17] = [
        Self::Ocean,
        Self::Lake,
        Self::Beach,
        Self::SubtropicalDesert,
        Self::TropicalSeasonalForest,
        Self::TropicalRainForest,
        Self::TemperateDesert,
        Self::TemperateDeciduousForest,
        Self::TemperateRainForest,
        Self::Grassland,
        Self::Shrubland,
        Self::Taiga,
        Self::Tundra,
        Self::Snow,
        Self::Bare,
        Self::Scorched,
        Self::Lava,
    ];

    /// Returns the `RGB` color of the biome. That of the ocean is its
    /// lightest shade, at the sea level.
    pub fn color(self) -> RGB {
        match self {
            Self::Ocean => RGB::new(48, 64, 127),
            Self::Lake => FRESH_WATER_COLOR,
            Self::Beach => RGB::new(245, 224, 158),
            Self::Snow => RGB::new(245, 248, 252),
            Self::Tundra => RGB::new(187, 187, 170),
            Self::Bare => RGB::new(136, 136, 136),
            Self::Scorched => RGB::new(85, 85, 85),
            Self::Taiga => RGB::new(94, 128, 108),
            Self::Shrubland => RGB::new(150, 160, 110),
            Self::TemperateDesert => RGB::new(201, 210, 155),
            Self::TemperateRainForest => RGB::new(50, 115, 95),
            Self::TemperateDeciduousForest => RGB::new(103, 148, 89),
            Self::Grassland => RGB::new(145, 185, 85),
            Self::TropicalRainForest => RGB::new(35, 100, 65),
            Self::TropicalSeasonalForest => RGB::new(75, 145, 60),
            Self::SubtropicalDesert => RGB::new(215, 180, 125),
            Self::Lava => RGB::new(232, 72, 18),
        }
    }
}

/// Color of the lakes and rivers.
pub const FRESH_WATER_COLOR: RGB = RGB {
    r: 0.35,
    g: 0.65,
    b: 0.85,
};

/// Biomes of the land, from low to high elevation, then from dry to wet.
const LAND_BIOMES: [[Biome; 6]; 4] = {
    use Biome::*;
    [
        [
            SubtropicalDesert,
            Grassland,
            TropicalSeasonalForest,
            TropicalSeasonalForest,
            TropicalRainForest,
            TropicalRainForest,
        ],
        [
            TemperateDesert,
            Grassland,
            Grassland,
            TemperateDeciduousForest,
            TemperateDeciduousForest,
            TemperateRainForest,
        ],
        [
            TemperateDesert,
            TemperateDesert,
            Shrubland,
            Shrubland,
            Taiga,
            Taiga,
        ],
        [Scorched, Bare, Tundra, Snow, Snow, Snow],
    ]
};

/// Shares of the land lying below each elevation zone but the lowest: the higher
/// the zone, the smaller. They come from the elevation distribution and the
/// thresholds of Amit Patel's mapgen2.
const ELEVATION_ZONES: [f32; 3] = [0.49, 0.82, 0.94];

/// Share of the moisture left one map unit away from the fresh water.
const MOISTURE_DECAY: f32 = 0.9;

/// Sets the `moisture` of every corner and region of a `MapGraph` whose water
/// and rivers are assigned, from its `MapSettings`. With fresh water or wind, the
/// corners of the land are spread evenly over `[0, 1]`, so that any map has as much
/// dry land as wet land. The wind does not blow on a planet.
pub fn assign_moisture(graph: &mut MapGraph, settings: &MapSettings) {
    let mut moisture = raw_moisture(graph, settings.cell_side());
    let mut land: Vec<_> = (0..moisture.len())
        .filter(|&c| graph.touches(c, Region::is_land))
        .collect();
    // A wind blowing one way has no meaning around a planet.
    if settings.wind > 0. && settings.shape == MapShape::Flat {
        let rain = rainfall(graph, settings.wind_angle, settings.sea_level);
        let rain: Vec<_> = land.iter().map(|&c| corner_rain(graph, &rain, c)).collect();
        let fresh: Vec<_> = land.iter().map(|&c| moisture[c]).collect();
        // Rain and distance to the fresh water have no common scale: their ranks do.
        let (rain, fresh) = (shares_below(&rain), shares_below(&fresh));
        for (i, &c) in land.iter().enumerate() {
            moisture[c] = settings.wind * rain[i] + (1. - settings.wind) * fresh[i];
        }
    }
    // Ranking a map without any moisture would make some of its land wet.
    if moisture.iter().any(|&m| m > 0.) {
        // The sort is stable: equally wet corners stay ordered by id.
        land.sort_by(|&a, &b| moisture[a].total_cmp(&moisture[b]));
        let last = land.len().saturating_sub(1).max(1) as f32;
        for (rank, c) in land.into_iter().enumerate() {
            moisture[c] = rank as f32 / last;
        }
    }
    for region in &mut graph.regions {
        let corners = region.corners.iter().map(|&c| moisture[c]);
        region.moisture = corners.sum::<f32>() / region.corners.len().max(1) as f32;
    }
    for (corner, moisture) in graph.corners.iter_mut().zip(moisture) {
        corner.moisture = moisture;
    }
}

/// Rain on a corner of the land: the mean of the `rain: &[f32]` of the land around it.
fn corner_rain(graph: &MapGraph, rain: &[f32], corner: usize) -> f32 {
    let touched = graph.corners[corner].touches.iter();
    let land = touched.filter(|&&r| graph.regions[r].is_land());
    let (count, sum) = land.fold((0, 0.), |(count, sum), &r| (count + 1, sum + rain[r]));
    sum / count as f32
}

/// Share of the other values lying below each one, in `[0, 1]`: equal values get the
/// same share, null when they are all equal.
fn shares_below(values: &[f32]) -> Vec<f32> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    let last = values.len().saturating_sub(1).max(1) as f32;
    let share = |value: &f32| sorted.partition_point(|v| v < value) as f32 / last;
    values.iter().map(share).collect()
}

/// Moisture of every corner before its redistribution: 1 on lakes and rivers,
/// then a constant decay per step from the nearest one, across land and sea. A
/// step counts for a whole `cell_side: f32`, whatever the length of its edge.
fn raw_moisture(graph: &MapGraph, cell_side: f32) -> Vec<f32> {
    let decay = MOISTURE_DECAY.powf(cell_side);
    let mut moisture = vec![0.; graph.corners.len()];
    let mut queue = VecDeque::new();
    for (c, corner) in graph.corners.iter().enumerate() {
        if corner.river_flow > 0 || graph.touches(c, |r| r.water && !r.ocean) {
            moisture[c] = 1.;
            queue.push_back(c);
        }
    }
    while let Some(c) = queue.pop_front() {
        for &next in &graph.corners[c].adjacent {
            // The nearest source comes first: a corner is never reached wetter later.
            let decayed = moisture[c] * decay;
            if decayed > moisture[next] {
                moisture[next] = decayed;
                queue.push_back(next);
            }
        }
    }
    moisture
}

/// Sets the `biome` of every region of a `MapGraph` whose elevation, water and
/// moisture are assigned. Ghost land, which is never drawn, is left as it is.
pub fn assign_biomes(graph: &mut MapGraph) {
    let land = graph.regions.iter().filter(|region| region.is_land());
    let mut elevations: Vec<_> = land.map(|region| region.elevation).collect();
    elevations.sort_by(f32::total_cmp);
    for region in &mut graph.regions {
        if region.ocean {
            region.biome = Biome::Ocean;
        } else if region.water {
            region.biome = Biome::Lake;
        } else if region.in_map {
            // Zone of the land by elevation rank, equal elevations staying together.
            let lower = elevations.partition_point(|&e| e < region.elevation);
            let rank = lower as f32 / elevations.len() as f32;
            let height = ELEVATION_ZONES.iter().filter(|&&z| rank >= z).count();
            // Sixth of the moisture range: the ranks have already spread the land over it.
            let wetness = ((6. * region.moisture) as usize).min(5);
            region.biome = if region.coast && height == 0 {
                Biome::Beach
            } else {
                LAND_BIOMES[height][wetness]
            };
        }
    }
    cover_volcanoes(graph);
}

/// Covers the active volcanoes of a `MapGraph` out of the water with dark rock, around a
/// crater of lava.
fn cover_volcanoes(graph: &mut MapGraph) {
    /// Share of the radius of a volcano that the rock covers: any wider, those by the sea
    /// would fall into it as black cliffs.
    const ROCK: f32 = 0.2;

    for volcano in graph.volcanoes.iter().filter(|v| v.active) {
        let center = &graph.regions[volcano.region];
        if center.water {
            continue;
        }
        let (site, neighbors) = (center.site, center.neighbors.clone());
        // In relief, the corners by the water are at its level: the lava would lie on a cliff.
        let inland = !neighbors.iter().any(|&id| graph.regions[id].water);
        for region in graph.regions.iter_mut().filter(|r| r.is_land()) {
            if (region.site - site).norm() < ROCK * volcano.radius {
                region.biome = Biome::Scorched;
            }
        }
        // The cells may be larger than that.
        for id in neighbors {
            let region = &mut graph.regions[id];
            if region.is_land() {
                region.biome = Biome::Scorched;
            }
        }
        if inland {
            graph.regions[volcano.region].biome = Biome::Lava;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Biome::*;
    use super::*;
    use crate::graph::Corner;
    use crate::map::{new_map, MapSettings, ReshapingFn};
    use crate::Boundary;
    use nalgebra_glm::{vec3, Vec2};

    const SEEDS: std::ops::RangeInclusive<u64> = 1..=20;

    /// Matrix of the design: from high to low elevation, then from wet to dry.
    const DESIGN: [[Biome; 6]; 4] = [
        [Snow, Snow, Snow, Tundra, Bare, Scorched],
        [
            Taiga,
            Taiga,
            Shrubland,
            Shrubland,
            TemperateDesert,
            TemperateDesert,
        ],
        [
            TemperateRainForest,
            TemperateDeciduousForest,
            TemperateDeciduousForest,
            Grassland,
            Grassland,
            TemperateDesert,
        ],
        [
            TropicalRainForest,
            TropicalRainForest,
            TropicalSeasonalForest,
            TropicalSeasonalForest,
            Grassland,
            SubtropicalDesert,
        ],
    ];

    /// Regions of the graphs made by `row`.
    const LAND: usize = 0;
    const OCEAN: usize = 1;
    const LAKE: usize = 2;
    const GHOST: usize = 3;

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

    fn region(in_map: bool, water: bool, ocean: bool) -> Region {
        Region {
            in_map,
            water,
            ocean,
            ..Region::default()
        }
    }

    /// Corners in a row, each linked to the next one and lying inside the given region.
    fn row(corners: &[usize]) -> MapGraph {
        let mut graph = MapGraph {
            plates: vec![],
            volcanoes: vec![],
            regions: vec![
                region(true, false, false),
                region(true, true, true),
                region(true, true, false),
                region(false, false, false),
            ],
            corners: vec![],
        };
        for (c, &region) in corners.iter().enumerate() {
            graph.regions[region].corners.push(c);
            graph.corners.push(Corner {
                adjacent: (c.saturating_sub(1)..=c + 1)
                    .filter(|&d| d != c && d < corners.len())
                    .collect(),
                touches: [region; 3],
                ..Corner::default()
            });
        }
        graph
    }

    fn moistures(graph: &MapGraph) -> Vec<f32> {
        graph.corners.iter().map(|c| c.moisture).collect()
    }

    fn assert_close(actual: &[f32], expected: &[f32], context: &str) {
        assert_eq!(actual.len(), expected.len(), "{context}");
        for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
            assert!((a - b).abs() < 1e-5, "{context}: {a} at {i}, not {b}");
        }
    }

    fn is_lake(region: &Region) -> bool {
        region.water && !region.ocean
    }

    fn touches(graph: &MapGraph, corner: usize, predicate: fn(&Region) -> bool) -> bool {
        let touched = graph.corners[corner].touches;
        touched.iter().any(|&i| predicate(&graph.regions[i]))
    }

    /// Ids of the corners around at least one land region of the map.
    fn land_corners(graph: &MapGraph) -> Vec<usize> {
        (0..graph.corners.len())
            .filter(|&c| touches(graph, c, |r| r.in_map && !r.water))
            .collect()
    }

    fn land_regions(graph: &MapGraph) -> Vec<&Region> {
        let regions = graph.regions.iter();
        regions.filter(|r| r.in_map && !r.water).collect()
    }

    #[test]
    fn moisture_decays_from_fresh_water() {
        // A lake, a river at the other end, and salt water in between.
        let mut graph = row(&[LAKE, LAND, LAND, LAND, OCEAN, LAND, LAND]);
        graph.corners[6].river_flow = 1;
        let expected = [1., 0.9, 0.81, 0.729, 0.81, 0.9, 1.];
        assert_close(&raw_moisture(&graph, 1.), &expected, "row");

        // The ocean and the ghosts are no source, even when the water is out of reach.
        let mut graph = row(&[LAKE, LAND, OCEAN, GHOST, LAND]);
        graph.corners[1].adjacent = vec![0];
        graph.corners[2].adjacent = vec![3];
        assert_close(&raw_moisture(&graph, 1.), &[1., 0.9, 0., 0., 0.], "cut row");

        let (mut lakes, mut rivers) = (0, 0);
        for seed in SEEDS {
            for reshape_fn in [ReshapingFn::Linear, ReshapingFn::Input] {
                let graph = self::graph(MapSettings {
                    reshape_fn,
                    ..seeded(seed)
                });
                // Steps from every corner to its nearest source, one ring at a time.
                let mut steps: Vec<Option<i32>> = (0..graph.corners.len())
                    .map(|c| {
                        let river = graph.corners[c].river_flow > 0;
                        let lake = touches(&graph, c, is_lake);
                        rivers += usize::from(river);
                        lakes += usize::from(lake);
                        (river || lake).then_some(0)
                    })
                    .collect();
                for ring in 1.. {
                    let reached: Vec<_> = (0..steps.len())
                        .filter(|&c| steps[c].is_none())
                        .filter(|&c| {
                            let mut adjacent = graph.corners[c].adjacent.iter();
                            adjacent.any(|&d| steps[d] == Some(ring - 1))
                        })
                        .collect();
                    if reached.is_empty() {
                        break;
                    }
                    for c in reached {
                        steps[c] = Some(ring);
                    }
                }
                let expected: Vec<_> = steps
                    .iter()
                    .map(|steps| steps.map_or(0., |n| 0.9f32.powi(n)))
                    .collect();
                let context = format!("seed {seed}, {reshape_fn:?}");
                assert_close(&raw_moisture(&graph, 1.), &expected, &context);
            }
        }
        assert!(lakes > 0 && rivers > 0, "a kind of source was not checked");
    }

    /// Raw moisture of the salt water, the only one left by the ranking, with its
    /// distance in map units to the nearest corner of fresh water. One corner in
    /// `step: usize` is sampled.
    fn salt_moistures(size: u32, seed: u64, step: usize) -> Vec<(f32, f32)> {
        let graph = graph(MapSettings {
            size,
            ..seeded(seed)
        });
        let pos = |c: usize| (graph.corners[c].pos.x, graph.corners[c].pos.y);
        let is_fresh = |&c: &usize| graph.corners[c].river_flow > 0 || touches(&graph, c, is_lake);
        let fresh: Vec<_> = (0..graph.corners.len()).filter(is_fresh).map(pos).collect();
        let salt = (0..graph.corners.len())
            .filter(|&c| !touches(&graph, c, |r| r.in_map && !r.water))
            .step_by(step);
        salt.map(|c| {
            let (x, y) = pos(c);
            let mut nearest = f32::MAX;
            for &(fx, fy) in &fresh {
                nearest = nearest.min((fx - x) * (fx - x) + (fy - y) * (fy - y));
            }
            (nearest.sqrt(), graph.corners[c].moisture)
        })
        .collect()
    }

    /// Mean of the `salt_moistures` of six maps, by distance rounded to a map unit.
    fn moisture_by_distance(size: u32, step: usize) -> [f32; 16] {
        let mut sums = [(0., 0); 16];
        // One thread per map: the largest ones are slow to generate.
        std::thread::scope(|scope| {
            let maps = [1, 2, 3, 4, 5, 6]
                .map(|seed| scope.spawn(move || salt_moistures(size, seed, step)));
            for (distance, moisture) in maps.into_iter().flat_map(|map| map.join().unwrap()) {
                if let Some((sum, count)) = sums.get_mut(distance.round() as usize) {
                    *sum += moisture;
                    *count += 1;
                }
            }
        });
        sums.map(|(sum, count)| {
            assert!(count >= 20, "size {size}: {sums:?}");
            sum / count as f32
        })
    }

    #[test]
    fn moisture_does_not_depend_on_the_size() {
        // The sampling gives both sizes as many corners.
        let (coarse, fine) = (moisture_by_distance(64, 1), moisture_by_distance(192, 9));
        assert_ne!(coarse, fine, "the size is ignored: nothing was checked");
        for (distance, (coarse, fine)) in coarse.iter().zip(&fine).enumerate() {
            let gap = (coarse - fine).abs();
            assert!(
                gap <= 0.1,
                "{coarse} at size 64, {fine} at 192, {distance} units from the water"
            );
        }
    }

    #[test]
    fn moisture_decays_from_fresh_water_and_is_null_without_it() {
        let mut graph = row(&[OCEAN, LAND, LAND, LAND]);
        graph.corners[2].moisture = 0.7;
        graph.regions[LAND].moisture = 0.7;
        assign_moisture(&mut graph, &MapSettings::default());
        assert_eq!(moistures(&graph), [0.; 4]);
        assert_eq!(graph.regions[LAND].moisture, 0.);

        // No river wanted, then no ocean to flow to.
        let mut checked = 0;
        for seed in SEEDS {
            for (sea_level, river_count) in [(0.5, 0), (0., 10)] {
                let graph = self::graph(MapSettings {
                    sea_level,
                    river_count,
                    ..seeded(seed)
                });
                if graph.regions.iter().any(is_lake) {
                    continue;
                }
                checked += 1;
                let dry = [Scorched, TemperateDesert, SubtropicalDesert, Beach];
                for region in land_regions(&graph) {
                    assert_eq!(region.moisture, 0., "seed {seed}");
                    let biome = region.biome;
                    assert!(dry.contains(&biome), "seed {seed}: {biome:?}");
                }
            }
        }
        assert!(checked > 20, "only {checked} maps without fresh water");
    }

    #[test]
    fn moisture_ranks_are_uniform() {
        // Corners 1 and 3 are as wet: the lowest id comes first.
        let mut graph = row(&[LAND, LAND, LAND, LAND, OCEAN]);
        graph.corners[2].river_flow = 1;
        assign_moisture(&mut graph, &MapSettings::default());
        // The salt water keeps its raw moisture, two steps away from the river.
        let expected = [0., 1. / 3., 1., 2. / 3., 0.81];
        assert_close(&moistures(&graph), &expected, "ranks");

        for seed in SEEDS {
            let graph = self::graph(seeded(seed));
            let raw = raw_moisture(&graph, 1.);
            let mut land = land_corners(&graph);
            assert!(land.len() > 100, "seed {seed}: {} corners", land.len());
            // A stable sort: the ids stay in order among equals.
            land.sort_by(|&a, &b| raw[a].total_cmp(&raw[b]));
            let last = (land.len() - 1) as f32;
            let expected: Vec<_> = (0..land.len()).map(|rank| rank as f32 / last).collect();
            let actual: Vec<_> = land.iter().map(|&c| graph.corners[c].moisture).collect();
            assert_close(&actual, &expected, &format!("seed {seed}"));
        }
    }

    #[test]
    fn the_moisture_of_a_region_is_the_mean_of_its_corners() {
        let graph = graph(seeded(1));
        let mut wettest = 0f32;
        for region in graph.regions.iter().filter(|r| r.in_map) {
            let corners = region.corners.iter().map(|&c| graph.corners[c].moisture);
            let mean = corners.sum::<f32>() / region.corners.len() as f32;
            assert_close(&[region.moisture], &[mean], "region");
            wettest = wettest.max(region.moisture);
        }
        assert!(wettest > 0.9, "the wettest region is at {wettest}");
    }

    #[test]
    fn a_single_land_corner_has_a_finite_moisture() {
        let mut graph = row(&[LAKE, LAND, OCEAN]);
        assign_moisture(&mut graph, &MapSettings::default());
        assert_eq!(graph.corners[1].moisture, 0.);
        assert_eq!(graph.regions[LAND].moisture, 0.);
        assert_eq!(graph.regions[LAKE].moisture, 1.);
    }

    #[test]
    fn a_map_without_land_has_no_land_biome() {
        let graph = graph(MapSettings {
            sea_level: 1.,
            ..seeded(1)
        });
        assert!(land_regions(&graph).is_empty());
        let mut cells = graph.regions.iter().filter(|r| r.in_map);
        assert!(cells.all(|r| r.biome == Ocean));

        let mut empty = MapGraph::default();
        assign_moisture(&mut empty, &MapSettings::default());
        assign_biomes(&mut empty);
        assert_eq!(empty, MapGraph::default());

        // The land of the ghosts is not on the map.
        let mut graph = row(&[LAKE, GHOST]);
        assign_moisture(&mut graph, &MapSettings::default());
        assign_biomes(&mut graph);
        assert_eq!(graph.regions[LAKE].biome, Lake);
    }

    #[test]
    fn moisture_ignores_the_elevation() {
        // `Input` ignores the distance, leaving elevation as a function of noise only.
        for seed in SEEDS {
            let mut graph = graph(MapSettings {
                reshape_fn: ReshapingFn::Input,
                ..seeded(seed)
            });
            let before = moistures(&graph);
            assert!(before.iter().any(|&m| m > 0.), "seed {seed}: dry map");
            for corner in &mut graph.corners {
                corner.elevation = 1. - corner.elevation;
            }
            for region in &mut graph.regions {
                region.elevation = 1. - region.elevation;
            }
            assign_moisture(&mut graph, &MapSettings::default());
            assert_eq!(moistures(&graph), before, "seed {seed}");
        }
    }

    /// Land of the map with a given elevation, moisture and coast.
    fn land(elevation: f32, moisture: f32, coast: bool) -> Region {
        Region {
            elevation,
            moisture,
            coast,
            ..region(true, false, false)
        }
    }

    fn biomes(regions: Vec<Region>) -> Vec<Biome> {
        let mut graph = MapGraph {
            plates: vec![],
            volcanoes: vec![],
            regions,
            corners: vec![],
        };
        assign_biomes(&mut graph);
        graph.regions.iter().map(|r| r.biome).collect()
    }

    /// One elevation per zone, and the number of regions out of 100 lying in it.
    const HEIGHTS: [f32; 4] = [0.9, 0.8, 0.7, 0.6];
    const SHARES: [usize; 4] = [6, 12, 33, 49];

    /// Biomes of the regions, on a land of 100 regions following `SHARES`. The
    /// regions must include as many of each of the `HEIGHTS`.
    fn biomes_among_100(mut regions: Vec<Region>) -> Vec<Biome> {
        let count = regions.len();
        for (elevation, share) in HEIGHTS.into_iter().zip(SHARES) {
            let fillers = share - count / 4;
            regions.extend((0..fillers).map(|_| land(elevation, 0., false)));
        }
        let mut biomes = biomes(regions);
        biomes.truncate(count);
        biomes
    }

    #[test]
    fn biome_matrix() {
        // One region per cell of the matrix, in the order of the design.
        let mut regions = vec![];
        for elevation in HEIGHTS {
            for moisture in [5.5, 4.5, 3.5, 2.5, 1.5, 0.5] {
                regions.push(land(elevation, moisture / 6., false));
            }
        }
        assert_eq!(biomes_among_100(regions.clone()), DESIGN.concat());

        // Neither the water nor the ghosts shift the zones of the land.
        for (elevation, share) in HEIGHTS.into_iter().zip(SHARES) {
            regions.extend((6..share).map(|_| land(elevation, 0., false)));
        }
        for (elevation, flags) in [
            (0.1, (true, true, true)),
            (0.2, (true, true, false)),
            (0., (false, false, false)),
            (1., (false, false, false)),
        ] {
            let (in_map, water, ocean) = flags;
            regions.extend((0..20).map(|_| Region {
                elevation,
                ..region(in_map, water, ocean)
            }));
        }
        let biomes = biomes(regions);
        assert_eq!(biomes[..24], DESIGN.concat());
        assert_eq!(biomes[100..140], [[Ocean; 20], [Lake; 20]].concat());
    }

    #[test]
    fn biome_matrix_includes_the_ends_of_each_zone() {
        // A sixth starts at its lower bound.
        let row = |moisture| biomes_among_100(HEIGHTS.map(|e| land(e, moisture, false)).to_vec());
        let column = |wetness: usize| DESIGN.map(|row| row[wetness]);
        assert_eq!(row(1.), column(0));
        assert_eq!(row(0.5), column(2));
        assert_eq!(row(0.4999), column(3));
        assert_eq!(row(0.), column(5));

        // So does a height zone: the 95th of 100 regions is the first of the highest.
        let slope = (0..100).map(|i| land(i as f32, 1., false)).collect();
        let slope = biomes(slope);
        for (i, below, above) in [
            (49, TropicalRainForest, TemperateRainForest),
            (82, TemperateRainForest, Taiga),
            (94, Taiga, Snow),
        ] {
            assert_eq!(slope[i - 1..=i], [below, above], "region {i}");
        }

        // A plateau is a single zone, the lowest when nothing lies below.
        let plateau = biomes(vec![land(0.7, 0., false); 8]);
        assert_eq!(plateau, [SubtropicalDesert; 8]);
    }

    #[test]
    fn biome_matrix_leaves_the_low_coasts_to_the_beach() {
        let coasts = HEIGHTS.map(|e| land(e, 1., true));
        assert_eq!(
            biomes_among_100(coasts.to_vec()),
            [Snow, Taiga, TemperateRainForest, Beach]
        );
    }

    #[test]
    fn biome_matrix_covers_real_maps() {
        let mut seen = vec![];
        for seed in SEEDS {
            let graph = graph(seeded(seed));
            let land = land_regions(&graph);
            for region in graph.regions.iter().filter(|r| r.in_map) {
                let lower = land.iter().filter(|r| r.elevation < region.elevation);
                let height = lower.count() as f32 / land.len() as f32;
                let expected = if region.ocean {
                    Ocean
                } else if region.water {
                    Lake
                } else if region.coast && height < 0.49 {
                    Beach
                } else {
                    let row = match height {
                        h if h < 0.49 => 3,
                        h if h < 0.82 => 2,
                        h if h < 0.94 => 1,
                        _ => 0,
                    };
                    let column = 5 - ((6. * region.moisture) as usize).min(5);
                    DESIGN[row][column]
                };
                assert_eq!(region.biome, expected, "seed {seed}: {:?}", region.site);
                if !seen.contains(&expected) {
                    seen.push(expected);
                }
            }
        }
        assert_eq!(seen.len(), 16, "biomes never met: {seen:?}");
    }

    #[test]
    fn biome_matrix_colors_the_map() {
        let gap = |a: [f32; 3], b: [f32; 3]| {
            let gaps = a.iter().zip(&b).map(|(a, b)| (a - b).abs());
            gaps.sum::<f32>()
        };
        let mut palette: Vec<Biome> = vec![Beach, Lake];
        for biome in DESIGN.concat() {
            if !palette.contains(&biome) {
                palette.push(biome);
            }
        }
        assert_eq!(palette.len(), 15);
        for (i, a) in palette.iter().enumerate() {
            for b in &palette[..i] {
                let gap = gap(a.color().into(), b.color().into());
                assert!(gap > 0.15, "{a:?} looks like {b:?}: {gap}");
            }
        }

        for seed in SEEDS {
            let graph = graph(seeded(seed));
            let mut depths = vec![];
            for region in graph.regions.iter().filter(|r| r.in_map) {
                if region.ocean {
                    depths.push((region.elevation, region.color));
                    for biome in &palette {
                        let gap = gap(region.color, biome.color().into());
                        assert!(gap > 0.15, "{biome:?} looks like the ocean: {gap}");
                    }
                } else {
                    let expected: [f32; 3] = region.biome.color().into();
                    assert_eq!(region.color, expected, "{:?}", region.biome);
                }
            }
            // The deeper, the darker.
            depths.sort_by(|a, b| a.0.total_cmp(&b.0));
            let shades: Vec<_> = depths.iter().map(|d| d.1.iter().sum::<f32>()).collect();
            assert!(shades.is_sorted(), "seed {seed}");
            assert!(shades[shades.len() - 1] - shades[0] > 0.2, "seed {seed}");
        }
    }

    fn windy(seed: u64, wind: f32, wind_angle: f32) -> MapSettings {
        MapSettings {
            wind,
            wind_angle,
            ..seeded(seed)
        }
    }

    #[test]
    fn shares_below_give_equal_values_the_same_share() {
        assert_eq!(
            shares_below(&[3., 1., 3., 2., 7.]),
            [0.5, 0., 0.5, 0.25, 1.]
        );
        assert_eq!(shares_below(&[4., 4., 4.]), [0.; 3]);
        assert_eq!(shares_below(&[4.]), [0.]);
        assert!(shares_below(&[]).is_empty());
    }

    #[test]
    fn no_wind_is_the_default_and_leaves_the_moisture_to_the_fresh_water() {
        assert_eq!(MapSettings::default().wind, 0.);
        for seed in SEEDS {
            let [calm, turned, windy] = [
                windy(seed, 0., 0.),
                windy(seed, 0., 135.),
                windy(seed, 0.01, 0.),
            ]
            .map(graph);
            assert!(calm == turned, "seed {seed}: the angle counts without wind");
            assert_ne!(moistures(&calm), moistures(&windy), "seed {seed}");
        }
    }

    /// Mean moisture of the land of a map whose ground rises along the wind, then of the
    /// land whose ground falls, the steepest fifth of each.
    fn moisture_by_slope(graph: &MapGraph, wind_angle: f32) -> [f32; 2] {
        let (sin, cos) = wind_angle.to_radians().sin_cos();
        let wind = vec3(cos, sin, 0.);
        let mut slopes = vec![];
        for region in land_regions(graph) {
            let upwind = region.neighbors.iter().map(|&n| &graph.regions[n]);
            let upwind = upwind.filter(|n| (region.site - n.site).dot(&wind) > 0.);
            let (count, sum) = upwind.fold((0, 0.), |(count, sum), n| {
                (count + 1, sum + if n.water { 0.5 } else { n.elevation })
            });
            if count > 0 {
                slopes.push((region.elevation - sum / count as f32, region.moisture));
            }
        }
        slopes.sort_by(|a, b| a.0.total_cmp(&b.0));
        let fifth = slopes.len() / 5;
        assert!(fifth > 20, "only {} slopes", slopes.len());
        let mean = |slopes: &[(f32, f32)]| slopes.iter().map(|s| s.1).sum::<f32>() / fifth as f32;
        [
            mean(&slopes[slopes.len() - fifth..]),
            mean(&slopes[..fifth]),
        ]
    }

    #[test]
    fn the_wind_wets_the_slopes_it_climbs_and_dries_those_behind() {
        for seed in SEEDS {
            for wind_angle in [0., 90., 180., 225.] {
                let settings = windy(seed, 1., wind_angle);
                let [windward, leeward] = moisture_by_slope(&graph(settings), wind_angle);
                assert!(
                    windward > leeward + 0.2,
                    "seed {seed}, wind to {wind_angle}: {windward} up, {leeward} down"
                );
                // Without wind, the slopes facing it are not that much wetter.
                let [up, down] = moisture_by_slope(&graph(seeded(seed)), wind_angle);
                assert!(
                    windward - leeward > up - down + 0.2,
                    "seed {seed}, no wind to {wind_angle}: {up} up, {down} down"
                );
            }
        }
    }

    #[test]
    fn the_wind_wets_the_plates_too() {
        for seed in 1..=3 {
            let settings = MapSettings {
                relief: crate::map::ReliefSource::Tectonic,
                ..windy(seed, 1., 0.)
            };
            let [windward, leeward] = moisture_by_slope(&graph(settings), 0.);
            assert!(
                windward > leeward + 0.2,
                "seed {seed}: {windward}, {leeward}"
            );
        }
    }

    #[test]
    fn the_wind_keeps_the_ranks_uniform_and_follows_its_share() {
        for seed in SEEDS {
            let [calm, mild, strong] = [0., 0.5, 1.].map(|wind| graph(windy(seed, wind, 45.)));
            for graph in [&mild, &strong] {
                let mut actual: Vec<_> = land_corners(graph)
                    .iter()
                    .map(|&c| graph.corners[c].moisture)
                    .collect();
                actual.sort_by(f32::total_cmp);
                let last = (actual.len() - 1) as f32;
                let expected: Vec<_> = (0..actual.len()).map(|rank| rank as f32 / last).collect();
                assert_close(&actual, &expected, &format!("seed {seed}"));
            }
            // A mild wind leaves the land closer to its moisture without wind.
            let gap = |windy: &MapGraph| {
                let gaps = calm.regions.iter().zip(&windy.regions);
                gaps.map(|(a, b)| (a.moisture - b.moisture).abs())
                    .sum::<f32>()
            };
            assert!(gap(&mild) < gap(&strong), "seed {seed}");
        }
    }

    #[test]
    fn the_wind_brings_moisture_without_fresh_water() {
        let mut checked = 0;
        for seed in SEEDS {
            let graph = self::graph(MapSettings {
                river_count: 0,
                ..windy(seed, 0.3, 0.)
            });
            if graph.regions.iter().any(is_lake) {
                continue;
            }
            checked += 1;
            let land = land_regions(&graph);
            let wet = land.iter().filter(|r| r.moisture > 0.5).count();
            assert!(wet > land.len() / 4, "seed {seed}: {wet} wet regions");
        }
        assert!(checked > 5, "only {checked} maps without fresh water");
    }
}
