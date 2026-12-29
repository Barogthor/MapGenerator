//! Biome pass: spreads moisture from the fresh water, then gives every region a biome over the
//! year, whose ice and snow follow the seasons.

use std::collections::VecDeque;

use crate::climate::FREEZING;
use crate::color::RGB;
use crate::graph::{MapGraph, Region};
use crate::map::{MapSettings, MapShape};
use crate::wind::{planet_rainfall, rainfall, PlanetWinds};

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
    /// Ocean or lake under the freezing point, on a planet.
    Ice,
}

impl Biome {
    /// Every biome: the water, then the land from low to high, the ice next to the snow, and
    /// what the volcanoes leave.
    pub const ALL: [Self; 18] = [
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
        Self::Ice,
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
            Self::Ice => RGB::new(176, 212, 232),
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

/// Biomes of the land, from low to high elevation on a flat map and from hot to frozen on a
/// planet, then from dry to wet.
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

/// Temperatures under which the land of a planet leaves each zone but the coldest: at sea
/// level with the default settings, those of latitudes of about 32°, 47° and 65°. The land
/// freezes with the water. In decreasing order.
const TEMPERATURE_ZONES: [f32; 3] = [0.75, 0.7, FREEZING];

/// Share of the moisture left one map unit away from the fresh water.
const MOISTURE_DECAY: f32 = 0.9;

/// Distance around a cell over which the relief tells a mountain from a plain or a plateau.
const MOUNTAIN_REACH: f32 = 2.;

/// Difference of elevation of the land within that distance, from which it is a mountain.
const MOUNTAIN_RELIEF: f32 = 0.2;

/// Sets the `moisture` of every corner and region of a `MapGraph` whose water
/// and rivers are assigned, and the temperature too on a planet, from its `MapSettings`.
/// With rain, or with fresh water and a wind below 1, the corners of the land are spread
/// evenly over `[0, 1]`: as much dry land as wet land. Otherwise it is all dry, like a planet
/// whose water is all frozen under a wind of 1, whatever its lakes and rivers.
pub fn assign_moisture(graph: &mut MapGraph, settings: &MapSettings) {
    let mut moisture = raw_moisture(graph, settings.cell_side());
    let mut land: Vec<_> = (0..moisture.len())
        .filter(|&c| graph.touches(c, Region::is_land))
        .collect();
    if settings.shape == MapShape::Planet {
        // Far behind the ice, no rain falls at all: the sort of the ranks is stable, and
        // leaves that land in the order of the fresh water instead of that of the ids.
        land.sort_by(|&a, &b| moisture[a].total_cmp(&moisture[b]));
    }
    if settings.wind > 0. {
        let rain = match settings.shape {
            MapShape::Flat => rainfall(graph, settings.wind_angle, settings.sea_level),
            MapShape::Planet => {
                planet_rainfall(graph, settings.sea_level, &PlanetWinds::new(settings))
            }
        };
        let rain: Vec<_> = land.iter().map(|&c| corner_rain(graph, &rain, c)).collect();
        let fresh: Vec<_> = land.iter().map(|&c| moisture[c]).collect();
        // Rain and distance to the fresh water have no common scale: their ranks do.
        let (rain, fresh) = (shares_below(&rain), shares_below(&fresh));
        for (i, &c) in land.iter().enumerate() {
            moisture[c] = settings.wind * rain[i] + (1. - settings.wind) * fresh[i];
        }
    }
    // Ranking a land without any moisture would make some of it wet: a strong wind from a
    // frozen ocean leaves none, whatever the lakes.
    if land.iter().any(|&c| moisture[c] > 0.) {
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

/// Sets the `biome` over the year and the `mountain` of every region of a `MapGraph` whose
/// elevation, water and moisture are assigned, from its `MapSettings`. On a planet, whose
/// temperature is assigned too, the zone of the land comes from it instead of the elevation,
/// the frozen land is never of rock but of snow on the mountains, however dry, and the cold
/// water is ice. Ghost land, which is never drawn, is left as it is.
pub fn assign_biomes(graph: &mut MapGraph, settings: &MapSettings) {
    let on_planet = settings.shape == MapShape::Planet;
    let land = graph.regions.iter().filter(|region| region.is_land());
    let mut elevations: Vec<_> = land.map(|region| region.elevation).collect();
    elevations.sort_by(f32::total_cmp);
    let mountains = if on_planet {
        mountains(graph, settings.cell_side())
    } else {
        vec![false; graph.regions.len()]
    };
    for (region, mountain) in graph.regions.iter_mut().zip(mountains) {
        let frozen = on_planet && region.temperature < FREEZING;
        if region.water {
            region.biome = water_biome(region, frozen);
        } else if region.in_map {
            region.mountain = mountain;
            // Zone of the land by elevation rank, equal elevations staying together.
            let lower = elevations.partition_point(|&e| e < region.elevation);
            let rank = lower as f32 / elevations.len() as f32;
            let height = ELEVATION_ZONES.iter().filter(|&&z| rank >= z).count();
            let zone = if on_planet {
                let zones = TEMPERATURE_ZONES.iter();
                zones.filter(|&&z| region.temperature < z).count()
            } else {
                height
            };
            region.biome = if frozen && is_snowy(region) {
                Biome::Snow
            } else if frozen {
                Biome::Tundra
            } else if region.coast && height == 0 {
                Biome::Beach
            } else {
                LAND_BIOMES[zone][wetness(region)]
            };
        }
    }
    cover_volcanoes(graph);
}

/// Returns the `Biome` of a `Region` of water: ice when it is `frozen: bool`.
fn water_biome(region: &Region, frozen: bool) -> Biome {
    match (frozen, region.ocean) {
        (true, _) => Biome::Ice,
        (false, true) => Biome::Ocean,
        (false, false) => Biome::Lake,
    }
}

/// Sixth of the moisture range a `Region` is in, as a `usize` from 0 to 5: the ranks have
/// already spread the land over it.
fn wetness(region: &Region) -> usize {
    ((6. * region.moisture) as usize).min(5)
}

/// Tells whether a `Region` of the land of a planet is under the snow when it freezes, as a
/// `bool`: the mountains, however dry, and the wettest half of the rest. The others are of
/// tundra: their rock would look like that of the volcanoes.
fn is_snowy(region: &Region) -> bool {
    region.mountain || wetness(region) >= 3
}

impl Region {
    /// Returns the `Biome` at a time of the year when the region is `frozen: bool` or not: that
    /// of the year, but for what freezes or thaws in between. The water turns to ice and back,
    /// the snow covers the land it would cover over a frozen year and leaves tundra. The
    /// vegetation, the rock and the lava stay.
    pub fn biome_when(&self, frozen: bool) -> Biome {
        if frozen == (self.temperature < FREEZING) {
            return self.biome;
        }
        match self.biome {
            Biome::Scorched | Biome::Lava => self.biome,
            _ if self.water => water_biome(self, frozen),
            _ if frozen && is_snowy(self) => Biome::Snow,
            Biome::Snow => Biome::Tundra,
            biome => biome,
        }
    }
}

/// Tells which regions lie on a mountain: where the land within `MOUNTAIN_REACH` spans more
/// than `MOUNTAIN_RELIEF`. A plateau is not one, but on its edges.
fn mountains(graph: &MapGraph, cell_side: f32) -> Vec<bool> {
    let steps = (MOUNTAIN_REACH / cell_side).round() as usize;
    // Lowest and highest land around each region, one more cell away at each step. The water
    // counts for none: the depth of the ocean does not raise its coasts.
    let regions = graph.regions.iter();
    let mut spans: Vec<_> = regions
        .map(|region| match region.is_land() {
            true => (region.elevation, region.elevation),
            false => (f32::INFINITY, f32::NEG_INFINITY),
        })
        .collect();
    for _ in 0..steps {
        let regions = graph.regions.iter().zip(&spans);
        spans = regions
            .map(|(region, &span)| {
                let around = region.neighbors.iter().map(|&id| spans[id]);
                around.fold(span, |(low, high), (l, h)| (low.min(l), high.max(h)))
            })
            .collect();
    }
    let spans = spans.into_iter();
    spans
        .map(|(low, high)| high - low > MOUNTAIN_RELIEF)
        .collect()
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
    use crate::climate::tests::{height, latitude, summer_of, under, PLANETS};
    use crate::currents::assign_currents;
    use crate::graph::Corner;
    use crate::map::{new_map, region_color, MapSettings, ReshapingFn};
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
            currents: vec![],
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
        assign_biomes(&mut empty, &seeded(1));
        assert_eq!(empty, MapGraph::default());

        // The land of the ghosts is not on the map.
        let mut graph = row(&[LAKE, GHOST]);
        assign_moisture(&mut graph, &MapSettings::default());
        assign_biomes(&mut graph, &seeded(1));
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
            currents: vec![],
            regions,
            corners: vec![],
        };
        assign_biomes(&mut graph, &seeded(1));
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

    /// The planets of the app under a global temperature and a tilt, with their settings.
    fn planets_under(temperature: f32, tilt: f32) -> Vec<(MapSettings, MapGraph)> {
        let planets = PLANETS.iter().map(|(settings, graph)| {
            let settings = MapSettings {
                temperature,
                tilt,
                ..*settings
            };
            (settings, under(graph, settings))
        });
        planets.collect()
    }

    /// Row of `DESIGN` of a temperature on a planet, from the freezing point to the heat.
    fn design_row(temperature: f32) -> usize {
        match temperature {
            t if t < FREEZING => 0,
            t if t < 0.7 => 1,
            t if t < 0.75 => 2,
            _ => 3,
        }
    }

    /// Column of `DESIGN` of the moisture of a region.
    fn design_column(region: &Region) -> usize {
        5 - ((6. * region.moisture) as usize).min(5)
    }

    /// Biome expected on a planet from its row and its column of `DESIGN`: the frozen land is
    /// tundra where that of a flat map is of rock.
    fn planet_design(row: usize, column: usize) -> Biome {
        match DESIGN[row][column] {
            Bare | Scorched => Tundra,
            biome => biome,
        }
    }

    /// Cells covered by the rock and the lava of the active volcanoes out of the water.
    fn volcanic_cells(graph: &MapGraph) -> Vec<bool> {
        let shown = graph.volcanoes.iter().filter(|v| v.active);
        let shown: Vec<_> = shown.filter(|v| !graph.regions[v.region].water).collect();
        let regions = graph.regions.iter().enumerate();
        let covered = regions.map(|(id, region)| {
            shown.iter().any(|volcano| {
                let center = &graph.regions[volcano.region];
                volcano.region == id
                    || center.neighbors.contains(&id)
                    || (region.site - center.site).norm() < 0.2 * volcano.radius
            })
        });
        covered.collect()
    }

    /// Difference between the highest and the lowest land within a distance of a region.
    fn relief_within(graph: &MapGraph, id: usize, distance: f32) -> f32 {
        let site = graph.regions[id].site;
        let near = |region: &&Region| (region.site - site).norm() <= distance;
        let land = graph.regions.iter().filter(|r| r.is_land()).filter(near);
        let (low, high) = land.fold((f32::MAX, f32::MIN), |(low, high), region| {
            (low.min(region.elevation), high.max(region.elevation))
        });
        high - low
    }

    /// Checks a dry frozen land: snow on the mountains, whose slopes rise next to it, tundra
    /// where none does even far away. The land in between may be of both.
    fn check_dry_frozen_land(graph: &MapGraph, id: usize, case: &str) {
        let region = &graph.regions[id];
        assert!([Snow, Tundra].contains(&region.biome), "{case}: {region:?}");
        if relief_within(graph, id, 1.2) > 0.2 {
            assert_eq!(region.biome, Snow, "{case}, mountain: {region:?}");
        } else if relief_within(graph, id, 4.) < 0.2 {
            assert_eq!(region.biome, Tundra, "{case}, plain: {region:?}");
        }
    }

    /// Checks the biome of every land of a planet, and counts those of each row of `DESIGN`.
    fn check_land_of_a_planet(graph: &MapGraph, case: &str) -> [usize; 4] {
        let land = land_regions(graph);
        let volcanic = volcanic_cells(graph);
        let mut rows = [0; 4];
        for (id, (region, volcanic)) in graph.regions.iter().zip(volcanic).enumerate() {
            if region.water {
                continue;
            }
            if volcanic {
                assert!(
                    [Scorched, Lava].contains(&region.biome),
                    "{case}: {region:?}"
                );
                continue;
            }
            let row = design_row(region.temperature);
            rows[row] += 1;
            if row == 0 && planet_design(row, design_column(region)) == Tundra {
                check_dry_frozen_land(graph, id, case);
                continue;
            }
            let lower = land.iter().filter(|r| r.elevation < region.elevation);
            let low = (lower.count() as f32 / land.len() as f32) < 0.49;
            let expected = if region.coast && low && row != 0 {
                Beach
            } else {
                planet_design(row, design_column(region))
            };
            assert_eq!(region.biome, expected, "{case}: {region:?}");
        }
        rows
    }

    #[test]
    fn the_biomes_of_a_planet_follow_its_temperature() {
        let (mut snowy_shores, mut frozen_shores) = (0, 0);
        for (settings, graph) in PLANETS.iter() {
            let case = format!("seed {}", settings.seed);
            let rows = check_land_of_a_planet(graph, &case);
            assert!(rows.iter().all(|&count| count > 20), "{case}: {rows:?}");
            // The wind off the ice leaves these shores dry, of tundra: the snow needs none.
            let low = graph.regions.iter().filter(|r| height(r) < 0.02);
            let frozen = |region: &&Region| {
                region.temperature < FREEZING && [Snow, Tundra].contains(&region.biome)
            };
            frozen_shores += usize::from(low.filter(frozen).count() > 0);
            let calm = self::graph(windy_planet(settings.seed, 0.));
            check_land_of_a_planet(&calm, &format!("{case}, no wind"));
            let snow = |region: &&Region| region.biome == Snow;
            let low = calm.regions.iter().filter(|r| height(r) < 0.02);
            snowy_shores += usize::from(low.filter(snow).count() > 0);
        }
        // The cold of the poles goes down to the shore, on the planets with a low land there.
        println!("AC-8: snow at sea level on {snowy_shores} planets of 20 without wind");
        println!("AC-8: snow or tundra at sea level on {frozen_shores} planets of 20");
        assert_eq!(frozen_shores, 20);
        assert!(snowy_shores >= 10, "{snowy_shores} planets");
        for (temperature, tilt) in [(0., 23.), (1., 23.), (0.5, 0.), (0.2, 90.), (0.5, 90.)] {
            for (settings, graph) in planets_under(temperature, tilt) {
                let case = format!("seed {}, {temperature}, {tilt}°", settings.seed);
                check_land_of_a_planet(&graph, &case);
            }
        }
        // Whatever raises the planet.
        for seed in [1, 2, 3] {
            let noise = graph(MapSettings {
                shape: MapShape::Planet,
                ..seeded(seed)
            });
            check_land_of_a_planet(&noise, &format!("noise, seed {seed}"));
        }
    }

    #[test]
    fn the_frozen_mountains_are_snowy_and_the_dry_plains_and_plateaus_of_tundra() {
        for (size, seeds) in [(64, 1..=20), (128, 1..=8), (192, 1..=2)] {
            let (mut mountains, mut snowy, mut high_plains, mut plains) = (0, 0, 0, 0);
            for seed in seeds {
                let settings = MapSettings {
                    size,
                    ..windy_planet(seed, 0.7)
                };
                let graph = graph(settings);
                let volcanic = volcanic_cells(&graph);
                for (id, region) in graph.regions.iter().enumerate() {
                    let dry = design_column(region) >= 3;
                    if region.water || volcanic[id] || region.temperature >= FREEZING || !dry {
                        continue;
                    }
                    check_dry_frozen_land(&graph, id, &format!("size {size}, seed {seed}"));
                    if relief_within(&graph, id, 1.2) > 0.2 {
                        mountains += 1;
                    } else if region.biome == Tundra {
                        plains += 1;
                        high_plains += usize::from(height(region) > 0.1);
                    }
                    snowy += usize::from(region.biome == Snow);
                }
            }
            println!("Size {size}: {mountains} dry frozen cells of mountain, {snowy} of snow, {plains} of tundra, {high_plains} of them high");
            assert!(mountains > 20 && plains > 200, "{mountains}, {plains}");
            assert!(high_plains > 10, "{high_plains}");
        }
    }

    /// Biomes of a row of dry land, each region next to the previous one, from its elevations
    /// and with water where there is none.
    fn dry_row(elevations: &[Option<f32>], temperature: f32, settings: &MapSettings) -> Vec<Biome> {
        let last = elevations.len() - 1;
        let regions = elevations.iter().enumerate().map(|(i, &elevation)| Region {
            temperature,
            neighbors: (i.saturating_sub(1)..=(i + 1).min(last))
                .filter(|&n| n != i)
                .collect(),
            ..match elevation {
                Some(elevation) => land(elevation, 0., false),
                None => region(true, true, true),
            }
        });
        let mut graph = MapGraph {
            regions: regions.collect(),
            ..MapGraph::default()
        };
        assign_biomes(&mut graph, settings);
        graph.regions.iter().map(|r| r.biome).collect()
    }

    #[test]
    fn a_mountain_is_a_steep_land_not_a_high_one() {
        let planet = |size| MapSettings {
            size,
            ..PLANETS[0].0
        };
        let [plain, plateau, deep] = [Some(0.55), Some(0.85), None];
        // A plain, then a cliff up to a plateau: the snow goes two units away from it.
        let cliff = [[plain; 8], [plateau; 8]].concat();
        for (size, reach) in [(64, 2), (128, 4), (192, 6)] {
            let expected = |i: usize| {
                if (8 - reach..8 + reach).contains(&i) {
                    Snow
                } else {
                    Tundra
                }
            };
            let expected: Vec<_> = (0..16).map(expected).collect();
            assert_eq!(dry_row(&cliff, 0., &planet(size)), expected, "size {size}");
        }
        // Neither a gentle slope nor a flat land by the deep water is a mountain.
        let gentle: Vec<_> = (0..16).map(|i| Some(0.5 + 0.03 * i as f32)).collect();
        assert_eq!(dry_row(&gentle, 0., &planet(64)), [Tundra; 16]);
        let shore = dry_row(&[plateau, plateau, deep, deep], 0., &planet(64));
        assert_eq!(shore, [Tundra, Tundra, Ice, Ice]);
        // Right around the difference of elevation that makes a mountain.
        for (height, expected) in [(0.19, Tundra), (0.21, Snow)] {
            let step = [plain, Some(0.55 + height)];
            assert_eq!(dry_row(&step, 0., &planet(64)), [expected; 2], "{height}");
        }
        // The mountains only change the biomes under the frost, and only on a planet.
        assert_eq!(
            dry_row(&cliff, FREEZING, &planet(64)),
            [TemperateDesert; 16]
        );
        let flat = [[SubtropicalDesert; 8], [TemperateDesert; 8]].concat();
        assert_eq!(dry_row(&cliff, 0., &seeded(1)), flat);
    }

    #[test]
    fn the_biomes_of_a_planet_follow_its_temperature_from_the_ends_of_each_zone() {
        let below = |temperature: f32| temperature - 1e-4;
        let temperatures = [
            1.,
            0.75,
            below(0.75),
            0.7,
            below(0.7),
            FREEZING,
            below(FREEZING),
            0.,
        ];
        // The elevations go against the temperatures: they no longer count, but on the beach.
        let lands = |coast| {
            let lands = temperatures
                .iter()
                .enumerate()
                .map(|(i, &temperature)| Region {
                    temperature,
                    ..land(1. - i as f32 / 8., 1., coast)
                });
            let mut graph = MapGraph {
                regions: lands.collect(),
                ..MapGraph::default()
            };
            assign_biomes(&mut graph, &PLANETS[0].0);
            graph.regions.iter().map(|r| r.biome).collect::<Vec<_>>()
        };
        let [hot, mild, cold, frozen] = [TropicalRainForest, TemperateRainForest, Taiga, Snow];
        let inland = [hot, hot, mild, mild, cold, cold, frozen, frozen];
        assert_eq!(lands(false), inland);
        // The low coasts are beaches, unless they are frozen.
        assert_eq!(
            lands(true),
            [hot, hot, mild, mild, Beach, Beach, frozen, frozen]
        );
    }

    #[test]
    fn cold_water_freezes() {
        let (mut ice, mut lakes) = (0, 0);
        for (temperature, tilt) in [(0.5, 23.), (0., 23.), (1., 23.), (0.2, 90.), (0.5, 90.)] {
            for (settings, graph) in planets_under(temperature, tilt) {
                let case = format!("seed {}, {temperature}, {tilt}°", settings.seed);
                for region in &graph.regions {
                    let frozen = region.water && region.temperature < FREEZING;
                    assert_eq!(region.biome == Ice, frozen, "{case}: {region:?}");
                    if region.water && !frozen {
                        let liquid = if region.ocean { Ocean } else { Lake };
                        assert_eq!(region.biome, liquid, "{case}: {region:?}");
                    }
                    ice += usize::from(frozen);
                    lakes += usize::from(frozen && is_lake(region));
                }
            }
        }
        println!("AC-9: {ice} cells of ice, {lakes} of them on lakes");
        assert!(ice > 1000 && lakes > 20, "{ice} and {lakes} cells of ice");

        // The default settings: icy poles, open tropics.
        let mut shares = vec![];
        for (settings, graph) in PLANETS.iter() {
            let seed = settings.seed;
            let ocean = || graph.regions.iter().filter(|r| r.ocean);
            let polar: Vec<_> = ocean().filter(|r| latitude(r) > 80.).collect();
            let frozen = polar.iter().filter(|r| r.biome == Ice).count();
            assert!(!polar.is_empty(), "seed {seed}: no polar ocean");
            shares.push(frozen as f32 / polar.len() as f32);
            assert!(shares[shares.len() - 1] >= 0.9, "seed {seed}: {frozen}");
            let warm = ocean().filter(|r| latitude(r) < 40.);
            let warm = warm.filter(|r| r.biome == Ice).count();
            assert_eq!(warm, 0, "seed {seed}: ice in the tropics");
        }
        let least = shares.iter().copied().fold(1., f32::min);
        println!("AC-9: at least {least:.3} of the polar ocean is frozen");
    }

    #[test]
    fn cold_water_freezes_under_the_freezing_point_of_a_planet() {
        let waters = |shape| {
            let waters = [FREEZING, FREEZING - 1e-4]
                .into_iter()
                .flat_map(|temperature| {
                    [true, false].map(|ocean| Region {
                        temperature,
                        ..region(true, true, ocean)
                    })
                });
            let mut graph = MapGraph {
                regions: waters.collect(),
                ..MapGraph::default()
            };
            assign_biomes(&mut graph, &MapSettings { shape, ..seeded(1) });
            graph.regions.iter().map(|r| r.biome).collect::<Vec<_>>()
        };
        assert_eq!(waters(MapShape::Planet), [Ocean, Lake, Ice, Ice]);
        assert_eq!(waters(MapShape::Flat), [Ocean, Lake, Ocean, Lake]);
    }

    #[test]
    fn cold_water_freezes_on_the_mountains_first() {
        // At the same place, an ocean, a lake at sea level and another one in the mountains.
        let water = |ocean, elevation| Region {
            site: vec3(10., 0., 15.),
            elevation,
            ..region(true, true, ocean)
        };
        let graph = MapGraph {
            regions: vec![water(true, 0.2), water(false, 0.5), water(false, 0.7)],
            ..MapGraph::default()
        };
        let mut seen: Vec<Vec<Biome>> = vec![];
        for step in (0..=100).rev() {
            let settings = MapSettings {
                shape: MapShape::Planet,
                temperature: step as f32 / 100.,
                ..MapSettings::default()
            };
            let graph = under(&graph, settings);
            let biomes = graph.regions.iter().map(|r| r.biome).collect();
            if seen.last() != Some(&biomes) {
                seen.push(biomes);
            }
        }
        // As the planet cools down.
        assert_eq!(seen, [[Ocean, Lake, Lake], [Ocean, Lake, Ice], [Ice; 3]]);
    }

    #[test]
    fn the_poles_are_not_always_frozen() {
        // The hottest planet, wherever its cold is.
        for tilt in [0., 23., 90.] {
            for (settings, graph) in planets_under(1., tilt) {
                let low = graph.regions.iter().filter(|r| height(r) < 0.02);
                for region in low {
                    let cold = [Ice, Snow].contains(&region.biome);
                    assert!(!cold, "seed {}, {tilt}°: {region:?}", settings.seed);
                }
            }
        }
        // Lying on its side, the planet whose poles are frozen by default thaws them.
        for (settings, graph) in planets_under(0.5, 90.) {
            let seed = settings.seed;
            let polar = |graph: &MapGraph, from: f32| {
                let polar = graph.regions.iter();
                let polar = polar.filter(|r| r.ocean && latitude(r) > from);
                let biomes: Vec<_> = polar.map(|r| r.biome).collect();
                assert!(!biomes.is_empty(), "seed {seed}: no polar ocean");
                biomes
            };
            assert!(
                polar(&graph, 75.).iter().all(|&b| b == Ocean),
                "seed {seed}"
            );
            let default = &PLANETS[seed as usize - 1].1;
            // The currents may thaw a little of the ice down from 80°.
            assert!(polar(default, 80.).iter().all(|&b| b == Ice), "seed {seed}");
        }
        // Then a colder one: a belt all around the equator, open towards both poles.
        for (settings, graph) in planets_under(0.2, 90.) {
            let seed = settings.seed;
            let (mut belt, mut open) = (0, 0);
            for region in graph.regions.iter().filter(|r| r.ocean) {
                match latitude(region) {
                    l if l < 15. => {
                        assert_eq!(region.biome, Ice, "seed {seed}: {region:?}");
                        belt += 1;
                    }
                    l if l > 45. => {
                        assert_eq!(region.biome, Ocean, "seed {seed}: {region:?}");
                        open += 1;
                    }
                    _ => {}
                }
            }
            assert!(belt > 300 && open > 300, "seed {seed}: {belt}, {open}");
        }
    }

    /// Rows of `DESIGN` a land may come from, from the coldest to the warmest: some biomes are
    /// in two of them. None for the rock and the lava of a volcano.
    fn possible_rows(region: &Region) -> Option<(usize, usize)> {
        if region.biome == Beach {
            return Some((1, 3));
        }
        // On a mountain, it is not in the column of its moisture.
        if region.biome == Snow {
            return Some((0, 0));
        }
        let column = design_column(region);
        let mut rows = (0..4).filter(|&row| planet_design(row, column) == region.biome);
        let first = rows.next()?;
        Some((first, rows.last().unwrap_or(first)))
    }

    #[test]
    fn warming_never_freezes_a_cell() {
        let (mut thawed, mut warmed) = (0, 0);
        for tilt in [0., 23., 55., 90.] {
            let mut colder = planets_under(0., tilt);
            for step in 1..=10 {
                let warmer = planets_under(step as f32 / 10., tilt);
                for ((settings, cold), (_, warm)) in colder.iter().zip(&warmer) {
                    let case = format!("seed {}, {tilt}°, step {step}", settings.seed);
                    for (cold, warm) in cold.regions.iter().zip(&warm.regions) {
                        if warm.biome == Ice {
                            assert_eq!(cold.biome, Ice, "{case}: {cold:?}");
                        }
                        if warm.water {
                            thawed += usize::from(warm.biome != cold.biome);
                            continue;
                        }
                        match (possible_rows(cold), possible_rows(warm)) {
                            (Some((coldest, _)), Some((_, warmest))) => {
                                assert!(warmest >= coldest, "{case}: {cold:?}, {warm:?}");
                            }
                            // The volcanoes ignore the climate.
                            _ => assert_eq!(cold.biome, warm.biome, "{case}"),
                        }
                        warmed += usize::from(warm.biome != cold.biome);
                    }
                }
                colder = warmer;
            }
        }
        println!("AC-11: {thawed} thaws, {warmed} lands in a warmer zone");
        assert!(thawed > 10_000 && warmed > 10_000, "{thawed}, {warmed}");
    }

    /// The planets of the app under a sunlight and a tilt, with their settings.
    fn planets_in_the_sun(sunlight: f32, tilt: f32) -> Vec<(MapSettings, MapGraph)> {
        let planets = PLANETS.iter().map(|(settings, graph)| {
            let settings = MapSettings {
                sunlight,
                tilt,
                ..*settings
            };
            (settings, under(graph, settings))
        });
        planets.collect()
    }

    #[test]
    fn more_sunlight_never_cools_a_cell() {
        let (mut thawed, mut warmed) = (0, 0);
        for tilt in [0., 23., 55., 90.] {
            let mut colder = planets_in_the_sun(0.5, tilt);
            for step in 6..=15 {
                let warmer = planets_in_the_sun(step as f32 / 10., tilt);
                for ((settings, cold), (_, warm)) in colder.iter().zip(&warmer) {
                    let case = format!("seed {}, {tilt}°, step {step}", settings.seed);
                    for (cold, warm) in cold.regions.iter().zip(&warm.regions) {
                        assert!(warm.temperature > cold.temperature, "{case}: {cold:?}");
                        if warm.biome == Ice {
                            assert_eq!(cold.biome, Ice, "{case}: {cold:?}");
                        }
                        if warm.water {
                            thawed += usize::from(warm.biome != cold.biome);
                            continue;
                        }
                        let zones = [cold, warm].map(|r| design_row(r.temperature));
                        assert!(zones[1] >= zones[0], "{case}: {cold:?}, {warm:?}");
                        warmed += usize::from(zones[1] > zones[0]);
                        // The biomes tell these zones, but those of the volcanoes.
                        for (region, zone) in [(cold, zones[0]), (warm, zones[1])] {
                            if let Some((coldest, warmest)) = possible_rows(region) {
                                let told = (coldest..=warmest).contains(&zone);
                                assert!(told, "{case}: {region:?}");
                            }
                        }
                    }
                }
                colder = warmer;
            }
        }
        println!("AC-21: {thawed} thaws, {warmed} lands in a warmer zone");
        assert!(thawed > 10_000 && warmed > 10_000, "{thawed}, {warmed}");
    }

    /// Latitudes of the ocean of a planet, the frozen one then the open one.
    fn ocean_latitudes(graph: &MapGraph) -> [Vec<f32>; 2] {
        let ocean = graph.regions.iter().filter(|r| r.ocean);
        let (ice, open): (Vec<_>, Vec<_>) = ocean.partition(|r| r.biome == Ice);
        [ice, open].map(|cells| cells.into_iter().map(latitude).collect())
    }

    #[test]
    fn the_sunlight_moves_the_ice() {
        for (sunlight, all_frozen) in [(0.5, true), (1.5, false)] {
            for (settings, graph) in planets_in_the_sun(sunlight, 23.) {
                let [ice, open] = ocean_latitudes(&graph).map(|cells| cells.len());
                let case = format!("seed {}, {sunlight}: {ice}, {open}", settings.seed);
                assert!(ice + open > 1000, "{case}");
                assert_eq!(if all_frozen { open } else { ice }, 0, "{case}");
            }
        }
        // In between, the ice comes down from the poles, to a latitude the currents move: the
        // first ice, then the last open water.
        for (sunlight, ice_edge, open_edge) in
            [(0.8, 42. ..=50., 54. ..=59.), (1., 61. ..=67., 70. ..=78.)]
        {
            let (mut lowest_ice, mut highest_open) = (90_f32, 0_f32);
            for (settings, graph) in planets_in_the_sun(sunlight, 23.) {
                let [ice, open] = ocean_latitudes(&graph);
                let ice = ice.into_iter().fold(90., f32::min);
                let open = open.into_iter().fold(0., f32::max);
                let case = format!("seed {}, {sunlight}: {ice}, {open}", settings.seed);
                assert!(ice_edge.contains(&ice), "{case}");
                assert!(open_edge.contains(&open), "{case}");
                lowest_ice = lowest_ice.min(ice);
                highest_open = highest_open.max(open);
            }
            println!(
                "AC-23: at {sunlight}, ice from {lowest_ice:.1}°, water to {highest_open:.1}°"
            );
        }
    }

    #[test]
    fn the_ice_no_longer_follows_a_parallel() {
        // Without any local wind, then with those of the app.
        for local_wind_count in [0, 6] {
            let (mut gaps, mut least) = (vec![], 1_f32);
            for (settings, graph) in PLANETS.iter() {
                let case = format!("seed {}, {local_wind_count} local winds", settings.seed);
                let settings = MapSettings {
                    local_wind_count,
                    ..*settings
                };
                let mut graph = graph.clone();
                assign_currents(&mut graph, &settings);
                let graph = under(&graph, settings);
                let [ice, open] = ocean_latitudes(&graph);
                let lowest_ice = ice.iter().copied().fold(90., f32::min);
                let highest_open = open.iter().copied().fold(0., f32::max);
                gaps.push(highest_open - lowest_ice);
                let polar = |latitudes: &[f32]| latitudes.iter().filter(|&&l| l > 80.).count();
                let (frozen, thawed) = (polar(&ice), polar(&open));
                let share = frozen as f32 / (frozen + thawed) as f32;
                assert!(share >= 0.9, "{case}: {frozen} frozen, {thawed} open");
                least = least.min(share);
                assert!(lowest_ice > 40., "{case}: ice at {lowest_ice}°");
            }
            let mean = gaps.iter().sum::<f32>() / gaps.len() as f32;
            println!("AC-9: {local_wind_count} local winds: {mean:.1}° on average, {gaps:.1?}");
            println!("AC-9: at least {least:.3} of the polar ocean is frozen");
            assert!(mean >= 5., "{local_wind_count} local winds: {mean}°");
        }
    }

    /// Settings of the app for a planet, with a share of the wind.
    fn windy_planet(seed: u64, wind: f32) -> MapSettings {
        MapSettings {
            wind,
            ..PLANETS[seed as usize - 1].0
        }
    }

    /// Moistures of the corners of the land of a planet.
    fn land_moistures(graph: &MapGraph) -> Vec<f32> {
        let land = land_corners(graph).into_iter();
        land.map(|c| graph.corners[c].moisture).collect()
    }

    /// Checks that the corners of the land are spread evenly between 0 and 1.
    fn assert_spread_evenly(graph: &MapGraph, case: &str) {
        let mut actual = land_moistures(graph);
        actual.sort_by(f32::total_cmp);
        let last = (actual.len() - 1) as f32;
        let expected: Vec<_> = (0..actual.len()).map(|rank| rank as f32 / last).collect();
        assert_close(&actual, &expected, case);
    }

    /// Checks that all the water of a planet is frozen, and that none of its land is wet.
    fn assert_frozen_and_dry(graph: &MapGraph, case: &str) {
        let mut water = graph.regions.iter().filter(|r| r.water);
        assert!(water.all(|r| r.biome == Ice), "{case}: open water");
        let dry = land_moistures(graph).iter().all(|&m| m == 0.);
        assert!(dry, "{case}: the ice wets the land");
        let mut land = land_regions(graph).into_iter();
        assert!(land.all(|r| r.moisture == 0.), "{case}: a wet region");
    }

    #[test]
    fn frozen_water_gives_no_rain() {
        let mut lakes = 0;
        for seed in SEEDS {
            let frozen = |wind| {
                graph(MapSettings {
                    temperature: 0.,
                    tilt: 55.,
                    river_count: 0,
                    ..windy_planet(seed, wind)
                })
            };
            assert_frozen_and_dry(&frozen(1.), &format!("seed {seed}"));
            // The same planet gets rain once its water is open.
            let open = graph(MapSettings {
                river_count: 0,
                ..windy_planet(seed, 1.)
            });
            assert_spread_evenly(&open, &format!("seed {seed}"));

            // A frozen lake still wets its shores, as much as without any wind.
            let (mild, calm) = (frozen(0.7), frozen(0.));
            assert_eq!(moistures(&mild), moistures(&calm), "seed {seed}");
            let shores = land_corners(&mild).into_iter();
            let shores: Vec<_> = shores.filter(|&c| touches(&mild, c, is_lake)).collect();
            let wettest = shores.iter().map(|&c| mild.corners[c].moisture);
            let wettest = wettest.fold(0., f32::max);
            assert_eq!(wettest == 1., !shores.is_empty(), "seed {seed}: {wettest}");
            let land = land_moistures(&mild);
            let drier = land.len() - shores.len();
            for &c in &shores {
                let below = land.iter().filter(|&&m| m < mild.corners[c].moisture);
                assert!(below.count() >= drier, "seed {seed}: a dry shore");
            }
            lakes += usize::from(!shores.is_empty());
        }
        assert!(lakes > 5, "only {lakes} planets with a lake");
    }

    #[test]
    fn frozen_water_gives_no_rain_along_the_rivers_either() {
        // Frozen by the cold of a tilted planet, then by a weak sun alone.
        let cold = |seed| MapSettings {
            temperature: 0.,
            tilt: 55.,
            ..windy_planet(seed, 1.)
        };
        let dim = |seed| MapSettings {
            sunlight: 0.5,
            ..windy_planet(seed, 1.)
        };
        let cases = (1..=5).flat_map(|seed| [("cold", cold(seed)), ("dim", dim(seed))]);
        for (case, settings) in cases {
            let graph = graph(settings);
            let case = format!("{case}, seed {}", settings.seed);
            assert_frozen_and_dry(&graph, &case);
            // Under less wind the rivers wet the land, as much as without any wind.
            let [mild, calm] =
                [0.7, 0.].map(|wind| under(&graph, MapSettings { wind, ..settings }));
            assert_eq!(moistures(&mild), moistures(&calm), "{case}");
            assert_spread_evenly(&mild, &case);
            let mut land = land_corners(&graph).into_iter();
            let river = land.any(|c| graph.corners[c].river_flow > 0);
            assert!(river, "{case}: no river");
        }
    }

    #[test]
    fn a_drowned_planet_has_a_climate() {
        // With all the wind. At the highest sea level of the app the summit of the planet
        // stays out of the water, under its sun then frozen; nothing does any higher.
        let cases = [(1., 1., 1), (1., 0.5, 1), (1.01, 1., 0)];
        for (sea_level, sunlight, summits) in cases {
            let settings = MapSettings {
                sea_level,
                sunlight,
                ..windy_planet(1, 1.)
            };
            let graph = graph(settings);
            let case = format!("sea level {sea_level}, sunlight {sunlight}");
            let land = land_regions(&graph).len();
            assert_eq!(land, summits, "{case}");
            let rain = planet_rainfall(&graph, sea_level, &PlanetWinds::new(&settings));
            assert!(rain.iter().all(|r| r.is_finite()), "{case}: {rain:?}");
            for region in &graph.regions {
                assert!(region.temperature.is_finite(), "{case}: {region:?}");
                let water = [Ocean, Lake, Ice].contains(&region.biome);
                assert_eq!(water, region.water, "{case}: {region:?}");
            }
            let moistures = moistures(&graph);
            assert!(moistures.iter().all(|m| (0. ..=1.).contains(m)), "{case}");
            let ice = graph.regions.iter().filter(|r| r.biome == Ice).count();
            let water = graph.regions.len() - land;
            assert!(
                ice > 0 && (ice == water) == (sunlight == 0.5),
                "{case}: {ice} cells of ice for {water} of water"
            );
        }
    }

    #[test]
    fn no_wind_keeps_the_moisture_of_a_planet() {
        for seed in SEEDS {
            let [calm, mild, strong] = [0., 0.3, 1.].map(|wind| graph(windy_planet(seed, wind)));
            // The fresh water alone, ranked over the land, and left as it is over the sea.
            let mut expected = raw_moisture(&calm, 1.);
            let mut land = land_corners(&calm);
            land.sort_by(|&a, &b| expected[a].total_cmp(&expected[b]));
            let last = (land.len() - 1) as f32;
            for (rank, c) in land.into_iter().enumerate() {
                expected[c] = rank as f32 / last;
            }
            assert_eq!(moistures(&calm), expected, "seed {seed}");

            for (graph, wind) in [(&calm, 0.), (&mild, 0.3), (&strong, 1.)] {
                assert_spread_evenly(graph, &format!("seed {seed}, wind {wind}"));
            }
            // The stronger the wind, the farther from that moisture.
            let gap = |windy: &MapGraph| {
                let gaps = calm.regions.iter().zip(&windy.regions);
                let gaps = gaps.map(|(a, b)| (a.moisture - b.moisture).abs());
                gaps.sum::<f32>() / calm.regions.len() as f32
            };
            let (mild, strong) = (gap(&mild), gap(&strong));
            assert!(
                0.01 < mild && mild < strong,
                "seed {seed}: {mild}, {strong}"
            );
        }
    }

    #[test]
    fn the_seed_alone_decides_the_climate() {
        let climate = |graph: &MapGraph| {
            let regions = graph.regions.iter();
            let regions = regions.map(|r| (r.temperature, r.moisture, r.biome));
            // The currents count for something in these temperatures.
            let moved = |r: &&Region| r.latitude_shift.abs() > 0.05;
            let moved = graph.regions.iter().filter(moved).count();
            assert!(
                moved > 100,
                "{moved} regions warmed or cooled by the currents"
            );
            let currents = graph.currents.clone();
            (regions.collect::<Vec<_>>(), moistures(graph), currents)
        };
        let mut seen = vec![];
        for seed in [1, 2, 3, 12345] {
            // The rain is the only moisture: without it, there would be none to compare.
            let settings = MapSettings {
                river_count: 0,
                seed,
                local_wind_count: 6,
                ..windy_planet(1, 1.)
            };
            let [first, again] = std::thread::scope(|scope| {
                let twice = [(); 2].map(|()| scope.spawn(|| climate(&graph(settings))));
                twice.map(|thread| thread.join().unwrap())
            });
            assert!(first == again, "seed {seed}");
            let wet = first.0.iter().filter(|r| r.1 > 0.5).count();
            assert!(wet > 200, "seed {seed}: {wet} wet regions");
            assert!(!seen.contains(&first), "seed {seed}: the seed is ignored");
            seen.push(first);
        }
    }

    #[test]
    fn the_moisture_of_a_planet_follows_its_rain_above_its_sea_level() {
        for sea_level in [0.4, 0.5, 0.6] {
            let settings = MapSettings {
                sea_level,
                river_count: 0,
                ..windy_planet(1, 1.)
            };
            let graph = graph(settings);
            // The elevations are final: the rain is that of the generation.
            let rain = planet_rainfall(&graph, sea_level, &PlanetWinds::new(&settings));
            let mut land = land_corners(&graph);
            land.sort_by(|&a, &b| {
                graph.corners[a]
                    .moisture
                    .total_cmp(&graph.corners[b].moisture)
            });
            let rain: Vec<_> = land
                .iter()
                .map(|&c| corner_rain(&graph, &rain, c))
                .collect();
            assert!(rain.is_sorted(), "sea level {sea_level}");
            assert!(
                rain[0] < rain[rain.len() / 2],
                "sea level {sea_level}: no rain"
            );
        }
    }

    #[test]
    fn the_fresh_water_ranks_the_land_of_a_planet_without_rain() {
        for seed in 1..=3 {
            // A wide belt of ice, too far across for any moisture at this size.
            let settings = MapSettings {
                size: 192,
                temperature: 0.,
                tilt: 90.,
                ..windy_planet(seed, 1.)
            };
            let graph = graph(settings);
            let rain = planet_rainfall(&graph, settings.sea_level, &PlanetWinds::new(&settings));
            let mut dry = land_corners(&graph);
            dry.retain(|&c| corner_rain(&graph, &rain, c) == 0.);
            assert!(dry.len() > 5_000, "seed {seed}: {}", dry.len());
            dry.sort_by(|&a, &b| {
                graph.corners[a]
                    .moisture
                    .total_cmp(&graph.corners[b].moisture)
            });
            let fresh = raw_moisture(&graph, settings.cell_side());
            let fresh: Vec<_> = dry.iter().map(|&c| fresh[c]).collect();
            assert!(fresh.is_sorted(), "seed {seed}: ranked by their ids");
            assert!(fresh[0] < fresh[fresh.len() - 1], "seed {seed}");
            assert_spread_evenly(&graph, &format!("seed {seed}"));
        }
    }

    /// The warmest and the coldest dates of a region in the north, on a round orbit, with the
    /// sign of the latitudes whose winter it is.
    fn extremes_of(region: &Region) -> [(f32, f32); 2] {
        let summer = summer_of(region);
        [(summer, -1.), (summer - 0.5, 1.)]
    }

    /// The biome of a region at a date.
    fn biome_at(region: &Region, date: f32) -> Biome {
        region.biome_when(region.temperature_at(date) < FREEZING)
    }

    /// Tells whether a region is in the hemisphere of a sign.
    fn in_hemisphere(region: &Region, sign: f32) -> bool {
        region.site.z * sign > 0.
    }

    /// The planets of the app with some local winds, whose currents move the ice.
    fn planets_with_local_winds(local_wind_count: usize) -> Vec<MapGraph> {
        let planets = PLANETS.iter().map(|(settings, graph)| {
            let settings = MapSettings {
                local_wind_count,
                ..*settings
            };
            let mut graph = graph.clone();
            assign_currents(&mut graph, &settings);
            under(&graph, settings)
        });
        planets.collect()
    }

    #[test]
    fn the_sea_ice_follows_the_seasons() {
        // Ice where the water is frozen at that time, and nowhere else.
        let (mut frozen_lakes, mut thawed_lakes, mut open, mut closed) = (0, 0, 0, 0);
        for (temperature, tilt) in [(0.5, 23.), (0.5, 60.), (0.2, 90.), (0.3, 23.)] {
            for (settings, graph) in planets_under(temperature, tilt) {
                let case = format!("seed {}, {temperature}, {tilt}°", settings.seed);
                for region in graph.regions.iter().filter(|r| r.water) {
                    for (date, _) in extremes_of(region) {
                        let frozen = region.temperature_at(date) < FREEZING;
                        let liquid = if region.ocean { Ocean } else { Lake };
                        let expected = if frozen { Ice } else { liquid };
                        let biome = biome_at(region, date);
                        assert_eq!(biome, expected, "{case}, {date}: {region:?}");
                        let thawed = region.biome == Ice && !frozen;
                        let froze = region.biome != Ice && frozen;
                        if region.ocean {
                            open += usize::from(thawed);
                            closed += usize::from(froze);
                        } else {
                            thawed_lakes += usize::from(thawed);
                            frozen_lakes += usize::from(froze);
                        }
                    }
                }
            }
        }
        println!("AC-8: ocean, {closed} cells freeze and {open} thaw");
        println!("AC-8: lakes, {frozen_lakes} cells freeze and {thawed_lakes} thaw");
        assert!(closed > 1000 && open > 1000, "{closed}, {open}");
        assert!(
            frozen_lakes > 20 && thawed_lakes > 20,
            "{frozen_lakes}, {thawed_lakes}"
        );

        // The first ice from the equator, in each hemisphere of each planet, with the currents
        // that the local winds push or not. No ice counts as an edge at the pole.
        for local_wind_count in [0, 6] {
            let (mut winters, mut years, mut summers) = (vec![], vec![], vec![]);
            // Cells of the ocean beyond 80°, and those still frozen in summer.
            let (mut polar, mut kept, mut bare) = (0, 0, 0);
            for graph in planets_with_local_winds(local_wind_count) {
                // The whole ocean is as late: a single date is the warmest of a hemisphere.
                let ocean = graph.regions.iter().find(|r| r.ocean).unwrap();
                let extremes = extremes_of(ocean);
                for (i, (winter, sign)) in extremes.into_iter().enumerate() {
                    let (summer, _) = extremes[1 - i];
                    let ocean = graph.regions.iter().filter(|r| r.ocean);
                    let ocean: Vec<_> = ocean.filter(|r| in_hemisphere(r, sign)).collect();
                    // Over the year without any date.
                    let ice = |date: Option<f32>, from: f32| {
                        let ice = ocean.iter().filter(|r| match date {
                            Some(date) => biome_at(r, date) == Ice,
                            None => r.biome == Ice,
                        });
                        let latitudes = ice.map(|r| latitude(r)).filter(|&l| l > from);
                        latitudes.collect::<Vec<_>>()
                    };
                    let [winter, summer] = [winter, summer].map(Some);
                    let [cold, mean, warm] = [winter, None, summer]
                        .map(|date| ice(date, 0.).into_iter().fold(90., f32::min));
                    assert!(cold <= mean && mean <= warm, "{cold}, {mean}, {warm}");
                    // Where the ocean has ice over the year, the winter brings more of it.
                    let [more, usual] = [winter, None].map(|date| ice(date, 0.).len());
                    assert!(more > usual || usual == 0, "{more} cells of ice, {usual}");
                    winters.push(cold);
                    years.push(mean);
                    summers.push(warm);
                    let cells = ocean.iter().filter(|r| latitude(r) > 80.).count();
                    assert_eq!(ice(winter, 80.).len(), cells, "a pole thaws in winter");
                    polar += cells;
                    kept += ice(summer, 80.).len();
                    bare += usize::from(cells > 0 && ice(summer, 0.).is_empty());
                }
            }
            let mean = |edges: &[f32]| edges.iter().sum::<f32>() / edges.len() as f32;
            let [winter, year, summer] = [winters, years, summers].map(|edges| mean(&edges));
            let share = kept as f32 / polar as f32;
            println!("AC-8: {local_wind_count} local winds, mean first ice in winter {winter:.1}");
            println!("AC-8: over the year {year:.1}, in summer {summer:.1}");
            println!("AC-8: {share:.3} of the polar ocean frozen in summer, {bare} poles bare");
            assert!(
                winter < year - 4. && summer > year + 4.,
                "{winter}, {year}, {summer}"
            );
            assert!(share > 0.9 && bare == 0, "{share}, {bare} poles bare");
        }
    }

    #[test]
    fn the_winter_covers_the_land_with_snow() {
        let (mut wet, mut dry_mountains, mut dry_plains, mut thawed) = (0, 0, 0, 0);
        let mut rocks = 0;
        for (temperature, tilt) in [(0.5, 23.), (0.5, 60.), (0.3, 23.)] {
            for (settings, graph) in planets_under(temperature, tilt) {
                let case = format!("seed {}, {temperature}, {tilt}°", settings.seed);
                let volcanic = volcanic_cells(&graph);
                // The same land, all frozen over the year: where its snow would lie.
                let mut iced = graph.clone();
                for region in &mut iced.regions {
                    region.temperature = 0.;
                }
                assign_biomes(&mut iced, &settings);
                for (id, region) in graph.regions.iter().enumerate() {
                    if region.water {
                        continue;
                    }
                    for (date, _) in extremes_of(region) {
                        let biome = biome_at(region, date);
                        let freezes = region.temperature_at(date) < FREEZING;
                        let changes = freezes != (region.temperature < FREEZING);
                        let case = format!("{case}, {date}: {region:?}");
                        if volcanic[id] {
                            assert!([Scorched, Lava].contains(&region.biome), "{case}");
                            assert_eq!(biome, region.biome, "{case}");
                            rocks += usize::from(changes);
                        } else if !changes {
                            assert_eq!(biome, region.biome, "{case}");
                        } else if !freezes {
                            assert_eq!(biome, Tundra, "{case}");
                            thawed += usize::from(region.biome == Snow);
                        } else if design_column(region) < 3 {
                            assert_eq!(biome, Snow, "{case}");
                            wet += 1;
                        } else {
                            // The rule of the year, then that of its mountains worked out apart.
                            let snowy = iced.regions[id].biome == Snow;
                            let expected = if snowy { Snow } else { region.biome };
                            assert_eq!(biome, expected, "{case}");
                            if relief_within(&graph, id, 1.2) > 0.2 {
                                assert_eq!(biome, Snow, "{case}");
                                dry_mountains += 1;
                            } else if relief_within(&graph, id, 4.) < 0.2 {
                                assert_eq!(biome, region.biome, "{case}");
                                dry_plains += 1;
                            }
                        }
                    }
                }
            }
        }
        println!("AC-9: {wet} wet cells, {dry_mountains} dry ones of mountain under the snow");
        println!("AC-9: {dry_plains} of dry plains without any, {thawed} thawed, {rocks} of rock");
        for count in [wet, dry_mountains, dry_plains, thawed] {
            assert!(count > 100, "{count} cells of a kind");
        }
        assert!(rocks > 20, "{rocks} cells of rock");
    }

    #[test]
    fn a_season_changes_a_biome_across_the_freezing_point_only() {
        const COLD: f32 = FREEZING - 0.01;
        // Its biome in the mean of the year, then on the warmest and the coldest dates of the north.
        let over_the_year = |region: &Region| {
            let dates = extremes_of(region).map(|(date, _)| biome_at(region, date));
            let mean = region.biome_when(region.temperature < FREEZING);
            [mean, dates[0], dates[1]]
        };
        let green = |mountain, moisture| Region {
            mountain,
            ..land(0.6, moisture, false)
        };
        let [ocean, lake] = [true, false].map(|ocean| region(true, true, ocean));
        let [plain, wet, mountain] = [green(false, 0.4999), green(false, 0.5), green(true, 0.)];
        let volcano = green(true, 1.);
        // Its biome over a year without frost, then at a season with some.
        for (region, warm, cold) in [
            (&ocean, Ocean, Ice),
            (&lake, Lake, Ice),
            (&plain, Grassland, Grassland),
            (&plain, Beach, Beach),
            (&wet, Beach, Snow),
            (&wet, TropicalRainForest, Snow),
            (&mountain, SubtropicalDesert, Snow),
            (&volcano, Scorched, Scorched),
            (&volcano, Lava, Lava),
        ] {
            let region = Region {
                temperature: FREEZING,
                seasonal_gap: 0.01,
                biome: warm,
                ..region.clone()
            };
            assert_eq!(over_the_year(&region), [warm, warm, cold], "{region:?}");
            // In the south, at the other end of the year.
            let south = Region {
                seasonal_gap: -0.01,
                ..region
            };
            assert_eq!(over_the_year(&south), [warm, cold, warm], "{south:?}");
        }
        // Its biome over a frozen year, then at a season without frost.
        for (region, cold, warm) in [
            (&ocean, Ice, Ocean),
            (&lake, Ice, Lake),
            (&wet, Snow, Tundra),
            (&mountain, Snow, Tundra),
            (&plain, Tundra, Tundra),
            (&volcano, Scorched, Scorched),
            (&volcano, Lava, Lava),
        ] {
            let region = Region {
                temperature: COLD,
                seasonal_gap: 0.02,
                biome: cold,
                ..region.clone()
            };
            assert_eq!(over_the_year(&region), [cold, warm, cold], "{region:?}");
        }
        // Water right on the freezing point is open, at a season as over the year.
        let exact = Region {
            temperature: FREEZING,
            biome: Ocean,
            ..ocean
        };
        assert_eq!(over_the_year(&exact), [Ocean; 3]);
    }

    #[test]
    fn a_strong_tilt_brings_snowy_winters() {
        /// The same dates everywhere, two months after the solstices, with the sign of the
        /// latitudes whose winter it is: the snow is judged on what the globe shows at once.
        const DATES: [(f32, f32); 2] = [(0.5 + 1. / 6., -1.), (1. / 6., 1.)];
        // Without any local wind, then with those of the app, whose currents move the cold.
        for local_wind_count in [0, 6] {
            // Land under the snow, then all of it, of the hemispheres in winter and in summer.
            let (mut winter, mut year, mut summer) = ([0; 2], [0; 2], [0; 2]);
            for (settings, graph) in PLANETS.iter() {
                let settings = MapSettings {
                    temperature: 0.5,
                    tilt: 60.,
                    local_wind_count,
                    ..*settings
                };
                let mut graph = graph.clone();
                assign_currents(&mut graph, &settings);
                let graph = under(&graph, settings);
                for region in land_regions(&graph) {
                    for (date, sign) in DATES {
                        let of_season = match in_hemisphere(region, sign) {
                            true => &mut winter,
                            false => &mut summer,
                        };
                        of_season[0] += usize::from(biome_at(region, date) == Snow);
                        of_season[1] += 1;
                    }
                    year[0] += usize::from(region.biome == Snow);
                    year[1] += 1;
                }
            }
            let [winter, year, summer] =
                [winter, year, summer].map(|[snowy, all]| snowy as f32 / all as f32);
            println!(
                "AC-10, {local_wind_count} local winds: snow on {winter:.4} in winter, \
                 {year:.4} over the year, {summer:.4} in summer"
            );
            assert!(winter >= 0.1, "{winter} of the land in winter");
            assert!(summer <= 0.01, "{summer} of the land in summer");
        }
    }

    #[test]
    fn a_season_leaves_the_vegetation_alone() {
        let (mut mild, mut icy) = (0, 0);
        for (temperature, tilt) in [(0.5, 23.), (0.5, 60.), (0.3, 90.)] {
            for (settings, graph) in planets_under(temperature, tilt) {
                let case = format!("seed {}, {temperature}, {tilt}°", settings.seed);
                for region in &graph.regions {
                    let frozen = region.temperature < FREEZING;
                    for date in (0..12).map(|month| month as f32 / 12.) {
                        if frozen != (region.temperature_at(date) < FREEZING) {
                            continue;
                        }
                        let case = format!("{case}, {date}: {region:?}");
                        let biome = biome_at(region, date);
                        assert_eq!(biome, region.biome, "{case}");
                        let color = region_color(region, biome, settings.sea_level);
                        assert_eq!(<[f32; 3]>::from(color), region.color, "{case}");
                        mild += usize::from(!frozen && region.is_land());
                        icy += usize::from(frozen);
                    }
                }
            }
        }
        println!("AC-11: {mild} lands never frozen, {icy} cells always frozen");
        assert!(mild > 10_000 && icy > 10_000, "{mild}, {icy}");

        // Always at 0 degrees of its own, a flat map has neither frost nor season.
        for region in &graph(seeded(1)).regions {
            for date in [0., 0.3, 0.7] {
                assert_eq!(biome_at(region, date), region.biome, "{region:?}");
            }
        }
    }
}
