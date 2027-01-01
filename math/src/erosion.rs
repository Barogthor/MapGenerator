//! Erosion pass: the rivers carve valleys into the relief of the plates.

use std::collections::BinaryHeap;
use std::ops::RangeInclusive;

use crate::graph::MapGraph;
use crate::map::{average_elevation, fractal_noise, MapSettings, MapShape, MAP_HALF_EXTENT};
use crate::rivers::{Basin, Drainage, Reached};
use crate::tectonics::{to_elevation, to_height};
use bracket_noise::prelude::FastNoise;
use nalgebra_glm::Vec3;

/// Strengths of the erosion offered to the user, see `MapSettings::erosion`.
pub const EROSIONS: RangeInclusive<f32> = 0.0..=2.0;

/// Steepest slope the erosion leaves, in km per map unit.
const STEEPEST: f32 = 3.3;

/// Steepest slope around a corner higher than all those next to it, in km per map unit.
const SHARPEST: f32 = 0.4;

/// Derives the seed of the roughness from that of the map.
const SEED_MASK: u64 = 0xE20D_ED00;

/// Lowers the land of a `MapGraph` whose elevation and water are assigned, the more water
/// flows there the lower. `heights: Vec<f32>` are those of its corners, in km, as given by
/// `assign_tectonic_elevation` then raised by the extinct volcanoes: unlike the elevations,
/// they are not cut at the summits. Neither the bottom of the water nor the outline of the
/// land changes.
pub(crate) fn erode(graph: &mut MapGraph, heights: Vec<f32>, settings: &MapSettings) {
    /// The more passes, the better the valleys follow the water they gather.
    const PASSES: usize = 10;

    if settings.erosion <= 0. || !graph.regions.iter().any(|r| r.in_map && r.ocean) {
        return;
    }
    let sea = to_height(settings.sea_level);
    let is_land = |elevation: f32| elevation >= settings.sea_level;
    let mut heights: Vec<_> = heights.into_iter().map(|height| height - sea).collect();
    // A light erosion hardly changes the map, except the mouths of the rivers.
    let rough = settings.erosion.min(1.);
    let noise = roughness_noise(settings.seed);
    let shape = graph.shape();
    let volcanoes = graph.volcanoes.iter().filter(|v| !v.active);
    let volcanoes = volcanoes.map(|v| (graph.regions[v.region].site, v.radius));
    let volcanoes: Vec<_> = volcanoes.collect();
    for (c, height) in heights.iter_mut().enumerate() {
        if is_land(graph.corners[c].elevation) {
            let pos = graph.corners[c].pos;
            *height = height.max(0.);
            let rise = rough * roughness(shape, pos, *height, &noise);
            // The extinct volcanoes only wear: the irregularities cut into them.
            let on_volcano = volcanoes
                .iter()
                .any(|&(site, radius)| (pos - site).norm() < radius);
            *height += if on_volcano { -rise.abs() } else { rise };
        }
    }
    let basin = Basin::new(graph);
    for _ in 0..PASSES {
        let strength = settings.erosion / PASSES as f32;
        carve(&basin, &mut heights, strength, settings.cell_side());
    }
    // Like the roughness, hardly there when the erosion is light.
    collapse(graph, &basin, &mut heights, STEEPEST / rough);
    cut_peaks(graph, &mut heights, SHARPEST / rough);
    for (corner, height) in graph.corners.iter_mut().zip(heights) {
        if is_land(corner.elevation) {
            corner.elevation = to_elevation(sea + height).max(settings.sea_level);
        }
    }
    average_elevation(graph);
}

/// Smooth irregularities, as large at every size of the map.
fn roughness_noise(seed: u64) -> FastNoise {
    let mut noise = fractal_noise(seed ^ SEED_MASK);
    noise.set_frequency(12.8);
    noise.set_fractal_octaves(3);
    noise
}

/// Irregularity of the land of a map of a given `MapShape`, at a `pos: Vec3` and a
/// `height: f32` above the sea, in km. The valleys branch out around it, instead of running
/// side by side. Null on the coast.
fn roughness(shape: MapShape, pos: Vec3, height: f32, noise: &FastNoise) -> f32 {
    /// Largest irregularity, in km, and height from which it is reached.
    const ROUGHNESS: f32 = 0.8;
    const FULL_HEIGHT: f32 = 1.5;

    let noise = shape.noise(noise, pos / MAP_HALF_EXTENT);
    ROUGHNESS * noise * (height / FULL_HEIGHT).min(1.)
}

/// One pass over the `Basin` of a map: every corner linked to the ocean gets closer to the next
/// one downhill, the more so as the area it drains is large. `heights: &mut [f32]` are those of
/// the corners above the sea, in km. Never digs below the sea, nor below the next corner.
fn carve(basin: &Basin, heights: &mut [f32], strength: f32, cell_side: f32) {
    /// Least area drained by a corner, in square map units: without it, the smaller the
    /// cells, the less they would erode.
    const MIN_AREA: f32 = 0.5;

    let Drainage { downhill, order } = basin.drain(heights);
    // There are two corners per cell.
    let mut areas = vec![cell_side.powi(2) / 2.; heights.len()];
    for &c in order.iter().rev() {
        if let Some((next, _)) = downhill[c] {
            areas[next] += areas[c];
        }
    }
    // From the ocean up: the next corner already has its new height, so that no strength
    // is too much.
    for c in order {
        let Some((next, length)) = downhill[c] else {
            continue;
        };
        // The mouths touch the ocean: the valleys start from the sea.
        let is_mouth = downhill[next].is_none();
        let base = if is_mouth { 0. } else { heights[next].max(0.) };
        if heights[c] > base {
            // Some corners nearly coincide.
            let length = length.max(0.2 * cell_side);
            let factor = strength * areas[c].max(MIN_AREA).sqrt() / length;
            heights[c] = ((heights[c] + factor * base) / (1. + factor)).max(base);
        }
        if is_mouth {
            // The coast opens where the water comes from.
            heights[next] = heights[next].min(heights[c].max(0.));
        }
    }
}

/// Height at which a corner is drawn in relief, as a `f32`: its `height: f32` above the sea,
/// or 0 by the water and on the rim of the map.
fn drawn_height(graph: &MapGraph, corner: usize, height: f32) -> f32 {
    if graph.touches(corner, |r| r.water || !r.in_map) {
        0.
    } else {
        height
    }
}

/// Brings down the rocks of the slopes over the `steepest: f32`, in km per map unit, like
/// screes: the foot of a slope stays, its top is lowered. `heights: &mut [f32]` are those of
/// the corners above the sea, in km, and the `Basin` that of the same map. As drawn in relief,
/// no corner becomes a pit.
fn collapse(graph: &MapGraph, basin: &Basin, heights: &mut [f32], steepest: f32) {
    let reached = |corner, height| Reached::new(drawn_height(graph, corner, height), corner);
    // From the lowest corner up: once out of the queue, a corner is never lowered again.
    let corners = heights.iter().enumerate();
    let mut queue: BinaryHeap<_> = corners.map(|(c, &height)| reached(c, height)).collect();
    while let Some(lowest) = queue.pop() {
        let (elevation, corner) = (lowest.elevation(), lowest.corner());
        if elevation > drawn_height(graph, corner, heights[corner]) {
            continue;
        }
        for &(next, length) in basin.around(corner) {
            let next = next as usize;
            let highest = elevation + steepest * length;
            if heights[next] > highest {
                heights[next] = highest;
                queue.push(reached(next, highest));
            }
        }
    }
}

/// Cuts the peaks that the active volcanoes of a `MapGraph` raise after the erosion, as much
/// as `erode` does: the craters stay flat. Its elevation and water are assigned; no land
/// becomes water.
pub(crate) fn cut_volcanic_peaks(graph: &mut MapGraph, settings: &MapSettings) {
    if settings.erosion <= 0. || !graph.volcanoes.iter().any(|v| v.active) {
        return;
    }
    let sea = to_height(settings.sea_level);
    let corners = graph.corners.iter();
    let before: Vec<_> = corners.map(|c| to_height(c.elevation) - sea).collect();
    let mut heights = before.clone();
    cut_peaks(graph, &mut heights, SHARPEST / settings.erosion.min(1.));
    for volcano in graph.volcanoes.iter().filter(|v| v.active) {
        for &c in &graph.regions[volcano.region].corners {
            heights[c] = before[c];
        }
    }
    for ((corner, before), height) in graph.corners.iter_mut().zip(before).zip(heights) {
        // The elevations of the other corners do not even change by a rounding.
        if height < before {
            corner.elevation = to_elevation(sea + height).max(settings.sea_level);
        }
    }
    average_elevation(graph);
}

/// Lowers the corners standing alone over all those next to them, down to a slope of
/// `sharpest: f32`, in km per map unit. `heights: &mut [f32]` are those of the corners above
/// the sea, in km.
fn cut_peaks(graph: &MapGraph, heights: &mut [f32], sharpest: f32) {
    for (c, corner) in graph.corners.iter().enumerate() {
        let around = corner.adjacent.iter().map(|&next| {
            let length = (corner.pos - graph.corners[next].pos).norm();
            drawn_height(graph, next, heights[next]) + sharpest * length
        });
        // Still over them all: a cut peak never makes another one.
        heights[c] = heights[c].min(around.fold(f32::MIN, f32::max).max(0.));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundaries::BoundaryKind::{self, *};
    use crate::graph::Region;
    use crate::map::{ReliefSource, TESTED_SIZES};
    use crate::plates::tests::{check_all, generate, small};
    use crate::water::assign_water;

    fn eroded(seed: u64, erosion: f32) -> MapSettings {
        MapSettings {
            relief: ReliefSource::Tectonic,
            erosion,
            ..small(seed)
        }
    }

    fn mean(values: &[f32]) -> f32 {
        assert!(values.len() > 100, "{} cells only", values.len());
        values.iter().sum::<f32>() / values.len() as f32
    }

    #[test]
    fn erosion_carves_the_valleys_of_the_rivers() {
        let cases: Vec<_> = (1..=20).map(|seed| eroded(seed, 1.)).collect();
        let rivers = check_all(&cases, |settings, graph| {
            let (mut climbs, mut stretches, mut arrived) = (0, 0, 0);
            let (mut falls, mut banks) = (0, vec![]);
            for (c, corner) in graph.corners.iter().enumerate() {
                if corner.river_flow == 0 {
                    continue;
                }
                match corner.downhill {
                    Some(next) => {
                        stretches += 1;
                        climbs += usize::from(graph.corners[next].elevation > corner.elevation);
                        falls += usize::from(graph.corners[next].elevation < corner.elevation);
                        let around = corner.adjacent.iter().map(|&d| &graph.corners[d]);
                        let dry = around.filter(|d| d.river_flow == 0);
                        banks.extend(dry.map(|d| d.elevation - corner.elevation));
                    }
                    None => {
                        assert!(graph.touches(c, |r| r.ocean), "seed {}", settings.seed);
                        arrived += corner.river_flow as usize;
                    }
                }
            }
            assert_eq!(arrived, settings.river_count, "seed {}", settings.seed);
            (climbs, stretches, falls, banks)
        });
        let climbs: usize = rivers.iter().map(|r| r.0).sum();
        let stretches: usize = rivers.iter().map(|r| r.1).sum();
        assert!(stretches > 1000, "{stretches} stretches only");
        assert!(
            climbs * 10 <= stretches,
            "{climbs} stretches of {stretches} climb"
        );
        // Neither flat nor on the crests: they run down valleys.
        let falls: usize = rivers.iter().map(|r| r.2).sum();
        assert!(falls * 10 >= stretches * 8, "{falls} of {stretches} fall");
        let banks: Vec<_> = rivers.into_iter().flat_map(|r| r.3).collect();
        let bank = mean(&banks);
        assert!(bank > 0.01, "banks {bank} over the rivers");
    }

    #[test]
    fn the_roughness_of_a_planet_is_read_in_space() {
        let noise = roughness_noise(1);
        let at = |shape, z| roughness(shape, Vec3::new(7., 9., z), 2., &noise);
        // Two places of the north and the south which only differ by their height.
        let gap = |shape| (at(shape, 14.) - at(shape, -14.)).abs();
        assert_eq!(gap(MapShape::Flat), 0.);
        assert!(gap(MapShape::Planet) > 1e-3, "the south mirrors the north");
    }

    #[test]
    fn the_waters_flow_on_an_eroded_planet() {
        let cases: Vec<_> = (1..=20)
            .map(|seed| MapSettings {
                shape: MapShape::Planet,
                ..eroded(seed, 1.)
            })
            .collect();
        let flags = |g: &MapGraph| {
            let flags = g.regions.iter().map(|r| (r.water, r.ocean, r.coast));
            flags.collect::<Vec<_>>()
        };
        let planets = check_all(&cases, |settings, graph| {
            let seed = settings.seed;
            let sea = settings.sea_level;
            // The same planet, had nothing worn it.
            let before = generate(MapSettings {
                erosion: 0.,
                ..*settings
            });
            assert!(flags(graph) == flags(&before), "seed {seed}: seas moved");
            assert!(
                graph.regions.iter().any(|r| r.ocean),
                "seed {seed}: no ocean"
            );
            assert!(
                graph.regions.iter().any(|r| r.coast),
                "seed {seed}: no coast"
            );
            let mut carved = 0;
            for (old, new) in before.corners.iter().zip(&graph.corners) {
                let case = format!("seed {seed}, {:?}", new.pos);
                if old.elevation < sea {
                    assert_eq!(new.elevation, old.elevation, "{case}: the bottom moved");
                } else {
                    assert!((sea..=1.).contains(&new.elevation), "{case}");
                    carved += usize::from(new.elevation < old.elevation);
                }
            }
            let (mut climbs, mut stretches, mut arrived) = (0, 0, 0);
            for (c, corner) in graph.corners.iter().enumerate() {
                if corner.river_flow == 0 {
                    continue;
                }
                match corner.downhill {
                    Some(next) => {
                        stretches += 1;
                        climbs += usize::from(graph.corners[next].elevation > corner.elevation);
                    }
                    None => {
                        assert!(graph.touches(c, |r| r.ocean), "seed {seed}: a lost river");
                        arrived += corner.river_flow as usize;
                    }
                }
            }
            assert_eq!(arrived, settings.river_count, "seed {seed}");
            (climbs, stretches, carved)
        });
        let [climbs, stretches, carved] =
            [0, 1, 2].map(|i| planets.iter().map(|p| [p.0, p.1, p.2][i]).sum::<usize>());
        let share = climbs as f32 / stretches as f32;
        println!("{climbs} stretches of {stretches} climb: {share:.4}; {carved} corners carved");
        let worst = planets.iter().map(|p| p.0 as f32 / p.1.max(1) as f32);
        println!("at worst on a planet: {:.4}", worst.fold(0., f32::max));
        assert!(stretches > 1000, "{stretches} stretches only");
        assert!(
            climbs * 100 <= 12 * stretches,
            "{climbs} stretches of {stretches} climb"
        );
        assert!(carved > 10_000, "{carved} corners carved only");
    }

    #[test]
    fn erosion_keeps_the_seas_and_the_lands() {
        let mut cases = vec![];
        for seed in 1..=5 {
            for sea_level in [0., 0.2, 0.4, 0.5, 0.65, 0.8, 1.] {
                cases.push(MapSettings {
                    sea_level,
                    ..eroded(seed, 0.)
                });
            }
        }
        let flags = |g: &MapGraph| {
            let flags = g.regions.iter().map(|r| (r.water, r.ocean, r.coast));
            flags.collect::<Vec<_>>()
        };
        let maps = check_all(&cases, |settings, before| {
            let sea = settings.sea_level;
            let mut carved = 0;
            for erosion in [0.01, 1., 2.] {
                let settings = MapSettings {
                    erosion,
                    ..*settings
                };
                let mut graph = generate(settings);
                assert!(flags(&graph) == flags(before), "{settings:?}: seas moved");
                // Nor would the new elevations flood or dry any region.
                assign_water(&mut graph, sea);
                assert!(flags(&graph) == flags(before), "{settings:?}: seas moved");
                for (old, new) in before.corners.iter().zip(&graph.corners) {
                    let case = format!("{settings:?}, {:?}", new.pos);
                    if old.elevation < sea {
                        assert_eq!(new.elevation, old.elevation, "{case}: the bottom moved");
                    } else {
                        assert!(new.elevation >= sea, "{case}: {}", new.elevation);
                        // The roughness alone may raise the land: by less than 0.8 km, and
                        // hardly when the erosion is light.
                        let raised = new.elevation - old.elevation;
                        assert!(raised < 0.07 * erosion.min(1.), "{case}: {raised}");
                        carved += usize::from(new.elevation < old.elevation);
                    }
                }
            }
            let lakes = before.regions.iter().filter(|r| r.water && !r.ocean);
            (lakes.count(), carved)
        });
        let [lakes, carved] = [
            maps.iter().map(|m| m.0).sum::<usize>(),
            maps.iter().map(|m| m.1).sum(),
        ];
        assert!(lakes > 100, "{lakes} cells of lake only");
        assert!(carved > 10_000, "{carved} corners carved only");
    }

    #[test]
    fn erosion_is_alike_at_every_size() {
        // Mean share of their height above the sea that the mountains keep.
        let kept = TESTED_SIZES.map(|size| {
            let cases: Vec<_> = (1..=10)
                .map(|seed| MapSettings {
                    size,
                    ..eroded(seed, 0.)
                })
                .collect();
            let heights = check_all(&cases, |settings, before| {
                let graph = generate(MapSettings {
                    erosion: 1.,
                    ..*settings
                });
                let cells = before.regions.iter().zip(&graph.regions);
                let high = cells.filter(|(r, _)| r.in_map && !r.water && r.elevation > 0.8);
                high.map(|(old, new)| (old.elevation - 0.5, new.elevation - 0.5))
                    .collect::<Vec<_>>()
            });
            let (old, new): (Vec<_>, Vec<_>) = heights.into_iter().flatten().unzip();
            mean(&new) / mean(&old)
        });
        assert!(kept.iter().all(|k| (0.5..=0.85).contains(k)), "{kept:?}");
        let (low, high) = (
            kept.iter().copied().fold(f32::MAX, f32::min),
            kept.iter().copied().fold(f32::MIN, f32::max),
        );
        assert!(high - low <= 0.05, "{kept:?}");
    }

    #[test]
    fn eroded_boundaries_keep_their_relief() {
        let cases: Vec<_> = (1..=20).map(|seed| eroded(seed, 1.)).collect();
        // Kind and elevation of the cells near a boundary, `None` far inside a continent.
        let maps = check_all(&cases, |settings, graph| {
            let on_border = |r: &Region| r.neighbors.iter().any(|&j| !graph.regions[j].in_map);
            let cells = graph.regions.iter().filter(|r| r.in_map);
            let (sea, land): (Vec<_>, Vec<_>) =
                cells.filter(|r| on_border(r)).partition(|r| r.ocean);
            assert!(
                sea.len() > 200 && land.is_empty(),
                "seed {}: {} dry cells on the border",
                settings.seed,
                land.len()
            );
            let mut cells = vec![];
            for region in graph.regions.iter().filter(|r| r.in_map && r.continental) {
                let plate = graph.regions.iter().filter(|r| r.plate == region.plate);
                let sides =
                    plate.filter_map(|r| Some((r.boundary?.kind, (r.site - region.site).norm())));
                let nearest = sides.min_by(|a, b| a.1.total_cmp(&b.1));
                // The same distances as in the tests of the plates.
                let place = match nearest {
                    Some((_, distance)) if distance > 6. => None,
                    Some((Collision, distance)) if distance <= 2. => Some(Collision),
                    Some((Cordillera, distance)) if distance <= 3. => Some(Cordillera),
                    Some((Rift, 0.)) => Some(Rift),
                    _ => continue,
                };
                cells.push((place, region.elevation));
            }
            cells
        });
        let cells: Vec<_> = maps.into_iter().flatten().collect();
        let along = |place: Option<BoundaryKind>| {
            let cells = cells.iter().filter(|c| c.0 == place);
            mean(&cells.map(|c| c.1).collect::<Vec<_>>())
        };
        let inside = along(None);
        for kind in [Collision, Cordillera] {
            let elevation = along(Some(kind));
            assert!(
                elevation >= inside + 0.05,
                "{kind:?}: {elevation}, {inside} inside"
            );
        }
        let rift = along(Some(Rift));
        assert!(rift <= inside - 0.03, "rift: {rift}, {inside} inside");
    }

    #[test]
    fn erosion_leaves_neither_cliffs_nor_peaks() {
        // In km per map unit: not the constants, so that they are not loosened unseen.
        const CLIFF: f32 = 3.3;
        const PEAK: f32 = 0.4;

        let volcanic = |settings| MapSettings {
            volcano_share: 0.5,
            hotspot_count: 3,
            ..settings
        };
        let mut cases = vec![];
        for seed in 1..=5 {
            let strong = eroded(seed, 1.);
            cases.extend([eroded(seed, 0.4), strong, volcanic(strong)]);
        }
        // There, the land reaches the rim of the map.
        cases.push(MapSettings {
            sea_level: 0.3,
            ..eroded(1, 1.)
        });
        cases.extend(TESTED_SIZES.map(|size| MapSettings {
            size,
            ..volcanic(eroded(3, 1.))
        }));
        let slopes = check_all(&cases, |settings, graph| {
            let sea = to_height(settings.sea_level);
            // As drawn in relief: flat by the water.
            let height = |c: usize| match graph.touches(c, |r| r.water || !r.in_map) {
                true => 0.,
                false => to_height(graph.corners[c].elevation) - sea,
            };
            let active: Vec<_> = graph.volcanoes.iter().filter(|v| v.active).collect();
            let mut climbs = 0;
            for (c, corner) in graph.corners.iter().enumerate() {
                if height(c) <= 0. {
                    continue;
                }
                let around: Vec<_> = corner
                    .adjacent
                    .iter()
                    .map(|&next| {
                        let length = (corner.pos - graph.corners[next].pos).norm();
                        (height(c) - height(next), length / settings.erosion)
                    })
                    .collect();
                let case = format!("{settings:?}, {:?}", corner.pos);
                // The active volcanoes rise after the erosion: they keep their slopes.
                let on_volcano = active
                    .iter()
                    .any(|v| (corner.pos - graph.regions[v.region].site).norm() < 1.5 * v.radius);
                for &(climb, length) in &around {
                    // Up to the rounding of the elevations.
                    let gentle = climb <= CLIFF * length + 1e-4;
                    assert!(on_volcano || gentle, "{case}: {climb}/{length}");
                    climbs += usize::from(climb > 0.5 * CLIFF * length);
                }
                // Nor do their craters change.
                let in_crater = active
                    .iter()
                    .any(|v| graph.regions[v.region].corners.contains(&c));
                let alone = |&(climb, length): &(f32, f32)| climb > PEAK * length + 1e-4;
                assert!(in_crater || !around.iter().all(alone), "{case}: a peak");
            }
            climbs
        });
        // There still are mountains.
        let slopes: usize = slopes.into_iter().sum();
        assert!(slopes > 3000, "{slopes} steep slopes only");
    }

    #[test]
    fn no_strength_digs_below_the_next_corner() {
        for (settings, graph) in [0.4, 0.5, 0.65].map(|sea_level| {
            let settings = MapSettings {
                sea_level,
                ..eroded(3, 0.)
            };
            (settings, generate(settings))
        }) {
            let sea = to_height(settings.sea_level);
            let corners = graph.corners.iter();
            let before: Vec<_> = corners.map(|c| to_height(c.elevation) - sea).collect();
            let basin = Basin::new(&graph);
            let downhill = basin.drain(&before).downhill;
            for strength in [0.1, 1., 1e6] {
                let mut after = before.clone();
                carve(&basin, &mut after, strength, settings.cell_side());
                let mut carved = 0;
                for (c, next) in downhill.iter().enumerate() {
                    let case = format!("{strength}, {:?}", graph.corners[c].pos);
                    assert!(after[c] <= before[c], "{case}: raised");
                    let Some((next, _)) = *next else { continue };
                    if downhill[next].is_none() && after[c] >= 0. {
                        assert!(after[next] <= after[c], "{case}: a cliff at the mouth");
                    }
                    if after[c] < before[c] {
                        carved += 1;
                        let base = after[next].max(0.);
                        assert!(after[c] >= base, "{case}: too deep");
                        // Down to what the next corner has become, not to what it was.
                        assert!(strength < 1e6 || after[c] < base + 0.01, "{case}: too high");
                    }
                }
                assert!(carved > 300, "{strength}: {carved} corners");
            }
        }
    }
}
