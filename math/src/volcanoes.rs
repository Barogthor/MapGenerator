//! Volcanoes: cones raised where the plates explain them, along the subductions and the rifts.

use std::collections::HashMap;
use std::ops::{Range, RangeInclusive};

use nalgebra_glm::Vec2;
use rand::{rngs::StdRng, RngExt, SeedableRng};

use crate::boundaries::BoundaryKind::{self, *};
use crate::graph::MapGraph;
use crate::map::{average_elevation, MapSettings, MAP_HALF_EXTENT};
use crate::tectonics::to_elevation;

/// Shares of the possible volcanoes offered to the user, see `MapSettings::volcano_share`.
pub const VOLCANO_SHARES: RangeInclusive<f32> = 0.0..=1.0;

/// A volcano raised over the relief of the plates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Volcano {
    /// Id of the region at its center, in `MapGraph::regions`.
    pub region: usize,
    /// Radius of its foot, in map units.
    pub radius: f32,
    /// Height of the cone over the terrain, in km, if it had no crater.
    pub height: f32,
    /// `false` for an extinct one, worn by the erosion.
    pub active: bool,
}

/// Derives the seed of the volcanoes from that of the map.
const SEED_MASK: u64 = 0x701C_A405;

/// Sets the volcanoes of a `MapGraph` whose boundaries are assigned: places drawn all over
/// the map, kept where the plates may raise a volcano far enough from the previous ones.
/// `MapSettings::volcano_share` then tells which of them hold one, so that changing it
/// moves neither the places nor the volcanoes left.
pub(crate) fn assign_volcanoes(graph: &mut MapGraph, settings: &MapSettings) {
    /// Places drawn: enough to fill the boundaries.
    const DRAWS: usize = 6000;
    /// No volcano reaches the border of the map, where the ocean closes it.
    const BORDER: f32 = 4.;
    /// Lowest intensity of a boundary with volcanoes.
    const MIN_INTENSITY: f32 = 0.15;

    graph.volcanoes.clear();
    if settings.volcano_share <= 0. {
        return;
    }
    let regions = graph.regions.iter().enumerate();
    let regions = Tiles::new(
        regions
            .filter(|(_, r)| r.in_map)
            .map(|(id, r)| (r.site, id)),
    );
    let fronts = Tiles::new(graph.plate_edges().map(|edge| {
        let [from, to] = edge.corners.map(|id| graph.corners[id].pos);
        ((from + to) / 2., edge.regions)
    }));

    let mut rng = StdRng::seed_from_u64(settings.seed ^ SEED_MASK);
    let reach = MAP_HALF_EXTENT - BORDER;
    let mut places: Vec<Vec2> = vec![];
    let mut volcanoes = vec![];
    for _ in 0..DRAWS {
        let place = Vec2::new(
            rng.random_range(-reach..reach),
            rng.random_range(-reach..reach),
        );
        // Drawn even for nothing: a place never changes the next ones.
        let [chance, width, rise]: [f32; 3] = rng.random();
        let Some((_, id)) = regions.nearest(place, |_| true) else {
            continue;
        };
        let region = &graph.regions[id];
        let on_plate = |&id: &usize| graph.regions[id].plate == region.plate;
        let front = fronts.nearest(region.site, |sides| sides.iter().any(on_plate));
        let Some((distance, sides)) = front else {
            continue;
        };
        let side = sides.into_iter().find(on_plate);
        let Some(boundary) = side.and_then(|id| graph.regions[id].boundary) else {
            continue;
        };
        let Some(family) = Family::along(boundary.kind) else {
            continue;
        };
        if boundary.intensity < MIN_INTENSITY
            || region.continental != family.continental
            || !family.distances.contains(&distance)
            || places
                .iter()
                .any(|other| (other - region.site).norm() < family.spacing)
        {
            continue;
        }
        places.push(region.site);
        if chance < settings.volcano_share {
            let within = |[low, high]: [f32; 2], share| low + share * (high - low);
            volcanoes.push(Volcano {
                region: id,
                radius: within(family.radii, width),
                height: within(family.heights, rise),
                // The largest two thirds: the others had time to wear.
                active: width + rise > 0.8,
            });
        }
    }
    graph.volcanoes = volcanoes;
}

/// The volcanoes of a `BoundaryKind`, in map units and in km.
struct Family {
    /// Crust they rise on.
    continental: bool,
    /// Distances to the boundary.
    distances: Range<f32>,
    /// Least distance to the other volcanoes.
    spacing: f32,
    /// Smallest and largest `Volcano::radius`.
    radii: [f32; 2],
    /// Smallest and largest `Volcano::height`.
    heights: [f32; 2],
}

impl Family {
    /// Volcanoes on the side of a boundary undergoing this `BoundaryKind`, if any: the
    /// sinking plate melts under the other one, and a rift opens the crust.
    fn along(kind: BoundaryKind) -> Option<Self> {
        match kind {
            Cordillera => Some(Self {
                continental: true,
                distances: 1.3..2.3,
                spacing: 3.,
                radii: [1.4, 1.9],
                heights: [2.6, 4.2],
            }),
            // Higher: they start from the bottom of the sea.
            Arc => Some(Self {
                continental: false,
                distances: 1.1..2.1,
                spacing: 3.,
                radii: [1.7, 2.3],
                heights: [4., 5.5],
            }),
            Rift => Some(Self {
                continental: true,
                distances: 0.5..1.5,
                spacing: 5.4,
                radii: [1.3, 1.9],
                heights: [2.2, 4.],
            }),
            Trench | Ridge | Transform | Collision => None,
        }
    }
}

/// Values by the square tile their position lies in.
struct Tiles<T>(HashMap<[i32; 2], Vec<(Vec2, T)>>);

impl<T: Copy> Tiles<T> {
    /// Side of a tile, in map units: over any distance looked for.
    const SIDE: f32 = 2.5;

    fn new(values: impl Iterator<Item = (Vec2, T)>) -> Self {
        let mut tiles: HashMap<_, Vec<_>> = HashMap::new();
        for (pos, value) in values {
            tiles.entry(Self::key(pos)).or_default().push((pos, value));
        }
        Self(tiles)
    }

    fn key(pos: Vec2) -> [i32; 2] {
        [pos.x, pos.y].map(|v| (v / Self::SIDE).floor() as i32)
    }

    /// Nearest value satisfying a predicate, after its distance to a `point: Vec2`. May be
    /// missed when farther than `SIDE`.
    fn nearest(&self, point: Vec2, keep: impl Fn(&T) -> bool) -> Option<(f32, T)> {
        let [x, y] = Self::key(point);
        let keys = (x - 1..=x + 1).flat_map(|x| (y - 1..=y + 1).map(move |y| [x, y]));
        let around = keys.filter_map(|key| self.0.get(&key)).flatten();
        let around = around.filter(|(_, value)| keep(value));
        let around = around.map(|&(pos, value)| ((pos - point).norm(), value));
        around.min_by(|a, b| a.0.total_cmp(&b.0))
    }
}

/// Raises the volcanoes of a `MapGraph` over its terrain: the active ones, whose crater is
/// then flat, or the extinct ones. `heights: &mut [f32]` are those of its corners above the
/// sea, in km; the elevations follow. `cell_side: f32` is the side of a cell in map units.
pub(crate) fn raise_volcanoes(
    graph: &mut MapGraph,
    heights: &mut [f32],
    active: bool,
    cell_side: f32,
) {
    /// Distance from the center to the rim of the crater, in cells.
    const RIM: f32 = 0.75;

    let mut cones = vec![0f32; heights.len()];
    for volcano in graph.volcanoes.iter().filter(|v| v.active == active) {
        let center = &graph.regions[volcano.region];
        let cone = |distance: f32| {
            let ratio = distance.max(RIM * cell_side) / volcano.radius;
            volcano.height * (1. - ratio).max(0.).powf(1.5)
        };
        for (added, corner) in cones.iter_mut().zip(&graph.corners) {
            let offset = corner.pos - center.site;
            if offset.amax() < volcano.radius {
                *added = added.max(cone(offset.norm()));
            }
        }
        // The corners of a stretched cell may lie beyond the rim.
        for &c in &center.corners {
            cones[c] = cones[c].max(cone(0.));
        }
        if active {
            let ground = center.corners.iter().map(|&c| heights[c]).sum::<f32>();
            let ground = ground / center.corners.len() as f32;
            center.corners.iter().for_each(|&c| heights[c] = ground);
        }
    }
    for ((corner, height), cone) in graph.corners.iter_mut().zip(heights).zip(cones) {
        // The elevations of the other corners do not even change by a rounding.
        if cone > 0. {
            *height += cone;
            corner.elevation = to_elevation(*height);
        }
    }
    average_elevation(graph);
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use super::*;
    use crate::biomes::Biome;
    use crate::map::{assign_plate_relief, ReliefSource, MAP_SIZES};
    use crate::plates::tests::{check_all, small};
    use crate::rivers::assign_rivers;
    use crate::tectonics::to_height;
    use crate::water::assign_water;

    fn volcanic(seed: u64, volcano_share: f32) -> MapSettings {
        MapSettings {
            relief: ReliefSource::Tectonic,
            erosion: 1.,
            volcano_share,
            ..small(seed)
        }
    }

    type SeededMap = (MapSettings, MapGraph);

    /// Maps of the seeds 1 to 20 with every volcano, at sizes 64 and 128: generated once
    /// for all the tests.
    static MAPS: LazyLock<[Vec<SeededMap>; 2]> = LazyLock::new(|| {
        [64, 128].map(|size| {
            let cases: Vec<_> = (1..=20).map(|seed| sized(seed, size)).collect();
            check_all(&cases, |settings, graph| (*settings, graph.clone()))
        })
    });

    fn sized(seed: u64, size: u32) -> MapSettings {
        MapSettings {
            size,
            ..volcanic(seed, 1.)
        }
    }

    /// Applies `check` to every map, on one thread each.
    fn check_maps<T: Send>(
        maps: &[SeededMap],
        check: impl Fn(&MapSettings, &MapGraph) -> T + Sync,
    ) -> Vec<T> {
        let check = &check;
        std::thread::scope(|scope| {
            let spawn = |(settings, graph)| scope.spawn(move || check(settings, graph));
            let workers: Vec<_> = maps.iter().map(|(s, g)| spawn((s, g))).collect();
            workers.into_iter().map(|w| w.join().unwrap()).collect()
        })
    }

    fn median(mut values: Vec<f32>) -> f32 {
        assert!(values.len() > 20, "{} values only", values.len());
        values.sort_by(f32::total_cmp);
        values[values.len() / 2]
    }

    /// Kind of the nearest boundary of the plate of a region, and its distance.
    fn nearest_boundary(graph: &MapGraph, region: usize) -> (BoundaryKind, f32) {
        let region = &graph.regions[region];
        let sides = graph.plate_edges().filter_map(|edge| {
            let sides = edge.regions.iter().map(|&id| &graph.regions[id]);
            let side = sides.into_iter().find(|r| r.plate == region.plate)?;
            let [from, to] = edge.corners.map(|id| graph.corners[id].pos);
            let distance = ((from + to) / 2. - region.site).norm();
            Some((side.boundary.unwrap().kind, distance))
        });
        sides.min_by(|a, b| a.1.total_cmp(&b.1)).unwrap()
    }

    #[test]
    fn volcanoes_follow_the_boundaries() {
        for maps in MAPS.iter() {
            let size = maps[0].0.size;
            let maps = check_maps(maps, |settings, graph| {
                let mut kinds = vec![];
                for (i, volcano) in graph.volcanoes.iter().enumerate() {
                    let case = format!("{settings:?}: {volcano:?}");
                    let region = &graph.regions[volcano.region];
                    assert!(region.in_map, "{case}");
                    assert!((1.3..=2.3).contains(&volcano.radius), "{case}");
                    let (kind, distance) = nearest_boundary(graph, volcano.region);
                    assert!(distance <= 3., "{case}: {distance} away");
                    let crust = match kind {
                        Cordillera | Rift => true,
                        Arc => false,
                        _ => panic!("{case}: along a {kind:?}"),
                    };
                    assert_eq!(region.continental, crust, "{case}: along a {kind:?}");
                    for other in &graph.volcanoes[..i] {
                        let gap = (graph.regions[other.region].site - region.site).norm();
                        assert!(gap >= 2.5, "{case}: {gap} away from {other:?}");
                    }
                    kinds.push(kind);
                }
                kinds
            });
            let kinds = maps.concat();
            for kind in [Cordillera, Arc, Rift] {
                let count = kinds.iter().filter(|&&k| k == kind).count();
                assert!(count >= 20, "size {size}: {count} along a {kind:?}");
            }
        }
    }

    #[test]
    fn active_volcanoes_stand_out() {
        for maps in MAPS.iter() {
            let size = maps[0].0.size;
            let maps = check_maps(maps, |_, graph| {
                // What shows: the water hides the slopes below the sea.
                let height = |elevation: f32| to_height(elevation).max(0.);
                let shown = graph.volcanoes.iter().filter(|v| v.active);
                let shown = shown.filter(|v| !graph.regions[v.region].water);
                let rises = shown.map(|volcano| {
                    let center = &graph.regions[volcano.region];
                    let foot = graph.regions.iter().filter(|r| {
                        let distance = (r.site - center.site).norm();
                        r.in_map && (volcano.radius..volcano.radius + 1.).contains(&distance)
                    });
                    let foot: Vec<_> = foot.map(|r| height(r.elevation)).collect();
                    assert!(foot.len() > 3, "{volcano:?}");
                    height(center.elevation) - foot.iter().sum::<f32>() / foot.len() as f32
                });
                rises.collect::<Vec<_>>()
            });
            let rise = median(maps.concat());
            assert!(rise >= 1., "size {size}: {rise} km over the foot");
        }
    }

    /// Mean height of the corners of a region, in km.
    fn height_of(graph: &MapGraph, region: usize) -> f32 {
        let corners = &graph.regions[region].corners;
        let heights = corners
            .iter()
            .map(|&c| to_height(graph.corners[c].elevation));
        heights.sum::<f32>() / corners.len() as f32
    }

    #[test]
    fn erosion_only_carves_the_extinct_volcanoes() {
        let maps = MAPS.concat();
        let maps = check_maps(&maps, |settings, graph| {
            // Same map with another erosion, and only some of its volcanoes.
            let relief = |erosion: f32, keep: fn(&Volcano) -> bool| {
                let mut graph = graph.clone();
                graph.volcanoes.retain(keep);
                let settings = MapSettings {
                    erosion,
                    ..*settings
                };
                assign_plate_relief(&mut graph, &settings);
                graph
            };
            let bare = [relief(0., |v| !v.active), relief(0., |_| true)];
            let carved = [relief(1., |v| !v.active), graph.clone()];
            // Terrain under the extinct ones.
            let grounds = [0., 1.].map(|e| relief(e, |_| false));
            let (mut added, mut lost) = (vec![], vec![]);
            for volcano in &graph.volcanoes {
                let id = volcano.region;
                if volcano.active {
                    let cones = [&bare, &carved].map(|[before, after]| {
                        let cut = after.regions[id].elevation > 0.999;
                        (!cut).then(|| height_of(after, id) - height_of(before, id))
                    });
                    // No elevation goes over 1: the highest cones are cut there.
                    if let [Some(bare), Some(carved)] = cones {
                        added.push([bare, carved]);
                    }
                } else if !bare[0].regions[id].water {
                    let heights = [&bare[0], &carved[0]].map(|graph| height_of(graph, id));
                    let cones = [0, 1].map(|i| heights[i] - height_of(&grounds[i], id));
                    lost.push([heights[0] - heights[1], cones[0] - cones[1]]);
                }
            }
            (added, lost)
        });
        let (added, lost): (Vec<_>, Vec<_>) = maps.into_iter().unzip();
        let (added, lost) = (added.concat(), lost.concat());
        let active = MAPS
            .iter()
            .flatten()
            .flat_map(|(_, graph)| &graph.volcanoes);
        let active = active.filter(|v| v.active).count();
        // Few cones are cut: 7 %, mostly without erosion.
        assert!(added.len() > 200 && 10 * added.len() >= 9 * active);
        for [bare, carved] in added {
            assert!(bare > 0.3, "a cone of {bare} km");
            assert!((bare - carved).abs() < 0.01, "{bare} km, then {carved}");
        }
        let kept = lost.iter().filter(|lost| lost[0] <= 0.).count();
        assert!(kept == 0, "{kept} of {} keep their height", lost.len());
        // Not only the ground under them: the cones themselves.
        let lost = median(lost.iter().map(|lost| lost[1]).collect());
        assert!(lost > 0.3, "{lost} km of cone lost");
    }

    #[test]
    fn craters_are_never_on_the_coast() {
        let large: Vec<_> = (1..=8).map(|seed| sized(seed, MAP_SIZES[2])).collect();
        let large = check_all(&large, |settings, graph| (*settings, graph.clone()));
        for maps in MAPS.iter().chain([&large]) {
            let size = maps[0].0.size;
            let maps = check_maps(maps, |settings, graph| {
                let mut craters = vec![];
                for volcano in graph.volcanoes.iter().filter(|v| v.active) {
                    let region = &graph.regions[volcano.region];
                    let mut around = region.neighbors.iter().map(|&i| &graph.regions[i]);
                    // In relief, the corners of the water are at the sea level.
                    if !region.water && !around.any(|r| r.water) {
                        craters.push(volcano.region);
                    }
                }
                for (id, region) in graph.regions.iter().enumerate() {
                    let case = format!("{settings:?}: {:?}", region.site);
                    let crater = region.biome == Biome::Lava;
                    assert_eq!(crater, craters.contains(&id), "{case}");
                    if !crater {
                        continue;
                    }
                    assert!(!region.coast, "{case}: on the coast");
                    assert_eq!(region.color, <[f32; 3]>::from(Biome::Lava.color()));
                    for &i in &region.neighbors {
                        assert_eq!(graph.regions[i].biome, Biome::Scorched, "{case}");
                    }
                    // Flat, unlike the slopes around.
                    let corners = region.corners.iter();
                    let elevations = corners.map(|&c| graph.corners[c].elevation);
                    let gaps = elevations.map(|e| (e - region.elevation).abs());
                    let gap = gaps.fold(0., f32::max);
                    assert!(gap < 1e-4, "{case}: {gap}");
                }
                craters.len()
            });
            let craters: usize = maps.iter().sum();
            assert!(craters >= 10, "size {size}: {craters} craters");
        }
    }

    #[test]
    fn volcanoes_keep_the_waters_flowing() {
        for share in [0.5, 1.] {
            let cases: Vec<_> = (1..=20).map(|seed| volcanic(seed, share)).collect();
            let rivers = check_all(&cases, |settings, graph| {
                let case = format!("{settings:?}");
                let shown = graph.volcanoes.iter();
                let shown = shown.filter(|v| !graph.regions[v.region].water).count();
                let border = graph
                    .regions
                    .iter()
                    .filter(|r| r.in_map && r.neighbors.iter().any(|&i| !graph.regions[i].in_map));
                border.for_each(|r| assert!(r.ocean, "{case}: {:?} is dry", r.site));
                let (mut climbs, mut stretches, mut arrived) = (0, 0, 0);
                for (c, corner) in graph.corners.iter().enumerate() {
                    if corner.river_flow == 0 {
                        continue;
                    }
                    if let Some(next) = corner.downhill {
                        stretches += 1;
                        climbs += usize::from(graph.corners[next].elevation > corner.elevation);
                    } else {
                        assert!(graph.touches(c, |r| r.ocean), "{case}");
                        arrived += corner.river_flow as usize;
                    }
                }
                assert_eq!(arrived, settings.river_count, "{case}");
                // The sea and the rivers are those of the final relief.
                let mut again = graph.clone();
                assign_water(&mut again, settings.sea_level);
                assign_rivers(&mut again, settings.seed, settings.river_count);
                assert!(again == *graph, "{case}");
                [climbs, stretches, shown]
            });
            let [climbs, stretches, shown] =
                [0, 1, 2].map(|i| rivers.iter().map(|r| r[i]).sum::<usize>());
            assert!(shown > 50, "{shown} volcanoes over the water only");
            assert!(stretches > 1000, "{stretches} stretches only");
            assert!(
                100 * climbs <= 12 * stretches,
                "share {share}: {climbs} stretches of {stretches} climb"
            );
        }
    }

    #[test]
    fn more_volcanoes_keep_the_others() {
        let counts = check_maps(&MAPS[0], |settings, all| {
            let shares = [0., 0.25, 0.5, 0.75];
            let maps = shares.map(|volcano_share| {
                let mut graph = all.clone();
                let settings = MapSettings {
                    volcano_share,
                    ..*settings
                };
                assign_volcanoes(&mut graph, &settings);
                graph.volcanoes
            });
            for pair in [&maps[..], std::slice::from_ref(&all.volcanoes)]
                .concat()
                .windows(2)
            {
                let kept = pair[1].iter().filter(|v| pair[0].contains(v));
                // The same ones, to the last field, in the same order.
                assert!(kept.eq(&pair[0]), "{settings:?}");
            }
            [maps[0].len(), maps[2].len(), all.volcanoes.len()]
        });
        let [none, half, all] = [0, 1, 2].map(|i| counts.iter().map(|c| c[i]).sum::<usize>());
        assert_eq!(none, 0);
        assert!(all > 100, "{all} volcanoes");
        let share = half as f32 / all as f32;
        assert!((0.4..=0.6).contains(&share), "{share} at 50 %");
    }
}
