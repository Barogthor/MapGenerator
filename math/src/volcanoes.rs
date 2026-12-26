//! Volcanoes: cones raised where the plates explain them, along the subductions and the
//! rifts, and in chains behind the hotspots the plates pass over.

use std::collections::HashMap;
use std::f32::consts::TAU;
use std::ops::{Range, RangeInclusive};

use nalgebra_glm::{vec3, Vec3};
use rand::{rngs::StdRng, RngExt, SeedableRng};

use crate::boundaries::BoundaryKind::{self, *};
use crate::graph::MapGraph;
use crate::map::{average_elevation, MapSettings, MapShape, MAP_HALF_EXTENT};
use crate::plates::{on_planet, past_plates, Plate};
use crate::tectonics::to_elevation;

/// Shares of the possible volcanoes offered to the user, see `MapSettings::volcano_share`.
pub const VOLCANO_SHARES: RangeInclusive<f32> = 0.0..=1.0;

/// Numbers of hotspots offered to the user, see `MapSettings::hotspot_count`.
pub const HOTSPOT_COUNTS: RangeInclusive<usize> = 0..=8;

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
    /// Rank of the hotspot it was born over, `None` along a boundary. Those of a hotspot
    /// follow one another in `MapGraph::volcanoes`, from the youngest to the oldest.
    pub hotspot: Option<usize>,
}

/// Derives the seed of the volcanoes from that of the map.
const SEED_MASK: u64 = 0x701C_A405;

/// Derives the seed of the hotspots from that of the map: another stream than that of the
/// other volcanoes, so that neither setting moves the volcanoes of the other one.
const HOTSPOT_SEED_MASK: u64 = 0x4075_9075;

/// Places drawn all over the map, at most: enough to fill it.
const DRAWS: usize = 6000;

/// Farthest from the center of a flat map a volcano is, along each axis: none along a
/// boundary reaches the border, where the ocean closes the map. The hotspots leave larger
/// ones. A planet has no border: its volcanoes rise anywhere.
const REACH: f32 = MAP_HALF_EXTENT - 4.;
const HOTSPOT_REACH: f32 = MAP_HALF_EXTENT - 5.;

/// Draws a place evenly all over a map of a given `MapShape`, as a `Vec3`: within
/// `reach: f32` of the center of a flat map along each axis, anywhere on a planet.
fn draw_place(shape: MapShape, reach: f32, rng: &mut StdRng) -> Vec3 {
    match shape {
        MapShape::Flat => vec3(
            rng.random_range(-reach..reach),
            rng.random_range(-reach..reach),
            0.,
        ),
        MapShape::Planet => {
            let z: f32 = rng.random_range(-1.0..1.0);
            on_planet(z, rng.random_range(0.0..TAU))
        }
    }
}

/// Sets the volcanoes of a `MapGraph` whose boundaries are assigned.
pub(crate) fn assign_volcanoes(graph: &mut MapGraph, settings: &MapSettings) {
    graph.volcanoes.clear();
    if settings.volcano_share <= 0. && settings.hotspot_count == 0 {
        return;
    }
    let regions = graph.regions.iter().enumerate();
    let regions = regions.filter(|(_, r)| r.in_map);
    let regions = Tiles::new(regions.map(|(id, r)| (r.site, id)));
    let possible = boundary_volcanoes(graph, &regions, settings);
    // The chains keep away from every place, so that they do not depend on the share.
    let places = possible.iter().map(|(v, _)| graph.regions[v.region].site);
    let chains = hotspot_volcanoes(graph, &regions, settings, places.collect());
    // `MapSettings::volcano_share` tells which places hold a volcano: changing it moves
    // neither the places nor the volcanoes left.
    let raised = possible.into_iter();
    let raised = raised.filter(|&(_, chance)| chance < settings.volcano_share);
    graph.volcanoes = raised.map(|(volcano, _)| volcano).chain(chains).collect();
}

/// Possible volcanoes along the boundaries of the plates, each with a chance in `[0, 1)`:
/// places drawn all over the map, kept where the plates may raise a volcano far enough from
/// the previous ones.
fn boundary_volcanoes(
    graph: &MapGraph,
    regions: &Tiles<usize>,
    settings: &MapSettings,
) -> Vec<(Volcano, f32)> {
    /// Lowest intensity of a boundary with volcanoes.
    const MIN_INTENSITY: f32 = 0.15;

    let fronts = Tiles::new(graph.plate_edges().map(|edge| {
        let [from, to] = edge.corners.map(|id| graph.corners[id].pos);
        ((from + to) / 2., edge.regions)
    }));

    let mut rng = StdRng::seed_from_u64(settings.seed ^ SEED_MASK);
    let mut places: Vec<Vec3> = vec![];
    let mut volcanoes = vec![];
    for _ in 0..DRAWS {
        let place = draw_place(settings.shape, REACH, &mut rng);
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
        let within = |[low, high]: [f32; 2], share| low + share * (high - low);
        let volcano = Volcano {
            region: id,
            radius: within(family.radii, width),
            height: within(family.heights, rise),
            // The largest two thirds: the others had time to wear.
            active: width + rise > 0.8,
            hotspot: None,
        };
        volcanoes.push((volcano, chance));
    }
    volcanoes
}

/// Chains left by the hotspots, one after the other: places drawn all over the map, kept
/// where there is room for a chain, until there are `MapSettings::hotspot_count`. They keep
/// away from the places `taken: Vec<Vec3>` by the other volcanoes.
fn hotspot_volcanoes(
    graph: &MapGraph,
    regions: &Tiles<usize>,
    settings: &MapSettings,
    mut taken: Vec<Vec3>,
) -> Vec<Volcano> {
    /// Least distances of a hotspot to the boundaries and to the other hotspots.
    const FROM_BOUNDARIES: f32 = 4.;
    const FROM_HOTSPOTS: f32 = 9.;
    /// Fewest volcanoes of a chain.
    const SHORTEST: usize = 4;

    if settings.hotspot_count == 0 {
        return vec![];
    }
    let fronts = graph.plate_edges().map(|edge| {
        let [from, to] = edge.corners.map(|id| graph.corners[id].pos);
        (from + to) / 2.
    });
    let fronts: Vec<_> = fronts.collect();
    // Movements of the plates, back in time.
    let past = past_plates(&graph.plates, settings.seed, settings.epochs as usize - 1);
    let past = past.iter().rev().map(Vec::as_slice);
    let history: Vec<_> = [&graph.plates[..]].into_iter().chain(past).collect();

    let mut rng = StdRng::seed_from_u64(settings.seed ^ HOTSPOT_SEED_MASK);
    let mut heads: Vec<Vec3> = vec![];
    let mut volcanoes = vec![];
    for _ in 0..DRAWS {
        if heads.len() == settings.hotspot_count {
            break;
        }
        let place = draw_place(settings.shape, HOTSPOT_REACH, &mut rng);
        let near = |other: &Vec3, distance: f32| (other - place).norm() < distance;
        if heads.iter().any(|head| near(head, FROM_HOTSPOTS))
            || fronts.iter().any(|front| near(front, FROM_BOUNDARIES))
        {
            continue;
        }
        let chain = chain_from(place, graph, regions, &history, &taken);
        if chain.len() < SHORTEST {
            continue;
        }
        volcanoes.extend(chain.iter().enumerate().map(|(age, &(_, region))| {
            // The older, the more it wore and sank.
            let size = 1. - 0.2 * age as f32 / LONGEST_CHAIN as f32;
            let [radius, height] = if graph.regions[region].continental {
                [2.1, 4.]
            } else {
                // From the bottom of the sea.
                [4.2, 9.]
            };
            Volcano {
                region,
                radius: radius * size.sqrt(),
                height: height * size,
                active: age == 0,
                hotspot: Some(heads.len()),
            }
        }));
        heads.push(place);
        taken.extend(chain.into_iter().map(|(pos, _)| pos));
    }
    volcanoes
}

/// Most volcanoes left by a hotspot.
const LONGEST_CHAIN: usize = 8;

/// Positions of the volcanoes left by a hotspot at `head: Vec3`, from the youngest, with
/// the ids of their regions. The older ones went away with their plate: from the hotspot,
/// they follow its movements `history: &[&[Plate]]`, the present one first. The chain ends
/// with the plate or its crust, and before coming back or reaching the `others: &[Vec3]`.
/// On a planet, each plate turns around its axis: the chain bends along its circles.
fn chain_from(
    head: Vec3,
    graph: &MapGraph,
    regions: &Tiles<usize>,
    history: &[&[Plate]],
    others: &[Vec3],
) -> Vec<(Vec3, usize)> {
    /// Distance between two volcanoes.
    const STEP: f32 = 3.4;
    /// Least distance to the other crust: along a continent, the islands would join it.
    const FROM_SHORE: f32 = 3.;
    /// Least distance to the volcanoes other than the previous one.
    const SPACING: f32 = 3.;

    let mut chain: Vec<(Vec3, usize)> = vec![];
    let mut pos = head;
    for age in 0..LONGEST_CHAIN {
        let Some((_, id)) = regions.nearest(pos, |_| true) else {
            break;
        };
        let region = &graph.regions[id];
        let first = &graph.regions[chain.first().map_or(id, |&(_, first)| first)];
        let other_crust = |&id: &usize| graph.regions[id].continental != first.continental;
        let shore = regions.nearest(pos, other_crust);
        let older = chain.iter().rev().skip(1).map(|(pos, _)| pos);
        let back = chain
            .last()
            .is_some_and(|(last, _)| (pos - head).norm() < (last - head).norm() + STEP / 3.);
        let beyond = graph.shape() == MapShape::Flat && pos.amax() > HOTSPOT_REACH;
        if beyond
            || region.plate != first.plate
            || shore.is_some_and(|(distance, _)| distance < FROM_SHORE)
            || back
            || older
                .chain(others)
                .any(|other| (other - pos).norm() < SPACING)
        {
            break;
        }
        chain.push((pos, id));
        // The epochs share the moves of the longest chain: one fewer than its volcanoes.
        let epoch = age * history.len() / (LONGEST_CHAIN - 1);
        let epoch = epoch.min(history.len() - 1);
        pos = history[epoch][region.plate].carried(pos, STEP);
    }
    chain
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

/// Values by the cube their position lies in: those of a flat map are all at the same height.
struct Tiles<T>(HashMap<[i32; 3], Vec<(Vec3, T)>>);

impl<T: Copy> Tiles<T> {
    /// Side of a cube, in map units: over any distance looked for.
    const SIDE: f32 = 3.;

    fn new(values: impl Iterator<Item = (Vec3, T)>) -> Self {
        let mut tiles: HashMap<_, Vec<_>> = HashMap::new();
        for (pos, value) in values {
            tiles.entry(Self::key(pos)).or_default().push((pos, value));
        }
        Self(tiles)
    }

    fn key(pos: Vec3) -> [i32; 3] {
        [pos.x, pos.y, pos.z].map(|v| (v / Self::SIDE).floor() as i32)
    }

    /// Nearest value satisfying a predicate, after its distance to a `point: Vec3`. May be
    /// missed when farther than `SIDE`.
    fn nearest(&self, point: Vec3, keep: impl Fn(&T) -> bool) -> Option<(f32, T)> {
        let [x, y, z] = Self::key(point);
        let keys = (x - 1..=x + 1).flat_map(|x| (y - 1..=y + 1).map(move |y| [x, y]));
        let keys = keys.flat_map(|[x, y]| (z - 1..=z + 1).map(move |z| [x, y, z]));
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
    let mut cones = cones(graph, |v| v.active == active, cell_side);
    if active {
        for volcano in graph.volcanoes.iter().filter(|v| v.active) {
            let corners = &graph.regions[volcano.region].corners;
            let ground = corners.iter().map(|&c| heights[c]).sum::<f32>();
            let ground = ground / corners.len() as f32;
            corners.iter().for_each(|&c| heights[c] = ground);
        }
    } else if graph.volcanoes.iter().any(|v| v.hotspot.is_some()) {
        // The head of a chain rises later, over the slopes of the next volcano: they would
        // add up, and join both islands.
        let heads = self::cones(graph, |v| v.active && v.hotspot.is_some(), cell_side);
        for (cone, head) in cones.iter_mut().zip(heads) {
            *cone = (*cone - head).max(0.);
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

/// Height that the volcanoes kept by a predicate add to every corner, in km: that of the
/// highest cone over it. `cell_side: f32` is the side of a cell in map units.
fn cones(graph: &MapGraph, keep: impl Fn(&Volcano) -> bool, cell_side: f32) -> Vec<f32> {
    /// Distance from the center to the rim of the crater, in cells.
    const RIM: f32 = 0.75;

    let mut cones = vec![0f32; graph.corners.len()];
    for volcano in graph.volcanoes.iter().filter(|v| keep(v)) {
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
    }
    cones
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use super::*;
    use crate::biomes::Biome;
    use crate::graph::Region;
    use crate::map::{assign_plate_relief, MapShape, ReliefSource, TESTED_SIZES};
    use crate::plates::tests::{check_all, small};
    use crate::rivers::assign_rivers;
    use crate::sphere::PLANET_RADIUS;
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

    /// Maps of the seeds 1 to 20 with the settings of the application, but with every
    /// hotspot there is room for, at sizes 64 and 128: generated once for all the tests.
    static HOTSPOT_MAPS: LazyLock<[Vec<SeededMap>; 2]> = LazyLock::new(|| {
        [64, 128].map(|size| {
            let settings = |seed| MapSettings {
                size,
                hotspot_count: *HOTSPOT_COUNTS.end(),
                ..volcanic(seed, 0.5)
            };
            let cases: Vec<_> = (1..=20).map(settings).collect();
            check_all(&cases, |settings, graph| (*settings, graph.clone()))
        })
    });

    /// Volcanoes of each hotspot, from the youngest to the oldest.
    fn chains(graph: &MapGraph) -> Vec<Vec<Volcano>> {
        let mut chains: Vec<Vec<Volcano>> = vec![];
        for volcano in &graph.volcanoes {
            let Some(hotspot) = volcano.hotspot else {
                assert!(chains.is_empty(), "the hotspots come last");
                continue;
            };
            if hotspot == chains.len() {
                chains.push(vec![]);
            }
            assert_eq!(hotspot + 1, chains.len(), "{volcano:?}");
            chains[hotspot].push(*volcano);
        }
        chains
    }

    /// Returns the volcanoes of a map with other settings. Its relief stays.
    fn volcanoes_with(graph: &MapGraph, settings: MapSettings) -> Vec<Volcano> {
        let mut graph = graph.clone();
        assign_volcanoes(&mut graph, &settings);
        graph.volcanoes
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
        let large: Vec<_> = (1..=8).map(|seed| sized(seed, TESTED_SIZES[2])).collect();
        let large = check_all(&large, |settings, graph| (*settings, graph.clone()));
        for maps in MAPS.iter().chain([&large]).chain(HOTSPOT_MAPS.iter()) {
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

    /// Checks the sea and the rivers of a map: returns the numbers of stretches of river
    /// that climb, of all of them, and of volcanoes out of the water.
    fn check_waters(settings: &MapSettings, graph: &MapGraph) -> [usize; 3] {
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
    }

    #[test]
    fn volcanoes_keep_the_waters_flowing() {
        for share in [0.5, 1.] {
            let cases: Vec<_> = (1..=20).map(|seed| volcanic(seed, share)).collect();
            let rivers = check_all(&cases, check_waters);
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

    #[test]
    fn hotspots_keep_the_waters_flowing() {
        for maps in HOTSPOT_MAPS.iter() {
            let size = maps[0].0.size;
            let rivers = check_maps(maps, check_waters);
            let [climbs, stretches] = [0, 1].map(|i| rivers.iter().map(|r| r[i]).sum::<usize>());
            let shown = maps.iter().map(|(_, graph)| {
                let volcanoes = graph.volcanoes.iter().filter(|v| v.hotspot.is_some());
                volcanoes.filter(|v| !graph.regions[v.region].water).count()
            });
            let shown = shown.sum::<usize>();
            assert!(
                shown > 200,
                "size {size}: {shown} volcanoes of hotspots shown"
            );
            assert!(stretches > 1000, "{stretches} stretches only");
            assert!(
                100 * climbs <= 12 * stretches,
                "size {size}: {climbs} stretches of {stretches} climb"
            );
        }
    }

    #[test]
    fn hotspots_leave_chains_behind_the_plates() {
        for epochs in [1, 3, 5] {
            for maps in HOTSPOT_MAPS.iter() {
                let size = maps[0].0.size;
                let turned = check_maps(maps, |settings, graph| {
                    let settings = MapSettings {
                        epochs,
                        ..*settings
                    };
                    // Movements of the plates, back in time.
                    let past = past_plates(&graph.plates, settings.seed, epochs as usize - 1);
                    let past = past.into_iter().rev();
                    let history: Vec<_> = [graph.plates.clone()].into_iter().chain(past).collect();
                    let mut graph = graph.clone();
                    assign_volcanoes(&mut graph, &settings);
                    let site = |volcano: &Volcano| graph.regions[volcano.region].site;
                    let chains = chains(&graph);
                    let mut counts = [chains.len(), 0];
                    for (rank, chain) in chains.iter().enumerate() {
                        let case = format!("{settings:?}: {chain:?}");
                        assert!((4..=8).contains(&chain.len()), "{case}");
                        let head = site(&chain[0]);
                        for other in &chains[..rank] {
                            let gap = (site(&other[0]) - head).norm();
                            assert!(gap > 8., "{case}: {gap} away from another hotspot");
                        }
                        let start = &graph.regions[chain[0].region];
                        let (plate, crust) = (start.plate, start.continental);
                        for (i, volcano) in chain.iter().enumerate() {
                            let region = &graph.regions[volcano.region];
                            assert!(region.in_map && region.plate == plate, "{case}");
                            assert_eq!(region.continental, crust, "{case}");
                            assert_eq!(volcano.active, i == 0, "{case}");
                            // Never back over itself, nor over any other volcano.
                            let boundaries = graph.volcanoes.iter();
                            let boundaries = boundaries.filter(|v| v.hotspot.is_none());
                            let others = chains[..rank].concat();
                            let others: Vec<_> = others.iter().chain(boundaries).collect();
                            let older = &chain[..i.saturating_sub(1)];
                            for other in others.into_iter().chain(older) {
                                let gap = (site(other) - region.site).norm();
                                assert!(gap >= 2.5, "{case}: {gap} away from {other:?}");
                            }
                        }
                        // Each step follows the plate, during the same epoch as the previous
                        // one or the one before: those that two epochs explain count for both.
                        let mut epochs = vec![0];
                        for pair in chain.windows(2) {
                            let [from, to] = [0, 1].map(|i| site(&pair[i]));
                            assert!((to - head).norm() > (from - head).norm(), "{case}");
                            // The centers of the cells are not exactly on the way.
                            let step = to - from;
                            assert!((2.2..4.6).contains(&step.norm()), "{case}: {step:?}");
                            let follows = |&epoch: &usize| {
                                history.get(epoch).is_some_and(|plates| {
                                    let movement = plates[plate].velocity_at(from);
                                    step.normalize().dot(&movement.normalize()) > 0.85
                                })
                            };
                            // The first volcano was born during the present epoch.
                            if pair[0] != chain[0] {
                                epochs.extend(epochs.clone().iter().map(|epoch| epoch + 1));
                            }
                            epochs.retain(follows);
                            assert!(!epochs.is_empty(), "{case}: {pair:?}");
                        }
                        counts[1] += usize::from(!epochs.contains(&0));
                    }
                    counts
                });
                let [chains, turned] = [0, 1].map(|i| turned.iter().map(|c| c[i]).sum::<usize>());
                assert!(chains >= 40, "size {size}: {chains} chains");
                assert_eq!(turned > 0, epochs > 1, "size {size}: {turned} chains turn");
            }
        }
    }

    /// Islands holding at least one of the `volcanoes: &[Volcano]`: the pieces of land,
    /// however many volcanoes share them, except the continents.
    fn islands(graph: &MapGraph, volcanoes: &[Volcano]) -> usize {
        // A hundredth of the map.
        let continent = graph.regions.iter().filter(|r| r.in_map).count() / 100;
        let mut seen = vec![false; graph.regions.len()];
        let mut count = 0;
        for volcano in volcanoes {
            let mut stack = vec![volcano.region];
            let mut cells = 0;
            while let Some(id) = stack.pop() {
                let region = &graph.regions[id];
                if region.in_map && !region.water && !std::mem::replace(&mut seen[id], true) {
                    cells += 1;
                    stack.extend(&region.neighbors);
                }
            }
            count += usize::from((1..continent).contains(&cells));
        }
        count
    }

    #[test]
    fn hotspots_raise_islands() {
        for maps in HOTSPOT_MAPS.iter() {
            let size = maps[0].0.size;
            let counts = check_maps(maps, |settings, graph| {
                let chains = chains(graph).into_iter();
                let at_sea = chains.filter(|chain| !graph.regions[chain[0].region].continental);
                let counts = at_sea.map(|chain| {
                    let case = format!("{settings:?}: {chain:?}");
                    assert!(!graph.regions[chain[0].region].water, "{case}: sunk");
                    let count = islands(graph, &chain);
                    assert!(count >= 2, "{case}: {count} islands");
                    count
                });
                counts.collect::<Vec<_>>()
            });
            let counts = counts.concat();
            assert!(counts.len() >= 40, "size {size}: {} chains", counts.len());
            let mean = counts.iter().sum::<usize>() as f32 / counts.len() as f32;
            assert!(mean >= 3., "size {size}: {mean} islands");
        }
    }

    #[test]
    fn old_hotspot_volcanoes_are_lower() {
        for maps in HOTSPOT_MAPS.iter() {
            let size = maps[0].0.size;
            let lost = check_maps(maps, |settings, graph| {
                let chains = chains(graph).into_iter();
                let lost = chains.map(|chain| {
                    for pair in chain.windows(2) {
                        let case = format!("{settings:?}: {pair:?}");
                        assert!(pair[1].height < pair[0].height, "{case}");
                        assert!(pair[1].radius <= pair[0].radius, "{case}");
                    }
                    // It shows on the map too.
                    let [young, old] =
                        [chain[0], chain[chain.len() - 1]].map(|v| height_of(graph, v.region));
                    young - old
                });
                lost.collect::<Vec<_>>()
            });
            let lost = median(lost.concat());
            assert!(lost > 0.5, "size {size}: {lost} km between both ends");
        }
    }

    #[test]
    fn more_hotspots_keep_the_others() {
        let missing = check_maps(&HOTSPOT_MAPS[0], |settings, graph| {
            let all = chains(graph);
            assert!(all.len() <= settings.hotspot_count);
            for volcano_share in [0., 0.5, 1.] {
                let bounds = MapSettings {
                    volcano_share,
                    hotspot_count: 0,
                    ..*settings
                };
                let bounds = volcanoes_with(graph, bounds);
                assert!(bounds.iter().all(|v| v.hotspot.is_none()));
                assert_eq!(bounds.is_empty(), volcano_share == 0.);
                for hotspot_count in HOTSPOT_COUNTS {
                    let settings = MapSettings {
                        volcano_share,
                        hotspot_count,
                        ..*settings
                    };
                    // Neither setting moves the volcanoes of the other one.
                    let kept = &all[..hotspot_count.min(all.len())];
                    let expected = [&bounds[..], &kept.concat()].concat();
                    assert!(volcanoes_with(graph, settings) == expected, "{settings:?}");
                }
            }
            // Crowded plates have less room.
            settings.hotspot_count - all.len()
        });
        assert!(missing.iter().any(|&m| m > 0), "there is always room");
        assert!(missing.contains(&0), "there is never room");
    }

    #[test]
    fn hotspots_need_no_other_volcano() {
        let settings = MapSettings {
            hotspot_count: 3,
            ..volcanic(1, 0.)
        };
        let [chains, active] = check_all(&[settings], |_, graph| {
            let heads = graph.volcanoes.iter().filter(|v| v.active);
            let shown = heads.filter(|v| {
                let region = &graph.regions[v.region];
                !region.water && [Biome::Lava, Biome::Scorched].contains(&region.biome)
            });
            assert!(graph.volcanoes.iter().all(|v| v.hotspot.is_some()));
            [chains(graph).len(), shown.count()]
        })[0];
        assert_eq!([chains, active], [3, 3]);
    }

    #[test]
    fn the_rock_leaves_the_slopes_of_the_islands() {
        let counts = check_maps(&HOTSPOT_MAPS[1], |settings, graph| {
            let heads = graph.volcanoes.iter().filter(|v| v.active);
            let heads = heads.filter(|v| v.hotspot.is_some());
            let at_sea = heads.filter(|v| !graph.regions[v.region].continental);
            // Cells of the coast covered with rock, and all of them.
            let coasts = at_sea.map(|head| {
                let site = graph.regions[head.region].site;
                let coast = graph.regions.iter().filter(|r| {
                    // Within the part of the cone out of the water.
                    r.in_map && r.coast && (r.site - site).norm() < head.radius / 2.
                });
                let rock = coast.clone().filter(|r| r.biome == Biome::Scorched);
                assert!(!graph.regions[head.region].coast, "{settings:?}: {head:?}");
                [rock.count(), coast.count()]
            });
            coasts.collect::<Vec<_>>()
        });
        let counts = counts.concat();
        assert!(counts.len() >= 40, "{} islands", counts.len());
        let [rock, coast] = [0, 1].map(|i| counts.iter().map(|c| c[i]).sum::<usize>());
        // The ring around the crater is always dark, even on the smallest islands.
        assert!(
            3 * rock < coast,
            "{rock} cells of {coast} are cliffs of rock"
        );
    }

    #[test]
    fn the_rock_leaves_the_coasts_of_the_boundaries() {
        let counts = check_maps(&HOTSPOT_MAPS[1], |_, graph| {
            let active = graph.volcanoes.iter().filter(|v| v.active);
            let shown = active.filter(|v| !graph.regions[v.region].water);
            let shown: Vec<_> = shown.map(|v| (v, &graph.regions[v.region])).collect();
            // Cells of the coast on their slopes, but not next to a center: always dark.
            let coast = graph.regions.iter().enumerate().filter(|(id, r)| {
                let on_slope = |(volcano, center): &(&Volcano, &Region)| {
                    volcano.hotspot.is_none() && (r.site - center.site).norm() < volcano.radius / 2.
                };
                let by_center = |(volcano, center): &(&Volcano, &Region)| {
                    volcano.region == *id || center.neighbors.contains(id)
                };
                r.in_map && r.coast && shown.iter().any(on_slope) && !shown.iter().any(by_center)
            });
            let rock = coast.clone().filter(|(_, r)| r.biome == Biome::Scorched);
            [rock.count(), coast.count()]
        });
        let [rock, coast] = [0, 1].map(|i| counts.iter().map(|c| c[i]).sum::<usize>());
        assert!(coast >= 40, "{coast} cells only");
        // The highest and driest ones are of rock by themselves.
        assert!(
            10 * rock < coast,
            "{rock} cells of {coast} are cliffs of rock"
        );
    }

    /// Planets of the seeds 1 to 20 at size 64, raised by their plates and generated once
    /// for all the tests: with every volcano of their boundaries, then with the settings of
    /// the application and every hotspot there is room for.
    static PLANETS: LazyLock<[Vec<SeededMap>; 2]> = LazyLock::new(|| {
        [(1., 0), (0.5, *HOTSPOT_COUNTS.end())].map(|(volcano_share, hotspot_count)| {
            let settings = |seed| MapSettings {
                shape: MapShape::Planet,
                hotspot_count,
                ..volcanic(seed, volcano_share)
            };
            let cases: Vec<_> = (1..=20).map(settings).collect();
            check_all(&cases, |settings, graph| (*settings, graph.clone()))
        })
    });

    /// Distance between two points of a planet along its surface, in map units.
    fn arc(from: Vec3, to: Vec3) -> f32 {
        let cos = from.normalize().dot(&to.normalize());
        PLANET_RADIUS * cos.clamp(-1., 1.).acos()
    }

    /// Kind of the nearest boundary of the plate of a region of a planet, and its distance
    /// along the surface.
    fn nearest_boundary_on_planet(graph: &MapGraph, region: usize) -> (BoundaryKind, f32) {
        let region = &graph.regions[region];
        let sides = graph.plate_edges().filter_map(|edge| {
            let sides = edge.regions.iter().map(|&id| &graph.regions[id]);
            let side = sides.into_iter().find(|r| r.plate == region.plate)?;
            let [from, to] = edge.corners.map(|id| graph.corners[id].pos);
            Some((
                side.boundary.unwrap().kind,
                arc((from + to) / 2., region.site),
            ))
        });
        sides.min_by(|a, b| a.1.total_cmp(&b.1)).unwrap()
    }

    #[test]
    fn volcanoes_follow_the_boundaries_of_a_planet() {
        let found = check_maps(&PLANETS[0], |settings, graph| {
            assert_eq!(settings.shape, MapShape::Planet);
            assert!(graph.regions.iter().all(|r| r.in_map), "{settings:?}");
            assert!(!graph.volcanoes.is_empty(), "{settings:?}: no volcano");
            let mut kinds = vec![];
            for (i, volcano) in graph.volcanoes.iter().enumerate() {
                let case = format!("{settings:?}: {volcano:?}");
                assert_eq!(volcano.hotspot, None, "{case}");
                let region = &graph.regions[volcano.region];
                assert!((1.3..=2.3).contains(&volcano.radius), "{case}");
                // The same rules as on a flat map, measured along the surface.
                let (kind, distance) = nearest_boundary_on_planet(graph, volcano.region);
                assert!(distance <= 3., "{case}: {distance} away");
                let crust = match kind {
                    Cordillera | Rift => true,
                    Arc => false,
                    _ => panic!("{case}: along a {kind:?}"),
                };
                assert_eq!(region.continental, crust, "{case}: along a {kind:?}");
                for other in &graph.volcanoes[..i] {
                    let gap = arc(graph.regions[other.region].site, region.site);
                    assert!(gap >= 2.5, "{case}: {gap} away from {other:?}");
                }
                kinds.push(kind);
            }
            // A higher share only adds volcanoes: the same ones stay, to the last field, in
            // the same order.
            let shares = [0., 0.25, 0.5, 0.75];
            let fewer = shares.map(|volcano_share| {
                let settings = MapSettings {
                    volcano_share,
                    ..*settings
                };
                volcanoes_with(graph, settings)
            });
            for pair in [&fewer[..], std::slice::from_ref(&graph.volcanoes)]
                .concat()
                .windows(2)
            {
                let kept = pair[1].iter().filter(|v| pair[0].contains(v));
                assert!(kept.eq(&pair[0]), "{settings:?}");
            }
            let sites = graph.volcanoes.iter();
            let sites: Vec<_> = sites.map(|v| graph.regions[v.region].site).collect();
            (kinds, [fewer[0].len(), fewer[2].len()], sites)
        });
        let kinds: Vec<_> = found.iter().flat_map(|(kinds, _, _)| kinds).collect();
        for kind in [Cordillera, Arc, Rift] {
            let count = kinds.iter().filter(|&&&k| k == kind).count();
            println!("{count} volcanoes along a {kind:?}");
            assert!(count >= 20, "{count} along a {kind:?}");
        }
        let all = kinds.len();
        let [none, half] = [0, 1].map(|i| found.iter().map(|(_, c, _)| c[i]).sum::<usize>());
        assert_eq!(none, 0);
        assert!(all > 100, "{all} volcanoes");
        let share = half as f32 / all as f32;
        println!("{all} volcanoes on 20 planets, {share} of them at 50 %");
        assert!((0.4..=0.6).contains(&share), "{share} at 50 %");

        // All around the planet, as its boundaries are: no side nor pole is left out, none
        // is crowded. On a sphere, half of the places are over half its radius along any axis.
        let sites: Vec<_> = found.iter().flat_map(|(_, _, sites)| sites).collect();
        for axis in 0..3 {
            let far = sites.iter().filter(|s| s[axis].abs() > PLANET_RADIUS / 2.);
            let share = far.count() as f32 / sites.len() as f32;
            println!("axis {axis}: {share} over half the radius");
            assert!((0.35..=0.65).contains(&share), "axis {axis}: {share} far");
            // And a tenth around both of its ends, the poles as the others: places drawn at
            // even angles would crowd there.
            let ends = sites.iter().filter(|s| s[axis].abs() > 0.9 * PLANET_RADIUS);
            let share = ends.count() as f32 / sites.len() as f32;
            println!("axis {axis}: {share} at its ends");
            assert!(
                (0.05..=0.15).contains(&share),
                "axis {axis}: {share} at its ends"
            );
        }
        for octant in 0..8 {
            let inside = sites
                .iter()
                .filter(|site| (0..3).all(|axis| (site[axis] > 0.) == (octant >> axis & 1 == 1)));
            let share = inside.count() as f32 / sites.len() as f32;
            println!("octant {octant}: {share}");
            assert!(share >= 0.06, "octant {octant}: {share} of the volcanoes");
        }
    }

    /// Axis a plate of a planet turns around, as a unit `Vec3`, from its velocities alone:
    /// `None` for a plate that does not move.
    fn axis_of(plate: &Plate) -> Option<Vec3> {
        // The velocity at a point is the cross product of the spin and the point.
        let [x, y] = [Vec3::x(), Vec3::y()].map(|point| plate.velocity_at(point));
        vec3(y.z, -x.z, x.y).try_normalize(f32::EPSILON)
    }

    #[test]
    fn hotspots_leave_chains_on_a_planet() {
        let maps = &PLANETS[1];
        for epochs in [1, 3, 5] {
            let turned = check_maps(maps, |generated, graph| {
                assert_eq!(generated.shape, MapShape::Planet);
                let settings = MapSettings {
                    epochs,
                    ..*generated
                };
                // Movements of the plates, back in time.
                let past = past_plates(&graph.plates, settings.seed, epochs as usize - 1);
                let past = past.into_iter().rev();
                let history: Vec<_> = [graph.plates.clone()].into_iter().chain(past).collect();
                let generated_volcanoes = &graph.volcanoes;
                let mut graph = graph.clone();
                assign_volcanoes(&mut graph, &settings);
                if epochs == generated.epochs {
                    // The planet is generated with these very chains.
                    assert!(&graph.volcanoes == generated_volcanoes, "{settings:?}");
                }
                let site = |volcano: &Volcano| graph.regions[volcano.region].site;
                let chains = chains(&graph);
                let mut counts = [chains.len(), 0];
                for (rank, chain) in chains.iter().enumerate() {
                    let case = format!("{settings:?}: {chain:?}");
                    assert!((4..=8).contains(&chain.len()), "{case}");
                    let head = site(&chain[0]);
                    for other in &chains[..rank] {
                        let gap = arc(site(&other[0]), head);
                        assert!(gap > 8., "{case}: {gap} away from another hotspot");
                    }
                    let start = &graph.regions[chain[0].region];
                    let (plate, crust) = (start.plate, start.continental);
                    for (i, volcano) in chain.iter().enumerate() {
                        let region = &graph.regions[volcano.region];
                        assert_eq!(region.plate, plate, "{case}");
                        assert_eq!(region.continental, crust, "{case}");
                        // The youngest one is the only active one: the plate carries the
                        // others away from the hotspot, as the steps below tell.
                        assert_eq!(volcano.active, i == 0, "{case}");
                        // Never back over itself, nor over any other volcano.
                        let boundaries = graph.volcanoes.iter();
                        let boundaries = boundaries.filter(|v| v.hotspot.is_none());
                        let others = chains[..rank].concat();
                        let others: Vec<_> = others.iter().chain(boundaries).collect();
                        let older = &chain[..i.saturating_sub(1)];
                        for other in others.into_iter().chain(older) {
                            let gap = arc(site(other), region.site);
                            assert!(gap >= 2.5, "{case}: {gap} away from {other:?}");
                        }
                    }
                    // Each step follows the plate where it is, during the same epoch as the
                    // previous one or the one before: those that two epochs explain count
                    // for both.
                    let mut epochs_left = vec![0];
                    for pair in chain.windows(2) {
                        let [from, to] = [0, 1].map(|i| site(&pair[i]));
                        assert!(arc(to, head) > arc(from, head), "{case}");
                        // The centers of the cells are not exactly on the way.
                        let step = to - from;
                        let length = arc(from, to);
                        assert!((2.2..4.6).contains(&length), "{case}: {length}");
                        let follows = |&epoch: &usize| {
                            history.get(epoch).is_some_and(|plates| {
                                // Half the way along the step, which turns with the plate.
                                let movement = plates[plate].velocity_at((from + to) / 2.);
                                step.normalize().dot(&movement.normalize()) > 0.85
                            })
                        };
                        // The first volcano was born during the present epoch.
                        if pair[0] != chain[0] {
                            let next = epochs_left.clone();
                            epochs_left.extend(next.iter().map(|epoch| epoch + 1));
                        }
                        epochs_left.retain(follows);
                        assert!(!epochs_left.is_empty(), "{case}: {pair:?}");
                    }
                    counts[1] += usize::from(!epochs_left.contains(&0));
                    // A plate that never changed its movement turns around a single axis: its
                    // chain is an arc of a circle around it, not a straight line.
                    if epochs == 1 {
                        let axis = axis_of(&graph.plates[plate]).expect("a still plate");
                        for volcano in chain {
                            let drift = (site(volcano) - head).dot(&axis);
                            assert!(drift.abs() < 1.7, "{case}: {drift} off its circle");
                        }
                    }
                }
                counts
            });
            let [chains, turned] = [0, 1].map(|i| turned.iter().map(|c| c[i]).sum::<usize>());
            println!("{epochs} epochs: {chains} chains on 20 planets, {turned} of them turn");
            assert!(chains >= 40, "{epochs} epochs: {chains} chains");
            assert_eq!(turned > 0, epochs > 1, "{epochs} epochs: {turned} turn");
        }
    }
}
