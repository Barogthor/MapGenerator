//! Water pass: splits the regions into ocean, lakes and land, then finds the coasts.

use std::collections::VecDeque;

use crate::graph::MapGraph;

/// Flags the `water`, `ocean` and `coast` regions of a `MapGraph` whose corners
/// have an elevation. `sea_level: f32` is the elevation under which a corner is
/// below water. Around a flat map, the ocean is the water reached from the ghost cells; on
/// a planet, which has none, it is every large body of water, see `find_oceans`.
pub fn assign_water(graph: &mut MapGraph, sea_level: f32) {
    for region in &mut graph.regions {
        let corners = region.corners.iter();
        let below = corners.filter(|&&c| graph.corners[c].elevation < sea_level);
        region.water = 2 * below.count() > region.corners.len();
    }
    // A planet has no ghost cell to flood the ocean from.
    if graph.regions.iter().all(|region| region.in_map) {
        find_oceans(graph);
    } else {
        flood_ocean(graph);
    }
    for i in 0..graph.regions.len() {
        let region = &graph.regions[i];
        let by_the_sea = region.neighbors.iter().any(|&j| graph.regions[j].ocean);
        graph.regions[i].coast = !region.water && by_the_sea;
    }
}

/// Spreads the ocean through water, starting from everything outside the map:
/// water on the border is ocean even next to a ghost cell above the sea.
fn flood_ocean(graph: &mut MapGraph) {
    let mut queue = VecDeque::new();
    for (i, region) in graph.regions.iter_mut().enumerate() {
        region.ocean = !region.in_map && region.water;
        if !region.in_map {
            queue.push_back(i);
        }
    }
    while let Some(i) = queue.pop_front() {
        for k in 0..graph.regions[i].neighbors.len() {
            let j = graph.regions[i].neighbors[k];
            let neighbor = &mut graph.regions[j];
            if neighbor.water && !neighbor.ocean {
                neighbor.ocean = true;
                queue.push_back(j);
            }
        }
    }
}

/// Flags as ocean every body of water of a closed `MapGraph` holding at least one of its
/// regions in `CELLS_PER_OCEAN`; the smaller ones are lakes.
fn find_oceans(graph: &mut MapGraph) {
    /// An ocean holds at least one cell of the planet in this many: a hundredth of them.
    const CELLS_PER_OCEAN: usize = 100;

    for region in &mut graph.regions {
        region.ocean = false;
    }
    let mut seen = vec![false; graph.regions.len()];
    let mut body = vec![];
    for start in 0..graph.regions.len() {
        if seen[start] || !graph.regions[start].water {
            continue;
        }
        seen[start] = true;
        body.clear();
        body.push(start);
        let mut next = 0;
        while next < body.len() {
            for &j in &graph.regions[body[next]].neighbors {
                if graph.regions[j].water && !seen[j] {
                    seen[j] = true;
                    body.push(j);
                }
            }
            next += 1;
        }
        if CELLS_PER_OCEAN * body.len() >= graph.regions.len() {
            body.iter().for_each(|&i| graph.regions[i].ocean = true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Corner, Region};
    use crate::map::{assign_elevation, new_map, DistanceFn, MapSettings, ReshapingFn};
    use crate::Boundary;
    use nalgebra_glm::Vec2;

    const SEEDS: std::ops::RangeInclusive<u64> = 1..=20;

    const RESHAPINGS: [ReshapingFn; 12] = [
        ReshapingFn::Input,
        ReshapingFn::Flat,
        ReshapingFn::Linear,
        ReshapingFn::LinearSteep,
        ReshapingFn::Clamped,
        ReshapingFn::Smooth,
        ReshapingFn::Smooth2,
        ReshapingFn::Smooth3,
        ReshapingFn::ClampedLess,
        ReshapingFn::SmoothLow,
        ReshapingFn::Smooth3Low,
        ReshapingFn::Archipelago,
    ];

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

    /// Share of the regions of the map satisfying a predicate.
    fn share(graph: &MapGraph, predicate: fn(&Region) -> bool) -> f32 {
        let cells: Vec<_> = graph.regions.iter().filter(|r| r.in_map).collect();
        cells.iter().filter(|r| predicate(r)).count() as f32 / cells.len() as f32
    }

    fn on_border(graph: &MapGraph, region: &Region) -> bool {
        region.in_map && region.neighbors.iter().any(|&j| !graph.regions[j].in_map)
    }

    fn elevations(graph: &MapGraph) -> Vec<f32> {
        graph.corners.iter().map(|c| c.elevation).collect()
    }

    /// Regions in a row, each a neighbor of the next one, with three corners of its own.
    fn row(cells: &[(bool, [f32; 3])]) -> MapGraph {
        let mut graph = MapGraph::default();
        for (i, &(in_map, elevations)) in cells.iter().enumerate() {
            graph.regions.push(Region {
                in_map,
                neighbors: (i.saturating_sub(1)..=i + 1)
                    .filter(|&j| j != i && j < cells.len())
                    .collect(),
                corners: vec![3 * i, 3 * i + 1, 3 * i + 2],
                ..Region::default()
            });
            graph.corners.extend(elevations.map(|elevation| Corner {
                elevation,
                ..Corner::default()
            }));
        }
        graph
    }

    fn flags(graph: &MapGraph, flag: fn(&Region) -> bool) -> Vec<bool> {
        graph.regions.iter().map(flag).collect()
    }

    #[test]
    fn default_map_is_an_island() {
        let settings = MapSettings::default();
        assert_eq!(settings.distance_fn, DistanceFn::Diagonal);
        assert_eq!(settings.reshape_fn, ReshapingFn::Linear);
        assert_eq!(settings.sea_level, 0.5);

        let mut failures = vec![];
        for seed in SEEDS {
            let graph = graph(seeded(seed));
            let border: Vec<_> = graph
                .regions
                .iter()
                .filter(|r| on_border(&graph, r))
                .collect();
            assert!(border.len() > 200, "seed {seed}: {} cells", border.len());
            // A noise peak may lift a few border cells above the sea.
            let wet = border.iter().filter(|r| r.water).count() as f32 / border.len() as f32;
            if wet < 0.98 {
                failures.push(format!("seed {seed}: only {wet} of the border is water"));
            }
            let (land, sea) = (share(&graph, |r| !r.water), share(&graph, |r| r.ocean));
            if !(0.5..=0.9).contains(&sea) {
                failures.push(format!("seed {seed}: {sea} of sea, {land} of land"));
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    #[test]
    fn every_reshaping_has_land_and_sea() {
        let mut failures = vec![];
        for seed in SEEDS {
            let mut graph = graph(seeded(seed));
            for reshape_fn in RESHAPINGS {
                let settings = MapSettings {
                    reshape_fn,
                    ..seeded(seed)
                };
                assign_elevation(&mut graph, &settings);
                assign_water(&mut graph, settings.sea_level);
                let (land, sea) = (share(&graph, |r| !r.water), share(&graph, |r| r.ocean));
                if land == 0. || sea == 0. {
                    failures.push(format!(
                        "{reshape_fn:?}, seed {seed}: {sea} sea, {land} land"
                    ));
                }
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    #[test]
    fn input_ignores_the_distance_and_flat_the_noise() {
        let mut graph = graph(seeded(1));
        let mut elevations_with = |seed, distance_fn, reshape_fn| {
            let settings = MapSettings {
                seed,
                distance_fn,
                reshape_fn,
                ..MapSettings::default()
            };
            assign_elevation(&mut graph, &settings);
            elevations(&graph)
        };
        for (reshape_fn, uses_distance, uses_noise) in [
            (ReshapingFn::Input, false, true),
            (ReshapingFn::Flat, true, false),
            (ReshapingFn::Linear, true, true),
        ] {
            let reference = elevations_with(1, DistanceFn::Diagonal, reshape_fn);
            let other_distance = elevations_with(1, DistanceFn::Manhattan, reshape_fn);
            let other_noise = elevations_with(2, DistanceFn::Diagonal, reshape_fn);
            assert_eq!(reference != other_distance, uses_distance, "{reshape_fn:?}");
            assert_eq!(reference != other_noise, uses_noise, "{reshape_fn:?}");
        }
    }

    #[test]
    fn ocean_reaches_the_border() {
        let mut lakes = 0;
        for seed in SEEDS {
            // `Input` leaves water anywhere: many lakes, and land on the border.
            for reshape_fn in [ReshapingFn::Linear, ReshapingFn::Input] {
                let graph = graph(MapSettings {
                    reshape_fn,
                    ..seeded(seed)
                });
                let mut seen = vec![false; graph.regions.len()];
                for start in 0..graph.regions.len() {
                    if seen[start] || !graph.regions[start].in_map || !graph.regions[start].water {
                        continue;
                    }
                    // Collect the whole body of water, then judge it as one.
                    seen[start] = true;
                    let mut body = vec![start];
                    let mut next = 0;
                    while next < body.len() {
                        for &j in &graph.regions[body[next]].neighbors {
                            let region = &graph.regions[j];
                            if region.in_map && region.water && !seen[j] {
                                seen[j] = true;
                                body.push(j);
                            }
                        }
                        next += 1;
                    }
                    let open = body.iter().any(|&i| on_border(&graph, &graph.regions[i]));
                    lakes += usize::from(!open);
                    for i in body {
                        let site = graph.regions[i].site;
                        assert_eq!(
                            graph.regions[i].ocean, open,
                            "seed {seed}, {reshape_fn:?}: water at {site:?}"
                        );
                    }
                }
                for region in &graph.regions {
                    assert!(region.water || !region.ocean, "seed {seed}: dry ocean");
                    let by_the_sea = region.neighbors.iter().any(|&j| graph.regions[j].ocean);
                    assert_eq!(region.coast, !region.water && by_the_sea, "seed {seed}");
                }
            }
        }
        assert!(lakes > 0, "no lake on any seed: nothing was checked");
    }

    #[test]
    fn a_lake_is_cut_from_the_ocean_by_land() {
        const SEA: [f32; 3] = [0.1; 3];
        const LAND: [f32; 3] = [0.9; 3];
        let mut graph = row(&[
            (false, SEA),
            (true, SEA),
            (true, SEA),
            (true, LAND),
            (true, LAND),
            (true, SEA),
            (true, LAND),
        ]);
        assign_water(&mut graph, 0.5);
        let (yes, no) = (true, false);
        assert_eq!(flags(&graph, |r| r.water), [yes, yes, yes, no, no, yes, no]);
        assert_eq!(flags(&graph, |r| r.ocean), [yes, yes, yes, no, no, no, no]);
        assert_eq!(flags(&graph, |r| r.coast), [no, no, no, yes, no, no, no]);
    }

    #[test]
    fn water_on_the_border_is_ocean_even_beside_ghost_land() {
        let mut graph = row(&[(false, [0.9; 3]), (true, [0.1; 3]), (true, [0.9; 3])]);
        assign_water(&mut graph, 0.5);
        assert_eq!(flags(&graph, |r| r.ocean), [false, true, false]);
        assert_eq!(flags(&graph, |r| r.coast), [true, false, true]);
    }

    #[test]
    fn on_a_closed_graph_an_ocean_holds_a_hundredth_of_the_cells() {
        const SEA: [f32; 3] = [0.1; 3];
        const LAND: [f32; 3] = [0.9; 3];
        // No ghost cell, as on a planet: 200 cells, so that an ocean needs 2 of them.
        let mut cells = vec![(true, LAND); 200];
        for sea in [10, 11, 50, 100, 101, 102] {
            cells[sea].1 = SEA;
        }
        let mut graph = row(&cells);
        assign_water(&mut graph, 0.5);
        let flagged = |flag: fn(&Region) -> bool| {
            let regions = graph.regions.iter().enumerate();
            let flagged = regions.filter(|(_, region)| flag(region));
            flagged.map(|(i, _)| i).collect::<Vec<_>>()
        };
        assert_eq!(flagged(|r| r.water), [10, 11, 50, 100, 101, 102]);
        assert_eq!(flagged(|r| r.ocean), [10, 11, 100, 101, 102]);
        assert_eq!(flagged(|r| r.coast), [9, 12, 99, 103]);

        // One more cell, and two of them are not a hundredth anymore.
        cells.push((true, LAND));
        let mut graph = row(&cells);
        assign_water(&mut graph, 0.5);
        let oceans = graph.regions.iter().filter(|r| r.ocean).count();
        assert_eq!(oceans, 3);
        // A new sea level replaces the previous flags.
        assign_water(&mut graph, 0.);
        assert!(graph
            .regions
            .iter()
            .all(|r| !r.water && !r.ocean && !r.coast));
    }

    #[test]
    fn a_region_is_water_when_most_corners_are_below_the_sea() {
        let mut graph = row(&[(true, [0.1, 0.1, 0.9]), (true, [0.1, 0.9, 0.9])]);
        assign_water(&mut graph, 0.5);
        assert_eq!(flags(&graph, |r| r.water), [true, false]);

        // Exactly half of the corners is not enough.
        graph.regions[0].corners = vec![0, 1, 4, 5];
        assign_water(&mut graph, 0.5);
        assert!(!graph.regions[0].water);
    }

    #[test]
    fn a_corner_at_sea_level_is_not_below_it() {
        let mut graph = row(&[(true, [0.3; 3]), (true, [0.29; 3])]);
        assign_water(&mut graph, 0.3);
        assert_eq!(flags(&graph, |r| r.water), [false, true]);
    }

    #[test]
    fn a_new_sea_level_replaces_the_previous_flags() {
        let mut graph = row(&[(false, [0.1; 3]), (true, [0.1; 3]), (true, [0.9; 3])]);
        assign_water(&mut graph, 0.5);
        assert_eq!(flags(&graph, |r| r.coast), [false, false, true]);
        assign_water(&mut graph, 0.);
        assert!(graph
            .regions
            .iter()
            .all(|r| !r.water && !r.ocean && !r.coast));
    }

    #[test]
    fn raising_sea_level_only_adds_water() {
        // One thread per seed: this test generates 140 maps.
        let check = |seed| {
            let levels = [0., 0.3, 0.4, 0.5, 0.6, 0.7, 1.];
            let maps = levels.map(|sea_level| {
                graph(MapSettings {
                    sea_level,
                    ..seeded(seed)
                })
            });
            for (low, high) in maps.iter().zip(&maps[1..]) {
                for (before, after) in low.regions.iter().zip(&high.regions) {
                    assert_eq!(before.site, after.site);
                    let site = before.site;
                    assert!(!before.water || after.water, "seed {seed}: {site:?} dried");
                    assert!(!before.ocean || after.ocean, "seed {seed}: {site:?} closed");
                }
            }
            let water = maps.each_ref().map(|map| share(map, |r| r.water));
            assert_eq!((water[0], water[6]), (0., 1.), "seed {seed}");
            assert!(
                water[1..6].is_sorted_by(|a, b| a < b),
                "seed {seed}: the sea level has no effect, {water:?}"
            );
        };
        std::thread::scope(|scope| {
            for seed in SEEDS {
                scope.spawn(move || check(seed));
            }
        });
    }
}
