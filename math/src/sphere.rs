//! Cells of a planet: sites of a subdivided icosahedron, moved at random then relaxed, and
//! their Delaunay triangles on the sphere.

#[cfg(test)]
mod tests {
    use super::*;
    use crate::biomes::Biome;
    use crate::graph::{MapGraph, Region};
    use crate::map::{fractal_noise, new_map, MapSettings, MapShape, MAP_HALF_EXTENT};
    use crate::Boundary;
    use nalgebra_glm::{Vec2, Vec3};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const SEEDS: std::ops::RangeInclusive<u64> = 1..=20;

    /// Number of cells of a planet of each size.
    const CELLS: [(u32, usize); 6] = [
        (64, 4_002),
        (128, 16_002),
        (192, 37_212),
        (256, 65_612),
        (384, 146_412),
        (512, 262_442),
    ];

    fn settings(seed: u64, size: u32) -> MapSettings {
        MapSettings {
            seed,
            size,
            shape: MapShape::Planet,
            ..MapSettings::default()
        }
    }

    fn generate(settings: MapSettings) -> MapGraph {
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        new_map(boundary, settings).graph().clone()
    }

    fn planet(seed: u64, size: u32) -> MapGraph {
        generate(settings(seed, size))
    }

    /// Runs `check` on the planet of every seed, one thread each.
    fn for_each_planet(size: u32, check: impl Fn(u64, MapGraph) + Sync) {
        let check = &check;
        std::thread::scope(|scope| {
            for seed in SEEDS {
                scope.spawn(move || check(seed, planet(seed, size)));
            }
        });
    }

    #[test]
    fn the_planet_has_the_area_of_the_flat_map() {
        let area = 4. * std::f32::consts::PI * PLANET_RADIUS.powi(2);
        assert!((area / 4096. - 1.).abs() < 1e-3, "{area}");
    }

    #[test]
    fn a_planet_is_closed() {
        std::thread::scope(|scope| {
            for (size, cells) in &CELLS[..3] {
                // The seeds of the story, then the ends of their range.
                let seeds = if *size == 64 { 1..=20 } else { 1..=3 };
                for seed in seeds.chain([0, u64::MAX]) {
                    scope.spawn(move || assert_closed(&planet(seed, *size), *cells, seed, *size));
                }
            }
        });
    }

    #[test]
    fn a_planet_is_closed_at_the_largest_sizes() {
        std::thread::scope(|scope| {
            for (size, cells) in &CELLS[3..] {
                scope.spawn(move || {
                    let graph = planet(1, *size);
                    assert_eq!(graph.regions.len(), *cells, "size {size}");
                    assert_eq!(graph.corners.len(), 2 * cells - 4, "size {size}");
                    assert!(graph.regions.iter().all(|r| r.in_map), "size {size}");
                });
            }
        });
    }

    fn assert_closed(graph: &MapGraph, cells: usize, seed: u64, size: u32) {
        let seed = format!("seed {seed}, size {size}");
        let MapGraph {
            regions, corners, ..
        } = graph;
        assert_eq!(regions.len(), cells, "{seed}");
        assert_eq!(corners.len(), 2 * cells - 4, "{seed}");
        let on_the_sphere = |p: Vec3| (p.norm() - 18.05).abs() < 1e-3;

        for (c, corner) in corners.iter().enumerate() {
            assert!(on_the_sphere(corner.pos), "{seed}: corner {c} {corner:?}");
            let [i, j, k] = corner.touches;
            assert!(i != j && j != k && k != i, "{seed}: corner {c}");
            for i in corner.touches {
                let count = regions[i].corners.iter().filter(|&&d| d == c).count();
                assert_eq!(count, 1, "{seed}: region {i}, corner {c}");
            }
            let [d, e, f] = corner.adjacent[..] else {
                panic!("{seed}: corner {c} has {} neighbors", corner.adjacent.len());
            };
            assert!(d != e && e != f && f != d, "{seed}: corner {c}");
            for &d in &corner.adjacent {
                assert_ne!(c, d, "{seed}");
                assert!(corners[d].adjacent.contains(&c), "{seed}: {c} -> {d}");
                let shared = corners[d].touches.iter();
                let shared = shared.filter(|i| corner.touches.contains(i)).count();
                assert_eq!(shared, 2, "{seed}: {c} -> {d} is not a Voronoi edge");
            }
        }

        let mut sides = 0;
        for (i, region) in regions.iter().enumerate() {
            let site = region.site;
            assert!(region.in_map, "{seed}: region {i} is out of the map");
            assert!(on_the_sphere(site), "{seed}: region {i} {site:?}");
            let count = region.corners.len();
            sides += count;
            assert!(count >= 3, "{seed}: region {i} has {count} corners");
            assert_eq!(region.neighbors.len(), count, "{seed}: region {i}");
            for (k, &j) in region.neighbors.iter().enumerate() {
                assert_ne!(i, j, "{seed}");
                assert!(!region.neighbors[..k].contains(&j), "{seed}: {i} -> {j}");
            }
            for k in 0..count {
                let (from, to) = (region.corners[k], region.corners[(k + 1) % count]);
                let neighbor = region.neighbors[(k + 1) % count];
                assert!(
                    corners[from].adjacent.contains(&to),
                    "{seed}: the outline of region {i} is open"
                );
                // The neighbor follows the same side the other way, and names this region.
                let other = &regions[neighbor];
                let back = other.corners.iter().position(|&c| c == to);
                let back = back.map(|m| (m + 1) % other.corners.len());
                assert!(
                    back.is_some_and(|m| other.corners[m] == from && other.neighbors[m] == i),
                    "{seed}: side {k} of region {i} is not shared with {neighbor}"
                );
                let [from, to] = [from, to].map(|c| corners[c].pos - site);
                assert!(
                    from.cross(&to).dot(&site) > 0.,
                    "{seed}: the corners of region {i} are not counterclockwise"
                );
            }
        }
        // Euler: cells - sides + corners = 2, each side being counted by both its cells.
        assert_eq!(sides, 3 * corners.len(), "{seed}");
        assert_eq!(2 * (cells + corners.len()), sides + 4, "{seed}");
    }

    #[test]
    fn no_site_lies_inside_the_circle_of_a_corner() {
        // Every site against every corner: the largest planets are slow to check.
        let planets = SEEDS.map(|seed| (seed, 64));
        let planets = planets.chain([(1, 128), (2, 128), (3, 128), (1, 192)]);
        std::thread::scope(|scope| {
            for (seed, size) in planets {
                scope.spawn(move || assert_voronoi(&planet(seed, size), seed, size));
            }
        });
    }

    fn assert_voronoi(graph: &MapGraph, seed: u64, size: u32) {
        let seed = format!("seed {seed}, size {size}");
        let cell_side = 64. / size as f32;
        for (c, corner) in graph.corners.iter().enumerate() {
            let distance = |i: usize| (graph.regions[i].site - corner.pos).norm();
            let [radius, b, c_] = corner.touches.map(distance);
            assert!(
                (radius - b).abs() < 1e-3 && (radius - c_).abs() < 1e-3,
                "{seed}: corner {c} is not the center of its cells"
            );
            // No cell is a point, none is many cells wide.
            assert!(
                radius > 0.05 * cell_side && radius < 3. * cell_side,
                "{seed}: corner {c} at {radius} of its cells"
            );
            for i in 0..graph.regions.len() {
                assert!(
                    distance(i) > radius - 1e-3,
                    "{seed}: site {i} is closer to corner {c} than its cells"
                );
            }
        }
    }

    /// Area of every cell: the triangles between its site and each side of its outline.
    fn areas(graph: &MapGraph) -> Vec<f32> {
        let area = |region: &Region| {
            let count = region.corners.len();
            let triangle = |k: usize| {
                let [from, to] = [k, (k + 1) % count]
                    .map(|k| graph.corners[region.corners[k]].pos - region.site);
                from.cross(&to).norm() / 2.
            };
            (0..count).map(triangle).sum()
        };
        graph.regions.iter().map(area).collect()
    }

    #[test]
    fn the_pentagons_hide_among_the_cells() {
        for size in [64, 128] {
            let (pentagons, worst) = (AtomicUsize::new(0), AtomicUsize::new(0));
            for_each_planet(size, |seed, graph| {
                let seed = format!("seed {seed}, size {size}");
                let cells = graph.regions.len() as f32;
                let share = |sides: std::ops::RangeInclusive<usize>| {
                    let regions = graph.regions.iter();
                    let regions = regions.filter(|r| sides.contains(&r.neighbors.len()));
                    regions.count() as f32 / cells
                };
                let hexagons = share(6..=6);
                assert!((0.4..=0.6).contains(&hexagons), "{seed}: {hexagons}");
                assert!(share(4..=8) >= 0.99, "{seed}: {}", share(4..=8));

                // Standard deviation of the areas, as a share of their mean.
                let areas = areas(&graph);
                let total: f32 = areas.iter().sum();
                assert!((total / 4096. - 1.).abs() < 0.01, "{seed}: area {total}");
                let mean = total / cells;
                let variance = areas.iter().map(|a| (a - mean).powi(2)).sum::<f32>() / cells;
                let spread = variance.sqrt() / mean;
                assert!(spread <= 0.32, "{seed}: areas spread by {spread}");

                let cell = (4096. / cells).sqrt();
                for (i, region) in graph.regions.iter().enumerate() {
                    for &j in &region.neighbors {
                        let gap = (region.site - graph.regions[j].site).norm() / cell;
                        assert!(gap >= 0.15, "{seed}: sites {i} and {j} are {gap} cell apart");
                    }
                }

                // The first sites are the vertices of the icosahedron, see `planet_graph`:
                // each one is still by 5 of the others, and opposite to another.
                let vertices = &graph.regions[..12];
                for vertex in vertices {
                    let gaps = vertices.iter().map(|other| (other.site - vertex.site).norm());
                    let near = gaps.clone().filter(|gap| (10. ..25.).contains(gap)).count();
                    let opposite = gaps.filter(|&gap| gap > 33.).count();
                    assert_eq!((near, opposite), (5, 1), "{seed}: {:?}", vertex.site);
                }
                let kept = vertices.iter();
                let kept = kept.filter(|r| r.neighbors.len() == 5).count();
                pentagons.fetch_add(kept, Ordering::Relaxed);
                worst.fetch_max(kept, Ordering::Relaxed);
            });
            // Over the planets of a size together: a single one may keep half of its own.
            let (pentagons, worst) = (pentagons.into_inner(), worst.into_inner());
            println!("size {size}: {pentagons} of 240 kept 5 neighbors, {worst} of 12 at worst");
            assert!(
                pentagons < 120,
                "size {size}: {pentagons} vertices of the icosahedron kept 5 neighbors"
            );
        }
    }

    #[test]
    fn the_seed_alone_decides_the_planet() {
        let planets = std::thread::scope(|scope| {
            let threads = [42, 42, 43].map(|seed| scope.spawn(move || planet(seed, 64)));
            threads.map(|thread| thread.join().unwrap())
        });
        let [planet, again, other] = &planets;
        // Every field, in the same order.
        assert!(planet == again);
        let sites = |graph: &MapGraph| graph.regions.iter().map(|r| r.site).collect::<Vec<_>>();
        let colors = |graph: &MapGraph| graph.regions.iter().map(|r| r.color).collect::<Vec<_>>();
        assert!(sites(planet) != sites(other));
        assert!(colors(planet) != colors(other));
        // So does the relief: the noise reads the seed too.
        let raised = planet.corners.iter().zip(&other.corners);
        let raised = raised.filter(|(a, b)| a.elevation != b.elevation).count();
        assert!(raised > 7_900, "{raised} corners raised");
        // Every site moves with the seed, not only some of them.
        let moved = planet.regions.iter().zip(&other.regions);
        let moved = moved.filter(|(a, b)| a.site != b.site).count();
        assert!(moved > 3_900, "{moved} sites moved");
    }

    /// Bodies of water of a graph: the ids of the regions of each one.
    fn bodies_of_water(graph: &MapGraph) -> Vec<Vec<usize>> {
        let mut seen = vec![false; graph.regions.len()];
        let mut bodies = vec![];
        for start in 0..graph.regions.len() {
            if seen[start] || !graph.regions[start].water {
                continue;
            }
            seen[start] = true;
            let mut body = vec![start];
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
            bodies.push(body);
        }
        bodies
    }

    /// Checks what holds on any planet, whatever its sea level, and returns its numbers of
    /// oceans, lakes and corners crossed by a river.
    fn assert_complete(graph: &MapGraph, context: &str) -> [usize; 3] {
        let unit = |v: f32| (0. ..=1.).contains(&v);
        for region in &graph.regions {
            let color = region.color.into_iter().all(unit);
            assert!(
                unit(region.elevation) && unit(region.moisture) && color,
                "{context}: {region:?}"
            );
            let by_the_sea = region.neighbors.iter().any(|&j| graph.regions[j].ocean);
            assert_eq!(region.coast, !region.water && by_the_sea, "{context}");
            let biome = match (region.water, region.ocean) {
                (true, true) => region.biome == Biome::Ocean,
                (true, false) => region.biome == Biome::Lake,
                (false, false) => !matches!(region.biome, Biome::Ocean | Biome::Lake | Biome::Lava),
                (false, true) => panic!("{context}: dry ocean"),
            };
            assert!(biome, "{context}: {region:?}");
        }
        for corner in &graph.corners {
            assert!(
                unit(corner.elevation) && unit(corner.moisture),
                "{context}: {corner:?}"
            );
        }

        let (mut oceans, mut lakes) = (0, 0);
        for body in bodies_of_water(graph) {
            let ocean = 100 * body.len() >= graph.regions.len();
            *if ocean { &mut oceans } else { &mut lakes } += 1;
            for i in body {
                assert_eq!(graph.regions[i].ocean, ocean, "{context}: region {i}");
            }
        }

        let corners = graph.corners.iter().enumerate();
        let rivers: Vec<_> = corners.filter(|(_, c)| c.river_flow > 0).collect();
        for &(start, _) in &rivers {
            let (mut c, mut steps) = (start, 0);
            while let Some(next) = graph.corners[c].downhill {
                assert!(graph.corners[next].river_flow > 0, "{context}");
                c = next;
                steps += 1;
                assert!(steps < graph.corners.len(), "{context}: a river loops");
            }
            assert!(
                graph.touches(c, |r| r.ocean),
                "{context}: the river through corner {start} ends away from the ocean"
            );
        }
        [oceans, lakes, rivers.len()]
    }

    #[test]
    fn a_noise_planet_has_oceans_and_rivers() {
        let all_lakes = AtomicUsize::new(0);
        for_each_planet(64, |seed, graph| {
            let context = format!("seed {seed}");
            let [oceans, lakes, rivers] = assert_complete(&graph, &context);
            all_lakes.fetch_add(lakes, Ordering::Relaxed);
            assert!(oceans > 0, "{context}: no ocean");
            assert!(rivers > 0, "{context}: no river");
            assert!(graph.regions.iter().any(|r| r.coast), "{context}: no coast");
            // The relief is the noise read in space, where the planet has no seam.
            let noise = fractal_noise(seed);
            for corner in &graph.corners {
                let at = corner.pos / MAP_HALF_EXTENT;
                let expected = (1. + noise.get_noise3d(at.x, at.y, at.z)) / 2.;
                assert!(
                    (corner.elevation - expected).abs() < 1e-6,
                    "{context}: {corner:?} instead of {expected}"
                );
            }
        });
        assert!(all_lakes.into_inner() > 0, "no lake on any seed");
    }

    #[test]
    fn a_noise_planet_has_oceans_and_rivers_at_any_sea_level() {
        for_each_planet(64, |seed, _| {
            let water = [0., 0.25, 0.5, 0.75, 1.].map(|sea_level| {
                let graph = generate(MapSettings {
                    sea_level,
                    ..settings(seed, 64)
                });
                let context = format!("seed {seed}, sea level {sea_level}");
                let [oceans, lakes, rivers] = assert_complete(&graph, &context);
                // Without an ocean, no river; under water, a single ocean.
                assert!(oceans > 0 || rivers == 0, "{context}");
                if sea_level == 1. {
                    assert_eq!([oceans, lakes, rivers], [1, 0, 0], "{context}");
                }
                graph.regions.iter().filter(|r| r.water).count()
            });
            assert_eq!((water[0], water[4]), (0, 4_002), "seed {seed}");
            assert!(water.is_sorted_by(|a, b| a < b), "seed {seed}: {water:?}");
        });
    }

    #[test]
    fn a_noise_planet_has_oceans_and_rivers_whatever_the_wind() {
        for seed in [1, 2, 3] {
            let calm = planet(seed, 64);
            for (wind, wind_angle) in [(0.7, 0.), (1., 90.), (0.3, 225.)] {
                let windy = generate(MapSettings {
                    wind,
                    wind_angle,
                    ..settings(seed, 64)
                });
                assert!(
                    windy == calm,
                    "seed {seed}: wind {wind} towards {wind_angle}"
                );
            }
            // The same settings do change a flat map: they are not idle.
            let flat = |wind| {
                generate(MapSettings {
                    wind,
                    shape: MapShape::Flat,
                    ..settings(seed, 64)
                })
            };
            assert!(flat(0.7) != flat(0.), "seed {seed}");
        }
    }
}
