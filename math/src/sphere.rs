//! Cells of a planet: sites of a subdivided icosahedron, moved at random then relaxed, and
//! their Delaunay triangles on the sphere.

use nalgebra_glm::DVec3;
use rand::{rngs::StdRng, RngExt, SeedableRng};
use spade::{DelaunayTriangulation, Point2, Triangulation};

use crate::graph::MapGraph;
use crate::map::MapSettings;

/// Radius of a planet, in map units: its area is that of the flat map, so that a cell
/// keeps its size and the constants in map units their meaning.
pub const PLANET_RADIUS: f32 = 18.05;

/// Farthest a site moves from its place on the icosahedron, along each tangent axis, in
/// cells: enough to hide the grid and its 12 pentagons.
const JITTER: f64 = 0.7;

/// Ids of three sites, counterclockwise seen from outside the sphere.
pub(crate) type Triangle = [usize; 3];

/// Builds the `MapGraph` of a planet from the seed and the size of its `MapSettings`: a
/// closed graph of about `size * size` cells, without any ghost. Its first 12 sites are
/// the vertices of the icosahedron, and the last one the pole of the projection.
pub(crate) fn planet_graph(settings: &MapSettings) -> MapGraph {
    let mut sites = icosphere(subdivisions(settings.size));
    jitter(&mut sites, settings.seed);
    let sites = relax(&sites, &triangulate(&sites));
    MapGraph::from_sphere(&sites, &triangulate(&sites), PLANET_RADIUS)
}

/// Number of times the edges of the icosahedron are cut for a `size: u32`, as a `usize`:
/// the one giving the closest number of cells to the `size * size` of the flat map.
fn subdivisions(size: u32) -> usize {
    (f64::from(size) / 10f64.sqrt()).round() as usize
}

/// Sites of a Goldberg polyhedron, on the unit sphere: the 12 vertices of the icosahedron,
/// then the points cutting each of its 30 edges in `n: usize`, then those inside each of
/// its 20 faces. `10 * n * n + 2` sites, always in the same order.
fn icosphere(n: usize) -> Vec<DVec3> {
    let phi = (1. + 5f64.sqrt()) / 2.;
    let mut vertices = vec![];
    for a in [-1., 1.] {
        for b in [-phi, phi] {
            vertices.extend([
                DVec3::new(0., a, b),
                DVec3::new(a, b, 0.),
                DVec3::new(b, 0., a),
            ]);
        }
    }
    // The edges of this icosahedron are 2 long, any other pair of vertices is farther.
    let linked = |a: usize, b: usize| (vertices[a] - vertices[b]).norm_squared() < 4.5;
    let at = |weights: &[(usize, usize)]| {
        let point: DVec3 = weights.iter().map(|&(v, w)| vertices[v] * w as f64).sum();
        point.normalize()
    };
    let mut sites: Vec<_> = vertices.iter().map(DVec3::normalize).collect();
    sites.reserve_exact(10 * n * n + 2 - sites.len());
    for a in 0..12 {
        for b in (a + 1..12).filter(|&b| linked(a, b)) {
            sites.extend((1..n).map(|i| at(&[(a, i), (b, n - i)])));
        }
    }
    for a in 0..12 {
        for b in (a + 1..12).filter(|&b| linked(a, b)) {
            for c in (b + 1..12).filter(|&c| linked(a, c) && linked(b, c)) {
                for i in 1..n {
                    sites.extend((1..n - i).map(|j| at(&[(a, i), (b, j), (c, n - i - j)])));
                }
            }
        }
    }
    sites
}

/// Two unit vectors tangent to the unit sphere at `point: DVec3`, at a right angle.
fn tangents(point: DVec3) -> [DVec3; 2] {
    let helper = if point.x.abs() < 0.9 {
        DVec3::x()
    } else {
        DVec3::y()
    };
    let u = point.cross(&helper).normalize();
    [u, point.cross(&u)]
}

/// Moves every site at random on the sphere, by `JITTER` cell at most along each tangent.
fn jitter(sites: &mut [DVec3], seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let cell = (4. * std::f64::consts::PI / sites.len() as f64).sqrt();
    for site in sites {
        let [u, v] = tangents(*site);
        let du = JITTER * cell * (rng.random::<f64>() - rng.random::<f64>());
        let dv = JITTER * cell * (rng.random::<f64>() - rng.random::<f64>());
        *site = (*site + u * du + v * dv).normalize();
    }
}

/// Delaunay triangles of `sites: &[DVec3]` on the unit sphere. Seen from the last site,
/// the others are projected on a plane, where a circle of the sphere stays a circle: their
/// triangles in the plane are those of the sphere, and the edges of their convex hull are
/// the ones facing the last site.
fn triangulate(sites: &[DVec3]) -> Vec<Triangle> {
    let (&pole, others) = sites.split_last().expect("a planet has sites");
    let [u, v] = tangents(pole);
    let project = |site: &DVec3| {
        let scale = 1. / (1. - site.dot(&pole));
        Point2::new(site.dot(&u) * scale, site.dot(&v) * scale)
    };
    let projected = others.iter().map(project).collect();
    let plane: DelaunayTriangulation<Point2<f64>> =
        DelaunayTriangulation::bulk_load_stable(projected).expect("the sites are finite");
    // Two sites at the same place would be merged, and shift the ids of the next ones.
    assert_eq!(plane.num_vertices(), others.len(), "two sites overlap");

    let mut triangles = Vec::with_capacity(2 * sites.len() - 4);
    let inner = plane.inner_faces();
    triangles.extend(inner.map(|face| face.vertices().map(|vertex| vertex.index())));
    let hull = plane.convex_hull();
    triangles.extend(hull.map(|edge| [edge.from().index(), edge.to().index(), others.len()]));
    // The projection mirrors the sphere: every triangle is turned to face outwards.
    for triangle in &mut triangles {
        let [a, b, c] = triangle.map(|site| sites[site]);
        if (b - a).cross(&(c - a)).dot(&(a + b + c)) < 0. {
            triangle.swap(1, 2);
        }
    }
    triangles
}

/// Center of the circle through the three sites of a `Triangle`, on the unit sphere.
pub(crate) fn circumcenter(sites: &[DVec3], triangle: Triangle) -> DVec3 {
    let [a, b, c] = triangle.map(|site| sites[site]);
    (b - a).cross(&(c - a)).normalize()
}

/// One pass of Lloyd, as on the flat map: every site moves to the mean of the corners of
/// its cell, back on the sphere.
fn relax(sites: &[DVec3], triangles: &[Triangle]) -> Vec<DVec3> {
    let mut sums = vec![DVec3::zeros(); sites.len()];
    for &triangle in triangles {
        let corner = circumcenter(sites, triangle);
        triangle.iter().for_each(|&site| sums[site] += corner);
    }
    sums.iter().map(DVec3::normalize).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::biomes::Biome;
    use crate::climate::FREEZING;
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
    fn the_plates_raise_a_planet_and_its_volcanoes_whatever_the_wind() {
        let tectonic = MapSettings {
            relief: crate::map::ReliefSource::Tectonic,
            erosion: 1.,
            ..settings(1, 64)
        };
        let raised = generate(tectonic);
        assert_eq!(raised.plates.len(), 12);
        let noise = planet(1, 64);
        let differ = raised.corners.iter().zip(&noise.corners);
        let differ = differ.filter(|(a, b)| a.elevation != b.elevation).count();
        assert!(differ > 7_900, "{differ} corners raised by the plates");
        assert_complete(&raised, "plates");
        assert!(raised.volcanoes.is_empty(), "{:?}", raised.volcanoes);
        // The plates raise volcanoes along their boundaries and behind their hotspots.
        let volcanic = MapSettings {
            volcano_share: 1.,
            hotspot_count: 3,
            ..tectonic
        };
        let erupted = generate(volcanic);
        let chains = erupted.volcanoes.iter().filter(|v| v.hotspot.is_some());
        let chains = chains.count();
        let along = erupted.volcanoes.len() - chains;
        assert!(
            along >= 5 && chains >= 4,
            "{along} volcanoes, {chains} in chains"
        );
        assert!(
            erupted != raised,
            "the volcanoes leave the planet as it was"
        );
        // The wind only brings moisture, whatever the direction of that of the flat maps.
        assert_only_the_moisture_follows_the_wind(volcanic, &erupted);
        assert_only_the_moisture_follows_the_wind(tectonic, &raised);
    }

    /// Checks what the wind changes on the planet generated without any from the settings.
    fn assert_only_the_moisture_follows_the_wind(settings: MapSettings, calm: &MapGraph) {
        assert_eq!(settings.wind, 0.);
        let blow = |wind, wind_angle| {
            generate(MapSettings {
                wind,
                wind_angle,
                ..settings
            })
        };
        assert!(blow(0., 135.) == *calm, "the angle counts without wind");
        for (wind, wind_angle) in [(0.7, 135.), (1., 90.), (0.3, 225.)] {
            let case = format!("seed {}: wind {wind} to {wind_angle}", settings.seed);
            let mut windy = blow(wind, wind_angle);
            assert!(windy == blow(wind, 0.), "{case}: the angle counts");
            assert!(windy != *calm, "{case}: no wind blows");
            if calm.volcanoes.is_empty() {
                assert_complete(&windy, &case);
            }
            for (region, calm) in windy.regions.iter_mut().zip(&calm.regions) {
                region.moisture = calm.moisture;
                region.rain_gap = calm.rain_gap;
                region.biome = calm.biome;
                region.color = calm.color;
            }
            for (corner, calm) in windy.corners.iter_mut().zip(&calm.corners) {
                corner.moisture = calm.moisture;
                corner.flow_gap = calm.flow_gap;
            }
            assert!(windy == *calm, "{case}: more than the moisture");
        }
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
            let measures = std::sync::Mutex::new(vec![]);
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
                let mut closest = f32::MAX;
                for (i, region) in graph.regions.iter().enumerate() {
                    for &j in &region.neighbors {
                        let gap = (region.site - graph.regions[j].site).norm() / cell;
                        assert!(
                            gap >= 0.15,
                            "{seed}: sites {i} and {j} are {gap} cell apart"
                        );
                        closest = closest.min(gap);
                    }
                }
                let measure = [hexagons, share(4..=8), spread, closest];
                measures.lock().unwrap().push(measure);

                // The first sites are the vertices of the icosahedron, see `planet_graph`:
                // each one is still by 5 of the others, and opposite to another.
                let vertices = &graph.regions[..12];
                for vertex in vertices {
                    let gaps = vertices
                        .iter()
                        .map(|other| (other.site - vertex.site).norm());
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
            let measures = measures.into_inner().unwrap();
            let names = ["hexagons", "4 to 8 sides", "area spread", "closest sites"];
            for (k, name) in names.into_iter().enumerate() {
                let values = measures.iter().map(|measure| measure[k]);
                let low = values.clone().fold(f32::MAX, f32::min);
                let high = values.fold(f32::MIN, f32::max);
                println!("size {size}: {name} from {low:.3} to {high:.3}");
            }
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

    /// With the settings of the app: the plates and the volcanoes are worked out on threads.
    #[test]
    fn the_seed_alone_decides_a_planet_with_plates_and_volcanoes() {
        let tectonic = |seed| MapSettings {
            relief: crate::map::ReliefSource::Tectonic,
            erosion: 1.,
            volcano_share: 0.5,
            hotspot_count: 3,
            wind: 0.7,
            ..settings(seed, 64)
        };
        let seeds = [1, 2, 3, 12345];
        let pairs = std::thread::scope(|scope| {
            let twice = |seed| [(); 2].map(|()| scope.spawn(move || generate(tectonic(seed))));
            let threads = seeds.map(twice);
            threads.map(|pair| pair.map(|thread| thread.join().unwrap()))
        });
        for (seed, [planet, again]) in seeds.iter().zip(&pairs) {
            assert!(!planet.volcanoes.is_empty(), "seed {seed}: no volcano");
            assert!(planet.regions == again.regions, "seed {seed}: regions");
            assert!(planet.corners == again.corners, "seed {seed}: corners");
            assert_eq!(planet.plates, again.plates, "seed {seed}");
            assert_eq!(planet.volcanoes, again.volcanoes, "seed {seed}");
            // Every field, whatever is added to the graph.
            assert!(planet == again, "seed {seed}");
        }
        for (i, [planet, _]) in pairs.iter().enumerate() {
            for (j, [other, _]) in pairs.iter().enumerate().skip(i + 1) {
                let case = format!("seeds {} and {}", seeds[i], seeds[j]);
                assert!(planet.regions != other.regions, "{case}: regions");
                assert!(planet.corners != other.corners, "{case}: corners");
                assert_ne!(planet.plates, other.plates, "{case}");
                assert_ne!(planet.volcanoes, other.volcanoes, "{case}");
            }
        }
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
            let frozen = region.temperature < FREEZING;
            let biome = match (region.water, region.ocean) {
                (true, _) if frozen => region.biome == Biome::Ice,
                (true, true) => region.biome == Biome::Ocean,
                (true, false) => region.biome == Biome::Lake,
                (false, false) => !matches!(
                    region.biome,
                    Biome::Ocean | Biome::Lake | Biome::Ice | Biome::Lava
                ),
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
            // The noise does not reach every level: a quarter of the way may still be dry.
            assert!(water.is_sorted(), "seed {seed}: {water:?}");
            assert!(0 < water[2] && water[2] < 4_002, "seed {seed}: {water:?}");
        });
    }

    #[test]
    fn a_noise_planet_has_oceans_and_rivers_whatever_the_wind() {
        for seed in [1, 2, 3] {
            let calm = planet(seed, 64);
            assert_only_the_moisture_follows_the_wind(settings(seed, 64), &calm);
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
