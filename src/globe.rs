//! The planet as a globe: its ground, outlines, sites and rivers on a sphere, independent
//! of any window.
//!
//! The sea is at `PLANET_RADIUS` from the center, whatever its level.

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;
    use std::sync::LazyLock;

    use math::biomes::FRESH_WATER_COLOR;
    use math::glm::{Vec2, Vec3};
    use math::map::{new_map, Map, MapSettings, MapShape};
    use math::sphere::PLANET_RADIUS;
    use math::Boundary;

    use super::Globe;
    use crate::edges::EdgeLines;
    use crate::mesh::{edge_corners, IndexedMesh, MapColors, MapMesh};
    use crate::relief::MAX_HEIGHT;
    use crate::view::View;
    use crate::VertexColor;

    /// A planet in relief by noise, with many rivers.
    pub(crate) fn planet(seed: u64, size: u32) -> Map {
        let settings = MapSettings {
            seed,
            size,
            shape: MapShape::Planet,
            river_count: 30,
            ..MapSettings::default()
        };
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        new_map(boundary, settings)
    }

    /// Planets of seeds 1 to 20 at size 64, then one of each other tested size: generated
    /// once for all the tests.
    pub(crate) static PLANETS: LazyLock<Vec<Map>> = LazyLock::new(|| {
        let planets = (1..=20).map(|seed| (seed, 64)).chain([(1, 128), (1, 192)]);
        std::thread::scope(|scope| {
            let planets: Vec<_> = planets
                .map(|(seed, size)| scope.spawn(move || planet(seed, size)))
                .collect();
            planets.into_iter().map(|p| p.join().unwrap()).collect()
        })
    });

    fn name(map: &Map) -> String {
        format!("seed {}, size {}", map.settings().seed, map.settings().size)
    }

    /// Number of segments of the edges of a planet: the same as those of a flat map.
    fn segments(map: &Map) -> usize {
        match map.settings().size {
            64 | 128 => 4,
            192 => 2,
            size => panic!("no planet of size {size} here"),
        }
    }

    fn position(vertex: &VertexColor) -> Vec3 {
        Vec3::from(vertex.position)
    }

    fn bits(point: Vec3) -> [u32; 3] {
        [point.x, point.y, point.z].map(f32::to_bits)
    }

    /// Vertices of the ground of a globe, by region: its site, then the points around it,
    /// `segments` of them from every corner to the next one. Every cell of a planet is drawn.
    fn fans(map: &Map, ground: &IndexedMesh) -> Vec<Vec<VertexColor>> {
        let (graph, segments) = (map.graph(), segments(map));
        assert!(graph.regions.iter().all(|region| region.in_map), "ghosts");
        let corners: usize = graph.regions.iter().map(|r| r.corners.len()).sum();
        assert_eq!(
            ground.vertices.len(),
            graph.regions.len() + segments * corners,
            "{}: not a site and its points for every cell",
            name(map)
        );
        assert_eq!(ground.indices.len(), 3 * segments * corners);
        let mut vertices = ground.vertices.iter().copied();
        let fans = graph.regions.iter().map(|region| {
            let count = 1 + segments * region.corners.len();
            vertices.by_ref().take(count).collect()
        });
        fans.collect()
    }

    /// Triangles by the cubes they reach, `CUBES` per map unit.
    struct Surface(HashMap<[i32; 3], Vec<[Vec3; 3]>>);

    impl Surface {
        /// Small ones: few triangles to look at around each point.
        const CUBES: f32 = 4.;

        fn cube(point: Vec3) -> [i32; 3] {
            [point.x, point.y, point.z].map(|x| (Self::CUBES * x).floor() as i32)
        }

        /// Sorts the triangles drawn from `vertices`, three in a row each.
        fn new(vertices: &[VertexColor]) -> Self {
            let mut cubes: HashMap<_, Vec<_>> = HashMap::new();
            for triangle in vertices.chunks(3) {
                let points = [0, 1, 2].map(|i| position(&triangle[i]));
                let [a, b, c] = points.map(Self::cube);
                let reach = |axis: usize| {
                    a[axis].min(b[axis]).min(c[axis])..=a[axis].max(b[axis]).max(c[axis])
                };
                for x in reach(0) {
                    for y in reach(1) {
                        for z in reach(2) {
                            cubes.entry([x, y, z]).or_default().push(points);
                        }
                    }
                }
            }
            Self(cubes)
        }

        /// Height of a point over the closest triangle it lies over or under, negative
        /// under it: `f32::MAX` away from all of them.
        fn gap(&self, point: Vec3) -> f32 {
            let triangles = self.0.get(&Self::cube(point)).into_iter().flatten();
            let gaps = triangles.filter_map(|&[a, b, c]| {
                let normal = (b - a).cross(&(c - a));
                let area = normal.norm_squared();
                // Shares of the triangle on each side of the point, once on its plane.
                let share = |from: Vec3, to: Vec3| (to - from).cross(&(point - from)).dot(&normal);
                let shares = [share(b, c), share(c, a), share(a, b)].map(|s| s / area);
                let inside = shares.iter().all(|&share| share >= -1e-2);
                inside.then(|| (point - a).dot(&normal) / area.sqrt())
            });
            gaps.fold(f32::MAX, |closest, gap| match gap.abs() < closest.abs() {
                true => gap,
                false => closest,
            })
        }

        /// Checks that a shape lies on the triangles: its points, the middle of its sides,
        /// and its own middle.
        fn assert_holds(&self, points: &[Vec3], what: &str) {
            let middle = points.iter().sum::<Vec3>() / points.len() as f32;
            let next = points.iter().cycle().skip(1);
            let sides = points.iter().zip(next).map(|(a, b)| (a + b) / 2.);
            for point in points.iter().copied().chain(sides).chain([middle]) {
                let gap = self.gap(point);
                // Neither over the ground, nor under it where nothing shows.
                assert!(gap.abs() < 2e-3, "{what} {gap} off the ground at {point:?}");
            }
        }
    }

    /// Lines of the edges of the cells drawn by the ground of a globe: the points from a
    /// corner to the next one, both included, by the ids of both corners in this order.
    fn edge_lines(map: &Map, ground: &IndexedMesh) -> HashMap<[usize; 2], Vec<Vec3>> {
        let segments = segments(map);
        let mut lines = HashMap::new();
        for (region, fan) in map.graph().regions.iter().zip(fans(map, ground)) {
            let outline: Vec<_> = fan[1..].iter().map(position).collect();
            for (side, ends) in edge_corners(region).enumerate() {
                let points = (0..=segments).map(|i| outline[(side * segments + i) % outline.len()]);
                lines.insert(ends, points.collect());
            }
        }
        lines
    }

    #[test]
    fn the_globe_is_closed_and_faces_outwards() {
        let mut raised = 0;
        for map in PLANETS.iter() {
            let name = name(map);
            let graph = map.graph();
            let sea_level = map.settings().sea_level;
            let shown = MapMesh::new(map, View::Biomes, false);
            for (region, fan) in graph.regions.iter().zip(fans(map, &shown.ground)) {
                let site = position(&fan[0]);
                let off = (site.normalize() - region.site.normalize()).norm();
                assert!(off < 1e-4, "{name}: a cell drawn {off} away from its site");
                for vertex in &fan {
                    let radius = position(vertex).norm();
                    let land = PLANET_RADIUS - 1e-3..=PLANET_RADIUS + MAX_HEIGHT + 1e-3;
                    if region.water {
                        let depth = radius - PLANET_RADIUS;
                        assert!(depth.abs() < 1e-3, "{name}: water at {radius}");
                    } else {
                        assert!(land.contains(&radius), "{name}: land at {radius}");
                    }
                }
                if !region.water {
                    let above = (region.elevation - sea_level) / (1. - sea_level);
                    let expected = PLANET_RADIUS + MAX_HEIGHT * above.clamp(0., 1.);
                    let radius = site.norm();
                    assert!(
                        (radius - expected).abs() < 1e-3,
                        "{name}: site at {radius}, not {expected}"
                    );
                    raised += (radius > PLANET_RADIUS + 0.5) as usize;
                }
            }

            // The corners are as high as their elevation tells, and in the water as soon as
            // one of their cells is.
            for (ends, line) in edge_lines(map, &shown.ground) {
                let corner = &graph.corners[ends[0]];
                let mut touches = corner.touches.iter().map(|&r| &graph.regions[r]);
                let above = (corner.elevation - sea_level) / (1. - sea_level);
                let expected = match touches.any(|region| region.water) {
                    true => PLANET_RADIUS,
                    false => PLANET_RADIUS + MAX_HEIGHT * above.clamp(0., 1.),
                };
                let radius = line[0].norm();
                assert!(
                    (radius - expected).abs() < 1e-3,
                    "{name}: corner at {radius}, not {expected}"
                );
            }

            // Every triangle is turned outwards, and each of its sides is that of another
            // one, the other way round: no hole.
            let mut sides: HashMap<[[u32; 3]; 2], i32> = HashMap::new();
            let mut area = 0.;
            for triangle in shown.ground.indices.chunks(3) {
                let [a, b, c] = [0, 1, 2].map(|i| {
                    let vertex = &shown.ground.vertices[triangle[i] as usize];
                    position(vertex)
                });
                let outwards = (b - a).cross(&(c - a)).dot(&(a + b + c).normalize()) / 2.;
                // Two corners may be so close that nothing is left of a triangle.
                assert!(outwards > -1e-5, "{name}: turned inwards, {outwards}");
                area += outwards;
                for (from, to) in [(a, b), (b, c), (c, a)] {
                    *sides.entry([bits(from), bits(to)]).or_default() += 1;
                }
            }
            for (&[from, to], &count) in &sides {
                let back = sides.get(&[to, from]).copied().unwrap_or(0);
                assert_eq!(count, back, "{name}: hole along {from:?} {to:?}");
            }
            let sphere = 4. * std::f32::consts::PI * PLANET_RADIUS.powi(2);
            assert!(
                (0.98..1.3).contains(&(area / sphere)),
                "{name}: {area} drawn for a sphere of {sphere}"
            );

            // The display and the view only change the colors: there is no flat planet.
            for view in View::ALL {
                for in_relief in [false, true] {
                    let other = MapMesh::new(map, view, in_relief);
                    assert!(other.ground.indices == shown.ground.indices, "{name}");
                    let same = other.ground.vertices.iter().zip(&shown.ground.vertices);
                    assert!(
                        same.clone().all(|(a, b)| a.position == b.position),
                        "{name}: another ground in {view:?}, 3D {in_relief}"
                    );
                    let cells = graph.regions.iter().zip(fans(map, &other.ground));
                    for (region, fan) in cells.filter(|(region, _)| region.water) {
                        let color = view.color(region, map.settings());
                        assert!(fan.iter().all(|v| v.color == color), "{name}: lit water");
                    }
                }
            }
        }
        assert!(raised > 1000, "flat planets: {raised} raised cells");
    }

    #[test]
    fn rivers_lie_on_the_globe() {
        let mut flowing = 0;
        for map in PLANETS.iter() {
            let name = name(map);
            let graph = map.graph();
            let mesh = MapMesh::new(map, View::Biomes, true);
            let ground = Surface::new(&mesh.ground.unrolled());
            let lines = edge_lines(map, &mesh.ground);

            // The rivers: on the ground, turned outwards, and along the edges they flow down.
            assert_eq!(mesh.layers.len() % 3, 0);
            for triangle in mesh.layers.chunks(3) {
                let points = [0, 1, 2].map(|i| position(&triangle[i]));
                ground.assert_holds(&points, &format!("{name}: river"));
                let [a, b, c] = points;
                let outwards = (b - a).cross(&(c - a)).dot(&(a + b + c));
                assert!(
                    outwards >= 0.,
                    "{name}: a river seen from inside the planet"
                );
                let color: [f32; 3] = FRESH_WATER_COLOR.into();
                assert!(triangle.iter().all(|vertex| vertex.color == color));
            }
            let rivers = Surface::new(&mesh.layers);
            let corners = graph.corners.iter().enumerate();
            let mut banks: HashMap<[i32; 3], Vec<Vec3>> = HashMap::new();
            for (id, corner) in corners.filter(|(_, corner)| corner.river_flow > 0) {
                let Some(next) = corner.downhill else {
                    continue;
                };
                for &point in &lines[&[id, next]] {
                    let gap = rivers.gap(point);
                    assert!(gap.abs() < 2e-3, "{name}: no river at {point:?} ({gap})");
                    banks.entry(Surface::cube(point)).or_default().push(point);
                    flowing += 1;
                }
            }
            // No water away from them: a river is never wider than a cell.
            let reach = map.cell_side();
            for vertex in &mesh.layers {
                let place = position(vertex);
                let [x, y, z] = Surface::cube(place);
                let cubes = (-4..=4).flat_map(|i| (-4..=4).map(move |j| (i, j)));
                let cubes = cubes.flat_map(|(i, j)| (-4..=4).map(move |k| [x + i, y + j, z + k]));
                let near = cubes.filter_map(|cube| banks.get(&cube)).flatten();
                let closest = near
                    .map(|point| (point - place).norm())
                    .fold(f32::MAX, f32::min);
                assert!(
                    closest <= reach,
                    "{name}: water {closest} away from a river"
                );
            }
            for view in [View::Biomes, View::Elevation] {
                let colors = MapColors::new(map, view, true);
                assert_eq!(colors.layers.len(), mesh.layers.len(), "{name}: {view:?}");
            }

            // The sites: that of every cell, where its ground is.
            let fans = fans(map, &mesh.ground);
            assert_eq!(mesh.sites.len(), fans.len(), "{name}: sites");
            for (site, fan) in mesh.sites.iter().zip(&fans) {
                assert_eq!(site.position, fan[0].position, "{name}: site off its cell");
            }

            // The outlines: every edge once, on the ground, and no frame around a planet.
            let edges = graph.regions.iter().map(|r| r.corners.len()).sum::<usize>() / 2;
            assert_eq!(
                mesh.outlines.indices.len(),
                2 * segments(map) * edges,
                "{name}: outlines"
            );
            for line in mesh.outlines.unrolled().chunks(2) {
                let points = [position(&line[0]), position(&line[1])];
                ground.assert_holds(&points, &format!("{name}: outline"));
            }
        }
        assert!(flowing > 10_000, "{flowing} points of rivers");
    }

    #[test]
    fn the_edges_are_irregular_on_the_globe() {
        let mut middles = 0;
        for map in PLANETS.iter() {
            let name = name(map);
            let graph = map.graph();
            let segments = segments(map);
            let mesh = MapMesh::new(map, View::Biomes, true);
            let lines = edge_lines(map, &mesh.ground);
            let (mut count, mut broken, mut broken_again) = (0, 0, 0);
            for (&[from, to], line) in &lines {
                assert_eq!(line.len(), segments + 1, "{name}");
                // The same line seen from both cells: neither slit nor overlap.
                let mut back = lines[&[to, from]].clone();
                back.reverse();
                assert_eq!(line, &back, "{name}: two lines between {from} and {to}");

                // On the surface, as high as the straight edge at the same place.
                let [low, high] = [line[0].norm(), line[segments].norm()];
                for (i, point) in line.iter().enumerate() {
                    let expected = low + (high - low) * i as f32 / segments as f32;
                    let radius = point.norm();
                    assert!(
                        (radius - expected).abs() < 1e-3,
                        "{name}: edge at {radius}, not {expected}"
                    );
                }

                // Broken across the edge as on a flat map, measured at the sea level.
                let level = |point: &Vec3| point.normalize() * PLANET_RADIUS;
                let [start, end] = [level(&line[0]), level(&line[segments])];
                let length = (end - start).norm();
                // Closer corners leave no precision to measure anything.
                if length < 0.01 {
                    continue;
                }
                let along = (end - start) / length;
                let side = (start + end).normalize().cross(&along);
                let gap = |i: usize| (level(&line[i]) - start).dot(&side) / length;
                for (i, point) in line.iter().enumerate() {
                    assert!(gap(i).abs() < 0.31, "{name}: {} at {point:?}", gap(i));
                    let ratio = (level(point) - start).dot(&along) / length;
                    let expected = i as f32 / segments as f32;
                    assert!(
                        (ratio - expected).abs() < 0.01,
                        "{name}: {ratio} at {point:?}"
                    );
                }
                let middle = gap(segments / 2);
                count += 1;
                broken += (middle.abs() >= 0.1) as usize;
                broken_again += ((gap(1) - middle / 2.).abs() >= 0.05) as usize;
            }
            assert!(count > 10_000, "{name}: {count} edges");
            let share = |broken: usize| broken as f32 / count as f32;
            assert!(share(broken) >= 0.5, "{name}: {} broken", share(broken));
            if segments > 2 {
                let share = share(broken_again);
                assert!(share >= 0.5, "{name}: {share} broken again");
            }

            // The outlines follow the same lines, each one once.
            let mut drawn: HashMap<[[u32; 3]; 2], usize> = HashMap::new();
            for line in mesh.outlines.unrolled().chunks(2) {
                let ends = [bits(position(&line[0])), bits(position(&line[1]))];
                *drawn.entry(ends).or_default() += 1;
            }
            for (ends, line) in &lines {
                for pair in line.windows(2) {
                    let [from, to] = [bits(pair[0]), bits(pair[1])];
                    let there = drawn.get(&[from, to]).copied().unwrap_or(0);
                    let back = drawn.get(&[to, from]).copied().unwrap_or(0);
                    // A segment without any length is the same in both directions.
                    let expected = if from == to { 2 } else { 1 };
                    assert_eq!(there + back, expected, "{name}: outline of {ends:?}");
                }
            }

            // So do the rivers: see `rivers_lie_on_the_globe` for every point of them.
            let rivers = Surface::new(&mesh.layers);
            let flows = graph.corners.iter().enumerate();
            let flows = flows.filter(|(_, corner)| corner.river_flow > 0);
            for (id, next) in flows.filter_map(|(id, c)| Some((id, c.downhill?))) {
                let middle = lines[&[id, next]][segments / 2];
                assert!(
                    rivers.gap(middle).abs() < 2e-3,
                    "{name}: river off its edge at {middle:?}"
                );
                middles += 1;
            }
        }
        assert!(middles > 2000, "{middles} rivers");
    }

    /// Mean of the three channels of the vertices in sight of `around: Vec3`, a direction
    /// from the center of the planet: those within 2 map units of it.
    fn brightness(vertices: &[VertexColor], around: Vec3) -> f32 {
        let near = vertices.iter().filter(|vertex| {
            let direction = position(vertex).normalize();
            direction.dot(&around) > (2. / PLANET_RADIUS).cos()
        });
        let colors: Vec<f32> = near.flat_map(|vertex| vertex.color).collect();
        assert!(colors.len() > 100, "nothing around {around:?}");
        colors.iter().sum::<f32>() / colors.len() as f32
    }

    #[test]
    fn flat_ground_keeps_its_colour_all_around_the_globe() {
        const COLOR: [f32; 3] = [0.4, 0.5, 0.6];
        let map = &PLANETS[0];
        // The ground of a planet of land alone, as high as `elevation` tells at each place.
        let ground_of = |elevation: &dyn Fn(Vec3) -> f32| {
            let mut graph = map.graph().clone();
            for region in &mut graph.regions {
                region.water = false;
                region.elevation = elevation(region.site);
            }
            for corner in &mut graph.corners {
                corner.elevation = elevation(corner.pos);
            }
            let edges = EdgeLines::new(map).on(&graph);
            Globe::new(edges, 0.5).ground(|_| COLOR).vertices
        };

        // A plateau all around the planet keeps its color, both poles included.
        let plateau = ground_of(&|_| 0.8);
        let height = PLANET_RADIUS + 0.6 * MAX_HEIGHT;
        for vertex in &plateau {
            let radius = position(vertex).norm();
            assert!((radius - height).abs() < 1e-3, "plateau at {radius}");
            let gaps = vertex.color.iter().zip(COLOR).map(|(a, b)| (a - b).abs());
            let gap = gaps.fold(0., f32::max);
            let at = vertex.position;
            assert!(gap < 1e-4, "{:?} at {at:?}", vertex.color);
        }
        for pole in [1., -1.] {
            let close = plateau
                .iter()
                .filter(|v| pole * v.position[2] > 0.999 * height);
            assert!(close.count() > 10, "nothing drawn at the pole {pole}");
        }

        // Everywhere, the light comes from the north-west of the place: a slope turned to it
        // is brighter than the plateau, the one behind it darker.
        let spots = [
            (0f32, 0f32),
            (0., 90.),
            (0., 180.),
            (0., 270.),
            (45., 30.),
            (-45., 200.),
            (80., 10.),
            (-80., 120.),
            (87., 250.),
            (-87., 310.),
        ];
        for (latitude, longitude) in spots {
            let (latitude, longitude) = (latitude.to_radians(), longitude.to_radians());
            let spot = Vec3::new(
                latitude.cos() * longitude.cos(),
                latitude.cos() * longitude.sin(),
                latitude.sin(),
            );
            let east = Vec3::z().cross(&spot).normalize();
            let north = spot.cross(&east);
            // A slope around the spot, going down towards `towards`: turned to it.
            let slope = |towards: Vec3| {
                let vertices = ground_of(&|place: Vec3| {
                    let offset = (place.normalize() - spot) * PLANET_RADIUS;
                    match offset.norm() < 4. {
                        true => (0.75 - 0.05 * offset.dot(&towards)).clamp(0.55, 0.95),
                        false => 0.75,
                    }
                });
                brightness(&vertices, spot)
            };
            let level = COLOR.iter().sum::<f32>() / 3.;
            for towards in [-east, north, (north - east).normalize()] {
                let (facing, opposite) = (slope(towards), slope(-towards));
                let case = format!("{latitude}, {longitude}, towards {towards:?}");
                assert!(facing > 1.1 * opposite, "{case}: {facing}, {opposite}");
                assert!(facing > 1.02 * level, "{case}: {facing} in the light");
                assert!(opposite < 0.98 * level, "{case}: {opposite} in the shade");
            }
        }

        // On real planets, the slopes are shaded on every side, and none is in the dark.
        let mut sides: [Vec<f32>; 6] = Default::default();
        for map in PLANETS.iter() {
            let mesh = MapMesh::new(map, View::Biomes, true);
            let cells = map.graph().regions.iter().zip(fans(map, &mesh.ground));
            for (region, fan) in cells.filter(|(region, _)| !region.water) {
                let unlit: f32 = View::Biomes.color(region, map.settings()).iter().sum();
                for vertex in fan {
                    let place = position(&vertex);
                    let axis = place.iamax();
                    let side = 2 * axis + (place[axis] > 0.) as usize;
                    sides[side].push(vertex.color.iter().sum::<f32>() / unlit);
                }
            }
        }
        for (side, lights) in sides.iter().enumerate() {
            assert!(
                lights.len() > 1000,
                "side {side}: {} vertices",
                lights.len()
            );
            let mean = lights.iter().sum::<f32>() / lights.len() as f32;
            assert!((0.6..1.3).contains(&mean), "side {side}: lit {mean}");
            let (darkest, brightest) = lights.iter().fold((f32::MAX, 0f32), |(low, high), &l| {
                (low.min(l), high.max(l))
            });
            assert!(darkest >= 0.3, "side {side}: as dark as {darkest}");
            assert!(
                darkest < 0.95 && brightest > 1.03,
                "side {side}: no shade, from {darkest} to {brightest}"
            );
        }
    }
}
