//! The map in relief: heights, light and layers of the 3D display, independent of any window.
//!
//! The sea level is at height 0, whatever its setting.

use std::collections::HashMap;

use math::glm::{vec3, Vec2, Vec3};
use math::graph::{MapGraph, Region};
use math::map::Map;

use crate::edges::EdgeLines;
use crate::mesh::{
    edge_corners, map_outlines, map_regions, region_sites, view_layers, FanMesh, IndexedMesh,
    MapColors, MapMesh, FRAME_VERTICES,
};
use crate::view::View;
use crate::VertexColor;

/// Height of the highest elevation above the sea, in map units.
pub const MAX_HEIGHT: f32 = 3.;

/// Builds what is drawn for a `Map` in relief, in a given `View`: a `MapMesh` whose
/// layers, sites and outlines lie exactly on the ground. Its edges are straight.
pub fn relief_mesh(map: &Map, view: View) -> MapMesh {
    let edges = EdgeLines::straight(map.graph());
    let relief = Relief::new(map.graph(), map.settings().sea_level);
    MapMesh {
        ground: relief.ground(|region| view.color(region, map.settings())),
        layers: relief.drape(&view_layers(&edges, map, view)),
        sites: raise(region_sites(map.graph()), relief.site_heights()),
        outlines: relief.outlines(map_outlines(&edges, map)),
    }
}

/// Builds what a `View` changes in the `relief_mesh` of a `Map`, as a `MapColors`.
pub fn relief_colors(map: &Map, view: View) -> MapColors {
    let edges = EdgeLines::straight(map.graph());
    let relief = Relief::new(map.graph(), map.settings().sea_level);
    let ground = relief.ground(|region| view.color(region, map.settings()));
    MapColors {
        ground: ground.vertices,
        layers: relief.drape(&view_layers(&edges, map, view)),
    }
}

/// Moves vertices to the given heights.
fn raise(mut vertices: Vec<VertexColor>, heights: impl Iterator<Item = f32>) -> Vec<VertexColor> {
    for (vertex, height) in vertices.iter_mut().zip(heights) {
        vertex.position[2] = height;
    }
    vertices
}

/// Heights of a `MapGraph`: a single one per site and per corner.
struct Relief<'a> {
    graph: &'a MapGraph,
    sites: Vec<Vec3>,
    corners: Vec<Vec3>,
}

impl<'a> Relief<'a> {
    /// Raises the land of a `MapGraph` over its `sea_level: f32`. The water is flat, and
    /// so is the rim of the map: nothing shows below it.
    fn new(graph: &'a MapGraph, sea_level: f32) -> Self {
        let height = |elevation: f32| {
            // Avoids 0 / 0 when the sea level is the highest elevation.
            let above = (elevation - sea_level) / (1. - sea_level).max(f32::EPSILON);
            MAX_HEIGHT * above.clamp(0., 1.)
        };
        let sites = graph.regions.iter().map(|region| {
            let height = if region.water {
                0.
            } else {
                height(region.elevation)
            };
            vec3(region.site.x, region.site.y, height)
        });
        let corners = graph.corners.iter().map(|corner| {
            let mut touches = corner.touches.iter().map(|&r| &graph.regions[r]);
            let height = if touches.any(|r| r.water || !r.in_map) {
                0.
            } else {
                height(corner.elevation)
            };
            vec3(corner.pos.x, corner.pos.y, height)
        });
        Self {
            graph,
            sites: sites.collect(),
            corners: corners.collect(),
        }
    }

    /// Triangles filling a region, counterclockwise: its site, then two corners.
    fn triangles(&self, region: usize) -> impl Iterator<Item = [Vec3; 3]> + '_ {
        edge_corners(&self.graph.regions[region])
            .map(move |[from, to]| [self.sites[region], self.corners[from], self.corners[to]])
    }

    /// Fills every region of the map like `region_triangles`, in relief and in the light:
    /// an `IndexedMesh`. The water keeps the color given by `color`.
    fn ground(&self, color: impl Fn(&Region) -> [f32; 3]) -> IndexedMesh {
        let land = |region: &Region| region.in_map && !region.water;
        // Normal of the land at each point: the larger a triangle, the more it counts.
        let mut site_normals = vec![Vec3::zeros(); self.sites.len()];
        let mut corner_normals = vec![Vec3::zeros(); self.corners.len()];
        for (id, region) in self.graph.regions.iter().enumerate() {
            if !land(region) {
                continue;
            }
            for ([from, to], [a, b, c]) in edge_corners(region).zip(self.triangles(id)) {
                let normal = (b - a).cross(&(c - a));
                site_normals[id] += normal;
                corner_normals[from] += normal;
                corner_normals[to] += normal;
            }
        }

        let mut ground = FanMesh::new(self.graph, 1);
        for (id, region) in self.graph.regions.iter().enumerate() {
            if !region.in_map {
                continue;
            }
            let color = color(region);
            let corners = region.corners.iter();
            let corners = corners.map(|&corner| (self.corners[corner], corner_normals[corner]));
            let points = [(self.sites[id], site_normals[id])]
                .into_iter()
                .chain(corners);
            ground.push(points.map(|(point, normal)| {
                let color = if land(region) {
                    lit(color, normal)
                } else {
                    color
                };
                VertexColor::new(point.x, point.y, point.z, color)
            }));
        }
        ground.finish()
    }

    /// Heights of the sites of the map, in the order of `region_sites`.
    fn site_heights(&self) -> impl Iterator<Item = f32> + '_ {
        let sites = self.graph.regions.iter().zip(&self.sites);
        sites.filter(|(region, _)| region.in_map).map(|(_, p)| p.z)
    }

    /// Lays the `map_outlines` on the ground, as an `IndexedMesh`: the frame of the map
    /// stays at the sea level, the other vertices take the height of their corner.
    fn outlines(&self, mut outlines: IndexedMesh) -> IndexedMesh {
        let corners = self.corners.iter().map(|corner| corner.z);
        let heights = [0.; FRAME_VERTICES].into_iter().chain(corners);
        outlines.vertices = raise(outlines.vertices, heights);
        outlines
    }

    /// Lays flat counterclockwise triangles on the ground: cuts them along its
    /// triangles, so that no part of them runs under or over it. What sticks out of
    /// the map is lost.
    fn drape(&self, layer: &[VertexColor]) -> Vec<VertexColor> {
        // Regions by the square their site lies in, as wide as the largest region.
        let regions = map_regions(self.graph);
        let radii = regions.flat_map(|region| {
            let corners = region.corners.iter();
            corners.map(|&c| (self.graph.corners[c].pos - region.site).norm())
        });
        let radius = radii.fold(f32::EPSILON, f32::max);
        let square = |value: f32| (value / radius).floor() as i32;
        let mut squares: HashMap<[i32; 2], Vec<usize>> = HashMap::new();
        for (id, region) in self.graph.regions.iter().enumerate() {
            if region.in_map {
                let key = [square(region.site.x), square(region.site.y)];
                squares.entry(key).or_default().push(id);
            }
        }

        let mut vertices = vec![];
        for triangle in layer.as_chunks::<3>().0 {
            let points = triangle.map(|vertex| Vec3::from(vertex.position).xy());
            let low = points[0].inf(&points[1]).inf(&points[2]);
            let high = points[0].sup(&points[1]).sup(&points[2]);
            let reach = |axis: usize| square(low[axis] - radius)..=square(high[axis] + radius);
            let keys = reach(0).flat_map(|x| reach(1).map(move |y| [x, y]));
            for &region in keys.filter_map(|key| squares.get(&key)).flatten() {
                for ground in self.triangles(region) {
                    let [a, b, c] = ground.map(|p| p.xy());
                    let apart = |axis: usize| {
                        a[axis].max(b[axis]).max(c[axis]) < low[axis]
                            || a[axis].min(b[axis]).min(c[axis]) > high[axis]
                    };
                    // Much faster than finding that nothing is left.
                    if apart(0) || apart(1) {
                        continue;
                    }
                    let piece = clip(&points, [a, b, c]);
                    // A convex piece is a fan of triangles around its first point.
                    for i in 2..piece.len() {
                        vertices.extend([0, i - 1, i].map(|i| {
                            let [x, y] = [piece[i].x, piece[i].y];
                            VertexColor::new(x, y, height_on(ground, piece[i]), triangle[0].color)
                        }));
                    }
                }
            }
        }
        vertices
    }
}

/// Color of the land in the light, brighter on the slopes turned to it: a `[f32; 3]`.
/// A flat ground keeps its `color: [f32; 3]`.
fn lit(color: [f32; 3], normal: Vec3) -> [f32; 3] {
    /// Direction the light comes from: the north-west.
    const LIGHT: [f32; 3] = [-0.6, 0.45, 0.65];
    /// Share of the light coming from everywhere.
    const AMBIENT: f32 = 0.35;

    let Some(normal) = normal.try_normalize(f32::EPSILON) else {
        return color;
    };
    let facing = normal.dot(&Vec3::from(LIGHT)).max(0.) / LIGHT[2];
    let light = AMBIENT + (1. - AMBIENT) * facing;
    color.map(|channel| (channel * light).min(1.))
}

/// Part of a convex `shape: &[Vec2]` inside a counterclockwise triangle, as the points
/// of a convex shape: a `Vec<Vec2>`, with fewer than 3 points when they do not overlap.
fn clip(shape: &[Vec2], triangle: [Vec2; 3]) -> Vec<Vec2> {
    let mut shape = shape.to_vec();
    for i in 0..3 {
        let from = triangle[i];
        let along = triangle[(i + 1) % 3] - from;
        // Positive on the inner side of the edge.
        let side = |point: Vec2| along.perp(&(point - from));
        let mut kept = vec![];
        for (j, &point) in shape.iter().enumerate() {
            let next = shape[(j + 1) % shape.len()];
            let (here, there) = (side(point), side(next));
            if here >= 0. {
                kept.push(point);
            }
            if here * there < 0. {
                kept.push(point + (next - point) * (here / (here - there)));
            }
        }
        shape = kept;
        if shape.len() < 3 {
            return vec![];
        }
    }
    shape
}

/// Height of a triangle of the ground at a point inside it, as a `f32`.
fn height_on([a, b, c]: [Vec3; 3], point: Vec2) -> f32 {
    let weight = |from: Vec3, to: Vec3| {
        let along = to.xy() - from.xy();
        along.perp(&(point - from.xy())).max(0.)
    };
    let weights = [weight(b, c), weight(c, a), weight(a, b)];
    let heights = weights[0] * a.z + weights[1] * b.z + weights[2] * c.z;
    // Avoids 0 / 0 on a triangle reduced to a line.
    heights / weights.iter().sum::<f32>().max(f32::MIN_POSITIVE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::region_triangles;
    use math::graph::Corner;
    use math::map::{new_map, MapSettings, ReliefSource, ReshapingFn};
    use math::Boundary;
    use std::sync::LazyLock;

    /// Maps with a low, a middle and a high sea, and one whose land reaches its border:
    /// generated once for all the tests.
    static MAPS: LazyLock<Vec<Map>> = LazyLock::new(maps);

    fn maps() -> Vec<Map> {
        let tectonic = |seed, size, sea_level| MapSettings {
            seed,
            size,
            sea_level,
            river_count: 30,
            relief: ReliefSource::Tectonic,
            ..MapSettings::default()
        };
        let land_everywhere = MapSettings {
            reshape_fn: ReshapingFn::Flat,
            sea_level: 0.4,
            ..MapSettings::default()
        };
        let settings = [
            tectonic(12345, 128, 0.5),
            tectonic(4000, 64, 0.35),
            tectonic(15, 64, 0.62),
            land_everywhere,
        ];
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        settings
            .map(|settings| new_map(boundary.clone(), settings))
            .into()
    }

    fn key(vertex: &VertexColor) -> [u32; 2] {
        [vertex.position[0], vertex.position[1]].map(f32::to_bits)
    }

    fn position(vertex: &VertexColor) -> Vec3 {
        Vec3::from(vertex.position)
    }

    /// The map seen from above, with the straight edges of the relief.
    fn straight_mesh(map: &Map, view: View) -> MapMesh {
        let edges = EdgeLines::straight(map.graph());
        MapMesh {
            ground: region_triangles(&edges, |region| view.color(region, map.settings())),
            layers: view_layers(&edges, map, view),
            sites: region_sites(map.graph()),
            outlines: map_outlines(&edges, map),
        }
    }

    /// Regions of the map, once per vertex of the ground.
    fn region_of_each_vertex(graph: &MapGraph) -> Vec<&Region> {
        let regions = graph.regions.iter().filter(|r| r.in_map);
        regions
            .flat_map(|r| std::iter::repeat_n(r, 3 * r.corners.len()))
            .collect()
    }

    #[test]
    fn the_relief_has_the_colors_of_the_map() {
        for map in MAPS.iter() {
            let regions = region_of_each_vertex(map.graph());
            for view in View::ALL {
                let flat = straight_mesh(map, view).ground.unrolled();
                let relief = relief_mesh(map, view).ground.unrolled();
                assert_eq!(relief.len(), regions.len());
                assert!(relief.iter().any(|v| v.position[2] > 0.5), "not in relief");
                // The 2D mesh also holds the vertices it always had.
                assert!(flat.iter().all(|v| v.position[2] == 0.));
                for ((flat, lit), region) in flat.iter().zip(&relief).zip(&regions) {
                    assert_eq!(key(flat), key(lit));
                    if region.water {
                        assert_eq!(flat.color, lit.color, "{view:?}: water is lit");
                        continue;
                    }
                    // The light changes the shade, not the hue, until a channel is full.
                    let channels = flat.color.iter().zip(lit.color);
                    let ratios = channels.filter(|&(&flat, lit)| flat > 0.01 && lit < 1.);
                    let ratios: Vec<_> = ratios.map(|(flat, lit)| lit / flat).collect();
                    for ratio in &ratios {
                        assert!((0.3..1.5).contains(ratio), "{view:?}: {ratio}");
                        assert!((ratio - ratios[0]).abs() < 1e-3, "{view:?}: {ratios:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_relief_has_neither_hole_nor_step() {
        for map in MAPS.iter() {
            let graph = map.graph();
            let sea_level = map.settings().sea_level;
            let ground = relief_mesh(map, View::Biomes).ground.unrolled();
            let mut heights: HashMap<_, f32> = HashMap::new();
            for vertex in &ground {
                let height = vertex.position[2];
                let known = *heights.entry(key(vertex)).or_insert(height);
                assert_eq!(known, height, "two heights at {:?}", vertex.position);
                assert!((0.0..=MAX_HEIGHT).contains(&height), "{height}");
            }
            for (vertex, region) in ground.iter().zip(region_of_each_vertex(graph)) {
                assert!(!region.water || vertex.position[2] == 0., "water not flat");
            }
            let height_of = |elevation: f32| {
                let above = (elevation - sea_level) / (1. - sea_level);
                MAX_HEIGHT * above.clamp(0., 1.)
            };
            for region in graph.regions.iter().filter(|r| r.in_map && !r.water) {
                let height = heights[&[region.site.x, region.site.y].map(f32::to_bits)];
                let expected = height_of(region.elevation);
                assert!((height - expected).abs() < 1e-4, "{height} for {expected}");
            }
            let mut raised = 0;
            for corner in &graph.corners {
                let at = [corner.pos.x, corner.pos.y].map(f32::to_bits);
                let Some(&height) = heights.get(&at) else {
                    continue;
                };
                let touches = corner.touches.map(|r| &graph.regions[r]);
                // The rim of the map lies at the sea level too: nothing shows below it.
                let expected = if touches.iter().any(|r| r.water || !r.in_map) {
                    0.
                } else {
                    height_of(corner.elevation)
                };
                assert!((height - expected).abs() < 1e-4, "{height} for {expected}");
                raised += (height > 0.5) as usize;
            }
            assert!(raised > 100, "flat: {raised} raised corners");
        }
    }

    /// Two cells of a roof whose ridge, through the origin, is perpendicular to
    /// `towards: Vec2`: the first one is the slope turned to it.
    fn roof(towards: Vec2) -> MapGraph {
        let along = Vec2::new(-towards.y, towards.x);
        let corner = |side: f32, end: f32| Corner {
            pos: towards * side + along * end,
            elevation: 1. - 0.3 * side.abs(),
            ..Corner::default()
        };
        let region = |side: f32, corners| Region {
            site: towards * side / 2.,
            elevation: 0.85,
            in_map: true,
            corners,
            ..Region::default()
        };
        MapGraph {
            regions: vec![region(1., vec![0, 1, 2, 3]), region(-1., vec![0, 3, 4, 5])],
            corners: vec![
                corner(0., -1.),
                corner(1., -1.),
                corner(1., 1.),
                corner(0., 1.),
                corner(-1., 1.),
                corner(-1., -1.),
            ],
            plates: vec![],
            volcanoes: vec![],
        }
    }

    #[test]
    fn slopes_facing_the_light_are_brighter() {
        const COLOR: [f32; 3] = [0.4, 0.5, 0.6];
        let brightness = |vertices: &[VertexColor]| {
            let sum: f32 = vertices.iter().flat_map(|v| v.color).sum();
            sum / vertices.len() as f32
        };
        let slopes = |towards| {
            let graph = roof(towards);
            let ground = Relief::new(&graph, 0.5).ground(|_| COLOR).unrolled();
            let (facing, opposite) = ground.split_at(ground.len() / 2);
            (brightness(facing), brightness(opposite))
        };
        // The light comes from the north-west.
        let diagonal = Vec2::new(-1., 1.).normalize();
        for towards in [Vec2::new(-1., 0.), Vec2::new(0., 1.), diagonal] {
            let (facing, opposite) = slopes(towards);
            assert!(facing > 1.1 * opposite, "{towards:?}: {facing}, {opposite}");
        }
        // A flat ground keeps its color.
        let mut flat = roof(diagonal);
        flat.corners.iter_mut().for_each(|c| c.elevation = 0.85);
        for vertex in Relief::new(&flat, 0.5).ground(|_| COLOR).vertices {
            let gaps = vertex.color.iter().zip(COLOR).map(|(a, b)| (a - b).abs());
            assert!(gaps.fold(0., f32::max) < 1e-4, "{:?}", vertex.color);
        }
    }

    /// Triangles of the ground by the squares of one map unit they reach.
    struct Ground(HashMap<[i32; 2], Vec<[Vec3; 3]>>);

    impl Ground {
        fn new(vertices: &[VertexColor]) -> Self {
            let mut squares: HashMap<_, Vec<_>> = HashMap::new();
            for triangle in vertices.chunks(3) {
                let points = [0, 1, 2].map(|i| position(&triangle[i]));
                let reach = |axis: usize| {
                    let values = points.map(|p| p[axis].floor() as i32);
                    values.into_iter().min().unwrap()..=values.into_iter().max().unwrap()
                };
                for x in reach(0) {
                    for y in reach(1) {
                        squares.entry([x, y]).or_default().push(points);
                    }
                }
            }
            Self(squares)
        }

        /// Distance from a point to the ground right under or over it.
        fn gap(&self, point: Vec3) -> f32 {
            let square = [point.x.floor() as i32, point.y.floor() as i32];
            let triangles = self.0.get(&square).into_iter().flatten();
            let gaps = triangles.filter_map(|[a, b, c]| {
                let normal = (b - a).cross(&(c - a));
                let [u, v, p] = [b - a, c - a, point - a].map(|v| v.xy());
                let (s, t) = (p.perp(&v) / normal.z, u.perp(&p) / normal.z);
                let inside = s >= -1e-2 && t >= -1e-2 && s + t <= 1.01;
                // Not the difference of height: two corners may be so close that the
                // ground is a wall between them.
                inside.then(|| (point - a).dot(&normal.normalize()).abs())
            });
            gaps.fold(f32::MAX, f32::min)
        }
    }

    fn flat_area(vertices: &[VertexColor]) -> f32 {
        let triangles = vertices.chunks(3).map(|triangle| {
            let [a, b, c] = [0, 1, 2].map(|i| position(&triangle[i]).xy());
            let area = (b - a).perp(&(c - a)) / 2.;
            assert!(area >= -1e-5, "clockwise triangle, culled");
            area
        });
        triangles.sum()
    }

    #[test]
    fn what_runs_over_the_map_follows_the_relief() {
        // One thread per map and view: there are many points to check.
        std::thread::scope(|scope| {
            for map in MAPS.iter() {
                for view in View::ALL {
                    scope.spawn(move || assert_on_the_ground(map, view));
                }
            }
        });
    }

    fn assert_on_the_ground(map: &Map, view: View) {
        let flat = straight_mesh(map, view);
        let relief = relief_mesh(map, view);
        let ground = Ground::new(&relief.ground.unrolled());
        let outlines = relief.outlines.unrolled();
        let on_ground = |points: &[Vec3], what: &str| {
            // The ends, the middle, and the middle of every side.
            let middle = points.iter().sum::<Vec3>() / points.len() as f32;
            let next = points.iter().cycle().skip(1);
            let sides = points.iter().zip(next).map(|(a, b)| (a + b) / 2.);
            for point in points.iter().copied().chain(sides).chain([middle]) {
                let gap = ground.gap(point);
                assert!(gap < 0.02, "{view:?}: {what} {gap} off at {point:?}");
            }
        };
        for (vertices, corners, what) in [
            (&relief.layers, 3, "layer"),
            (&relief.sites, 1, "site"),
            // The frame of the map stays around it.
            (&outlines[2 * FRAME_VERTICES..].to_vec(), 2, "outline"),
        ] {
            // Only the layers depend on the view.
            if what != "layer" && view != View::default() {
                continue;
            }
            assert!(vertices.iter().any(|v| v.position[2] > 0.3), "flat {what}");
            for shape in vertices.chunks(corners) {
                let points: Vec<_> = shape.iter().map(position).collect();
                on_ground(&points, what);
            }
        }
        assert_eq!(relief.sites.len(), flat.sites.len());
        assert_eq!(relief.outlines.indices, flat.outlines.indices);
        let frame = &relief.outlines.vertices[..FRAME_VERTICES];
        assert!(frame.iter().all(|v| v.position[2] == 0.), "raised frame");
        // Nothing is lost, except what sticks out of the map.
        let (drawn, whole) = (flat_area(&relief.layers), flat_area(&flat.layers));
        let kept = drawn / whole;
        assert!((0.97..1.001).contains(&kept), "{view:?}: {kept} kept");
    }
}
