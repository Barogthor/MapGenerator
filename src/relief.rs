//! The map in relief: heights, light and layers of the 3D display, independent of any window.
//!
//! The sea level is at height 0, whatever its setting.

use std::collections::HashMap;
use std::iter::once;

use math::glm::{vec3, Vec2, Vec3};
use math::graph::{MapGraph, Region};
use math::map::Map;

use crate::edges::EdgeLines;
use crate::mesh::{
    edge_corners, map_outlines, map_regions, outlined_edges, region_sites, view_layers, FanMesh,
    IndexedMesh, MapColors, MapMesh, FRAME_VERTICES,
};
use crate::view::View;
use crate::VertexColor;

/// Height of the highest elevation above the sea, in map units.
pub const MAX_HEIGHT: f32 = 3.;

/// Builds what is drawn for a `Map` in relief, in a given `View`: a `MapMesh` whose
/// layers, sites and outlines lie exactly on the ground, along the same edges as in 2D.
pub fn relief_mesh(map: &Map, view: View) -> MapMesh {
    let edges = EdgeLines::new(map);
    let relief = Relief::new(edges, map.settings().sea_level);
    MapMesh {
        ground: relief.ground(|region| view.color(region, map.settings())),
        layers: relief.drape(&view_layers(&edges, map, view)),
        sites: raise(region_sites(map.graph()), relief.site_heights()),
        outlines: relief.outlines(map_outlines(&edges, map)),
        winds: Box::default(),
        seasons: vec![],
        rivers: vec![],
        banks: vec![],
    }
}

/// Builds what a `View` changes in the `relief_mesh` of a `Map`, as a `MapColors`.
pub fn relief_colors(map: &Map, view: View) -> MapColors {
    let edges = EdgeLines::new(map);
    let relief = Relief::new(edges, map.settings().sea_level);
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

/// Heights of a `MapGraph`: a single one per site and per corner, from which those of the
/// points between two corners follow.
struct Relief<'a> {
    graph: &'a MapGraph,
    /// Number of segments of every edge.
    segments: usize,
    sites: Vec<Vec3>,
    corners: Vec<Vec3>,
    /// Points around the regions of the map, one region after the other: kept, as breaking
    /// the edges is slow.
    points: Vec<Vec3>,
    /// Where the points of each region start in `points`, then where the last ones end.
    starts: Vec<usize>,
}

impl<'a> Relief<'a> {
    /// Raises the land of the `MapGraph` of the `EdgeLines` over its `sea_level: f32`. The
    /// water is flat, and so is the rim of the map: nothing shows below it.
    fn new(edges: EdgeLines<'a>, sea_level: f32) -> Self {
        let graph = edges.graph();
        let height = |elevation: f32| height_above_sea(elevation, sea_level);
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
        let count: usize = map_regions(graph).map(|region| region.corners.len()).sum();
        let mut relief = Self {
            graph,
            segments: edges.segments(),
            sites: sites.collect(),
            corners: corners.collect(),
            points: Vec::with_capacity(edges.segments() * count),
            starts: vec![0],
        };
        for region in &graph.regions {
            if region.in_map {
                for ends in edge_corners(region) {
                    relief.points.push(relief.corners[ends[0]]);
                    let between = edges.between(ends).zip(relief.heights(ends));
                    let between = between.map(|(point, z)| vec3(point.x, point.y, z));
                    relief.points.extend(between);
                }
            }
            relief.starts.push(relief.points.len());
        }
        relief
    }

    /// Heights of the points of an edge between its two corners, given by their ids: a `f32`
    /// each, that of the straight edge as far along it. The same seen from both cells.
    fn heights(&self, ends: [usize; 2]) -> impl Iterator<Item = f32> {
        let [from, to] = ends.map(|corner| self.corners[corner].z);
        self.ratios()
            .map(move |ratio| from * (1. - ratio) + to * ratio)
    }

    /// Where the points between two corners are along their edge, from 0 to 1: a `f32` each.
    fn ratios(&self) -> impl Iterator<Item = f32> {
        let segments = self.segments;
        (1..segments).map(move |i| i as f32 / segments as f32)
    }

    /// Points around a region, counterclockwise from its first corner: none around a ghost.
    fn outline(&self, region: usize) -> &[Vec3] {
        &self.points[self.starts[region]..self.starts[region + 1]]
    }

    /// Triangles filling a region, counterclockwise: its site, then two points around it.
    fn triangles(&self, region: usize) -> impl Iterator<Item = [Vec3; 3]> + '_ {
        let outline = self.outline(region);
        let next = outline.iter().cycle().skip(1);
        let sides = outline.iter().zip(next);
        sides.map(move |(&from, &to)| [self.sites[region], from, to])
    }

    /// Fills every region of the map like `region_triangles`, in relief and in the light:
    /// an `IndexedMesh`. The water keeps the color given by `color`.
    fn ground(&self, color: impl Fn(&Region) -> [f32; 3]) -> IndexedMesh {
        let land = |region: &Region| region.in_map && !region.water;
        // Normal of the land at each site and corner: the larger a triangle, the more it
        // counts. Taken from the triangles along straight edges, as those along the
        // irregular ones would crease the ground.
        let mut site_normals = vec![Vec3::zeros(); self.sites.len()];
        let mut corner_normals = vec![Vec3::zeros(); self.corners.len()];
        for (id, region) in self.graph.regions.iter().enumerate() {
            if !land(region) {
                continue;
            }
            for [from, to] in edge_corners(region) {
                let [a, b, c] = [self.sites[id], self.corners[from], self.corners[to]];
                let normal = (b - a).cross(&(c - a));
                site_normals[id] += normal;
                corner_normals[from] += normal;
                corner_normals[to] += normal;
            }
        }

        let mut ground = FanMesh::new(self.graph, self.segments);
        for (id, region) in self.graph.regions.iter().enumerate() {
            if !region.in_map {
                continue;
            }
            let color = color(region);
            let sides = self.outline(id).chunks(self.segments);
            let outline = sides.zip(edge_corners(region)).flat_map(|(points, ends)| {
                let ends = ends.map(|corner| corner_normals[corner]);
                // Mixed as directions: the size of the cells around does not count.
                let between = self.ratios().map(move |ratio| {
                    let [from, to] = ends.map(direction);
                    from * (1. - ratio) + to * ratio
                });
                let normals = once(ends[0]).chain(between);
                points.iter().copied().zip(normals)
            });
            let points = once((self.sites[id], site_normals[id])).chain(outline);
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
    /// stays at the sea level, the other vertices take the height of their corner, or of
    /// their place between two corners.
    fn outlines(&self, mut outlines: IndexedMesh) -> IndexedMesh {
        let corners = self.corners.iter().map(|corner| corner.z);
        let between = outlined_edges(self.graph).flat_map(|ends| self.heights(ends));
        let heights = [0.; FRAME_VERTICES].into_iter().chain(corners);
        let heights = heights.chain(between);
        outlines.vertices = raise(outlines.vertices, heights);
        outlines
    }

    /// Lays flat counterclockwise triangles on the ground: cuts them along its
    /// triangles, so that no part of them runs under or over it. What sticks out of
    /// the map is lost.
    fn drape(&self, layer: &[VertexColor]) -> Vec<VertexColor> {
        // Regions by the square their site lies in, as wide as the largest region.
        let regions = 0..self.graph.regions.len();
        let radii = regions.flat_map(|id| {
            let site = self.sites[id].xy();
            let outline = self.outline(id).iter();
            outline.map(move |point| (point.xy() - site).norm())
        });
        let radius = radii.fold(f32::EPSILON, f32::max);
        let square = |value: f32| (value / radius).floor() as i32;
        // With the lowest and highest coordinates of each region.
        let mut squares: HashMap<[i32; 2], Vec<(usize, [Vec2; 2])>> = HashMap::new();
        for (id, region) in self.graph.regions.iter().enumerate() {
            if region.in_map {
                let key = [square(region.site.x), square(region.site.y)];
                let outline = self.outline(id).iter().map(|point| point.xy());
                let bounds = outline.fold([region.site.xy(); 2], |[low, high], point| {
                    [low.inf(&point), high.sup(&point)]
                });
                squares.entry(key).or_default().push((id, bounds));
            }
        }

        let mut vertices = vec![];
        // Kept from one piece to the next: there are too many to allocate each.
        let (mut piece, mut spare) = (vec![], vec![]);
        for triangle in layer.as_chunks::<3>().0 {
            let points = triangle.map(|vertex| Vec3::from(vertex.position).xy());
            let low = points[0].inf(&points[1]).inf(&points[2]);
            let high = points[0].sup(&points[1]).sup(&points[2]);
            let reach = |axis: usize| square(low[axis] - radius)..=square(high[axis] + radius);
            let keys = reach(0).flat_map(|x| reach(1).map(move |y| [x, y]));
            // Much faster than finding that nothing is left of the triangle.
            let apart = |[least, most]: [Vec2; 2]| {
                (0..2).any(|axis| most[axis] < low[axis] || least[axis] > high[axis])
            };
            for &(region, bounds) in keys.filter_map(|key| squares.get(&key)).flatten() {
                if apart(bounds) {
                    continue;
                }
                for ground in self.triangles(region) {
                    let [a, b, c] = ground.map(|p| p.xy());
                    let [least, most] = [a.inf(&b).inf(&c), a.sup(&b).sup(&c)];
                    if apart([least, most]) {
                        continue;
                    }
                    piece.clear();
                    piece.extend(points);
                    clip(&mut piece, &mut spare, [a, b, c]);
                    // The rounding takes a piece out of the thinnest triangles, those of a
                    // wall between two close corners. The straight edges of the largest
                    // maps keep the exact mesh they had.
                    if self.segments > 1 {
                        for point in &mut piece {
                            *point = point.sup(&least).inf(&most);
                        }
                    }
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

/// Height of the land above the sea, as a `f32` in map units up to `MAX_HEIGHT`, from its
/// `elevation: f32` and the `sea_level: f32` of the map: null at the sea level and under it.
pub(crate) fn height_above_sea(elevation: f32, sea_level: f32) -> f32 {
    // Avoids 0 / 0 when the sea level is the highest elevation.
    let above = (elevation - sea_level) / (1. - sea_level).max(f32::EPSILON);
    MAX_HEIGHT * above.clamp(0., 1.)
}

/// Direction the light comes from: the north-west, to the east, the north and the sky.
pub(crate) const LIGHT: [f32; 3] = [-0.6, 0.45, 0.65];

/// Color of the land in the light, brighter on the slopes turned to it: a `[f32; 3]`.
/// A flat ground keeps its `color: [f32; 3]`.
fn lit(color: [f32; 3], normal: Vec3) -> [f32; 3] {
    lit_by(color, light_on(normal, Vec3::from(LIGHT)))
}

/// Color of the ground under a `light: f32` from `light_on`, as a `[f32; 3]`.
pub(crate) fn lit_by(color: [f32; 3], light: f32) -> [f32; 3] {
    color.map(|channel| (channel * light).min(1.))
}

/// Light on the land when it comes from `light: Vec3`, whose height over the ground is
/// `LIGHT[2]`, as a `f32` its color is multiplied by: 1 on a flat ground.
pub(crate) fn light_on(normal: Vec3, light: Vec3) -> f32 {
    /// Share of the light coming from everywhere.
    const AMBIENT: f32 = 0.35;

    let normal = direction(normal);
    if normal == Vec3::zeros() {
        return 1.;
    }
    let facing = normal.dot(&light).max(0.) / LIGHT[2];
    AMBIENT + (1. - AMBIENT) * facing
}

/// Direction of a normal, as a `Vec3` of length 1: null when the normal is.
fn direction(normal: Vec3) -> Vec3 {
    normal.try_normalize(f32::EPSILON).unwrap_or_default()
}

/// Cuts a convex `shape: &mut Vec<Vec2>` to its part inside a counterclockwise triangle, as
/// the points of a convex shape: none when they do not overlap. The content of
/// `spare: &mut Vec<Vec2>` is lost.
pub(crate) fn clip(shape: &mut Vec<Vec2>, spare: &mut Vec<Vec2>, triangle: [Vec2; 3]) {
    for i in 0..3 {
        let from = triangle[i];
        let along = triangle[(i + 1) % 3] - from;
        // Positive on the inner side of the edge.
        let side = |point: Vec2| along.perp(&(point - from));
        spare.clear();
        for (j, &point) in shape.iter().enumerate() {
            let next = shape[(j + 1) % shape.len()];
            let (here, there) = (side(point), side(next));
            if here >= 0. {
                spare.push(point);
            }
            if here * there < 0. {
                spare.push(point + (next - point) * (here / (here - there)));
            }
        }
        std::mem::swap(shape, spare);
        if shape.len() < 3 {
            shape.clear();
            return;
        }
    }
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
    use crate::edges;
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

    /// Regions of the map, once per vertex of the ground drawn.
    fn region_of_each_vertex(map: &Map) -> Vec<&Region> {
        let segments = EdgeLines::new(map).segments();
        map_regions(map.graph())
            .flat_map(|r| std::iter::repeat_n(r, 3 * segments * r.corners.len()))
            .collect()
    }

    #[test]
    fn the_relief_has_the_colors_of_the_map() {
        for map in MAPS.iter() {
            let regions = region_of_each_vertex(map);
            for view in View::ALL {
                let flat = MapMesh::flat(map, view).ground.unrolled();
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
            for (vertex, region) in ground.iter().zip(region_of_each_vertex(map)) {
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

    /// Vertices of the ground of a map in relief, by region: its site, then the points
    /// around it, `segments` of them from every corner to the next one.
    fn fans(map: &Map, ground: &IndexedMesh) -> Vec<(usize, Vec<VertexColor>)> {
        let segments = EdgeLines::new(map).segments();
        let regions = map_regions(map.graph());
        let expected = regions.map(|region| 1 + segments * region.corners.len());
        assert_eq!(
            ground.vertices.len(),
            expected.sum::<usize>(),
            "points missing around the regions"
        );
        let mut vertices = ground.vertices.iter().copied();
        let regions = map.graph().regions.iter().enumerate();
        let regions = regions.filter(|(_, region)| region.in_map);
        let fans = regions.map(|(id, region)| {
            let count = 1 + segments * region.corners.len();
            (id, vertices.by_ref().take(count).collect())
        });
        fans.collect()
    }

    #[test]
    fn the_relief_follows_the_noisy_edges() {
        for map in edges::tests::MAPS.iter() {
            let name = format!("seed {}, size {}", map.settings().seed, map.settings().size);
            let segments = EdgeLines::new(map).segments();
            assert!(segments > 1, "{name}: straight edges");
            let flat = MapMesh::flat(map, View::Biomes).ground;
            let ground = relief_mesh(map, View::Biomes).ground;
            // The same cells as in 2D, in the same order.
            let keys = |mesh: &IndexedMesh| mesh.vertices.iter().map(key).collect::<Vec<_>>();
            assert!(keys(&ground) == keys(&flat), "{name}: not the edges of 2D");
            assert!(ground.indices == flat.indices, "{name}: other triangles");

            // Points of the edges, by their ends and their rank from the first one: not by
            // place, as two corners at the same one may have two heights.
            let mut known: HashMap<_, [f32; 3]> = HashMap::new();
            let (mut shared, mut sloping) = (0, 0);
            for (id, fan) in fans(map, &ground) {
                let region = &map.graph().regions[id];
                if region.water {
                    assert!(fan.iter().all(|v| v.position[2] == 0.), "{name}: waves");
                }
                let outline: Vec<_> = fan[1..].iter().map(|vertex| vertex.position).collect();
                for (side, ends) in edge_corners(region).enumerate() {
                    let point = |i: usize| outline[(side * segments + i) % outline.len()];
                    let (from, to) = (point(0)[2], point(segments)[2]);
                    for i in 0..=segments {
                        // Neither hole nor step: the same point seen from both cells.
                        let place = match i {
                            0 => [ends[0], ends[0], 0],
                            _ if i == segments => [ends[1], ends[1], 0],
                            _ if ends[0] < ends[1] => [ends[0], ends[1], i],
                            _ => [ends[1], ends[0], segments - i],
                        };
                        if let Some(other) = known.insert(place, point(i)) {
                            assert_eq!(other, point(i), "{name}: step along {ends:?}");
                            shared += (place[2] > 0) as usize;
                        }
                        let (height, within) = (point(i)[2], from.min(to)..=from.max(to));
                        assert!(within.contains(&height), "{name}: {height} in {within:?}");
                        let expected = from + (to - from) * i as f32 / segments as f32;
                        assert!((height - expected).abs() < 1e-5, "{name}: {height}");
                        sloping += (place[2] > 0 && (to - from).abs() > 0.05) as usize;
                    }
                }
            }
            assert!(shared > 10_000, "{name}: {shared} points between two cells");
            assert!(sloping > 1000, "{name}: {sloping} points on slopes");
        }
    }

    #[test]
    fn noisy_edges_keep_the_light() {
        for map in edges::tests::MAPS.iter() {
            let name = format!("seed {}, size {}", map.settings().seed, map.settings().size);
            let graph = map.graph();
            let segments = EdgeLines::new(map).segments();
            let color = |region: &Region| View::Biomes.color(region, map.settings());
            let straight = Relief::new(EdgeLines::straight(graph), map.settings().sea_level);
            let straight = straight.ground(color).vertices;
            let ground = relief_mesh(map, View::Biomes).ground;
            let fans = fans(map, &ground);

            // Normals of the ground between the sites and the corners only.
            let mut normals = vec![Vec3::zeros(); graph.corners.len()];
            for (id, fan) in &fans {
                let region = &graph.regions[*id];
                let corners: Vec<_> = fan[1..].iter().step_by(segments).map(position).collect();
                for (i, [from, to]) in edge_corners(region).enumerate() {
                    let site = position(&fan[0]);
                    let [a, b] = [i, (i + 1) % corners.len()].map(|i| corners[i] - site);
                    if !region.water {
                        normals[from] += a.cross(&b);
                        normals[to] += a.cross(&b);
                    }
                }
            }

            let mut straight = straight.into_iter();
            let mut turning = 0;
            for (id, fan) in &fans {
                let region = &graph.regions[*id];
                // Sites and corners: exactly as along straight edges.
                let kept = fan[..1].iter().chain(fan[1..].iter().step_by(segments));
                for vertex in kept {
                    let before = straight.next().unwrap();
                    assert_eq!(vertex.position, before.position, "{name}");
                    assert_eq!(vertex.color, before.color, "{name}: another light");
                }
                for (ends, points) in edge_corners(region).zip(fan[1..].chunks(segments)) {
                    let [from, to] = ends.map(|corner| normals[corner].normalize());
                    for (i, vertex) in points.iter().enumerate().skip(1) {
                        let ratio = i as f32 / segments as f32;
                        let expected = if region.water {
                            color(region)
                        } else {
                            lit(color(region), from * (1. - ratio) + to * ratio)
                        };
                        let gap = Vec3::from(vertex.color) - Vec3::from(expected);
                        let at = vertex.position;
                        assert!(gap.amax() < 1e-4, "{name}: {gap:?} at {at:?}");
                        turning += (!region.water && from.dot(&to) < 0.95) as usize;
                    }
                }
            }
            assert!(straight.next().is_none());
            // Enough of them to check something.
            assert!(turning > 900, "{name}: {turning} points between two lights");
        }
    }

    /// Two cells of a roof whose ridge, through the origin, is perpendicular to
    /// `towards: Vec2`: the first one is the slope turned to it.
    fn roof(towards: Vec2) -> MapGraph {
        let along = Vec2::new(-towards.y, towards.x);
        let corner = |side: f32, end: f32| Corner {
            pos: (towards * side + along * end).push(0.),
            elevation: 1. - 0.3 * side.abs(),
            ..Corner::default()
        };
        let region = |side: f32, corners| Region {
            site: (towards * side / 2.).push(0.),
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
            currents: vec![],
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
            let ground = Relief::new(EdgeLines::straight(&graph), 0.5)
                .ground(|_| COLOR)
                .unrolled();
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
        for vertex in Relief::new(EdgeLines::straight(&flat), 0.5)
            .ground(|_| COLOR)
            .vertices
        {
            let gaps = vertex.color.iter().zip(COLOR).map(|(a, b)| (a - b).abs());
            assert!(gaps.fold(0., f32::max) < 1e-4, "{:?}", vertex.color);
        }
    }

    /// Triangles of the ground by the squares they reach, `SQUARES` per map unit.
    struct Ground(HashMap<[i32; 2], Vec<[Vec3; 3]>>);

    impl Ground {
        /// Small ones: few triangles to look at around each point.
        const SQUARES: f32 = 6.;

        fn new(vertices: &[VertexColor]) -> Self {
            let mut squares: HashMap<_, Vec<_>> = HashMap::new();
            for triangle in vertices.chunks(3) {
                let points = [0, 1, 2].map(|i| position(&triangle[i]));
                let reach = |axis: usize| {
                    let values = points.map(|p| (Self::SQUARES * p[axis]).floor() as i32);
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
            let square = [point.x, point.y].map(|x| (Self::SQUARES * x).floor() as i32);
            let triangles = self.0.get(&square).into_iter().flatten();
            let gaps = triangles.filter_map(|[a, b, c]| {
                let [u, v, p] = [b - a, c - a, point - a].map(|v| v.xy());
                let area = u.perp(&v);
                let (s, t) = (p.perp(&v) / area, u.perp(&p) / area);
                let inside = s >= -1e-2 && t >= -1e-2 && s + t <= 1.01;
                // Not the difference of height: two corners may be so close that the
                // ground is a wall between them.
                let normal = || (b - a).cross(&(c - a)).normalize();
                inside.then(|| (point - a).dot(&normal()).abs())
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
            // The last one breaks its edges in two, the others in four.
            for map in MAPS.iter().chain(edges::tests::MAPS.last()) {
                for view in View::ALL {
                    scope.spawn(move || assert_on_the_ground(map, view));
                }
            }
        });
    }

    fn assert_on_the_ground(map: &Map, view: View) {
        let flat = MapMesh::flat(map, view);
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
        assert!(
            relief.outlines.indices == flat.outlines.indices,
            "{view:?}: other outlines than in 2D"
        );
        let frame = &relief.outlines.vertices[..FRAME_VERTICES];
        assert!(frame.iter().all(|v| v.position[2] == 0.), "raised frame");
        // Nothing is lost, except what sticks out of the map.
        let (drawn, whole) = (flat_area(&relief.layers), flat_area(&flat.layers));
        let kept = drawn / whole;
        assert!((0.97..1.001).contains(&kept), "{view:?}: {kept} kept");
    }
}
