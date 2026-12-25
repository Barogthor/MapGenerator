//! Conversion of the map graph into vertices, independent of any window.

use std::collections::HashMap;
use std::f32::consts::TAU;

use math::biomes::FRESH_WATER_COLOR;
use math::color::PresetColors;
use math::glm::Vec2;
use math::graph::{MapGraph, Region};
use math::map::Map;
use math::Boundary;

use crate::relief::{relief_colors, relief_mesh};
use crate::view::{boundary_color, volcano_color, View};
use crate::VertexColor;

/// Height of the rivers and arrows, above the outlines.
const OVERLAY_Z: f32 = 2.;

/// Heights of the marks of the volcanoes and of their outlines, above the arrows.
const MARK_Z: f32 = 3.;
const OUTLINE_Z: f32 = 2.5;

/// Height of the boundaries of the plates, between their strips and the arrows.
const BOUNDARY_Z: f32 = 1.5;

/// Height of the strips along the boundaries, between the outlines and the boundaries.
const STRIP_Z: f32 = 1.25;

/// Number of vertices of the frame of the map, at the start of `MapMesh::outlines`.
pub(crate) const FRAME_VERTICES: usize = 4;

/// Vertices shared by the shapes drawn from them: every shape lists its own by their
/// index, a `u32` as the largest maps hold more than `u16::MAX` vertices.
#[derive(Clone, Debug, Default)]
pub struct IndexedMesh {
    pub vertices: Vec<VertexColor>,
    /// Indices in `vertices`: three per triangle, or two per line.
    pub indices: Vec<u32>,
}

impl IndexedMesh {
    /// Vertices in the order they are drawn, one per index: a `Vec<VertexColor>`.
    #[cfg(test)]
    pub(crate) fn unrolled(&self) -> Vec<VertexColor> {
        let drawn = self.indices.iter();
        drawn.map(|&index| self.vertices[index as usize]).collect()
    }
}

/// Everything drawn for a map, as vertices.
pub struct MapMesh {
    /// Triangles filling the regions.
    pub ground: IndexedMesh,
    /// Triangles of what runs over the regions, in the order they cover each other.
    pub layers: Vec<VertexColor>,
    /// One point per region.
    pub sites: Vec<VertexColor>,
    /// Lines: the frame of the map, then the edges of the regions.
    pub outlines: IndexedMesh,
}

/// What a `View` alone changes in a `MapMesh`: the map and the display stay the same.
pub struct MapColors {
    /// Vertices of `MapMesh::ground`, whose indices do not change.
    pub ground: Vec<VertexColor>,
    /// Replaces `MapMesh::layers`.
    pub layers: Vec<VertexColor>,
}

impl MapColors {
    /// Builds what a `View` changes in the `MapMesh` of a `Map`: in relief (3D) when
    /// `in_relief: bool`, from above (2D) otherwise.
    pub fn new(map: &Map, view: View, in_relief: bool) -> Self {
        if in_relief {
            return relief_colors(map, view);
        }
        let ground = region_triangles(map.graph(), |region| view.color(region, map.settings()));
        Self {
            ground: ground.vertices,
            layers: view_layers(map, view),
        }
    }
}

impl MapMesh {
    /// Builds what is drawn for a `Map` in a `View`: in relief (3D) when
    /// `in_relief: bool`, from above (2D) otherwise.
    pub fn new(map: &Map, view: View, in_relief: bool) -> Self {
        if in_relief {
            relief_mesh(map, view)
        } else {
            Self::flat(map, view)
        }
    }

    /// Builds what is drawn for a `Map` seen from above, in a given `View`.
    pub fn flat(map: &Map, view: View) -> Self {
        let graph = map.graph();
        Self {
            ground: region_triangles(graph, |region| view.color(region, map.settings())),
            layers: view_layers(map, view),
            sites: region_sites(graph),
            outlines: map_outlines(map),
        }
    }
}

/// Outlines of a `Map` seen from above, as an `IndexedMesh` of lines: the
/// `FRAME_VERTICES` of its frame, then one vertex per corner of its graph.
pub fn map_outlines(map: &Map) -> IndexedMesh {
    let mut outlines = map_frame(map.get_boundary());
    let cells = region_outlines(map.graph());
    outlines.vertices.extend(cells.vertices);
    let indices = cells.indices.iter();
    outlines
        .indices
        .extend(indices.map(|index| index + FRAME_VERTICES as u32));
    outlines
}

/// Triangles of what runs over the regions in a `View`, as a `Vec<VertexColor>`:
/// the boundaries, movements and volcanoes of the plates, or the rivers.
pub fn view_layers(map: &Map, view: View) -> Vec<VertexColor> {
    match view {
        View::Plates => [
            boundary_strips(map.graph()),
            plate_boundaries(map.graph()),
            plate_arrows(map.graph()),
            volcano_marks(map.graph()),
        ]
        .concat(),
        View::Biomes | View::Elevation => river_triangles(map.graph(), map.cell_side()),
    }
}

/// Outlines the `Boundary` of the map: an `IndexedMesh` of one line per side, between
/// its `FRAME_VERTICES` corners.
fn map_frame(boundary: &Boundary) -> IndexedMesh {
    let corners = [
        boundary.top_left(),
        boundary.top_right(),
        boundary.bottom_right(),
        boundary.bottom_left(),
    ];
    let vertices =
        corners.map(|pos| VertexColor::new(pos.x, pos.y, 1.0, PresetColors::TEAL.into()));
    IndexedMesh {
        vertices: vertices.into(),
        indices: vec![0, 1, 1, 2, 2, 3, 3, 0],
    }
}

/// Fills every region of the map: an `IndexedMesh` of counterclockwise triangles, one
/// per edge of the cell, in the color given by `color`. Ghost regions are skipped.
pub fn region_triangles(graph: &MapGraph, color: impl Fn(&Region) -> [f32; 3]) -> IndexedMesh {
    let mut ground = FanMesh::new(graph);
    for region in map_regions(graph) {
        let color = color(region);
        let corners = region
            .corners
            .iter()
            .map(|&corner| graph.corners[corner].pos);
        let points = [region.site].into_iter().chain(corners);
        ground.push(points.map(|pos| VertexColor::new(pos.x, pos.y, 0.0, color)));
    }
    ground.finish()
}

/// Triangles filling the regions of a map, each one as a fan around its site: the
/// vertices of a region are its site, then its corners, shared by its triangles.
pub(crate) struct FanMesh(IndexedMesh);

impl FanMesh {
    /// An empty mesh, with the room the regions of a `MapGraph` take.
    pub(crate) fn new(graph: &MapGraph) -> Self {
        let corners: usize = map_regions(graph).map(|region| region.corners.len()).sum();
        Self(IndexedMesh {
            vertices: Vec::with_capacity(map_regions(graph).count() + corners),
            indices: Vec::with_capacity(3 * corners),
        })
    }

    /// Returns the triangles of the regions added so far, as an `IndexedMesh`.
    pub(crate) fn finish(self) -> IndexedMesh {
        self.0
    }

    /// Adds a region: its site, then its corners counterclockwise. One triangle per
    /// edge is drawn, from the site to both ends of the edge.
    pub(crate) fn push(&mut self, region: impl Iterator<Item = VertexColor>) {
        let IndexedMesh { vertices, indices } = &mut self.0;
        let site = vertices.len() as u32;
        vertices.extend(region);
        let corners = vertices.len() as u32 - site - 1;
        for edge in 0..corners {
            indices.extend([site, site + 1 + edge, site + 1 + (edge + 1) % corners]);
        }
    }
}

/// Outlines every region of the map: an `IndexedMesh` of one line per cell edge, each
/// edge once, between one vertex per corner of the graph. Ghost regions are skipped.
pub fn region_outlines(graph: &MapGraph) -> IndexedMesh {
    let corners = graph.corners.iter().map(|corner| corner.pos);
    let vertices =
        corners.map(|pos| VertexColor::new(pos.x, pos.y, 1.0, PresetColors::BLACK.into()));
    let mut indices = Vec::with_capacity(6 * map_regions(graph).count());
    for (id, region) in graph.regions.iter().enumerate().filter(|(_, r)| r.in_map) {
        // The first edge is shared with the second neighbor, see `Region::corners`.
        let neighbors = region.neighbors.iter().cycle().skip(1);
        for (ends, &neighbor) in edge_corners(region).zip(neighbors) {
            // An edge between two cells of the map is drawn by the first one only.
            if id < neighbor || !graph.regions[neighbor].in_map {
                indices.extend(ends.map(|corner| corner as u32));
            }
        }
    }
    IndexedMesh {
        vertices: vertices.collect(),
        indices,
    }
}

/// Sites of the regions of the map, one `VertexColor` each. Ghost regions are skipped.
pub fn region_sites(graph: &MapGraph) -> Vec<VertexColor> {
    map_regions(graph)
        .map(|region| region.site)
        .map(|pos| VertexColor::new(pos.x, pos.y, 1.0, PresetColors::RED.into()))
        .collect()
}

/// Draws the rivers: a `Vec<VertexColor>` of two counterclockwise triangles per
/// corner a river leaves. `cell_side: f32` is the side of a cell in map units.
pub fn river_triangles(graph: &MapGraph, cell_side: f32) -> Vec<VertexColor> {
    let rivers = graph.corners.iter().filter(|c| c.river_flow > 0);
    let mut vertices = Vec::with_capacity(6 * rivers.clone().count());
    for corner in rivers {
        let Some(next) = corner.downhill else {
            continue;
        };
        let ends = [corner.pos, graph.corners[next].pos];
        let width = river_width(corner.river_flow, cell_side);
        vertices.extend(thick_line(ends, width, OVERLAY_Z, FRESH_WATER_COLOR.into()));
    }
    vertices
}

/// Draws the movement of the plates: a `Vec<VertexColor>` of one counterclockwise
/// triangle per moving plate, from its center, whose length follows its speed.
pub fn plate_arrows(graph: &MapGraph) -> Vec<VertexColor> {
    /// Length of the fastest arrow, in map units.
    const LENGTH: f32 = 6.;
    /// Half the width of the base of an arrow, relative to its length.
    const HALF_WIDTH: f32 = 0.15;

    let moving = graph.plates.iter().filter(|p| p.velocity != Vec2::zeros());
    let arrows = moving.flat_map(|plate| {
        let along = plate.velocity * LENGTH;
        let side = Vec2::new(-along.y, along.x) * HALF_WIDTH;
        [-side, along, side].map(|offset| plate.center + offset)
    });
    arrows
        .map(|pos| VertexColor::new(pos.x, pos.y, OVERLAY_Z, PresetColors::WHITE.into()))
        .collect()
}

/// Draws the boundaries between the plates: a `Vec<VertexColor>` of two
/// counterclockwise triangles per edge between two cells of different plates.
pub fn plate_boundaries(graph: &MapGraph) -> Vec<VertexColor> {
    /// Width of the lines, in map units.
    const WIDTH: f32 = 0.3;

    let edges = graph.plate_edges().map(|edge| edge.corners);
    let lines = edges.flat_map(|corners| {
        let ends = corners.map(|id| graph.corners[id].pos);
        thick_line(ends, WIDTH, BOUNDARY_Z, PresetColors::BLACK.into())
    });
    lines.collect()
}

/// Colors both sides of the boundaries between the plates: a `Vec<VertexColor>` of
/// two triangles per side of an edge, in the color of the `BoundaryKind` of its cell.
pub fn boundary_strips(graph: &MapGraph) -> Vec<VertexColor> {
    /// Width of a strip, in map units: the same at every size of the map.
    const WIDTH: f32 = 0.6;

    // Both sides of every edge: the cell, and the ends counterclockwise around it.
    let sides = graph.plate_edges().flat_map(|edge| {
        let ([first, second], [from, to]) = (edge.regions, edge.corners);
        [(first, [from, to]), (second, [to, from])]
    });
    let sides: Vec<_> = sides.map(|(id, ends)| (&graph.regions[id], ends)).collect();

    // Normal of the boundary of a plate at each corner, towards the plate: two strips
    // in a row share it, which leaves neither gap nor overlap between them.
    let mut normals: HashMap<(usize, usize), Vec2> = HashMap::new();
    for (region, ends) in &sides {
        let [from, to] = ends.map(|id| graph.corners[id].pos);
        let along = to - from;
        for corner in ends {
            let normal = normals.entry((region.plate, *corner)).or_default();
            *normal += Vec2::new(-along.y, along.x);
        }
    }

    let mut vertices = Vec::with_capacity(6 * sides.len());
    for (region, ends) in sides {
        let Some(boundary) = region.boundary else {
            continue;
        };
        let [from, to] = ends.map(|id| graph.corners[id].pos);
        let [inner_from, inner_to] = ends.map(|id| {
            let normal = normals[&(region.plate, id)].try_normalize(f32::EPSILON);
            graph.corners[id].pos + WIDTH * normal.unwrap_or_default()
        });
        let color = boundary_color(boundary.kind);
        for [a, b, c] in [[from, to, inner_to], [from, inner_to, inner_from]] {
            // Small cells zigzag within the strip, and may turn a triangle over.
            let clockwise = (b - a).perp(&(c - a)) < 0.;
            let triangle = if clockwise { [a, c, b] } else { [a, b, c] };
            vertices.extend(triangle.map(|p| VertexColor::new(p.x, p.y, STRIP_Z, color)));
        }
    }
    vertices
}

/// Marks the volcanoes standing out of the water: a `Vec<VertexColor>` of two discs each,
/// as counterclockwise triangles, in the color given by `volcano_color` over a white one.
/// Unlike any other shape, a disc still looks the same once laid on a cone.
pub fn volcano_marks(graph: &MapGraph) -> Vec<VertexColor> {
    /// Radius of a mark, in map units, without and with its outline.
    const RADIUS: f32 = 0.65;
    const OUTLINED_RADIUS: f32 = 0.95;

    let volcanoes = graph.volcanoes.iter();
    let shown = volcanoes.map(|volcano| (volcano, &graph.regions[volcano.region]));
    let shown = shown.filter(|(_, region)| !region.water);
    let marks = shown.flat_map(|(volcano, region)| {
        let color = volcano_color(volcano.active);
        [
            disc(
                region.site,
                OUTLINED_RADIUS,
                OUTLINE_Z,
                PresetColors::WHITE.into(),
            ),
            disc(region.site, RADIUS, MARK_Z, color),
        ]
    });
    marks.flatten().collect()
}

/// Fills a disc, as a `Vec<VertexColor>` of counterclockwise triangles around its center.
fn disc(center: Vec2, radius: f32, z: f32, color: [f32; 3]) -> Vec<VertexColor> {
    const SIDES: u16 = 12;

    let rim = |i: u16| {
        let (sin, cos) = (TAU * f32::from(i) / f32::from(SIDES)).sin_cos();
        center + radius * Vec2::new(cos, sin)
    };
    let triangles = (0..SIDES).flat_map(|i| [center, rim(i), rim((i + 1) % SIDES)]);
    triangles
        .map(|pos| VertexColor::new(pos.x, pos.y, z, color))
        .collect()
}

/// Draws a line as two counterclockwise triangles, as OpenGL does not guarantee
/// thick lines: a `Vec<VertexColor>`, empty when both ends are at the same place.
fn thick_line([from, to]: [Vec2; 2], width: f32, z: f32, color: [f32; 3]) -> Vec<VertexColor> {
    let Some(direction) = (to - from).try_normalize(f32::EPSILON) else {
        return vec![];
    };
    let along = direction * width / 2.;
    let side = Vec2::new(-along.y, along.x);
    // Overlapping the next line fills the gap where they turn.
    let (from, to) = (from - along, to + along);
    let [a, b, c, d] = [from - side, to - side, to + side, from + side];
    let corners = [a, b, c, a, c, d].into_iter();
    corners
        .map(|pos| VertexColor::new(pos.x, pos.y, z, color))
        .collect()
}

/// Width of a river, in map units: its section grows like its flow, until it
/// fills a cell.
fn river_width(flow: u32, cell_side: f32) -> f32 {
    (0.12 * (flow as f32).sqrt()).min(cell_side)
}

pub(crate) fn map_regions(graph: &MapGraph) -> impl Iterator<Item = &Region> {
    graph.regions.iter().filter(|region| region.in_map)
}

/// Positions of both ends of every edge of a region, counterclockwise.
#[cfg(test)]
fn edges<'a>(graph: &'a MapGraph, region: &'a Region) -> impl Iterator<Item = [Vec2; 2]> + 'a {
    edge_corners(region).map(|ends| ends.map(|corner| graph.corners[corner].pos))
}

/// Ids of the corners at both ends of every edge of a region, counterclockwise.
pub(crate) fn edge_corners(region: &Region) -> impl Iterator<Item = [usize; 2]> + '_ {
    let next = region.corners.iter().cycle().skip(1);
    let ends = region.corners.iter().zip(next);
    ends.map(|(&from, &to)| [from, to])
}

#[cfg(test)]
mod tests {
    use super::*;
    use math::biomes::Biome;
    use math::glm::Vec3;
    use math::graph::Corner;
    use math::map::{new_map, MapSettings, ReliefSource};
    use math::plates::Plate;
    use math::volcanoes::Volcano;

    const MAP_COLOR: [f32; 3] = [0.1, 0.2, 0.3];

    /// A square cell of area 4 in the map, next to a ghost triangle.
    fn square_and_ghost() -> MapGraph {
        let corner = |x, y| Corner {
            pos: Vec2::new(x, y),
            ..Corner::default()
        };
        let region = |x, y, in_map, corners: Vec<usize>| Region {
            site: Vec2::new(x, y),
            in_map,
            // Each cell only has the other one around it.
            neighbors: vec![usize::from(!in_map); corners.len()],
            corners,
            color: if in_map { MAP_COLOR } else { [1.; 3] },
            ..Region::default()
        };
        MapGraph {
            regions: vec![
                region(2., 0., false, vec![1, 4, 2]),
                region(0.2, 0.1, true, vec![0, 1, 2, 3]),
            ],
            corners: vec![
                corner(-1., -1.),
                corner(1., -1.),
                corner(1., 1.),
                corner(-1., 1.),
                corner(3., 0.),
            ],
            plates: vec![],
            volcanoes: vec![],
        }
    }

    fn position(vertex: &VertexColor) -> Vec2 {
        Vec2::new(vertex.position[0], vertex.position[1])
    }

    /// Signed area of a polygon, positive when counterclockwise.
    fn area(points: &[Vec2]) -> f32 {
        let next = points.iter().cycle().skip(1);
        points.iter().zip(next).map(|(a, b)| a.perp(b)).sum::<f32>() / 2.
    }

    /// Checks that `triangles` cover the outline exactly once, without any other vertex.
    fn assert_filled(triangles: &[VertexColor], site: Vec2, outline: &[Vec2]) {
        assert_eq!(triangles.len(), 3 * outline.len(), "site {site:?}");
        let mut total = 0.;
        let mut edges = vec![];
        for triangle in triangles.chunks(3) {
            let points: Vec<_> = triangle.iter().map(position).collect();
            let signed = area(&points);
            assert!(signed >= 0., "site {site:?}: clockwise triangle, culled");
            assert_eq!(points[0], site);
            total += signed;
            edges.push([points[1], points[2]]);
        }
        let expected = area(outline);
        assert!(
            (total - expected).abs() < 1e-3,
            "site {site:?}: filled area {total}, cell area {expected}"
        );
        for (i, &from) in outline.iter().enumerate() {
            let edge = [from, outline[(i + 1) % outline.len()]];
            let count = edges.iter().filter(|&&e| e == edge).count();
            assert_eq!(
                count, 1,
                "site {site:?}: edge {edge:?} filled {count} times"
            );
        }
    }

    #[test]
    fn a_cell_is_filled_exactly_once() {
        let graph = square_and_ghost();
        let mut triangles = region_triangles(&graph, |r| r.color).unrolled();
        triangles.retain(|v| v.color == MAP_COLOR);
        let outline: Vec<_> = graph.corners[..4].iter().map(|c| c.pos).collect();
        assert_filled(&triangles, graph.regions[1].site, &outline);
    }

    #[test]
    fn ghost_cells_are_never_drawn() {
        let graph = square_and_ghost();
        let ground = region_triangles(&graph, |r| r.color);
        // The site and the corners of the square are shared by its triangles.
        assert_eq!((ground.vertices.len(), ground.indices.len()), (5, 3 * 4));
        assert_eq!(region_outlines(&graph).indices.len(), 2 * 4);
        assert_eq!(region_sites(&graph).len(), 1);
        for vertex in ground.vertices {
            assert_eq!(vertex.color, MAP_COLOR);
        }
        for vertex in region_outlines(&graph).unrolled() {
            assert_ne!(position(&vertex), graph.corners[4].pos);
        }
        let sites = region_sites(&graph);
        assert_eq!(position(&sites[0]), graph.regions[1].site);
    }

    #[test]
    fn outlines_list_both_ends_of_every_edge() {
        let graph = square_and_ghost();
        let outlines = region_outlines(&graph).unrolled();
        let edges: Vec<_> = outlines.chunks(2).map(|e| [&e[0], &e[1]]).collect();
        let edges: Vec<_> = edges.iter().map(|e| e.map(position)).collect();
        let pos = |c: usize| graph.corners[c].pos;
        let expected = [[0, 1], [1, 2], [2, 3], [3, 0]].map(|e| e.map(pos));
        assert_eq!(edges, expected);
    }

    #[test]
    fn every_edge_of_a_real_map_is_outlined_once() {
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        let map = new_map(boundary, MapSettings::default());
        let graph = map.graph();
        // Ends of every edge of the cells of the map, whatever the cell and the way around it.
        let sides = map_regions(graph).flat_map(edge_corners);
        let mut expected: Vec<_> = sides
            .map(|[from, to]| [from.min(to), from.max(to)])
            .collect();
        let sides = expected.len();
        expected.sort();
        expected.dedup();
        assert!(
            expected.len() < sides * 6 / 10,
            "most edges lie between two cells"
        );

        let outlines = region_outlines(graph);
        let lines = outlines.indices.chunks(2);
        let mut drawn: Vec<_> = lines
            .map(|l| [l[0].min(l[1]), l[0].max(l[1])].map(|i| i as usize))
            .collect();
        drawn.sort();
        assert_eq!(drawn, expected);
        // Each vertex is the corner of its index.
        assert_eq!(outlines.vertices.len(), graph.corners.len());
        for (vertex, corner) in outlines.vertices.iter().zip(&graph.corners) {
            assert_eq!(position(vertex), corner.pos);
        }
        // The frame comes first, and moves the corners after it.
        let whole = map_outlines(&map);
        assert_eq!(
            whole.indices.len(),
            2 * FRAME_VERTICES + outlines.indices.len()
        );
        assert_eq!(
            whole.unrolled()[2 * FRAME_VERTICES..]
                .iter()
                .map(position)
                .collect::<Vec<_>>(),
            outlines.unrolled().iter().map(position).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_view_only_changes_the_colors_and_the_layers() {
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        let settings = MapSettings {
            relief: ReliefSource::Tectonic,
            ..MapSettings::default()
        };
        let map = new_map(boundary, settings);
        let raw = |vertices: &[VertexColor]| -> Vec<_> {
            vertices.iter().map(|v| (v.position, v.color)).collect()
        };
        for in_relief in [false, true] {
            let shown = MapMesh::new(&map, View::Biomes, in_relief);
            assert_eq!(
                shown.ground.vertices.iter().any(|v| v.position[2] > 0.5),
                in_relief
            );
            for view in View::ALL {
                let whole = MapMesh::new(&map, view, in_relief);
                let colors = MapColors::new(&map, view, in_relief);
                assert_eq!(raw(&colors.ground), raw(&whole.ground.vertices));
                assert_eq!(raw(&colors.layers), raw(&whole.layers));
                // What the colors leave in place is the same in every view.
                assert_eq!(whole.ground.indices, shown.ground.indices);
                assert_eq!(whole.outlines.indices, shown.outlines.indices);
                assert_eq!(raw(&whole.outlines.vertices), raw(&shown.outlines.vertices));
                assert_eq!(raw(&whole.sites), raw(&shown.sites));
            }
        }
    }

    #[test]
    fn every_cell_of_a_real_map_is_filled() {
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        let map = new_map(boundary, MapSettings::default());
        let graph = map.graph();
        let cells: Vec<_> = graph.regions.iter().filter(|r| r.in_map).collect();
        assert!(!cells.is_empty(), "no region in the map");

        let triangles = region_triangles(graph, |r| r.color).unrolled();
        let mut rest = &triangles[..];
        for region in cells {
            let outline: Vec<_> = region
                .corners
                .iter()
                .map(|&c| graph.corners[c].pos)
                .collect();
            let (own, others) = rest.split_at(3 * outline.len());
            assert_filled(own, region.site, &outline);
            assert!(own.iter().all(|v| v.color == region.color));
            rest = others;
        }
        assert!(rest.is_empty(), "{} extra vertices", rest.len());
    }

    /// Corners linked in a row by a river, with their position and flow.
    fn river(corners: &[(f32, f32, u32)]) -> MapGraph {
        let corners = corners.iter().enumerate().map(|(i, &(x, y, river_flow))| {
            let next = i + 1;
            Corner {
                pos: Vec2::new(x, y),
                downhill: (next < corners.len()).then_some(next),
                river_flow,
                ..Corner::default()
            }
        });
        MapGraph {
            regions: vec![],
            corners: corners.collect(),
            plates: vec![],
            volcanoes: vec![],
        }
    }

    /// Extent of a quad across and along a unit direction, relative to `origin`.
    fn extent(quad: &[VertexColor], origin: Vec2, direction: Vec2) -> [(f32, f32); 2] {
        [Vec2::new(-direction.y, direction.x), direction].map(|axis| {
            let offsets = quad.iter().map(|v| (position(v) - origin).dot(&axis));
            offsets.fold((f32::MAX, f32::MIN), |(min, max), o| {
                (min.min(o), max.max(o))
            })
        })
    }

    #[test]
    fn river_width_grows_with_the_flow() {
        // A slanted river, twice as long as wide: 5 units per step.
        let graph = river(&[(1., 2., 1), (4., 6., 2), (7., 10., 9), (10., 14., 9)]);
        let direction = Vec2::new(0.6, 0.8);
        let vertices = river_triangles(&graph, 1.);
        assert_eq!(vertices.len(), 3 * 6, "one quad per step");
        let mut widths = vec![];
        for (quad, corner) in vertices.chunks(6).zip(&graph.corners) {
            let [(left, right), (start, end)] = extent(quad, corner.pos, direction);
            assert!((left + right).abs() < 1e-4, "off the edge: {left}, {right}");
            assert!(start <= 0. && end >= 5., "too short: {start} to {end}");
            let areas = quad
                .chunks(3)
                .map(|t| area(&[position(&t[0]), position(&t[1]), position(&t[2])]));
            let areas: Vec<_> = areas.collect();
            assert!(areas.iter().all(|&a| a > 0.), "clockwise triangle, culled");
            let expected = (right - left) * (end - start);
            assert!((areas.iter().sum::<f32>() - expected).abs() < 1e-3);
            widths.push(right - left);
        }
        assert!(widths[0] > 0.);
        assert!(widths.is_sorted_by(|a, b| a < b), "{widths:?}");
        // The width follows the square root of the flow: 9 rivers are 3 times wider than one.
        assert!((widths[2] / widths[0] - 3.).abs() < 1e-3, "{widths:?}");
    }

    #[test]
    fn a_river_is_never_wider_than_a_cell() {
        let width = |flow, cell_side| {
            let quad = river_triangles(&river(&[(0., 0., flow), (1., 0., flow)]), cell_side);
            let [(left, right), _] = extent(&quad, Vec2::zeros(), Vec2::new(1., 0.));
            right - left
        };
        assert!((width(50, 1. / 3.) - 1. / 3.).abs() < 1e-6);
        // A narrower river keeps its width at every size.
        assert_eq!(width(1, 1. / 3.), width(1, 1.));
        assert!(width(50, 1.) > 0.8, "{}", width(50, 1.));
    }

    #[test]
    fn river_width_is_null_without_flow() {
        assert!(river_triangles(&river(&[(0., 0., 0), (1., 0., 0)]), 1.).is_empty());
        // Two corners at the same place leave nothing to draw, not a NaN.
        let vertices = river_triangles(&river(&[(0., 0., 1), (0., 0., 1), (1., 0., 1)]), 1.);
        assert_eq!(vertices.len(), 6);
        assert!(vertices
            .iter()
            .all(|v| position(v).iter().all(|x| x.is_finite())));
    }

    #[test]
    fn rivers_cover_the_outlines() {
        let graph = river(&[(0., 0., 1), (1., 0., 1)]);
        let outline = region_outlines(&square_and_ghost()).vertices[0].position[2];
        assert!(river_triangles(&graph, 1.)
            .iter()
            .all(|v| v.position[2] > outline));
    }

    #[test]
    fn boundaries_follow_the_edges_between_plates() {
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        let map = new_map(boundary, MapSettings::default());
        let graph = map.graph();
        // Ends of the edges shared by two cells of the map, on different plates.
        let mut expected = vec![];
        for corner in 0..graph.corners.len() {
            for &next in graph.corners[corner]
                .adjacent
                .iter()
                .filter(|&&d| d > corner)
            {
                let touches = graph.corners[corner].touches.iter();
                let sides = touches.filter(|i| graph.corners[next].touches.contains(i));
                let sides: Vec<_> = sides.map(|&i| &graph.regions[i]).collect();
                if sides[0].plate != sides[1].plate && sides.iter().all(|r| r.in_map) {
                    expected.push((graph.corners[corner].pos + graph.corners[next].pos) / 2.);
                }
            }
        }
        assert!(expected.len() > 200, "{} edges", expected.len());

        let vertices = plate_boundaries(graph);
        assert_eq!(vertices.len(), 6 * expected.len(), "one quad per edge");
        let quads: Vec<Vec<_>> = vertices
            .chunks(6)
            .map(|quad| quad.iter().map(position).collect())
            .collect();
        for edge in expected {
            let middle = |quad: &Vec<Vec2>| quad.iter().sum::<Vec2>() / 6.;
            let near = quads
                .iter()
                .filter(|quad| (middle(quad) - edge).norm() < 1e-3);
            assert!(near.count() >= 1, "no boundary at {edge:?}");
        }
        // Thick enough to stand out from the outlines, never hiding a cell.
        for width in quads.iter().map(|quad| (quad[1] - quad[2]).norm()) {
            assert!((0.2..0.6).contains(&width), "{width} units wide");
        }
        for triangle in vertices.chunks(3) {
            let points: Vec<_> = triangle.iter().map(position).collect();
            assert!(area(&points) >= 0., "clockwise triangle, culled");
        }
        // Over the outlines, under the arrows.
        let outline = region_outlines(graph).vertices[0].position[2];
        let arrow = plate_arrows(graph)[0].position[2];
        let between = |v: &VertexColor| outline < v.position[2] && v.position[2] < arrow;
        assert!(vertices.iter().all(between));
    }

    #[test]
    fn strips_show_the_kind_of_both_sides_of_the_boundaries() {
        for size in [64, 192] {
            let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
            let settings = MapSettings {
                size,
                ..MapSettings::default()
            };
            let map = new_map(boundary, settings);
            let graph = map.graph();
            // Both sides of the edges between two plates: ends, then cell of this side.
            let mut sides = vec![];
            for region in graph.regions.iter().filter(|r| r.in_map) {
                let neighbors = region.neighbors.iter().cycle().skip(1);
                for (ends, &neighbor) in edges(graph, region).zip(neighbors) {
                    let other = &graph.regions[neighbor];
                    if other.in_map && other.plate != region.plate {
                        sides.push((ends, region));
                    }
                }
            }
            let strips = boundary_strips(graph);
            assert_eq!(strips.len(), 6 * sides.len(), "size {size}");
            let mut quads: HashMap<_, Vec<_>> = HashMap::new();
            for quad in strips.chunks(6) {
                for vertex in quad {
                    let key = vertex.position.map(f32::to_bits);
                    quads.entry([key[0], key[1]]).or_default().push(quad);
                }
            }
            let (mut drawn, mut length) = (0., 0.);
            for (ends, region) in sides {
                let kind = region.boundary.unwrap().kind;
                let from = [ends[0].x.to_bits(), ends[0].y.to_bits()];
                let mut near = quads.get(&from).into_iter().flatten().filter(|quad| {
                    let holds = |end: &Vec2| quad.iter().any(|v| position(v) == *end);
                    // Counterclockwise edges: the cell is on their left.
                    let along = ends[1] - ends[0];
                    let depths = quad.iter().map(|v| along.perp(&(position(v) - ends[0])));
                    let inside = depths.sum::<f32>() >= 0.;
                    inside && ends.iter().all(holds) && quad[0].color == boundary_color(kind)
                });
                let quad = near.next();
                let quad = quad.unwrap_or_else(|| panic!("no {kind:?} at {ends:?}"));
                for triangle in quad.chunks(3) {
                    let area = area(&[0, 1, 2].map(|i| position(&triangle[i])));
                    assert!(area >= 0., "clockwise triangle, culled");
                    drawn += area;
                }
                length += (ends[1] - ends[0]).norm();
            }
            // As wide at every size.
            let width = drawn / length;
            assert!((0.3..0.8).contains(&width), "size {size}: {width} wide");
            // Over the outlines, under the black line between the plates.
            let outline = region_outlines(graph).vertices[0].position[2];
            let line = plate_boundaries(graph)[0].position[2];
            let between = |v: &VertexColor| outline < v.position[2] && v.position[2] < line;
            assert!(strips.iter().all(between));
        }
    }

    #[test]
    fn the_plates_show_the_volcanoes() {
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        let mut hidden = 0;
        for (seed, size, volcano_share, hotspot_count) in [
            (12345, 64, 1., 0),
            (12345, 128, 1., 0),
            (4000, 128, 1., 0),
            (4000, 128, 0., 3),
        ] {
            let settings = MapSettings {
                seed,
                size,
                relief: ReliefSource::Tectonic,
                erosion: 1.,
                volcano_share,
                hotspot_count,
                ..MapSettings::default()
            };
            let map = new_map(boundary.clone(), settings);
            let graph = map.graph();
            let volcanoes = graph.volcanoes.iter();
            let (sunk, shown): (Vec<&Volcano>, Vec<&Volcano>) =
                volcanoes.partition(|v| graph.regions[v.region].water);
            hidden += sunk.len();
            for active in [true, false] {
                let count = shown.iter().filter(|v| v.active == active).count();
                assert!(count > 2, "size {size}: {count} volcanoes, {active}");
            }
            let relief = relief_mesh(&map, View::Plates).layers;
            for (layers, display) in [(&view_layers(&map, View::Plates), "2D"), (&relief, "3D")] {
                // The last triangle drawn over a place is the one that shows.
                let color_at = |place: Vec2| {
                    let triangles = layers.chunks(3).filter(|triangle| {
                        let points: Vec<_> = triangle.iter().map(position).collect();
                        (0..3).all(|i| {
                            let along = points[(i + 1) % 3] - points[i];
                            // The site is the corner of several pieces.
                            along.perp(&(place - points[i])) >= -1e-5
                        })
                    });
                    let height = |t: &&[VertexColor]| {
                        if display == "2D" {
                            t[0].position[2]
                        } else {
                            0.
                        }
                    };
                    let top = triangles.max_by(|a, b| height(a).total_cmp(&height(b)));
                    top.map(|triangle| triangle[0].color)
                };
                let site = |v: &Volcano| graph.regions[v.region].site;
                for volcano in &shown {
                    let color = color_at(site(volcano));
                    let expected = Some(volcano_color(volcano.active));
                    assert_eq!(color, expected, "size {size}, {display}: {volcano:?}");
                }
                for volcano in &sunk {
                    let color = color_at(site(volcano));
                    let marks = [true, false].map(|active| Some(volcano_color(active)));
                    assert!(
                        !marks.contains(&color),
                        "size {size}, {display}: {volcano:?}"
                    );
                }
            }
            assert_ne!(volcano_color(true), volcano_color(false));
            for view in [View::Biomes, View::Elevation] {
                let marks = [true, false].map(volcano_color);
                let layers = view_layers(&map, view);
                assert!(layers.iter().all(|v| !marks.contains(&v.color)), "{view:?}");
            }
        }
        assert!(hidden > 0, "every volcano is out of the water");
    }

    #[test]
    fn the_craters_show_in_2d_and_in_3d() {
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        let settings = MapSettings {
            size: 128,
            relief: ReliefSource::Tectonic,
            volcano_share: 1.,
            ..MapSettings::default()
        };
        let map = new_map(boundary, settings);
        let regions = map.graph().regions.iter();
        let craters: Vec<_> = regions.filter(|r| r.biome == Biome::Lava).collect();
        assert!(craters.len() > 3, "{} craters", craters.len());
        let lava: [f32; 3] = Biome::Lava.color().into();
        for mesh in [
            MapMesh::flat(&map, View::Biomes),
            relief_mesh(&map, View::Biomes),
        ] {
            let ground = mesh.ground.unrolled();
            for crater in &craters {
                let center = ground.iter().filter(|v| position(v) == crater.site);
                // Flat: the light leaves its color.
                let gap = |v: &VertexColor| Vec3::from(v.color) - Vec3::from(lava);
                let same = center.filter(|v| gap(v).amax() < 0.01).count();
                assert_eq!(same, crater.corners.len(), "{:?}", crater.site);
            }
        }
    }

    #[test]
    fn arrows_show_where_the_plates_go() {
        let plate = |x, y, velocity| Plate {
            center: Vec2::new(x, y),
            velocity,
            rotation: 0.01,
            density: 0.,
        };
        let graph = MapGraph {
            plates: vec![
                plate(1., 2., Vec2::new(1., 0.)),
                plate(-5., 3., Vec2::new(-0.3, -0.4)),
                plate(0., 0., Vec2::zeros()),
            ],
            ..MapGraph::default()
        };
        let arrows = plate_arrows(&graph);
        assert_eq!(arrows.len(), 2 * 3, "a still plate has no arrow");
        let mut lengths = vec![];
        for (arrow, plate) in arrows.chunks(3).zip(&graph.plates) {
            let points: Vec<_> = arrow.iter().map(position).collect();
            assert!(area(&points) > 0., "clockwise triangle, culled");
            // The tip is the only vertex ahead of the center, straight ahead.
            let tips = points.iter().map(|p| p - plate.center);
            let tips: Vec<_> = tips.filter(|p| p.dot(&plate.velocity) > 1e-4).collect();
            assert_eq!(tips.len(), 1);
            assert!(tips[0].perp(&plate.velocity).abs() < 1e-4);
            let near = |p: &Vec2| (p - plate.center).norm() <= tips[0].norm() + 1e-4;
            assert!(points.iter().all(near), "{points:?}");
            lengths.push(tips[0].norm());
        }
        assert!((lengths[0] / lengths[1] - 2.).abs() < 1e-3, "{lengths:?}");
        let outline = region_outlines(&square_and_ghost()).vertices[0].position[2];
        assert!(arrows.iter().all(|v| v.position[2] > outline));
    }
}
