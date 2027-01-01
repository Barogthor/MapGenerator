//! Conversion of the map graph into vertices, independent of any window.

use std::collections::HashMap;
use std::f32::consts::TAU;

use math::biomes::FRESH_WATER_COLOR;
use math::color::PresetColors;
use math::glm::{Vec2, Vec3};
use math::graph::{MapGraph, Region};
use math::map::{Map, MapShape};
use math::wind::PlanetWinds;
use math::Boundary;

use crate::edges::EdgeLines;
use crate::globe::{globe_colors, globe_mesh};
use crate::relief::{relief_colors, relief_mesh};
use crate::view::{boundary_color, volcano_color, Look, View};
use crate::{VertexBank, VertexColor, VertexSeason, VertexWind};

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

/// Length of the fastest arrow of a plate, in map units.
pub(crate) const ARROW_LENGTH: f32 = 6.;

/// Half the width of the base of an arrow, relative to its length.
pub(crate) const ARROW_HALF_WIDTH: f32 = 0.15;

/// Width of the lines between the plates, in map units.
pub(crate) const BOUNDARY_WIDTH: f32 = 0.3;

/// Width of a strip along them, in map units: the same at every size of the map.
pub(crate) const STRIP_WIDTH: f32 = 0.6;

/// Radius of the mark of a volcano, in map units, without and with its outline.
pub(crate) const MARK_RADIUS: f32 = 0.65;
pub(crate) const OUTLINED_MARK_RADIUS: f32 = 0.95;

/// Number of sides of the disc of a mark.
pub(crate) const MARK_SIDES: u16 = 12;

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

/// The ground around the arrows of the wind of a planet: the shader draws them on it, whichever
/// way they point.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WindMesh {
    /// What the arrows show at each date, see `PlanetWinds::shown`.
    pub winds: PlanetWinds,
    /// Direction of each arrow from the center of the planet, as a unit vector.
    pub places: Vec<Vec3>,
    /// Vertices of the ground around the places, and three indices per triangle: those around a
    /// place are not shared with another one.
    pub vertices: Vec<VertexWind>,
    pub indices: Vec<u32>,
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
    /// Arrows of the wind over a planet, the same in every `View`: none on a flat map, nor
    /// without any wind. In a box, as the worker sends a mesh next to much smaller things.
    pub winds: Box<WindMesh>,
    /// What each vertex of the ground of a planet follows over the year, the same in every
    /// `View`: none on a flat map.
    pub seasons: Vec<VertexSeason>,
    /// What each vertex of the rivers of a planet follows over the year: those of the first
    /// `layers`, in every `View` that shows them. None on a flat map.
    pub rivers: Vec<VertexSeason>,
    /// How the width of these rivers changes, in the same order.
    pub banks: Vec<VertexBank>,
}

/// What a `View` alone changes in a `MapMesh`: the map and the display stay the same.
pub struct MapColors {
    /// Vertices of `MapMesh::ground`, whose indices do not change.
    pub ground: Vec<VertexColor>,
    /// Replaces `MapMesh::layers`.
    pub layers: Vec<VertexColor>,
}

impl MapColors {
    /// Builds what the view of a `Look` changes in the `MapMesh` of a `Map`.
    pub fn new(map: &Map, look: Look) -> Self {
        if map.settings().shape == MapShape::Planet {
            return globe_colors(map, look);
        }
        let view = look.view;
        if look.in_relief {
            return relief_colors(map, view);
        }
        let edges = EdgeLines::new(map);
        let ground = region_triangles(&edges, |region| view.color(region, map.settings()));
        Self {
            ground: ground.vertices,
            layers: view_layers(&edges, map, view),
        }
    }
}

impl MapMesh {
    /// Builds what is drawn for a `Map` with a given `Look`.
    pub fn new(map: &Map, look: Look) -> Self {
        if map.settings().shape == MapShape::Planet {
            return globe_mesh(map, look);
        }
        let view = look.view;
        if look.in_relief {
            relief_mesh(map, view)
        } else {
            Self::flat(map, view)
        }
    }

    /// Builds what is drawn for a `Map` seen from above, in a given `View`.
    pub fn flat(map: &Map, view: View) -> Self {
        let edges = EdgeLines::new(map);
        Self {
            ground: region_triangles(&edges, |region| view.color(region, map.settings())),
            layers: view_layers(&edges, map, view),
            sites: region_sites(map.graph()),
            outlines: map_outlines(&edges, map),
            winds: Box::default(),
            seasons: vec![],
            rivers: vec![],
            banks: vec![],
        }
    }
}

/// Outlines of a `Map` seen from above, as an `IndexedMesh` of lines: the
/// `FRAME_VERTICES` of its frame, then the `region_outlines` along its `EdgeLines`.
pub fn map_outlines(edges: &EdgeLines, map: &Map) -> IndexedMesh {
    let mut outlines = map_frame(map.get_boundary());
    let cells = region_outlines(edges);
    outlines.vertices.extend(cells.vertices);
    let indices = cells.indices.iter();
    outlines
        .indices
        .extend(indices.map(|index| index + FRAME_VERTICES as u32));
    outlines
}

/// Triangles of what runs over the regions of a `Map` in a `View`, as a
/// `Vec<VertexColor>`: the boundaries, movements and volcanoes of the plates, or the
/// rivers. Only the rivers follow the `EdgeLines`: the plates are an information over the
/// map, along straight edges.
pub fn view_layers(edges: &EdgeLines, map: &Map, view: View) -> Vec<VertexColor> {
    match view {
        View::Plates => [
            boundary_strips(map.graph()),
            plate_boundaries(map.graph()),
            plate_arrows(map.graph()),
            volcano_marks(map.graph()),
        ]
        .concat(),
        View::Biomes | View::Elevation | View::Temperature => {
            river_triangles(edges, map.cell_side())
        }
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
/// per segment of the `EdgeLines` around the cell, in the color given by `color`. Ghost
/// regions are skipped.
pub fn region_triangles(edges: &EdgeLines, color: impl Fn(&Region) -> [f32; 3]) -> IndexedMesh {
    let mut ground = FanMesh::new(edges.graph(), edges.segments());
    for region in map_regions(edges.graph()) {
        let color = color(region);
        let points = [region.site.xy()].into_iter().chain(edges.outline(region));
        ground.push(points.map(|pos| VertexColor::new(pos.x, pos.y, 0.0, color)));
    }
    ground.finish()
}

/// Triangles filling the regions of a map, each one as a fan around its site: the
/// vertices of a region are its site, then the points around it, shared by its triangles.
pub(crate) struct FanMesh(IndexedMesh);

impl FanMesh {
    /// An empty mesh, with the room the regions of a `MapGraph` take when each of their
    /// edges is broken into `segments: usize`.
    pub(crate) fn new(graph: &MapGraph, segments: usize) -> Self {
        let corners: usize = map_regions(graph).map(|region| region.corners.len()).sum();
        let points = segments * corners;
        Self(IndexedMesh {
            vertices: Vec::with_capacity(map_regions(graph).count() + points),
            indices: Vec::with_capacity(3 * points),
        })
    }

    /// Returns the triangles of the regions added so far, as an `IndexedMesh`.
    pub(crate) fn finish(self) -> IndexedMesh {
        self.0
    }

    /// Adds a region: its site, then the points around it counterclockwise. One triangle
    /// is drawn from the site to every two points in a row.
    pub(crate) fn push(&mut self, region: impl Iterator<Item = VertexColor>) {
        let IndexedMesh { vertices, indices } = &mut self.0;
        let site = vertices.len() as u32;
        // Much faster than `extend` on the nested iterators of the outlines.
        region.for_each(|vertex| vertices.push(vertex));
        let points = vertices.len() as u32 - site - 1;
        for point in 0..points {
            indices.extend([site, site + 1 + point, site + 1 + (point + 1) % points]);
        }
    }
}

/// Outlines every region of the map along its `EdgeLines`: an `IndexedMesh` of one line
/// per segment, each edge once. Its vertices are the corners of the graph, then the points
/// between them. Ghost regions are skipped.
pub fn region_outlines(edges: &EdgeLines) -> IndexedMesh {
    let graph = edges.graph();
    let vertex = |pos: Vec2| VertexColor::new(pos.x, pos.y, 1.0, PresetColors::BLACK.into());
    // A cell has six edges on average, each one shared with another cell.
    let count = 3 * map_regions(graph).count();
    let between = edges.segments() - 1;
    let mut vertices = Vec::with_capacity(graph.corners.len() + between * count);
    vertices.extend(graph.corners.iter().map(|corner| vertex(corner.pos.xy())));
    let mut indices = Vec::with_capacity(2 * edges.segments() * count);
    for ends in outlined_edges(graph) {
        let mut from = ends[0] as u32;
        for point in edges.between(ends) {
            let to = vertices.len() as u32;
            vertices.push(vertex(point));
            indices.extend([from, to]);
            from = to;
        }
        indices.extend([from, ends[1] as u32]);
    }
    IndexedMesh { vertices, indices }
}

/// Ids of the corners at both ends of every edge of the cells of the map, each edge once:
/// in the order of `region_outlines`.
pub(crate) fn outlined_edges(graph: &MapGraph) -> impl Iterator<Item = [usize; 2]> + '_ {
    let regions = graph.regions.iter().enumerate().filter(|(_, r)| r.in_map);
    regions.flat_map(move |(id, region)| {
        // The first edge is shared with the second neighbor, see `Region::corners`.
        let neighbors = region.neighbors.iter().cycle().skip(1);
        let edges = edge_corners(region).zip(neighbors);
        // An edge between two cells of the map is drawn by the first one only.
        let first = edges.filter(move |(_, &other)| id < other || !graph.regions[other].in_map);
        first.map(|(ends, _)| ends)
    })
}

/// Sites of the regions of the map, one `VertexColor` each. Ghost regions are skipped.
pub fn region_sites(graph: &MapGraph) -> Vec<VertexColor> {
    map_regions(graph)
        .map(|region| region.site)
        .map(|pos| VertexColor::new(pos.x, pos.y, 1.0, PresetColors::RED.into()))
        .collect()
}

/// Draws the rivers: a `Vec<VertexColor>` of one thick line along the `EdgeLines` per
/// corner a river leaves. `cell_side: f32` is the side of a cell in map units.
pub fn river_triangles(edges: &EdgeLines, cell_side: f32) -> Vec<VertexColor> {
    let corners = edges.graph().corners.iter().enumerate();
    let mut vertices = vec![];
    for (id, corner) in corners.filter(|(_, corner)| corner.river_flow > 0) {
        let Some(next) = corner.downhill else {
            continue;
        };
        let line = edges.line([id, next]);
        let width = river_width(corner.river_flow, cell_side);
        vertices.extend(thick_line(line, width, OVERLAY_Z, FRESH_WATER_COLOR.into()));
    }
    vertices
}

/// Draws the movement of the plates: a `Vec<VertexColor>` of one counterclockwise
/// triangle per moving plate, from its center, whose length follows its speed.
pub fn plate_arrows(graph: &MapGraph) -> Vec<VertexColor> {
    let moving = graph.plates.iter().filter(|p| p.velocity != Vec3::zeros());
    let arrows = moving.flat_map(|plate| {
        let along = plate.velocity.xy() * ARROW_LENGTH;
        let side = Vec2::new(-along.y, along.x) * ARROW_HALF_WIDTH;
        [-side, along, side].map(|offset| plate.center.xy() + offset)
    });
    arrows
        .map(|pos| VertexColor::new(pos.x, pos.y, OVERLAY_Z, PresetColors::WHITE.into()))
        .collect()
}

/// Draws the boundaries between the plates: a `Vec<VertexColor>` of two
/// counterclockwise triangles per edge between two cells of different plates.
pub fn plate_boundaries(graph: &MapGraph) -> Vec<VertexColor> {
    let edges = graph.plate_edges().map(|edge| edge.corners);
    let lines = edges.flat_map(|corners| {
        let ends = corners.map(|id| graph.corners[id].pos.xy());
        thick_line(
            ends.into_iter(),
            BOUNDARY_WIDTH,
            BOUNDARY_Z,
            PresetColors::BLACK.into(),
        )
    });
    lines.collect()
}

/// Colors both sides of the boundaries between the plates: a `Vec<VertexColor>` of
/// two triangles per side of an edge, in the color of the `BoundaryKind` of its cell.
pub fn boundary_strips(graph: &MapGraph) -> Vec<VertexColor> {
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
        let [from, to] = ends.map(|id| graph.corners[id].pos.xy());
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
        let [from, to] = ends.map(|id| graph.corners[id].pos.xy());
        let [inner_from, inner_to] = ends.map(|id| {
            let normal = normals[&(region.plate, id)].try_normalize(f32::EPSILON);
            graph.corners[id].pos.xy() + STRIP_WIDTH * normal.unwrap_or_default()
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
    let volcanoes = graph.volcanoes.iter();
    let shown = volcanoes.map(|volcano| (volcano, &graph.regions[volcano.region]));
    let shown = shown.filter(|(_, region)| !region.water);
    let marks = shown.flat_map(|(volcano, region)| {
        let color = volcano_color(volcano.active);
        [
            disc(
                region.site.xy(),
                OUTLINED_MARK_RADIUS,
                OUTLINE_Z,
                PresetColors::WHITE.into(),
            ),
            disc(region.site.xy(), MARK_RADIUS, MARK_Z, color),
        ]
    });
    marks.flatten().collect()
}

/// Fills a disc, as a `Vec<VertexColor>` of counterclockwise triangles around its center.
fn disc(center: Vec2, radius: f32, z: f32, color: [f32; 3]) -> Vec<VertexColor> {
    let rim = |i: u16| {
        let (sin, cos) = (TAU * f32::from(i) / f32::from(MARK_SIDES)).sin_cos();
        center + radius * Vec2::new(cos, sin)
    };
    let triangles = (0..MARK_SIDES).flat_map(|i| [center, rim(i), rim((i + 1) % MARK_SIDES)]);
    triangles
        .map(|pos| VertexColor::new(pos.x, pos.y, z, color))
        .collect()
}

/// Draws a broken line through the points of `line`, as OpenGL does not guarantee thick
/// lines: a `Vec<VertexColor>` of two counterclockwise triangles per segment, and one more
/// where two of them meet. The points at the same place as the one before are skipped.
fn thick_line(
    line: impl Iterator<Item = Vec2> + Clone,
    width: f32,
    z: f32,
    color: [f32; 3],
) -> Vec<VertexColor> {
    // Both ends of the segments, and half the width along them.
    let segments = line.clone().zip(line.skip(1)).filter_map(|(from, to)| {
        let direction = (to - from).try_normalize(f32::EPSILON)?;
        Some((from, to, direction * width / 2.))
    });
    let mut segments: Vec<_> = segments.collect();
    let side = |along: Vec2| Vec2::new(-along.y, along.x);
    // The outer side of a turn is open between two segments.
    let turns = segments.windows(2).flat_map(|pair| {
        let [(_, at, before), (_, _, after)] = [pair[0], pair[1]];
        if before.perp(&after) > 0. {
            [at, at - side(before), at - side(after)]
        } else {
            [at, at + side(after), at + side(before)]
        }
    });
    let turns: Vec<_> = turns.collect();
    // Overlapping the next line fills the gap where they turn.
    if let Some((from, _, along)) = segments.first_mut() {
        *from -= *along;
    }
    if let Some((_, to, along)) = segments.last_mut() {
        *to += *along;
    }
    let quads = segments.into_iter().flat_map(|(from, to, along)| {
        let side = side(along);
        let [a, b, c, d] = [from - side, to - side, to + side, from + side];
        [a, b, c, a, c, d]
    });
    quads
        .chain(turns)
        .map(|pos| VertexColor::new(pos.x, pos.y, z, color))
        .collect()
}

/// Width of a river, in map units: its section grows like its flow, until it
/// fills a cell.
pub(crate) fn river_width(flow: u32, cell_side: f32) -> f32 {
    (0.12 * (flow as f32).sqrt()).min(cell_side)
}

pub(crate) fn map_regions(graph: &MapGraph) -> impl Iterator<Item = &Region> {
    graph.regions.iter().filter(|region| region.in_map)
}

/// Positions of both ends of every edge of a region, counterclockwise.
#[cfg(test)]
fn edges<'a>(graph: &'a MapGraph, region: &'a Region) -> impl Iterator<Item = [Vec2; 2]> + 'a {
    edge_corners(region).map(|ends| ends.map(|corner| graph.corners[corner].pos.xy()))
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
    use math::glm::vec3;
    use math::graph::Corner;
    use math::map::{new_map, MapSettings, ReliefSource};
    use math::plates::Plate;
    use math::volcanoes::Volcano;
    use std::collections::HashSet;

    use crate::edges::tests::MAPS;

    const MAP_COLOR: [f32; 3] = [0.1, 0.2, 0.3];

    /// A square cell of area 4 in the map, next to a ghost triangle.
    fn square_and_ghost() -> MapGraph {
        let corner = |x, y| Corner {
            pos: vec3(x, y, 0.),
            ..Corner::default()
        };
        let region = |x, y, in_map, corners: Vec<usize>| Region {
            site: vec3(x, y, 0.),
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
            currents: vec![],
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
        let mut triangles = region_triangles(&EdgeLines::straight(&graph), |r| r.color).unrolled();
        triangles.retain(|v| v.color == MAP_COLOR);
        let outline: Vec<_> = graph.corners[..4].iter().map(|c| c.pos.xy()).collect();
        assert_filled(&triangles, graph.regions[1].site.xy(), &outline);
    }

    #[test]
    fn ghost_cells_are_never_drawn() {
        let graph = square_and_ghost();
        let ground = region_triangles(&EdgeLines::straight(&graph), |r| r.color);
        // The site and the corners of the square are shared by its triangles.
        assert_eq!((ground.vertices.len(), ground.indices.len()), (5, 3 * 4));
        assert_eq!(
            region_outlines(&EdgeLines::straight(&graph)).indices.len(),
            2 * 4
        );
        assert_eq!(region_sites(&graph).len(), 1);
        for vertex in ground.vertices {
            assert_eq!(vertex.color, MAP_COLOR);
        }
        for vertex in region_outlines(&EdgeLines::straight(&graph)).unrolled() {
            assert_ne!(position(&vertex), graph.corners[4].pos.xy());
        }
        let sites = region_sites(&graph);
        assert_eq!(position(&sites[0]), graph.regions[1].site.xy());
    }

    #[test]
    fn outlines_list_both_ends_of_every_edge() {
        let graph = square_and_ghost();
        let outlines = region_outlines(&EdgeLines::straight(&graph)).unrolled();
        let edges: Vec<_> = outlines.chunks(2).map(|e| [&e[0], &e[1]]).collect();
        let edges: Vec<_> = edges.iter().map(|e| e.map(position)).collect();
        let pos = |c: usize| graph.corners[c].pos.xy();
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

        let outlines = region_outlines(&EdgeLines::straight(graph));
        let lines = outlines.indices.chunks(2);
        let mut drawn: Vec<_> = lines
            .map(|l| [l[0].min(l[1]), l[0].max(l[1])].map(|i| i as usize))
            .collect();
        drawn.sort();
        assert_eq!(drawn, expected);
        // Each vertex is the corner of its index.
        assert_eq!(outlines.vertices.len(), graph.corners.len());
        for (vertex, corner) in outlines.vertices.iter().zip(&graph.corners) {
            assert_eq!(position(vertex), corner.pos.xy());
        }
        // The frame comes first, and moves the corners after it.
        let whole = map_outlines(&EdgeLines::straight(graph), &map);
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
            let shown = MapMesh::new(&map, Look::new(View::Biomes, in_relief));
            assert_eq!(
                shown.ground.vertices.iter().any(|v| v.position[2] > 0.5),
                in_relief
            );
            for view in View::ALL {
                let whole = MapMesh::new(&map, Look::new(view, in_relief));
                let colors = MapColors::new(&map, Look::new(view, in_relief));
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

        let triangles = region_triangles(&EdgeLines::straight(graph), |r| r.color).unrolled();
        let mut rest = &triangles[..];
        for region in cells {
            let outline: Vec<_> = region
                .corners
                .iter()
                .map(|&c| graph.corners[c].pos.xy())
                .collect();
            let (own, others) = rest.split_at(3 * outline.len());
            assert_filled(own, region.site.xy(), &outline);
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
                pos: vec3(x, y, 0.),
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
            currents: vec![],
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
        let vertices = river_triangles(&EdgeLines::straight(&graph), 1.);
        assert_eq!(vertices.len(), 3 * 6, "one quad per step");
        let mut widths = vec![];
        for (quad, corner) in vertices.chunks(6).zip(&graph.corners) {
            let [(left, right), (start, end)] = extent(quad, corner.pos.xy(), direction);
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
            let quad = river_triangles(
                &EdgeLines::straight(&river(&[(0., 0., flow), (1., 0., flow)])),
                cell_side,
            );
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
        assert!(river_triangles(
            &EdgeLines::straight(&river(&[(0., 0., 0), (1., 0., 0)])),
            1.
        )
        .is_empty());
        // Two corners at the same place leave nothing to draw, not a NaN.
        let vertices = river_triangles(
            &EdgeLines::straight(&river(&[(0., 0., 1), (0., 0., 1), (1., 0., 1)])),
            1.,
        );
        assert_eq!(vertices.len(), 6);
        assert!(vertices
            .iter()
            .all(|v| position(v).iter().all(|x| x.is_finite())));
    }

    #[test]
    fn rivers_cover_the_outlines() {
        let graph = river(&[(0., 0., 1), (1., 0., 1)]);
        let outline =
            region_outlines(&EdgeLines::straight(&square_and_ghost())).vertices[0].position[2];
        assert!(river_triangles(&EdgeLines::straight(&graph), 1.)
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
                    expected
                        .push((graph.corners[corner].pos.xy() + graph.corners[next].pos.xy()) / 2.);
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
        let outline = region_outlines(&EdgeLines::straight(graph)).vertices[0].position[2];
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
            let outline = region_outlines(&EdgeLines::straight(graph)).vertices[0].position[2];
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
            for (layers, display) in [
                (
                    &view_layers(&EdgeLines::new(&map), &map, View::Plates),
                    "2D",
                ),
                (&relief, "3D"),
            ] {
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
                let site = |v: &Volcano| graph.regions[v.region].site.xy();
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
                let layers = view_layers(&EdgeLines::new(&map), &map, view);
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
        let segments = EdgeLines::new(&map).segments();
        for in_relief in [false, true] {
            let mesh = MapMesh::new(&map, Look::new(View::Biomes, in_relief));
            let ground = mesh.ground.unrolled();
            for crater in &craters {
                let center = ground.iter().filter(|v| position(v) == crater.site.xy());
                // Flat: the light leaves its color.
                let gap = |v: &VertexColor| Vec3::from(v.color) - Vec3::from(lava);
                let same = center.filter(|v| gap(v).amax() < 0.01).count();
                assert_eq!(same, segments * crater.corners.len(), "{:?}", crater.site);
            }
        }
    }

    #[test]
    fn arrows_show_where_the_plates_go() {
        let plate = |x, y, velocity| Plate {
            center: vec3(x, y, 0.),
            velocity,
            rotation: 0.01,
            density: 0.,
            shape: MapShape::Flat,
        };
        let graph = MapGraph {
            plates: vec![
                plate(1., 2., vec3(1., 0., 0.)),
                plate(-5., 3., vec3(-0.3, -0.4, 0.)),
                plate(0., 0., Vec3::zeros()),
            ],
            ..MapGraph::default()
        };
        let arrows = plate_arrows(&graph);
        assert_eq!(arrows.len(), 2 * 3, "a still plate has no arrow");
        let mut lengths = vec![];
        for (arrow, plate) in arrows.chunks(3).zip(&graph.plates) {
            let (center, velocity) = (plate.center.xy(), plate.velocity.xy());
            let points: Vec<_> = arrow.iter().map(position).collect();
            assert!(area(&points) > 0., "clockwise triangle, culled");
            // The tip is the only vertex ahead of the center, straight ahead.
            let tips = points.iter().map(|p| p - center);
            let tips: Vec<_> = tips.filter(|p| p.dot(&velocity) > 1e-4).collect();
            assert_eq!(tips.len(), 1);
            assert!(tips[0].perp(&velocity).abs() < 1e-4);
            let near = |p: &Vec2| (p - center).norm() <= tips[0].norm() + 1e-4;
            assert!(points.iter().all(near), "{points:?}");
            lengths.push(tips[0].norm());
        }
        assert!((lengths[0] / lengths[1] - 2.).abs() < 1e-3, "{lengths:?}");
        let outline =
            region_outlines(&EdgeLines::straight(&square_and_ghost())).vertices[0].position[2];
        assert!(arrows.iter().all(|v| v.position[2] > outline));
    }

    /// Both ends of the pieces of edges around the cells of the map, as they are filled:
    /// counterclockwise, by region. Checks that they are those of the `EdgeLines`.
    fn filled_pieces(map: &Map) -> Vec<Vec<[Vec2; 2]>> {
        let triangles = MapMesh::flat(map, View::Biomes).ground.unrolled();
        let mut pieces = triangles.chunks(3).map(|t| [&t[1], &t[2]].map(position));
        let regions = map_regions(map.graph());
        let edges = EdgeLines::new(map);
        let cells = regions.map(|region| {
            let count = edges.segments() * region.corners.len();
            let filled: Vec<_> = pieces.by_ref().take(count).collect();
            let lines = edge_corners(region).flat_map(|ends| {
                let line: Vec<_> = edges.line(ends).collect();
                line.windows(2).map(|p| [p[0], p[1]]).collect::<Vec<_>>()
            });
            assert_eq!(filled, lines.collect::<Vec<_>>());
            filled
        });
        let cells = cells.collect();
        assert!(pieces.next().is_none(), "more pieces than the edges have");
        cells
    }

    fn bits(point: Vec2) -> [u32; 2] {
        [point.x, point.y].map(f32::to_bits)
    }

    /// Checks that something is drawn along broken lines on a `Map`.
    fn assert_broken(map: &Map, pieces: &[Vec<[Vec2; 2]>]) {
        let size = map.settings().size;
        let corners: HashSet<_> = map
            .graph()
            .corners
            .iter()
            .map(|c| bits(c.pos.xy()))
            .collect();
        let starts = pieces.iter().flatten().map(|[from, _]| bits(*from));
        let added = starts.filter(|from| !corners.contains(from)).count();
        assert!(
            added > 10_000,
            "size {size}: {added} points between corners"
        );
    }

    #[test]
    fn noisy_cells_neither_overlap_nor_leave_holes() {
        for map in MAPS.iter() {
            let graph = map.graph();
            let name = format!("seed {}, size {}", map.settings().seed, map.settings().size);
            let cells = filled_pieces(map);
            assert_broken(map, &cells);

            // No triangle is turned over: a cell never folds over itself.
            let slack = 1e-6 * f64::from(map.cell_side()).powi(2);
            for (region, pieces) in map_regions(graph).zip(&cells) {
                for piece in pieces {
                    let [from, to] = piece.map(|end| {
                        let offset = |axis| f64::from(end[axis]) - f64::from(region.site[axis]);
                        [offset(0), offset(1)]
                    });
                    let area = (from[0] * to[1] - from[1] * to[0]) / 2.;
                    assert!(area >= -slack, "{name}: {area} at {piece:?}");
                }
                // The outline is closed.
                let next = pieces.iter().cycle().skip(1);
                assert!(pieces
                    .iter()
                    .zip(next)
                    .all(|(piece, next)| piece[1] == next[0]));
            }

            // Every piece has the cell of the other side against it, the way around: there is
            // nothing between them. Only the rim of the map has no other side.
            let mut sides: HashMap<_, i32> = HashMap::new();
            for [from, to] in cells.iter().flatten().map(|piece| piece.map(bits)) {
                *sides.entry([from, to]).or_default() += 1;
                *sides.entry([to, from]).or_default() -= 1;
            }
            let alone = sides.values().filter(|&&count| count > 0).sum::<i32>() as usize;
            let rim = map_regions(graph).flat_map(|region| &region.neighbors);
            let rim = rim.filter(|&&neighbor| !graph.regions[neighbor].in_map);
            let expected = EdgeLines::new(map).segments() * rim.count();
            assert_eq!(alone, expected, "{name}");
        }
    }

    /// Triangles by the squares of one map unit they reach.
    struct Painting<'a>(HashMap<[i32; 2], Vec<&'a [VertexColor]>>);

    impl<'a> Painting<'a> {
        fn new(triangles: &'a [VertexColor]) -> Self {
            let mut squares: HashMap<_, Vec<_>> = HashMap::new();
            for triangle in triangles.chunks(3) {
                let points = [0, 1, 2].map(|i| position(&triangle[i]));
                assert!(area(&points) >= -1e-4, "clockwise triangle, culled");
                let low = points[0].inf(&points[1]).inf(&points[2]);
                let high = points[0].sup(&points[1]).sup(&points[2]);
                let reach = |axis: usize| low[axis].floor() as i32..=high[axis].floor() as i32;
                for square in reach(0).flat_map(|x| reach(1).map(move |y| [x, y])) {
                    squares.entry(square).or_default().push(triangle);
                }
            }
            Self(squares)
        }

        /// Color seen at a place: the first one drawn, all being at the same height.
        fn color_at(&self, place: Vec2) -> Option<[f32; 3]> {
            let square = [place.x.floor() as i32, place.y.floor() as i32];
            let mut triangles = self.0.get(&square)?.iter();
            let seen = triangles.find(|triangle| {
                let points = [0, 1, 2].map(|i| position(&triangle[i]));
                (0..3).all(|i| {
                    let along = points[(i + 1) % 3] - points[i];
                    along.perp(&(place - points[i])) >= -1e-5
                })
            });
            seen.map(|triangle| triangle[0].color)
        }
    }

    /// Checks that a thick line runs right along pieces of edges: it covers them, half
    /// its width on both sides.
    fn assert_runs_along(
        painting: &Painting,
        line: &[Vec2],
        width: f32,
        color: [f32; 3],
        what: &str,
    ) {
        let side = |from: Vec2, to: Vec2| {
            let along = to - from;
            Vec2::new(-along.y, along.x).try_normalize(1e-4)
        };
        let check = |place: Vec2| {
            assert_eq!(painting.color_at(place), Some(color), "{what} at {place:?}");
        };
        for piece in line.windows(2) {
            let Some(side) = side(piece[0], piece[1]) else {
                continue;
            };
            let middle = (piece[0] + piece[1]) / 2.;
            for place in [
                piece[0],
                middle,
                piece[1],
                middle + side * 0.49 * width,
                middle - side * 0.49 * width,
            ] {
                check(place);
            }
        }
        // Where two pieces meet, on both sides of the turn.
        for turn in line.windows(3) {
            let sides = [side(turn[0], turn[1]), side(turn[1], turn[2])];
            if let [Some(before), Some(after)] = sides {
                let across = (before + after) / 2.;
                check(turn[1] + across * 0.49 * width);
                check(turn[1] - across * 0.49 * width);
            }
        }
    }

    /// Distance from a point to a line.
    fn distance(point: Vec2, line: &[Vec2]) -> f32 {
        let distances = line.windows(2).map(|piece| {
            let along = piece[1] - piece[0];
            let ratio = (point - piece[0]).dot(&along) / along.norm_squared().max(1e-12);
            (piece[0] + along * ratio.clamp(0., 1.) - point).norm()
        });
        distances.fold(f32::MAX, f32::min)
    }

    #[test]
    fn what_runs_along_the_cells_follows_their_edges() {
        std::thread::scope(|scope| {
            for map in MAPS.iter() {
                scope.spawn(move || assert_follows_the_edges(map));
            }
        });
    }

    fn assert_follows_the_edges(map: &Map) {
        let graph = map.graph();
        let edges = EdgeLines::new(map);
        let name = format!("seed {}, size {}", map.settings().seed, map.settings().size);
        let cells = filled_pieces(map);
        assert_broken(map, &cells);

        // Outlines: every piece around the cells, once.
        let either_way = |piece: [Vec2; 2]| {
            let mut ends = piece.map(bits);
            ends.sort();
            ends
        };
        let expected: HashSet<_> = cells.iter().flatten().copied().map(either_way).collect();
        let outlines = MapMesh::flat(map, View::Biomes).outlines.unrolled();
        let lines = outlines[2 * FRAME_VERTICES..].chunks(2);
        let outlined: Vec<_> = lines
            .map(|line| either_way([0, 1].map(|i| position(&line[i]))))
            .collect();
        // The edges on the rim of the map have a single cell.
        let rim = map_regions(graph).flat_map(|region| &region.neighbors);
        let rim = rim.filter(|&&neighbor| !graph.regions[neighbor].in_map);
        let sides = map_regions(graph).flat_map(edge_corners).count();
        let count = edges.segments() * (sides + rim.count()) / 2;
        assert_eq!(outlined.len(), count, "{name}");
        assert!(
            outlined.into_iter().collect::<HashSet<_>>() == expected,
            "{name}"
        );

        let drawn = |view, z| {
            let mut layers = MapMesh::flat(map, view).layers;
            layers.retain(|vertex| vertex.position[2] == z);
            layers
        };

        // Rivers along the pieces of their edges, boundaries along the straight ones.
        let rivers = graph.corners.iter().enumerate();
        let rivers = rivers.filter(|(_, corner)| corner.river_flow > 0);
        let rivers = rivers.filter_map(|(id, corner)| {
            let width = river_width(corner.river_flow, map.cell_side());
            Some(([id, corner.downhill?], width))
        });
        let boundaries = graph.plate_edges().map(|edge| (edge.corners, 0.3));
        // The rivers are part of the land, the plates only an information over it.
        let straight = EdgeLines::straight(graph);
        let layers: [(&str, EdgeLines, Vec<_>, Vec<_>, [f32; 3]); 2] = [
            (
                "river",
                edges,
                rivers.collect(),
                drawn(View::Biomes, OVERLAY_Z),
                FRESH_WATER_COLOR.into(),
            ),
            (
                "boundary",
                straight,
                boundaries.collect(),
                drawn(View::Plates, BOUNDARY_Z),
                PresetColors::BLACK.into(),
            ),
        ];
        for (what, edges, drawn_edges, triangles, color) in layers {
            assert!(
                drawn_edges.len() > 20,
                "{name}: {} {what}",
                drawn_edges.len()
            );
            let painting = Painting::new(&triangles);
            let lines = drawn_edges.iter().map(|&(ends, width)| {
                let line: Vec<_> = edges.line(ends).collect();
                assert_runs_along(&painting, &line, width, color, &format!("{name}, {what}"));
                (line, width)
            });
            let lines: Vec<_> = lines.collect();
            // Nothing is drawn further than the corner of the square end of a line.
            for vertex in &triangles {
                let near = lines
                    .iter()
                    .any(|(line, width)| distance(position(vertex), line) <= width * 0.708 + 1e-4);
                assert!(near, "{name}: {what} away at {:?}", vertex.position);
            }
        }

        // Strips: each side of the straight edges has the color of its cell, without any hole.
        let strips = drawn(View::Plates, STRIP_Z);
        let painting = Painting::new(&strips);
        let (mut count, mut other, mut hidden) = (0, 0, vec![]);
        for edge in graph.plate_edges() {
            // They hide the irregular line between the cells of both plates.
            let line: Vec<_> = edges.line(edge.corners).collect();
            let middles = line.windows(2).map(|piece| (piece[0] + piece[1]) / 2.);
            for point in line.iter().copied().chain(middles) {
                hidden.push(painting.color_at(point).is_some());
            }
            let line: Vec<_> = straight.line(edge.corners).collect();
            for piece in line.windows(2) {
                let along = piece[1] - piece[0];
                let Some(left) = Vec2::new(-along.y, along.x).try_normalize(1e-3) else {
                    continue;
                };
                for ratio in [0.05, 0.5, 0.95] {
                    let place = piece[0] + along * ratio;
                    for (region, side) in edge.regions.into_iter().zip([left, -left]) {
                        let kind = graph.regions[region].boundary.unwrap().kind;
                        let color = painting.color_at(place + side * 0.02 * along.norm());
                        assert!(color.is_some(), "{name}: hole in a strip at {place:?}");
                        count += 1;
                        other += (color != Some(boundary_color(kind))) as usize;
                    }
                }
            }
        }
        // As wide as along straight edges, over the length of both sides.
        let drawn = strips
            .chunks(3)
            .map(|t| area(&[0, 1, 2].map(|i| position(&t[i]))));
        let lengths = graph.plate_edges().map(|edge| {
            let [from, to] = edge.corners.map(|corner| graph.corners[corner].pos.xy());
            2. * (to - from).norm()
        });
        let width = drawn.sum::<f32>() / lengths.sum::<f32>();
        assert!((0.3..0.8).contains(&width), "{name}: {width} wide");
        let shown = hidden.iter().filter(|hidden| !**hidden).count();
        assert_eq!(shown, 0, "{name}: {shown} of {} points shown", hidden.len());
        assert!(count > 1000, "{name}: {count} strips");
        assert!(
            other as f32 <= 0.02 * count as f32,
            "{name}: {other} of {count} strips in the color of another cell"
        );
    }
}
