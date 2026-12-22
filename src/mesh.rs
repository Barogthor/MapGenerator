//! Conversion of the map graph into vertices, independent of any window.

use math::color::PresetColors;
use math::glm::Vec2;
use math::graph::{MapGraph, Region};

use crate::VertexColor;

/// Fills every region of the map: a `Vec<VertexColor>` of counterclockwise
/// triangles, one per edge of the cell. Ghost regions are skipped.
pub fn region_triangles(graph: &MapGraph) -> Vec<VertexColor> {
    let mut vertices = vec![];
    for region in map_regions(graph) {
        for [from, to] in edges(graph, region) {
            for pos in [region.site, from, to] {
                vertices.push(VertexColor::new(pos.x, pos.y, 0.0, region.color));
            }
        }
    }
    vertices
}

/// Outlines every region of the map: a `Vec<VertexColor>` holding two vertices
/// per cell edge, as expected by a `LinesList`. Ghost regions are skipped.
pub fn region_outlines(graph: &MapGraph) -> Vec<VertexColor> {
    map_regions(graph)
        .flat_map(|region| edges(graph, region))
        .flatten()
        .map(|pos| VertexColor::new(pos.x, pos.y, 1.0, PresetColors::BLACK.into()))
        .collect()
}

/// Sites of the regions of the map, one `VertexColor` each. Ghost regions are skipped.
pub fn region_sites(graph: &MapGraph) -> Vec<VertexColor> {
    map_regions(graph)
        .map(|region| region.site)
        .map(|pos| VertexColor::new(pos.x, pos.y, 1.0, PresetColors::RED.into()))
        .collect()
}

fn map_regions(graph: &MapGraph) -> impl Iterator<Item = &Region> {
    graph.regions.iter().filter(|region| region.in_map)
}

/// Both ends of every edge of a region, counterclockwise.
fn edges<'a>(graph: &'a MapGraph, region: &'a Region) -> impl Iterator<Item = [Vec2; 2]> + 'a {
    let next = region.corners.iter().cycle().skip(1);
    let ends = region.corners.iter().zip(next);
    ends.map(|(&from, &to)| [graph.corners[from].pos, graph.corners[to].pos])
}

#[cfg(test)]
mod tests {
    use super::*;
    use math::graph::Corner;
    use math::map::{new_map, DistanceFn, ReshapingFn};
    use math::Boundary;

    const MAP_COLOR: [f32; 3] = [0.1, 0.2, 0.3];

    /// A square cell of area 4 in the map, next to a ghost triangle.
    fn square_and_ghost() -> MapGraph {
        let corner = |x, y| Corner {
            pos: Vec2::new(x, y),
            adjacent: vec![],
            touches: [0; 3],
        };
        let region = |x, y, in_map, corners| Region {
            site: Vec2::new(x, y),
            in_map,
            neighbors: vec![],
            corners,
            color: if in_map { MAP_COLOR } else { [1.; 3] },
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
        let mut triangles = region_triangles(&graph);
        triangles.retain(|v| v.color == MAP_COLOR);
        let outline: Vec<_> = graph.corners[..4].iter().map(|c| c.pos).collect();
        assert_filled(&triangles, graph.regions[1].site, &outline);
    }

    #[test]
    fn ghost_cells_are_never_drawn() {
        let graph = square_and_ghost();
        assert_eq!(region_triangles(&graph).len(), 3 * 4);
        assert_eq!(region_outlines(&graph).len(), 2 * 4);
        assert_eq!(region_sites(&graph).len(), 1);
        for vertex in region_triangles(&graph) {
            assert_eq!(vertex.color, MAP_COLOR);
        }
        for vertex in region_outlines(&graph) {
            assert_ne!(position(&vertex), graph.corners[4].pos);
        }
        let sites = region_sites(&graph);
        assert_eq!(position(&sites[0]), graph.regions[1].site);
    }

    #[test]
    fn outlines_list_both_ends_of_every_edge() {
        let graph = square_and_ghost();
        let outlines = region_outlines(&graph);
        let edges: Vec<_> = outlines.chunks(2).map(|e| [&e[0], &e[1]]).collect();
        let edges: Vec<_> = edges.iter().map(|e| e.map(position)).collect();
        let pos = |c: usize| graph.corners[c].pos;
        let expected = [[0, 1], [1, 2], [2, 3], [3, 0]].map(|e| e.map(pos));
        assert_eq!(edges, expected);
    }

    #[test]
    fn every_cell_of_a_real_map_is_filled() {
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        let map = new_map(boundary, 42, DistanceFn::Diagonal, ReshapingFn::Flat);
        let graph = map.graph();
        let cells: Vec<_> = graph.regions.iter().filter(|r| r.in_map).collect();
        assert!(!cells.is_empty(), "no region in the map");

        let triangles = region_triangles(graph);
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
}
