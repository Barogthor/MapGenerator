//! Dual graph of the map: Voronoi regions, their corners, and both adjacencies.

use nalgebra_glm::{vec3, DVec3, Vec3};

use spade::handles::{FaceHandle, InnerTag};
use spade::Triangulation;

use crate::biomes::Biome;
use crate::boundaries::PlateBoundary;
use crate::climate::sun_of;
use crate::currents::Current;
use crate::delaunay::{
    DirectedEdgeType, FaceType, NormalTriangulation, UndirectedEdgeType, VertexType,
};
use crate::map::MapShape;
use crate::plates::Plate;
use crate::sphere::{circumcenter, Triangle};
use crate::volcanoes::Volcano;
use crate::Boundary;

/// A Voronoi cell.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Region {
    /// Position in space: a flat map lies in the plane of null height.
    pub site: Vec3,
    /// `false` for the ghost cells surrounding the map, which are never drawn. A planet
    /// has none.
    pub in_map: bool,
    /// Ids of the regions sharing an edge with this one.
    pub neighbors: Vec<usize>,
    /// Ids of the corners, counterclockwise around the site. They form a closed
    /// outline when `in_map`; cells on the outer rim of the ghosts are open.
    /// The edge from `corners[i]` to the next corner is shared with
    /// `neighbors[i + 1]` (wrapping), not `neighbors[i]`.
    pub corners: Vec<usize>,
    /// Id of its tectonic plate, in `MapGraph::plates`.
    pub plate: usize,
    /// `true` for the thick crust of the continents, `false` for that of the oceans.
    /// Carried by the cell: a plate may hold both.
    pub continental: bool,
    /// What happens where it meets another plate. `None` for the cells away from the
    /// boundaries, and for the ghosts.
    pub boundary: Option<PlateBoundary>,
    /// Mean elevation of the corners.
    pub elevation: f32,
    /// `true` when most corners lie below the sea level: ocean or lake.
    pub water: bool,
    /// `true` for water connected to the border of the map, or on a planet for any large
    /// body of water, see `assign_water`; other water is a lake.
    pub ocean: bool,
    /// `true` for land next to the ocean.
    pub coast: bool,
    /// What the currents of a planet carry there: added to the square of the sine of its
    /// latitude, it gives that of the latitude its warmth comes from, closer to the pole when
    /// positive. Next to nothing far from the ocean, and always 0 on a flat map.
    pub latitude_shift: f32,
    /// Over the year, from the coldest to the warmest, in `climate::TEMPERATURE_SCALE` on a
    /// planet, see `climate::FREEZING`. Always 0, under that scale, on a flat map, which has no
    /// climate.
    pub temperature: f32,
    /// What the seasons add to the temperature in the summer of the north, and take away in its
    /// winter: negative in the south. An eccentric orbit lowers it everywhere: it is then also
    /// negative in the north, up to some latitude. Always 0 on a flat map.
    pub seasonal_gap: f32,
    /// How late the seasons come after the sun, in radians, a whole year being 2π: from about
    /// 54 days far inland to 88 at sea.
    pub seasonal_lag: f32,
    /// Mean moisture of the corners. On the land of a planet, its rank once smoothed over the
    /// land around: from the driest region (0) to the wettest (1).
    pub moisture: f32,
    /// What the rain of the summer of the north adds to the moisture of the land of a planet, and
    /// that of its winter takes away: negative where the winter is the rainy season. Smoothed
    /// over the land around, and null along the fresh water.
    pub rain_gap: f32,
    /// `true` for the land of a planet lying on a mountain, whose snow needs no moisture: a
    /// steep relief around it, not a high plateau. Always `false` on a flat map.
    pub mountain: bool,
    /// That of the year, see `Region::biome_when` for the seasons.
    pub biome: Biome,
    /// That of its biome over the year, see `map::region_color`.
    pub color: [f32; 3],
}

impl Region {
    /// Tells whether the region is land of the map, as a `bool`: neither a ghost nor
    /// under water.
    pub fn is_land(&self) -> bool {
        self.in_map && !self.water
    }

    /// Returns what the temperature follows over the year, as a `[f32; 3]`: its mean, then
    /// what it takes from each of both numbers of `climate::sun_of` at a date.
    pub fn seasonal_waves(&self) -> [f32; 3] {
        let (sin, cos) = self.seasonal_lag.sin_cos();
        [
            self.temperature,
            self.seasonal_gap * cos,
            self.seasonal_gap * sin,
        ]
    }

    /// Returns the temperature at a `date: f32` of the year, see `climate::sun_of`, as a `f32`.
    /// That of a hot summer may leave `climate::TEMPERATURE_SCALE`. The shader of the seasons
    /// computes the same.
    pub fn temperature_at(&self, date: f32) -> f32 {
        let [mean, with_sun, after_sun] = self.seasonal_waves();
        let [cos, sin] = sun_of(date);
        mean + with_sun * cos + after_sun * sin
    }
}

/// A Voronoi vertex, where three regions meet.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Corner {
    /// Position in space: a flat map lies in the plane of null height.
    pub pos: Vec3,
    /// Ids of the corners linked to this one by a Voronoi edge.
    pub adjacent: Vec<usize>,
    /// Ids of the regions meeting at this corner.
    pub touches: [usize; 3],
    pub elevation: f32,
    /// Next corner on the way to the ocean. `None` for the corners of the ocean
    /// itself, and for those it cannot be reached from.
    pub downhill: Option<usize>,
    /// Number of rivers flowing through this corner.
    pub river_flow: u32,
    /// On a planet, what the northern summer adds to the water coming from upstream, as a share of
    /// it times that of the wind: from -1, where all its rain falls in the northern winter, to 1.
    /// Null without seasons of the rain: on a flat map, without tilt or without wind.
    pub flow_gap: f32,
    /// For a corner of the land, its rank from the driest (0) to the wettest (1).
    /// Elsewhere, 1 on fresh water and less with each step away from it. Always 0
    /// on a map without fresh water or rain.
    pub moisture: f32,
}

/// A Voronoi edge between two regions of the map lying on different plates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlateEdge {
    /// Ids of both regions: the first one is on the plate with the lowest id.
    pub regions: [usize; 2],
    /// Ids of the corners at both ends, counterclockwise around the first region.
    pub corners: [usize; 2],
}

/// Regions, corners and plates, all addressed by their index.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MapGraph {
    pub regions: Vec<Region>,
    pub corners: Vec<Corner>,
    pub plates: Vec<Plate>,
    /// Those along the boundaries of the plates, then the chains of the hotspots, even under
    /// the sea.
    pub volcanoes: Vec<Volcano>,
    /// Those of the ocean of a planet, over a grid of cells of its own, the same at every size
    /// of the map. None on a flat map, nor without any ocean.
    pub currents: Vec<Current>,
}

impl MapGraph {
    /// What the cells lie on, as a `MapShape`: that of the plates, flat before they are
    /// assigned. Nothing may ask for it earlier: a planet would be taken for a flat map.
    pub(crate) fn shape(&self) -> MapShape {
        self.plates.first().map_or(MapShape::Flat, |p| p.shape)
    }

    /// Builds the graph of a `NormalTriangulation`. Regions whose site lies in
    /// the `Boundary` are flagged `in_map`; the fields filled by the later passes
    /// (plates, elevation, water, rivers, moisture, biome, color) keep their default value.
    pub fn from_triangulation(triangulation: &NormalTriangulation, boundary: &Boundary) -> Self {
        let regions = triangulation.vertices().map(|vertex| {
            let site = vertex.data().position;
            Region {
                site: vec3(site.x, site.y, 0.),
                in_map: boundary.point_inside(site),
                neighbors: vertex.out_edges().map(|e| e.to().index()).collect(),
                corners: vertex
                    .out_edges()
                    .filter_map(|e| e.face().as_inner())
                    .map(corner_id)
                    .collect(),
                ..Region::default()
            }
        });
        let corners = triangulation.inner_faces().map(|face| {
            let center = face.circumcenter();
            Corner {
                pos: vec3(center.x, center.y, 0.),
                adjacent: face
                    .adjacent_edges()
                    .into_iter()
                    .filter_map(|e| e.rev().face().as_inner())
                    .map(corner_id)
                    .collect(),
                touches: face.vertices().map(|v| v.index()),
                ..Corner::default()
            }
        });
        Self {
            regions: regions.collect(),
            corners: corners.collect(),
            plates: vec![],
            volcanoes: vec![],
            currents: vec![],
        }
    }

    /// Builds the closed graph of a planet from its `sites: &[DVec3]` on the unit sphere and
    /// their Delaunay `triangles: &[Triangle]`, scaled to a `radius: f32`. Every region is
    /// `in_map`, with the outline described by `Region::corners`; the corner of a triangle
    /// has its id. The other fields keep their default value, as in `from_triangulation`.
    pub(crate) fn from_sphere(sites: &[DVec3], triangles: &[Triangle], radius: f32) -> Self {
        let position = |unit: DVec3| (unit * f64::from(radius)).map(|v| v as f32);
        // Triangles around each site, with the place of the site in each: first unordered.
        let mut ends = vec![0; sites.len() + 1];
        for &site in triangles.iter().flatten() {
            ends[site + 1] += 1;
        }
        for site in 0..sites.len() {
            ends[site + 1] += ends[site];
        }
        let mut filled = ends.clone();
        let mut around = vec![(0, 0); 3 * triangles.len()];
        for (id, triangle) in triangles.iter().enumerate() {
            for (place, &site) in triangle.iter().enumerate() {
                around[filled[site]] = (id, place);
                filled[site] += 1;
            }
        }
        // Sites following the one at a `place` of a triangle, counterclockwise.
        let next = |(id, place): (usize, usize)| triangles[id][(place + 1) % 3];
        let last = |(id, place): (usize, usize)| triangles[id][(place + 2) % 3];

        let corners = triangles.iter().map(|&triangle| Corner {
            pos: position(circumcenter(sites, triangle)),
            adjacent: vec![0; 3],
            touches: triangle,
            ..Corner::default()
        });
        let mut corners: Vec<_> = corners.collect();
        let regions = sites.iter().enumerate().map(|(site, &unit)| {
            let ring = &mut around[ends[site]..ends[site + 1]];
            // Each triangle ends on the neighbor the next one starts from.
            for i in 1..ring.len() {
                let follows = |&candidate: &(usize, usize)| next(candidate) == last(ring[i - 1]);
                let found = ring[i..].iter().position(follows);
                ring.swap(i, i + found.expect("the cells of a planet are closed"));
            }
            debug_assert_eq!(
                ring.first().map(|&first| next(first)),
                ring.last().map(|&end| last(end)),
                "the cells of a planet are closed"
            );
            for (i, &(id, place)) in ring.iter().enumerate() {
                // Across the side from the site to its neighbor lies the previous triangle.
                let (previous, _) = ring[(i + ring.len() - 1) % ring.len()];
                corners[id].adjacent[place] = previous;
            }
            Region {
                site: position(unit),
                in_map: true,
                neighbors: ring.iter().map(|&triangle| next(triangle)).collect(),
                corners: ring.iter().map(|&(id, _)| id).collect(),
                ..Region::default()
            }
        });
        Self {
            regions: regions.collect(),
            corners,
            plates: vec![],
            volcanoes: vec![],
            currents: vec![],
        }
    }

    /// Every edge where two plates of the map meet, each one once: an iterator of `PlateEdge`.
    pub fn plate_edges(&self) -> impl Iterator<Item = PlateEdge> + '_ {
        let regions = self.regions.iter().enumerate().filter(|(_, r)| r.in_map);
        regions.flat_map(move |(id, region)| {
            let next = region.corners.iter().cycle().skip(1);
            // The first edge is shared with the second neighbor, see `Region::corners`.
            let neighbors = region.neighbors.iter().cycle().skip(1);
            let edges = region.corners.iter().zip(next).zip(neighbors);
            let edges = edges.map(move |((&from, &to), &neighbor)| PlateEdge {
                regions: [id, neighbor],
                corners: [from, to],
            });
            edges.filter(move |edge| {
                let other = &self.regions[edge.regions[1]];
                other.in_map && region.plate < other.plate
            })
        })
    }

    /// Returns `true` when one of the regions meeting at `corner: usize`
    /// satisfies the predicate.
    pub(crate) fn touches(&self, corner: usize, predicate: fn(&Region) -> bool) -> bool {
        let mut regions = self.corners[corner].touches.iter();
        regions.any(|&i| predicate(&self.regions[i]))
    }
}

type InnerFace<'a> =
    FaceHandle<'a, InnerTag, VertexType, DirectedEdgeType, UndirectedEdgeType, FaceType>;

/// Id of the corner dual to a face: spade reserves face 0 for the outside.
fn corner_id(face: InnerFace) -> usize {
    face.index() - 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::{new_map, MapSettings, ReshapingFn, TESTED_SIZES};
    use nalgebra_glm::Vec2;

    const SEEDS: std::ops::RangeInclusive<u64> = 1..=40;

    /// Coordinate of a position along the direction leaving the map by one side.
    type Outward = fn(Vec3) -> f32;

    fn graph(seed: u64, size: u32) -> MapGraph {
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        let settings = MapSettings {
            seed,
            size,
            reshape_fn: ReshapingFn::Flat,
            ..MapSettings::default()
        };
        new_map(boundary, settings).graph().clone()
    }

    #[test]
    fn map_cells_are_closed() {
        for seed in SEEDS {
            let graph = graph(seed, 64);
            assert_cells_are_closed(&graph, 64, seed);
            for region in graph.regions.iter().filter(|r| r.in_map) {
                assert!(region.corners.len() >= 4, "seed {seed}: {region:?}");
            }
        }
    }

    #[test]
    fn cells_are_closed_at_every_size() {
        // One thread per map: the largest ones are slow to check.
        std::thread::scope(|scope| {
            for size in TESTED_SIZES {
                for seed in 1..=5 {
                    scope.spawn(move || assert_cells_are_closed(&graph(seed, size), size, seed));
                }
            }
        });
    }

    fn assert_cells_are_closed(graph: &MapGraph, size: u32, seed: u64) {
        let cell_side = 64. / size as f32;
        let seed = format!("{seed}, size {size}");
        let cells: Vec<_> = graph.regions.iter().filter(|r| r.in_map).collect();
        assert!(!cells.is_empty(), "seed {seed}: no region in the map");
        assert!(
            (0.952..=1.0255).contains(&(cells.len() as f32 / size.pow(2) as f32)),
            "seed {seed}: {} cells",
            cells.len()
        );

        // The map is `size` cells wide, whatever their side: every side must be lined with cells.
        let sides: [(&str, Outward); 4] = [
            ("left", |p| -p.x),
            ("right", |p| p.x),
            ("bottom", |p| -p.y),
            ("top", |p| p.y),
        ];
        for (side, outward) in sides {
            let count = cells
                .iter()
                .filter(|r| outward(r.site) > 32. - cell_side)
                .count();
            assert!(
                count as f32 >= 0.93 * size as f32,
                "seed {seed}: {count} cells on the {side} side"
            );
        }

        for region in cells {
            let site = region.site;
            assert!(region.corners.len() >= 3, "seed {seed}: {region:?}");
            for (i, &id) in region.corners.iter().enumerate() {
                let next = region.corners[(i + 1) % region.corners.len()];
                let corner = &graph.corners[id];
                let to_corner = corner.pos - site;
                let to_next = graph.corners[next].pos - site;
                assert!(corner.pos.iter().all(|v| v.is_finite()), "seed {seed}");
                assert!(
                    to_corner.norm() < 2. * cell_side,
                    "seed {seed}: {site:?} {corner:?}"
                );
                assert!(
                    corner.adjacent.contains(&next),
                    "seed {seed}: the outline of {site:?} is open"
                );
                assert!(
                    to_corner.xy().perp(&to_next.xy()) >= 0.,
                    "seed {seed}: the corners of {site:?} are not counterclockwise"
                );
            }
        }
    }

    #[test]
    fn graph_is_consistent() {
        for seed in SEEDS {
            let MapGraph {
                regions, corners, ..
            } = graph(seed, 64);
            assert!(!regions.is_empty(), "seed {seed}: no region");
            assert!(!corners.is_empty(), "seed {seed}: no corner");

            for (i, region) in regions.iter().enumerate() {
                assert!(!region.neighbors.is_empty(), "seed {seed}: region {i}");
                for &j in &region.neighbors {
                    assert_ne!(i, j);
                    assert!(regions[j].neighbors.contains(&i), "seed {seed}: {i} -> {j}");
                    if region.in_map {
                        let shared = regions[j].corners.iter();
                        let shared = shared.filter(|c| region.corners.contains(c)).count();
                        assert_eq!(shared, 2, "seed {seed}: {i} and {j} share no edge");
                    }
                }
                if region.in_map {
                    assert_eq!(region.neighbors.len(), region.corners.len());
                }
                for &c in &region.corners {
                    let touches = corners[c].touches;
                    assert!(touches.contains(&i), "seed {seed}: region {i}, corner {c}");
                }
            }
            for (c, corner) in corners.iter().enumerate() {
                let [i, j, k] = corner.touches;
                assert!(i != j && j != k && k != i, "seed {seed}: corner {c}");
                for i in corner.touches {
                    let count = regions[i].corners.iter().filter(|&&d| d == c).count();
                    assert_eq!(count, 1, "seed {seed}: region {i}, corner {c}");
                }
                // The corner is the circumcenter of its regions' sites: ids are not shifted.
                if corner.touches.iter().all(|&i| regions[i].in_map) {
                    let [a, b, c] = corner
                        .touches
                        .map(|i| (regions[i].site - corner.pos).norm());
                    assert!((a - b).abs() < 1e-3 && (a - c).abs() < 1e-3, "seed {seed}");
                }
                assert!(!corner.adjacent.is_empty(), "seed {seed}: corner {c}");
                for &d in &corner.adjacent {
                    assert_ne!(c, d);
                    assert!(corners[d].adjacent.contains(&c), "seed {seed}: {c} -> {d}");
                    let shared = corners[d].touches.iter();
                    let shared = shared.filter(|i| corner.touches.contains(i)).count();
                    assert_eq!(shared, 2, "seed {seed}: {c} -> {d} is not a Voronoi edge");
                }
            }
        }
    }
}
