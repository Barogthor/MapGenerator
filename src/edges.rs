//! Lines the edges of the cells are drawn along: broken at random rather than straight, for
//! a more natural look. Only the drawing changes, never the map.

use std::iter::once;

use math::glm::{Vec2, Vec3};
use math::graph::{Corner, MapGraph, Region};
use math::map::Map;

/// Most segments an edge is broken into.
const MAX_SEGMENTS: usize = 4;

/// Furthest the middle of an edge goes from the straight line, relative to its length.
const LARGEST_GAP: f32 = 0.3;

/// Largest share of a triangle an edge may take, between the site of a cell and a segment.
const TAKEN_SHARE: f32 = 0.8;

/// Length under which an edge stays straight, in map units: its direction is lost in the
/// rounding of the positions.
const SHORTEST: f32 = 1e-3;

/// Draws the edges of the cells of a `MapGraph`: each one always along the same line,
/// whatever is drawn along it.
#[derive(Clone, Copy)]
pub struct EdgeLines<'a> {
    graph: &'a MapGraph,
    /// Seed of the map: another one breaks the edges elsewhere.
    seed: u64,
    /// Number of segments of every edge: a power of two, up to `MAX_SEGMENTS`.
    segments: usize,
}

impl<'a> EdgeLines<'a> {
    /// Irregular edges of a `Map`, the finer the larger its cells.
    pub fn new(map: &'a Map) -> Self {
        Self {
            graph: map.graph(),
            seed: map.settings().seed,
            segments: segments(map.settings().size),
        }
    }

    /// Edges of a `MapGraph` left as they are.
    #[cfg(test)]
    pub fn straight(graph: &'a MapGraph) -> Self {
        Self {
            graph,
            seed: 0,
            segments: 1,
        }
    }

    /// The same lines along the edges of another `MapGraph`.
    #[cfg(test)]
    pub(crate) fn on<'b>(self, graph: &'b MapGraph) -> EdgeLines<'b> {
        EdgeLines {
            graph,
            seed: self.seed,
            segments: self.segments,
        }
    }

    /// The `MapGraph` whose edges are drawn.
    pub fn graph(&self) -> &'a MapGraph {
        self.graph
    }

    /// Number of segments of every edge, as a `usize`.
    pub fn segments(&self) -> usize {
        self.segments
    }

    /// Line of the edge between two corners, given by their ids: an iterator of
    /// `segments + 1` points, a `Vec2` each, from the first corner to the second one.
    pub fn line(&self, ends: [usize; 2]) -> impl Iterator<Item = Vec2> + Clone {
        let [from, to] = ends.map(|corner| self.graph.corners[corner].pos.xy());
        once(from).chain(self.between(ends)).chain(once(to))
    }

    /// Points of the line of an edge between its two corners, from the first one to the
    /// second one: `segments - 1` of them.
    // Always inlined, and `break_line` never: the straight edges of the largest maps, which
    // do not need it, then cost almost nothing.
    #[inline(always)]
    pub fn between(&self, ends: [usize; 2]) -> impl Iterator<Item = Vec2> + Clone {
        self.broken(ends, Self::break_line)
    }

    /// Points of the line of an edge of a planet between its two corners, like `between`:
    /// a `Vec3` each, as far from the center of the planet as the corners.
    #[inline(always)]
    pub fn between_on_sphere(&self, ends: [usize; 2]) -> impl Iterator<Item = Vec3> + Clone {
        self.broken(ends, Self::break_arc)
    }

    /// Points between both `ends` of an edge, placed by `break_line` from its end of lowest
    /// id: the line is the same seen from both cells.
    #[inline(always)]
    fn broken<P: Copy + Default>(
        &self,
        ends: [usize; 2],
        break_line: impl Fn(&Self, [usize; 2], &mut [P]),
    ) -> std::iter::Take<std::array::IntoIter<P, { MAX_SEGMENTS - 1 }>> {
        let mut points = [P::default(); MAX_SEGMENTS - 1];
        let count = self.segments - 1;
        if count > 0 {
            let [first, last] = [ends[0].min(ends[1]), ends[0].max(ends[1])];
            break_line(self, [first, last], &mut points[..count]);
            if first != ends[0] {
                points[..count].reverse();
            }
        }
        points.into_iter().take(count)
    }

    /// Places the points between both `ends` of an edge, one less than its segments: evenly
    /// spaced along it, and away from it at random.
    #[inline(never)]
    fn break_line(&self, ends: [usize; 2], points: &mut [Vec2]) {
        let [from, to] = ends.map(|corner| &self.graph.corners[corner]);
        let [from_pos, to_pos] = [from.pos.xy(), to.pos.xy()];
        let count = self.segments;
        let along = to_pos - from_pos;
        let length = along.norm();
        let step = length / count as f32;
        if length < SHORTEST {
            for (i, point) in (1..).zip(points) {
                *point = from_pos + along * (i as f32 / count as f32);
            }
            return;
        }
        let along = along / length;
        let side = Vec2::new(-along.y, along.x);
        let gaps = self.gaps(ends, [from, to], length, |site| {
            let site = site.xy() - from_pos;
            (site.dot(&along), site.dot(&side))
        });
        for (i, point) in (1..).zip(points) {
            *point = from_pos + along * (i as f32 * step) + side * gaps[i];
        }
    }

    /// Places the points between both `ends` of an edge of a planet, like `break_line`:
    /// broken in the plane tangent to the planet at the middle of the edge, then brought
    /// back as far from the center as the corners.
    #[inline(never)]
    fn break_arc(&self, ends: [usize; 2], points: &mut [Vec3]) {
        let [from, to] = ends.map(|corner| &self.graph.corners[corner]);
        let count = self.segments;
        let along = to.pos - from.pos;
        let length = along.norm();
        let step = length / count as f32;
        let radius = (from.pos.norm() + to.pos.norm()) / 2.;
        if length < SHORTEST {
            for (i, point) in (1..).zip(points) {
                let straight = from.pos + along * (i as f32 / count as f32);
                *point = straight.normalize() * radius;
            }
            return;
        }
        let along = along / length;
        // To the left of the edge seen from outside the planet, as on a flat map.
        let side = (from.pos + to.pos).cross(&along).normalize();
        let gaps = self.gaps(ends, [from, to], length, |site| {
            let site = site - from.pos;
            (site.dot(&along), site.dot(&side))
        });
        for (i, point) in (1..).zip(points) {
            let broken = from.pos + along * (i as f32 * step) + side * gaps[i];
            *point = broken.normalize() * radius;
        }
    }

    /// How far the points of an edge of `length: f32` go from the straight line between its
    /// `ends`, at random: a `f32` each, null at both ends. `place` tells where the site of
    /// a cell is from the first end: ahead along the edge, then away on its side.
    fn gaps(
        &self,
        ends: [usize; 2],
        [from, to]: [&Corner; 2],
        length: f32,
        place: impl Fn(Vec3) -> (f32, f32),
    ) -> [f32; MAX_SEGMENTS + 1] {
        let count = self.segments;
        let step = length / count as f32;
        // Cuts every part in its middle, away from the straight line between its ends:
        // half as far each time.
        let mut gaps = [0.; MAX_SEGMENTS + 1];
        let mut random = Random::new(self.seed, ends);
        let (mut part, mut reach) = (count, LARGEST_GAP * length);
        while part > 1 {
            for middle in (part / 2..count).step_by(part) {
                let ends = gaps[middle - part / 2] + gaps[middle + part / 2];
                gaps[middle] = ends / 2. + reach * random.next();
            }
            part /= 2;
            reach /= 2.;
        }

        // Share of the gaps which keeps every triangle, from the site of a cell to a
        // segment, the right way round. The area of a triangle decreases evenly with it.
        let mut share = 1f32;
        let regions = from.touches.iter().filter(|r| to.touches.contains(r));
        for region in regions {
            let (ahead, away) = place(self.graph.regions[*region].site);
            for i in 0..count {
                let rise = gaps[i + 1] - gaps[i];
                // Twice the area lost to the whole gaps, out of `step * away.abs()`.
                let lost = step * gaps[i] + rise * (ahead - i as f32 * step);
                let lost = lost * away.signum();
                if lost > 0. {
                    share = share.min(TAKEN_SHARE * step * away.abs() / lost);
                }
            }
        }
        gaps.map(|gap| gap * share)
    }

    /// Points around a `Region`, counterclockwise: an iterator of a `Vec2` each, its
    /// first corner first.
    pub fn outline(&self, region: &'a Region) -> impl Iterator<Item = Vec2> + '_ {
        let corners = &region.corners;
        corners.iter().enumerate().flat_map(move |(i, &from)| {
            let to = corners[(i + 1) % corners.len()];
            once(self.graph.corners[from].pos.xy()).chain(self.between([from, to]))
        })
    }
}

/// Number of segments of the edges of a map of `size: u32` cells per side: the smaller
/// the cells, the less it shows.
fn segments(size: u32) -> usize {
    match size {
        0..=128 => 4,
        129..=256 => 2,
        _ => 1,
    }
}

/// Random numbers of an edge (SplitMix64): they need nothing kept between two edges.
struct Random(u64);

impl Random {
    /// Numbers of the edge between two corners, given by their ids, for the `seed: u64`
    /// of a map.
    fn new(seed: u64, ends: [usize; 2]) -> Self {
        let [from, to] = ends.map(|corner| corner as u64);
        Self(scramble(seed ^ scramble(from << 32 | to)))
    }

    /// Next number, a `f32` between -1 and 1.
    fn next(&mut self) -> f32 {
        self.0 = scramble(self.0);
        // The highest bits, as many as a `f32` holds.
        (self.0 >> 40) as f32 / (1u32 << 23) as f32 - 1.
    }
}

/// Scrambles the bits of a number: close ones give results without any link.
fn scramble(value: u64) -> u64 {
    let value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::mesh::{edge_corners, map_regions, MapMesh};
    use crate::view::View;
    use crate::State;
    use math::map::{new_map, MapSettings, MAP_SIZES};
    use math::Boundary;
    use std::sync::LazyLock;

    /// Maps of the default settings of the app: seeds 1 to 20 of size 64, then 1 to 3 of
    /// sizes 128 and 192. Generated once for all the tests.
    pub(crate) static MAPS: LazyLock<Vec<Map>> = LazyLock::new(|| {
        let small = (1..=20).map(|seed| (seed, 64));
        let large = [128, 192].into_iter();
        let large = large.flat_map(|size| (1..=3).map(move |seed| (seed, size)));
        std::thread::scope(|scope| {
            let maps = small.chain(large).map(|(seed, size)| {
                scope.spawn(move || {
                    let settings = MapSettings {
                        seed,
                        size,
                        ..State::default().settings
                    };
                    let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
                    new_map(boundary, settings)
                })
            });
            let maps: Vec<_> = maps.collect();
            maps.into_iter().map(|map| map.join().unwrap()).collect()
        })
    });

    /// Ids of both ends of every edge of the cells of the map, seen from each cell.
    fn all_edges(graph: &MapGraph) -> impl Iterator<Item = [usize; 2]> + '_ {
        map_regions(graph).flat_map(edge_corners)
    }

    fn line(edges: &EdgeLines, ends: [usize; 2]) -> Vec<Vec2> {
        edges.line(ends).collect()
    }

    #[test]
    fn edges_are_broken_by_size() {
        assert_eq!(MAP_SIZES.map(segments), [4, 4, 2, 2, 1, 1]);
        for map in MAPS.iter() {
            let graph = map.graph();
            let edges = EdgeLines::new(map);
            assert_eq!(edges.segments, segments(map.settings().size));
            // The largest maps are too slow to generate here: their count on this one.
            for size in [map.settings().size, 256, 384, 512] {
                let edges = EdgeLines {
                    segments: segments(size),
                    ..edges
                };
                let (mut count, mut broken, mut broken_again) = (0, 0, 0);
                for ends in all_edges(graph) {
                    let line = line(&edges, ends);
                    let [from, to] = ends.map(|corner| graph.corners[corner].pos.xy());
                    assert_eq!(line.len(), segments(size) + 1);
                    assert_eq!([line[0], line[segments(size)]], [from, to]);
                    let length = (to - from).norm();
                    // Distances to the straight edge, relative to its length.
                    let gap = |i: usize| (to - from).perp(&(line[i] - from)) / length.powi(2);
                    let middle = gap(segments(size) / 2);
                    count += 1;
                    broken += (middle.abs() >= 0.1) as usize;
                    broken_again += ((gap(1) - middle / 2.).abs() >= 0.05) as usize;
                    // Closer corners leave no precision to measure anything.
                    if length > 0.01 {
                        for (i, point) in line.iter().enumerate() {
                            assert!(gap(i).abs() < 0.301, "{} at {point:?}", gap(i));
                            let ratio = (point - from).dot(&(to - from)) / length.powi(2);
                            let expected = i as f32 / segments(size) as f32;
                            assert!((ratio - expected).abs() < 1e-3, "{ratio} at {point:?}");
                        }
                    }
                }
                assert!(count > 10_000, "{count} edges");
                let name = format!("seed {}, size {size}", map.settings().seed);
                let share = |broken| broken as f32 / count as f32;
                if segments(size) > 1 {
                    assert!(share(broken) >= 0.5, "{name}: {} broken", share(broken));
                }
                if segments(size) > 2 {
                    let share = share(broken_again);
                    assert!(share >= 0.5, "{name}: {share} broken again");
                }
            }
        }
    }

    #[test]
    fn both_cells_share_the_same_edge() {
        for map in MAPS.iter() {
            let graph = map.graph();
            let edges = EdgeLines::new(map);
            let other_seed = EdgeLines {
                seed: edges.seed + 1,
                ..edges
            };
            assert_eq!(edges.seed, map.settings().seed, "not the seed of the map");
            let (mut count, mut changed) = (0, 0);
            for [from, to] in all_edges(graph) {
                let there = line(&edges, [from, to]);
                let mut back = line(&edges, [to, from]);
                back.reverse();
                assert_eq!(there, back);
                assert_eq!(there, line(&EdgeLines::new(map), [from, to]));
                count += 1;
                changed += (there != line(&other_seed, [from, to])) as usize;
            }
            let changed = changed as f32 / count as f32;
            assert!(changed > 0.99, "{changed} of the edges follow the seed");
        }
        // Whatever the view, the cells drawn have these edges.
        let map = &MAPS[0];
        let edges = EdgeLines::new(map);
        for view in View::ALL {
            let mut drawn = MapMesh::flat(map, view).ground.vertices.into_iter();
            for region in map_regions(map.graph()) {
                let lines = edge_corners(region).map(|ends| line(&edges, ends));
                let around = lines.flat_map(|line| line[..edges.segments].to_vec());
                for point in [region.site.xy()].into_iter().chain(around) {
                    let vertex = drawn.next().unwrap().position;
                    assert_eq!([vertex[0], vertex[1]], [point.x, point.y], "{view:?}");
                }
            }
            assert!(drawn.next().is_none());
        }
    }
}
