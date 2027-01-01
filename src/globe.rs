//! The planet as a globe: its ground, outlines, sites, rivers, currents, plates, volcanoes and
//! winds on a sphere, independent of any window.
//!
//! The sea is at `PLANET_RADIUS` from the center, whatever its level.

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::iter::once;

use math::biomes::{Biome, FRESH_WATER_COLOR};
use math::color::PresetColors;
use math::currents::Current;
use math::glm::{Vec2, Vec3};
use math::graph::{MapGraph, Region};
use math::map::{region_color, Map};
use math::sphere::PLANET_RADIUS;
use math::wind::PlanetWinds;

use crate::edges::EdgeLines;
use crate::mesh::{
    edge_corners, outlined_edges, river_width, FanMesh, IndexedMesh, MapColors, MapMesh, WindMesh,
    ARROW_HALF_WIDTH, ARROW_LENGTH, BOUNDARY_WIDTH, MARK_RADIUS, MARK_SIDES, OUTLINED_MARK_RADIUS,
    STRIP_WIDTH,
};
use crate::relief::{clip, height_above_sea, light_on, lit_by, LIGHT, MAX_HEIGHT};
use crate::view::{boundary_color, volcano_color, Look, View};
use crate::{VertexColor, VertexRiver, VertexSeason, VertexWind};

/// Number of places around a planet with an arrow of the wind.
const WIND_ARROWS: u16 = 400;

/// Sizes of an arrow of the wind or of a current, in map units: its whole length, that of its
/// head, half the widths of its shaft and of the base of its head, and the width of the
/// background around it.
pub(crate) const LENGTH: f32 = 1.8;
pub(crate) const HEAD: f32 = 0.75;
pub(crate) const HALF_SHAFT: f32 = 0.09;
pub(crate) const HALF_HEAD: f32 = 0.33;
pub(crate) const MARGIN: f32 = 0.1;

/// Color of the arrows of the currents, over white, and of what is under those of the wind.
pub(crate) const DARK: [f32; 3] = [20. / 255., 20. / 255., 30. / 255.];

/// A triangle of what the plates or the currents show, before it is laid on the ground: its three
/// points near the sphere, counterclockwise seen from the sky, and its color.
type Facet = ([Vec3; 3], [f32; 3]);

/// Turns three points counterclockwise seen from the sky, as a `Facet` of a given color:
/// the other side is never drawn.
fn facet(points: [Vec3; 3], color: [f32; 3]) -> Facet {
    let [a, b, c] = points;
    match (b - a).cross(&(c - a)).dot(&(a + b + c)) < 0. {
        true => ([a, c, b], color),
        false => (points, color),
    }
}

/// Builds what is drawn for a planet with a given `Look`: a `MapMesh` whose layers, sites and
/// outlines lie exactly on the ground, along the same irregular edges, with the arrows of its
/// winds, none on a planet generated without wind, and what its ground follows over the year.
pub fn globe_mesh(map: &Map, look: Look) -> MapMesh {
    let globe = Globe::new(EdgeLines::new(map), map.settings().sea_level);
    let lights = globe.lights();
    let seasons = globe.seasons(&lights, map);
    MapMesh {
        ground: globe.ground(&lights, |region| look.view.color(region, map.settings())),
        rivers: globe.river_seasons(&seasons, map.cell_side()),
        seasons,
        layers: globe.layers(look.view, map.cell_side()),
        sites: globe.sites(),
        outlines: globe.outlines(),
        winds: match map.settings().wind > 0. {
            true => Box::new(globe.winds(PlanetWinds::new(map.settings()))),
            false => Box::default(),
        },
    }
}

/// Builds what a `Look` changes in the `globe_mesh` of a planet, as a `MapColors`.
pub fn globe_colors(map: &Map, look: Look) -> MapColors {
    let globe = Globe::new(EdgeLines::new(map), map.settings().sea_level);
    let ground = globe.ground(&globe.lights(), |region| {
        look.view.color(region, map.settings())
    });
    MapColors {
        ground: ground.vertices,
        layers: globe.layers(look.view, map.cell_side()),
    }
}

/// Places of the arrows of the wind, from the north pole to the south one: a unit `Vec3` each.
fn wind_places() -> impl Iterator<Item = Vec3> {
    (0..WIND_ARROWS).map(|i| {
        // A spiral from a pole to the other, whose places are as far from each other
        // everywhere: each one is a golden angle further around the axis.
        let height = 1. - f32::from(2 * i + 1) / f32::from(WIND_ARROWS);
        let (sin, cos) = (f32::from(i) * PI * (3. - 5f32.sqrt())).sin_cos();
        let radius = (1. - height * height).sqrt();
        Vec3::new(radius * cos, radius * sin, height)
    })
}

/// How far past the tip of an arrow its background reaches, as a `f32` in map units: more than
/// its margin, as its sides are parallel to those of the head.
pub(crate) fn point() -> f32 {
    let slope = HALF_HEAD / HEAD;
    MARGIN * (1. + slope * slope).sqrt() / slope
}

/// An arrow over a planet in a direction `up: Vec3` from its center, pointing `along: Vec3`,
/// both unit vectors: `Facet`s in the plane touching the planet at its middle. Its color comes
/// first, then that of a background a little wider, with which it shows on any other one. Its
/// `size: f32` multiplies all its lengths.
fn arrow(up: Vec3, along: Vec3, size: f32, [color, background]: [[f32; 3]; 2]) -> [Facet; 6] {
    let slope = HALF_HEAD / HEAD;
    let side = up.cross(&along);
    let at = |x: f32, y: f32| {
        up * PLANET_RADIUS + along * (size * (x - LENGTH / 2.)) + side * (size * y)
    };
    let shape = |margin: f32, point: f32, color| {
        let (tail, base, tip) = (-margin, LENGTH - HEAD - margin, LENGTH + point);
        let (shaft, head) = (HALF_SHAFT + margin, slope * (tip - base));
        let [a, b] = [at(tail, -shaft), at(base, -shaft)];
        let [c, d] = [at(base, shaft), at(tail, shaft)];
        [
            facet([a, b, c], color),
            facet([a, c, d], color),
            facet([at(base, -head), at(tip, 0.), at(base, head)], color),
        ]
    };
    let ([a, b, c], [d, e, f]) = (shape(MARGIN, point(), background), shape(0., 0., color));
    [a, b, c, d, e, f]
}

/// Slope of the ground at a point of the planet: its normal, without the part which only
/// comes from the roundness of the planet.
#[derive(Clone, Copy, Default)]
struct Slope {
    /// Part of the normal along the ground.
    along: Vec3,
    /// Part of the normal away from the center of the planet.
    up: f32,
}

impl Slope {
    /// Slope of a triangle of the ground, the larger the more it counts: `raised` is the
    /// triangle, `level` the same one at the sea level. An empty triangle has no slope.
    fn of(raised: [Vec3; 3], level: [Vec3; 3]) -> Self {
        let normal = |[a, b, c]: [Vec3; 3]| (b - a).cross(&(c - a));
        let Some(up) = normal(level).try_normalize(f32::MIN_POSITIVE) else {
            return Self::default();
        };
        let normal = normal(raised);
        let height = normal.dot(&up);
        Self {
            along: normal - up * height,
            up: height,
        }
    }

    fn add(&mut self, other: Self) {
        self.along += other.along;
        self.up += other.up;
    }

    /// The same slope, as a direction: the size of the cells around does not count.
    fn direction(self) -> Self {
        let length = (self.along.norm_squared() + self.up * self.up).sqrt();
        match length > f32::EPSILON {
            true => self.mixed(Self::default(), 1. / length, 0.),
            false => Self::default(),
        }
    }

    /// Sum of two slopes, each with its weight.
    fn mixed(self, other: Self, weight: f32, other_weight: f32) -> Self {
        Self {
            along: self.along * weight + other.along * other_weight,
            up: self.up * weight + other.up * other_weight,
        }
    }

    /// Normal of the ground at a `place: Vec3` of the planet: straight away from its center
    /// on a flat ground, at the poles as anywhere else.
    fn normal_at(self, place: Vec3) -> Vec3 {
        self.along + place.normalize() * self.up
    }
}

/// Direction the light comes from at a `place: Vec3` of the planet, as a `Vec3`: the same
/// everywhere for who stands there, the north being towards the z axis.
fn light_at(place: Vec3) -> Vec3 {
    let [east, north, up] = compass_at(place);
    east * LIGHT[0] + north * LIGHT[1] + up * LIGHT[2]
}

/// The east, the north and the sky at a `place: Vec3` of the planet, as unit `Vec3`: the
/// north is towards the z axis.
fn compass_at(place: Vec3) -> [Vec3; 3] {
    let up = place.normalize();
    // Right at a pole, any direction is the east.
    let east = Vec3::z().cross(&up).try_normalize(1e-6);
    let east = east.unwrap_or_else(Vec3::x);
    [east, up.cross(&east), up]
}

/// Height of the land above the sea on a globe, as a `f32` in map units, from its
/// `elevation: f32` and the `sea_level: f32` of the map. The plains are about as high as on a
/// flat map and the summits much lower: they would break the outline of the planet.
fn height_on_globe(elevation: f32, sea_level: f32) -> f32 {
    /// Height of the highest elevation, in map units: `MAX_HEIGHT` on a flat map.
    const SUMMIT: f32 = 1.7;
    /// The lower, the sooner the heights level off towards `SUMMIT`.
    const SOFTNESS: f32 = 0.75;

    let above = height_above_sea(elevation, sea_level) / MAX_HEIGHT;
    SUMMIT * above * (1. + SOFTNESS) / (above + SOFTNESS)
}

/// Colors of a place of the ground over the year: frozen, thawed, then on the summer solstice of
/// the north and on its winter one.
type YearColors = [[f32; 3]; 4];

/// Colors, or waves, between two others, `ratio: f32` going from 0 to 1.
fn mixed<const N: usize>(from: [[f32; 3]; N], to: [[f32; 3]; N], ratio: f32) -> [[f32; 3]; N] {
    let mix = |i: usize, j: usize| from[i][j] * (1. - ratio) + to[i][j] * ratio;
    std::array::from_fn(|i| std::array::from_fn(|j| mix(i, j)))
}

/// Mean of some colors, or waves, or `None` without any.
fn mean<const N: usize>(colors: impl Iterator<Item = [[f32; 3]; N]>) -> Option<[[f32; 3]; N]> {
    let (sum, count) = colors.fold(([[0.; 3]; N], 0.), |(mut sum, count), colors| {
        for (sum, color) in sum.iter_mut().flatten().zip(colors.iter().flatten()) {
            *sum += color;
        }
        (sum, count + 1.)
    });
    (count > 0.).then(|| sum.map(|color| color.map(|channel| channel / count)))
}

/// Colors of a planet whose biomes fade into each other: every region has some at its site, and
/// shares others at each corner with those it fades into.
struct Blend {
    /// Whether each region fades into the others that do.
    soft: Vec<bool>,
    /// Colors at the site of each region.
    sites: Vec<YearColors>,
    /// Mean of those of the soft regions around each corner: `None` where there is not any.
    corners: Vec<Option<YearColors>>,
}

impl Blend {
    /// Blends the colors of the regions of a `MapGraph`, given as `sites: Vec<YearColors>` in their
    /// order. The cells are `cell_side: f32` wide.
    fn new(graph: &MapGraph, mut sites: Vec<YearColors>, cell_side: f32) -> Self {
        /// Distance over which the colors are smoothed first, in map units, but on the maps whose
        /// cells are too large for it: the borders of a large map would look sharp. Any wider, the
        /// small deserts would fade away.
        const WIDTH: f32 = 0.25;
        /// Biomes so narrow that this distance is enough to wash them out: they keep their color,
        /// which only spreads around them.
        const NARROW: [Biome; 3] = [Biome::Oasis, Biome::Beach, Biome::Scorched];

        let soft: Vec<_> = graph.regions.iter().map(is_soft).collect();
        // The means spread as a random walk does: as far as the square root of their number.
        for _ in 0..(WIDTH / cell_side).powi(2).round() as usize {
            let smoothed = graph.regions.iter().enumerate().map(|(id, region)| {
                let neighbors = region.neighbors.iter();
                let smooth = soft[id] && !NARROW.contains(&region.biome);
                let around = neighbors.filter(|&&other| smooth && soft[other]);
                let colors = once(&id).chain(around).map(|&other| sites[other]);
                mean(colors).unwrap_or(sites[id])
            });
            sites = smoothed.collect();
        }
        let corners = graph.corners.iter().map(|corner| {
            let touches = corner.touches.iter().filter(|&&id| soft[id]);
            mean(touches.map(|&id| sites[id]))
        });
        Self {
            corners: corners.collect(),
            soft,
            sites,
        }
    }

    /// Colors of a region at one of its corners, both given by their ids.
    fn at_corner(&self, region: usize, corner: usize) -> YearColors {
        let shared = self.corners[corner].filter(|_| self.soft[region]);
        shared.unwrap_or(self.sites[region])
    }
}

/// Tells whether the color of a `Region` of a planet fades into those around, as a `bool`: the
/// land does, but for the lava.
fn is_soft(region: &Region) -> bool {
    region.is_land() && region.biome != Biome::Lava
}

/// Tells whether a `Region` is of the rock or of the lava of a volcano, as a `bool`.
fn is_volcanic(region: &Region) -> bool {
    matches!(region.biome, Biome::Scorched | Biome::Lava)
}

/// What multiplies the width of a river at the driest of its year: any thinner, it would break up
/// into dots from afar.
const DRIEST: f32 = 0.55;

/// What multiplies the width of a river at the wettest of its year.
const WETTEST: f32 = 1.5;

/// A point of the bank of a river, on a line from a point of the outline of a region towards
/// another vertex of its ground. Both are given by their place among those of the region, the site
/// being the first one.
#[derive(Clone, Copy)]
struct BankPoint {
    region: usize,
    from: usize,
    towards: usize,
    /// How far along this line, from 0 to 1.
    ratio: f32,
    /// What multiplies this ratio on the summer solstice of the north, then on its winter one.
    widths: [f32; 2],
}

/// What multiplies the width of the rivers at every corner of a planet on the summer solstice of
/// the north, then on its winter one: a `[f32; 2]` each, from their `Corner::flow_gap`.
///
/// No river is thinner than those that flow into it: each one hands its width down its way. As
/// this holds for the widths of the year and for those of both solstices, it does on any date, the
/// width of which is in between.
fn seasonal_widths(graph: &MapGraph, cell_side: f32) -> Vec<[f32; 2]> {
    /// `Corner::flow_gap` from which a river is at its thinnest, and at its widest.
    const FULL: f32 = 0.35;

    let width = |corner: usize| river_width(graph.corners[corner].river_flow, cell_side);
    let corners = graph.corners.iter().map(|corner| {
        let gap = (corner.flow_gap / FULL).clamp(-1., 1.);
        [gap, -gap].map(|gap| match gap < 0. {
            true => 1. + gap * (1. - DRIEST),
            false => 1. + gap * (WETTEST - 1.),
        })
    });
    let mut widths: Vec<_> = corners.collect();
    for first in (0..widths.len()).filter(|&c| graph.corners[c].river_flow > 0) {
        let mut corner = first;
        while let Some(next) = graph.corners[corner].downhill {
            let least = widths[corner].map(|w| w * width(corner) / width(next));
            if [0, 1].iter().all(|&i| widths[next][i] >= least[i]) {
                break;
            }
            widths[next] = [0, 1].map(|i| widths[next][i].max(least[i]));
            corner = next;
        }
    }
    widths
}

/// A planet in relief: the land raised away from its center, a single height per site and
/// per corner, from which those of the points between two corners follow.
struct Globe<'a> {
    edges: EdgeLines<'a>,
    graph: &'a MapGraph,
    /// Number of segments of every edge.
    segments: usize,
    sites: Vec<Vec3>,
    corners: Vec<Vec3>,
    /// Points around the regions, one region after the other: kept, as breaking the edges
    /// is slow.
    points: Vec<Vec3>,
    /// Where the points of each region start in `points`, then where the last ones end.
    starts: Vec<usize>,
}

impl<'a> Globe<'a> {
    /// Raises the land of the planet of the `EdgeLines` over its `sea_level: f32`. The
    /// water stays where the graph has it: on the sphere.
    fn new(edges: EdgeLines<'a>, sea_level: f32) -> Self {
        let graph = edges.graph();
        let raised = |place: Vec3, elevation: f32| {
            place * (1. + height_on_globe(elevation, sea_level) / place.norm())
        };
        let sites = graph.regions.iter().map(|region| match region.water {
            true => region.site,
            false => raised(region.site, region.elevation),
        });
        let corners = graph.corners.iter().map(|corner| {
            let mut touches = corner.touches.iter().map(|&r| &graph.regions[r]);
            match touches.any(|region| region.water) {
                true => corner.pos,
                false => raised(corner.pos, corner.elevation),
            }
        });
        let count: usize = graph.regions.iter().map(|r| r.corners.len()).sum();
        let mut globe = Self {
            edges,
            graph,
            segments: edges.segments(),
            sites: sites.collect(),
            corners: corners.collect(),
            points: Vec::with_capacity(edges.segments() * count),
            starts: vec![0],
        };
        for region in &graph.regions {
            for ends in edge_corners(region) {
                globe.points.push(globe.corners[ends[0]]);
                let between: Vec<_> = globe.between(ends).collect();
                globe.points.extend(between);
            }
            globe.starts.push(globe.points.len());
        }
        globe
    }

    /// Points of an edge between its two corners, given by their ids: on its irregular
    /// line, as high as the straight edge as far along it. The same seen from both cells.
    fn between(&self, ends: [usize; 2]) -> impl Iterator<Item = Vec3> + '_ {
        let [from, to] = ends.map(|corner| self.corners[corner].norm());
        let points = self.edges.between_on_sphere(ends).zip(self.ratios());
        points.map(move |(point, ratio)| {
            let radius = from * (1. - ratio) + to * ratio;
            point * (radius / point.norm())
        })
    }

    /// Where the points between two corners are along their edge, from 0 to 1: a `f32` each.
    fn ratios(&self) -> impl Iterator<Item = f32> {
        let segments = self.segments;
        (1..segments).map(move |i| i as f32 / segments as f32)
    }

    /// Points around a region, counterclockwise seen from outside, from its first corner.
    fn outline(&self, region: usize) -> &[Vec3] {
        &self.points[self.starts[region]..self.starts[region + 1]]
    }

    /// Light on every vertex of the `ground`, in their order: a `f32` each, its color being
    /// multiplied by it. The water is not lit: 1.
    fn lights(&self) -> Vec<f32> {
        // Slope of the land at each site and corner, from the triangles along straight
        // edges: those along the irregular ones would crease the ground.
        let mut site_slopes = vec![Slope::default(); self.sites.len()];
        let mut corner_slopes = vec![Slope::default(); self.corners.len()];
        for (id, region) in self.graph.regions.iter().enumerate() {
            if region.water {
                continue;
            }
            for [from, to] in edge_corners(region) {
                let raised = [self.sites[id], self.corners[from], self.corners[to]];
                let corners = &self.graph.corners;
                let level = [region.site, corners[from].pos, corners[to].pos];
                let slope = Slope::of(raised, level);
                site_slopes[id].add(slope);
                corner_slopes[from].add(slope);
                corner_slopes[to].add(slope);
            }
        }

        let mut lights = Vec::with_capacity(self.sites.len() + self.points.len());
        for (id, region) in self.graph.regions.iter().enumerate() {
            let sides = self.outline(id).chunks(self.segments);
            let outline = sides.zip(edge_corners(region)).flat_map(|(points, ends)| {
                let [from, to] = ends.map(|corner| corner_slopes[corner].direction());
                let between = self
                    .ratios()
                    .map(move |ratio| from.mixed(to, 1. - ratio, ratio));
                points.iter().copied().zip(once(from).chain(between))
            });
            let points = once((self.sites[id], site_slopes[id])).chain(outline);
            lights.extend(points.map(|(point, slope)| match region.water {
                true => 1.,
                false => light_on(slope.normal_at(point), light_at(point)),
            }));
        }
        lights
    }

    /// Fills every region like `region_triangles`, in relief and in the light of each
    /// place, from its `lights`: an `IndexedMesh` of triangles turned outwards.
    fn ground(&self, lights: &[f32], color: impl Fn(&Region) -> [f32; 3]) -> IndexedMesh {
        let mut ground = FanMesh::new(self.graph, self.segments);
        let mut lights = lights.iter();
        for (id, region) in self.graph.regions.iter().enumerate() {
            let color = color(region);
            let points = once(&self.sites[id]).chain(self.outline(id));
            ground.push(points.zip(lights.by_ref()).map(|(point, &light)| {
                VertexColor::new(point.x, point.y, point.z, lit_by(color, light))
            }));
        }
        ground.finish()
    }

    /// What every vertex of the `ground` follows over the year, in their order, from its
    /// `lights` and the `map: &Map`. The colors of the biomes fade into each other, see `Blend`.
    fn seasons(&self, lights: &[f32], map: &Map) -> Vec<VertexSeason> {
        let sea_level = map.settings().sea_level;
        let colors = self.graph.regions.iter().map(|region| {
            let [frozen, thawed] = [true, false]
                .map(|frozen| region_color(region, region.biome_when(frozen), sea_level).into());
            // The water has none: its color, which darkens with the depth, is that of the year.
            let [summer, winter] = [region.rain_gap, -region.rain_gap].map(|gap| match gap == 0. {
                true => thawed,
                false => region.biome_when(false).color_after(gap).into(),
            });
            [frozen, thawed, summer, winter]
        });
        let blend = Blend::new(self.graph, colors.collect(), map.cell_side());
        let regions = &self.graph.regions;
        let waves: Vec<_> = regions.iter().map(|r| [r.seasonal_waves()]).collect();
        // Mean of the waves of the regions of a kind around each corner, if any.
        let shared = |kind: fn(&Region) -> bool| -> Vec<_> {
            let corners = self.graph.corners.iter().map(|corner| {
                let touches = corner.touches.iter().copied();
                mean(touches.filter(|&id| kind(&regions[id])).map(|id| waves[id]))
            });
            corners.collect()
        };
        let water = shared(|region| region.water);
        let land = shared(|region| region.is_land() && !is_volcanic(region));
        let volcanic = shared(is_volcanic);

        let mut lights = lights.iter();
        let mut seasons = Vec::with_capacity(lights.len());
        for (id, region) in self.graph.regions.iter().enumerate() {
            let own = waves[id];
            // The frost crosses the land, and the water, but never from one to the other: the coast
            // stays sharp.
            let same = if region.water { &water } else { &land };
            let outline = edge_corners(region).flat_map(|ends| {
                let [from, to] = ends.map(|corner| blend.at_corner(id, corner));
                // No snow lies on the volcanoes, often colder than the land around, as they are
                // higher: this land ignores them, or its snow would last around them, and the
                // edges of the rock follow it, to show its snow only while there is some. Away
                // from it, the rock and the lava follow each other.
                let [corner, end] = ends.map(|id| same[id].or(volcanic[id]).unwrap_or(own));
                // An edge which leaves this land for the rock alone follows the land all along.
                let waves = match ends.map(|id| same[id]) {
                    [None, Some(land)] | [Some(land), None] => [land; 2],
                    _ => [corner, end],
                };
                let between = self.ratios().map(move |ratio| {
                    let waves = mixed(waves[0], waves[1], ratio);
                    (mixed(from, to, ratio), waves)
                });
                once((from, corner)).chain(between)
            });
            let year = once((blend.sites[id], own)).chain(outline);
            seasons.extend(year.zip(lights.by_ref()).map(|(year, &light)| {
                let ([frozen, thawed, summer, winter], [waves]) = year;
                let season = VertexSeason::new(waves, light, frozen, thawed, [summer, winter]);
                match region.biome == Biome::Scorched {
                    true => season.uncrossed(),
                    false => season,
                }
            }));
        }
        seasons
    }

    /// Site of every region, one `VertexColor` each, on its ground.
    fn sites(&self) -> Vec<VertexColor> {
        let color = PresetColors::RED.into();
        let sites = self.sites.iter();
        sites
            .map(|site| VertexColor::new(site.x, site.y, site.z, color))
            .collect()
    }

    /// Outlines every region like `region_outlines`, on the ground: an `IndexedMesh` of one
    /// line per segment, each edge once. A planet has no frame.
    fn outlines(&self) -> IndexedMesh {
        let vertex =
            |point: Vec3| VertexColor::new(point.x, point.y, point.z, PresetColors::BLACK.into());
        let mut vertices: Vec<_> = self.corners.iter().map(|&corner| vertex(corner)).collect();
        let mut indices = vec![];
        for ends in outlined_edges(self.graph) {
            let mut from = ends[0] as u32;
            for point in self.between(ends) {
                let to = vertices.len() as u32;
                vertices.push(vertex(point));
                indices.extend([from, to]);
                from = to;
            }
            indices.extend([from, ends[1] as u32]);
        }
        IndexedMesh { vertices, indices }
    }

    /// Triangles of what runs over the regions in a `View`, as a `Vec<VertexColor>`: the
    /// boundaries, the movements and the volcanoes of the plates, or the rivers, with the
    /// currents of the ocean over the temperature. As on a
    /// flat map, only the rivers follow the irregular edges: the plates are an information
    /// over the planet, along straight edges, each painted over the one before.
    fn layers(&self, view: View, cell_side: f32) -> Vec<VertexColor> {
        match view {
            View::Plates => {
                let shapes = [
                    self.boundary_strips(),
                    self.plate_boundaries(),
                    self.plate_arrows(),
                    self.volcano_marks(),
                ];
                self.drape(&shapes.concat())
            }
            View::Temperature => {
                let mut layers = self.rivers(cell_side);
                layers.extend(self.drape(&self.current_arrows()));
                layers
            }
            View::Biomes | View::Elevation => self.rivers(cell_side),
        }
    }

    /// Colors both sides of the boundaries between the plates like `boundary_strips`: two
    /// `Facet` per side of an edge, in the color of the `BoundaryKind` of its cell.
    fn boundary_strips(&self) -> Vec<Facet> {
        let graph = self.graph;
        let ends_of = |ends: [usize; 2]| ends.map(|id| graph.corners[id].pos);
        // Both sides of every edge: the cell, and the ends with the cell on their left,
        // seen from the sky.
        let sides = graph.plate_edges().flat_map(|edge| {
            edge.regions.map(|id| {
                let (region, [from, to]) = (&graph.regions[id], ends_of(edge.corners));
                let towards = (from + to).cross(&(to - from)).dot(&(region.site - from));
                let [from, to] = edge.corners;
                (region, if towards < 0. { [to, from] } else { [from, to] })
            })
        });
        let sides: Vec<_> = sides.collect();

        // Normal of the boundary of a plate at each corner, towards the plate: two strips
        // in a row share it, which leaves neither gap nor overlap between them.
        let mut normals: HashMap<(usize, usize), Vec3> = HashMap::new();
        for (region, ends) in &sides {
            let [from, to] = ends_of(*ends);
            for corner in ends {
                *normals.entry((region.plate, *corner)).or_default() +=
                    (from + to).normalize().cross(&(to - from));
            }
        }

        let mut shapes = Vec::with_capacity(2 * sides.len());
        for (region, ends) in sides {
            let Some(boundary) = region.boundary else {
                continue;
            };
            let [from, to] = ends_of(ends);
            let [inner_from, inner_to] = ends.map(|id| {
                // Only what touches the planet at the corner counts.
                let (corner, normal) = (graph.corners[id].pos, normals[&(region.plate, id)]);
                let up = corner.normalize();
                let normal = (normal - up * normal.dot(&up)).try_normalize(f32::EPSILON);
                corner + STRIP_WIDTH * normal.unwrap_or_default()
            });
            let color = boundary_color(boundary.kind);
            // Small cells zigzag within the strip, and may turn a triangle over.
            shapes.push(facet([from, to, inner_to], color));
            shapes.push(facet([from, inner_to, inner_from], color));
        }
        shapes
    }

    /// Draws the boundaries between the plates like `plate_boundaries`: two `Facet` per
    /// edge between two cells of different plates, straight from a corner to the other.
    fn plate_boundaries(&self) -> Vec<Facet> {
        let color = PresetColors::BLACK.into();
        let edges = self.graph.plate_edges().filter_map(|edge| {
            let [from, to] = edge.corners.map(|id| self.graph.corners[id].pos);
            let along = (to - from).try_normalize(f32::EPSILON)? * (BOUNDARY_WIDTH / 2.);
            let side = (from + to).normalize().cross(&along);
            // Overlapping the next line fills the gap where they turn.
            let (from, to) = (from - along, to + along);
            let [a, b, c, d] = [from - side, to - side, to + side, from + side];
            Some([facet([a, b, c], color), facet([a, c, d], color)])
        });
        edges.flatten().collect()
    }

    /// Draws the movement of the plates like `plate_arrows`: one `Facet` per moving plate,
    /// from its center, whose length follows its speed, in the plane touching the planet
    /// there.
    fn plate_arrows(&self) -> Vec<Facet> {
        let plates = self.graph.plates.iter();
        let moving = plates.filter(|plate| plate.velocity != Vec3::zeros());
        let arrows = moving.map(|plate| {
            let along = plate.velocity * ARROW_LENGTH;
            let side = plate.center.normalize().cross(&along) * ARROW_HALF_WIDTH;
            let points = [-side, along, side].map(|offset| plate.center + offset);
            facet(points, PresetColors::WHITE.into())
        });
        arrows.collect()
    }

    /// Draws the currents of the ocean: arrows as `Facet`s, the longer and the wider the faster
    /// the water, neither on the land nor on each other. Dark over a white background, unlike
    /// those of the wind.
    fn current_arrows(&self) -> Vec<Facet> {
        /// Sizes of the arrows of a still water and of the fastest current, those of the wind
        /// being 1.
        const SIZES: [f32; 2] = [0.5, 1.2];
        /// Share of the speed of the fastest current under which the water is not worth an arrow.
        const STILL: f32 = 0.01;
        /// Distance between the middles of two arrows: more than the largest one is long, with
        /// its background.
        const SPACING: f32 = 2.6;

        let graph = self.graph;
        let speed = |current: &Current| current.velocity.norm();
        let fastest = graph.currents.iter().map(speed);
        let fastest = fastest.fold(f32::MIN_POSITIVE, f32::max);
        let mut currents: Vec<_> = graph.currents.iter().collect();
        // The main streams first: the others show in the room they leave.
        currents.sort_by(|a, b| speed(b).total_cmp(&speed(a)));

        // Where the land starts, with how far it reaches around: nothing else is by the ocean.
        let coasts = graph.regions.iter().enumerate();
        let coasts = coasts.filter(|(_, region)| region.coast);
        let coasts = coasts.map(|(id, region)| {
            let outline = self.outline(id).iter();
            let at_sea_level = outline.map(|point| point.normalize() * PLANET_RADIUS);
            let reach = at_sea_level.map(|point| (point - region.site).norm());
            (region.site, reach.fold(0., f32::max))
        });
        let coasts: Vec<(Vec3, f32)> = coasts.collect();

        let mut places: Vec<Vec3> = vec![];
        let mut arrows = vec![];
        for current in currents {
            let share = speed(current) / fastest;
            if share < STILL {
                break;
            }
            let place = current.site;
            if places.iter().any(|other| (other - place).norm() < SPACING) {
                continue;
            }
            // Half of the currents are ten times slower than the fastest one: the square root
            // tells them apart.
            let size = SIZES[0] + (SIZES[1] - SIZES[0]) * share.sqrt();
            let along = current.velocity.normalize();
            let half = size * LENGTH / 2.;
            let on_the_land = coasts.iter().any(|&(site, reach)| {
                let offset = site - place;
                let nearest = along * offset.dot(&along).clamp(-half, half);
                // The head on its background, whose sides lean out of its margin.
                (offset - nearest).norm() < reach + size * (HALF_HEAD + 2. * MARGIN)
            });
            if !on_the_land {
                places.push(place);
                let colors = [DARK, PresetColors::WHITE.into()];
                arrows.extend(arrow(place.normalize(), along, size, colors));
            }
        }
        arrows
    }

    /// Marks the volcanoes standing out of the water like `volcano_marks`: two discs each,
    /// as `Facet`s around its site in the plane touching the planet there, in the color
    /// given by `volcano_color` over a white one.
    fn volcano_marks(&self) -> Vec<Facet> {
        let graph = self.graph;
        let volcanoes = graph.volcanoes.iter();
        let shown = volcanoes.map(|volcano| (volcano, &graph.regions[volcano.region]));
        let shown = shown.filter(|(_, region)| !region.water);
        let mut marks = vec![];
        for (volcano, region) in shown {
            let [east, north, _] = compass_at(region.site);
            let discs = [
                (OUTLINED_MARK_RADIUS, PresetColors::WHITE.into()),
                (MARK_RADIUS, volcano_color(volcano.active)),
            ];
            for (radius, color) in discs {
                let rim = |i: u16| {
                    let (sin, cos) = (TAU * f32::from(i) / f32::from(MARK_SIDES)).sin_cos();
                    region.site + radius * (east * cos + north * sin)
                };
                let sides =
                    (0..MARK_SIDES).map(|i| [region.site, rim(i), rim((i + 1) % MARK_SIDES)]);
                marks.extend(sides.map(|points| facet(points, color)));
            }
        }
        marks
    }

    /// Triangles of the ground around the places of the wind, as a `WindMesh` of the
    /// `PlanetWinds`: all those an arrow there can reach, whichever way it points.
    fn winds(&self, winds: PlanetWinds) -> WindMesh {
        /// More than what the roundness of the planet hides of a triangle, in map units.
        const SPARE: f32 = 0.05;

        // How far from its place an arrow reaches, with its background, seen from the center on
        // a sphere of radius 1.
        let arrow_reach = (LENGTH / 2. + point() + SPARE) / PLANET_RADIUS;
        let places: Vec<_> = wind_places().collect();
        let (mut vertices, mut indices) = (vec![], vec![]);
        for (id, site) in self.sites.iter().enumerate() {
            let points: Vec<_> = once(site).chain(self.outline(id)).copied().collect();
            let seen: Vec<_> = points.iter().map(|point| point.normalize()).collect();
            let reach = seen.iter().map(|point| (point - seen[0]).norm());
            let reach = reach.fold(0., f32::max) + arrow_reach;
            // The places go down from the north pole, evenly.
            let count = f32::from(WIND_ARROWS);
            let after = |height: f32| ((1. - height) * count / 2.).clamp(0., count) as usize;
            for place in after(seen[0].z + reach)..after(seen[0].z - reach) + 1 {
                let near = |up: &&Vec3| (*up - seen[0]).norm() < reach;
                let Some(up) = places.get(place).filter(near) else {
                    continue;
                };
                let first = vertices.len() as u32;
                let before = indices.len();
                for i in 1..points.len() {
                    let next = i % (points.len() - 1) + 1;
                    let middle = (seen[0] + seen[i] + seen[next]) / 3.;
                    let around = [0, i, next].map(|i| (seen[i] - middle).norm());
                    if (up - middle).norm() < arrow_reach + around.into_iter().fold(0., f32::max) {
                        indices.extend([0, i, next].map(|i| first + i as u32));
                    }
                }
                if indices.len() > before {
                    vertices.extend(points.iter().map(|&point| VertexWind::new(point, place)));
                }
            }
        }
        WindMesh {
            winds,
            places,
            vertices,
            indices,
        }
    }

    /// Lays every `Facet` on the ground, seen from the center of the planet: cuts it along
    /// the triangles of the ground, so that no part of it runs under or over them. Returns
    /// the pieces in the order of their shapes, as a `Vec<VertexColor>` of triangles turned
    /// outwards.
    fn drape(&self, shapes: &[Facet]) -> Vec<VertexColor> {
        /// Side of a cube relative to the largest region: the fastest one measured.
        const CUBE_SIDE: f32 = 3.;

        // Where a point is seen from the center, on a sphere of radius 1.
        let seen = |point: Vec3| point.normalize();
        // Regions by the cube their site is seen in, with where the site is seen and how far
        // around it the region reaches.
        let reaches = (0..self.sites.len()).map(|id| {
            let site = seen(self.sites[id]);
            let outline = self.outline(id).iter();
            let reach = outline.map(|&point| (seen(point) - site).norm());
            (site, reach.fold(0., f32::max))
        });
        let reaches: Vec<(Vec3, f32)> = reaches.collect();
        let width = reaches.iter().map(|reach| reach.1);
        let width = width.fold(f32::EPSILON, f32::max);
        // Wider than the regions: most of the cubes of small ones would be empty.
        let side = CUBE_SIDE * width;
        let cube = |point: Vec3| [point.x, point.y, point.z].map(|v| (v / side).floor() as i32);
        let mut cubes: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
        for (id, (site, _)) in reaches.iter().enumerate() {
            cubes.entry(cube(*site)).or_default().push(id);
        }

        // Kept from one piece to the next: there are too many to allocate each.
        let (mut piece, mut spare) = (vec![], vec![]);
        let mut vertices = vec![];
        for &(points, color) in shapes {
            let corners = points.map(seen);
            let middle = (corners[0] + corners[1] + corners[2]) / 3.;
            let around = corners.iter().map(|corner| (corner - middle).norm());
            let around = around.fold(0., f32::max);
            let (low, high) = (
                middle.add_scalar(-around - width),
                middle.add_scalar(around + width),
            );
            let (low, high) = (cube(low), cube(high));
            let keys = (low[0]..=high[0]).flat_map(|x| {
                (low[1]..=high[1]).flat_map(move |y| (low[2]..=high[2]).map(move |z| [x, y, z]))
            });
            for &region in keys.filter_map(|key| cubes.get(&key)).flatten() {
                let (site, reach) = reaches[region];
                if (site - middle).norm() > reach + around {
                    continue;
                }
                let outline = self.outline(region);
                for (i, &from) in outline.iter().enumerate() {
                    let ground = [self.sites[region], from, outline[(i + 1) % outline.len()]];
                    let Some(plane) = Tangent::over(ground) else {
                        continue;
                    };
                    // Nothing of what lies on the other side of the planet.
                    if !points.iter().all(|&point| plane.faces(point)) {
                        continue;
                    }
                    piece.clear();
                    piece.extend(points.map(|point| plane.sees(point)));
                    clip(
                        &mut piece,
                        &mut spare,
                        ground.map(|point| plane.sees(point)),
                    );
                    // A convex piece is a fan of triangles around its first point.
                    for i in 2..piece.len() {
                        let triangle = [0, i - 1, i].map(|i| {
                            let point = plane.ground_at(piece[i]);
                            VertexColor::new(point.x, point.y, point.z, color)
                        });
                        vertices.extend(triangle);
                    }
                }
            }
        }
        vertices
    }

    /// Draws the rivers on the ground: a `Vec<VertexColor>` of triangles turned outwards,
    /// along the irregular line of every edge a river flows down. Each one lies on a
    /// triangle of the ground, so that nothing has to be cut. `cell_side: f32` is the side
    /// of a cell in map units.
    fn rivers(&self, cell_side: f32) -> Vec<VertexColor> {
        let color: [f32; 3] = FRESH_WATER_COLOR.into();
        let points = self.river_points(cell_side).into_iter();
        let places = points.map(|point| {
            let [from, towards] =
                [point.from, point.towards].map(|at| self.place(point.region, at));
            from + (towards - from) * point.ratio
        });
        places
            .map(|point| VertexColor::new(point.x, point.y, point.z, color))
            .collect()
    }

    /// What every vertex of the `rivers` follows over the year, in their order, from the
    /// `seasons` of the ground: they freeze with the ground under them, in the same light, and
    /// with the lakes they cross. They keep the temperature of their place over the year while
    /// their width changes: it is the same within a fraction of `MELTING`.
    fn river_seasons(&self, seasons: &[VertexSeason], cell_side: f32) -> Vec<VertexRiver> {
        let ice: [f32; 3] = Biome::Ice.color().into();
        let points = self.river_points(cell_side).into_iter();
        let rivers = points.map(|point| {
            let first = self.starts[point.region] + point.region;
            let [from, towards] = [point.from, point.towards].map(|at| &seasons[first + at]);
            let mix = |from: f32, to: f32| from + (to - from) * point.ratio;
            let waves = [0, 1, 2].map(|i| mix(from.waves[i], towards.waves[i]));
            let ice = lit_by(ice, mix(from.light, towards.light));
            VertexRiver::new(
                waves,
                ice,
                self.place(point.region, point.from),
                point.widths,
            )
        });
        rivers.collect()
    }

    /// Place of a vertex of the ground of a region: its site, then the points around it.
    fn place(&self, region: usize, vertex: usize) -> Vec3 {
        match vertex {
            0 => self.sites[region],
            _ => self.outline(region)[vertex - 1],
        }
    }

    /// Points of the triangles of the `rivers`, three each.
    fn river_points(&self, cell_side: f32) -> Vec<BankPoint> {
        let widths = seasonal_widths(self.graph, cell_side);
        let mut points = vec![];
        let corners = self.graph.corners.iter().enumerate();
        for (id, corner) in corners.filter(|(_, corner)| corner.river_flow > 0) {
            let Some(next) = corner.downhill else {
                continue;
            };
            let half_width = river_width(corner.river_flow, cell_side) / 2.;
            // It goes little by little to what it becomes further down, but never gets thinner.
            let widest = [0, 1].map(|i| widths[id][i].max(widths[next][i]));
            let other = &self.graph.corners[next];
            // The bank of the river in each of the two cells along the edge.
            let banks = corner.touches.iter().filter(|r| other.touches.contains(r));
            for &region in banks {
                let ends = [(id, widths[id]), (next, widest)];
                self.bank(region, ends, half_width, &mut points);
            }
        }
        points
    }

    /// Adds the half of a river lying in a region, along its edge between two corners given
    /// by their ids, with what multiplies its width there at both solstices: `half_width: f32`
    /// wide towards its site over the year, and rounded at both ends.
    fn bank(
        &self,
        region: usize,
        ends: [(usize, [f32; 2]); 2],
        half_width: f32,
        points: &mut Vec<BankPoint>,
    ) {
        /// Place of the site among the vertices of the ground of a region.
        const SITE: usize = 0;

        let [(id, upstream), (next, downstream)] = ends;
        let mut sides = edge_corners(&self.graph.regions[region]).enumerate();
        let side = sides.find(|&(_, ends)| ends == [id, next] || ends == [next, id]);
        let Some((side, [first, _])) = side else {
            return;
        };
        // Around the region, the edge may go up the river.
        let (start, end) = match first == id {
            true => (upstream, downstream),
            false => (downstream, upstream),
        };
        // Points of the edge around the site, then the one before and the one after it.
        let count = self.outline(region).len();
        let at = |i: usize| 1 + (side * self.segments + i) % count;
        let edge = |i: usize| BankPoint {
            region,
            from: at(i),
            towards: SITE,
            ratio: 0.,
            widths: [1.; 2],
        };
        // As far as the river goes from a point of its edge towards another point, and never
        // past it: the river would leave its triangle of the ground.
        let reach = |i: usize, towards: usize| {
            let way = self.place(region, towards) - self.place(region, at(i));
            let whole = half_width / way.norm().max(f32::MIN_POSITIVE);
            let ratio = whole.min(1.);
            let along = i as f32 / self.segments as f32;
            let widths = [0, 1].map(|solstice| {
                let (start, end) = (start[solstice], end[solstice]);
                let width = start + (end - start) * along;
                (whole * width).min(1.) / ratio
            });
            BankPoint {
                towards,
                ratio,
                widths,
                ..edge(i)
            }
        };
        for i in 0..self.segments {
            let (from, to) = (edge(i), edge(i + 1));
            let (inner_from, inner_to) = (reach(i, SITE), reach(i + 1, SITE));
            points.extend([from, to, inner_to, from, inner_to, inner_from]);
        }
        let (first, last) = (0, self.segments);
        let (before, after) = (at(count - 1), at(self.segments + 1));
        points.extend([edge(first), reach(first, SITE), reach(first, before)]);
        points.extend([edge(last), reach(last, after), reach(last, SITE)]);
    }
}

/// The plane touching the planet over a triangle of the ground: seen from the center of
/// the planet, straight lines stay straight on it.
struct Tangent {
    up: Vec3,
    east: Vec3,
    north: Vec3,
    /// Normal of the triangle, and how far along it the triangle is from the center.
    normal: Vec3,
    height: f32,
}

impl Tangent {
    /// Plane over a triangle turned outwards: `None` when the triangle is seen edge-on
    /// from the center, or has no area.
    fn over([a, b, c]: [Vec3; 3]) -> Option<Self> {
        let normal = (b - a).cross(&(c - a));
        let up = (a + b + c).normalize();
        let east = (b - a - up * (b - a).dot(&up)).try_normalize(f32::EPSILON)?;
        (normal.dot(&up) > f32::EPSILON).then(|| Self {
            up,
            east,
            north: up.cross(&east),
            normal,
            height: a.dot(&normal),
        })
    }

    /// Whether a `point: Vec3` is on the side of the planet of the plane.
    fn faces(&self, point: Vec3) -> bool {
        point.dot(&self.up) > f32::EPSILON
    }

    /// Where a `point: Vec3` it `faces` is seen on the plane, as a `Vec2`.
    fn sees(&self, point: Vec3) -> Vec2 {
        let point = point / point.dot(&self.up);
        Vec2::new(point.dot(&self.east), point.dot(&self.north))
    }

    /// Point of the triangle seen at a `point: Vec2` of the plane, as a `Vec3`.
    fn ground_at(&self, point: Vec2) -> Vec3 {
        let towards = self.up + self.east * point.x + self.north * point.y;
        towards * (self.height / towards.dot(&self.normal))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::{HashMap, HashSet};
    use std::f32::consts::TAU;
    use std::sync::LazyLock;

    use math::biomes::{Biome, FRESH_WATER_COLOR};
    use math::boundaries::BoundaryKind;
    use math::climate::{sun_of, FREEZING};
    use math::color::PresetColors;
    use math::currents::Current;
    use math::glm::{Vec2, Vec3};
    use math::graph::{MapGraph, Region};
    use math::map::{new_map, Map, MapSettings, MapShape, ReliefSource};
    use math::sphere::PLANET_RADIUS;
    use math::volcanoes::Volcano;
    use math::wind::PlanetWinds;
    use math::Boundary;

    use super::{is_soft, Globe};
    use crate::edges::EdgeLines;
    use crate::mesh::{edge_corners, river_width, IndexedMesh, MapColors, MapMesh};
    use crate::relief::MAX_HEIGHT;
    use crate::view::{boundary_color, temperature_color, volcano_color, Look, View};
    use crate::{State, VertexColor, VertexSeason};

    /// A planet raised by its plates, then worn by the water, without any volcano: their
    /// marks, which cover the plates, have their own tests on `volcanic_planet`.
    fn plate_planet(seed: u64, size: u32) -> Map {
        let settings = MapSettings {
            seed,
            size,
            shape: MapShape::Planet,
            relief: ReliefSource::Tectonic,
            erosion: 1.,
            wind: 0.7,
            ..MapSettings::default()
        };
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        new_map(boundary, settings)
    }

    /// A point of the planet, brought back on its sphere along its radius.
    fn level(point: Vec3) -> Vec3 {
        point.normalize() * PLANET_RADIUS
    }

    /// Triangles brought back on the sphere of the planet: what they cover, seen from above.
    fn levelled(vertices: &[VertexColor]) -> Vec<VertexColor> {
        let level = |v: &VertexColor| {
            let point = level(position(v));
            VertexColor::new(point.x, point.y, point.z, v.color)
        };
        vertices.iter().map(level).collect()
    }

    /// Distance from a point to the straight line between two others.
    fn away(point: Vec3, [from, to]: [Vec3; 2]) -> f32 {
        let along = to - from;
        let share = (point - from).dot(&along) / along.norm_squared().max(f32::MIN_POSITIVE);
        (point - from - along * share.clamp(0., 1.)).norm()
    }

    #[test]
    fn the_plates_show_on_the_globe() {
        /// Width of the black line between two plates and of the strips along it, length
        /// of the fastest arrow and half the width of its base for each unit of length:
        /// those of a flat map.
        const LINE: f32 = 0.3;
        const STRIP: f32 = 0.6;
        const ARROW: f32 = 6.;
        const HALF_BASE: f32 = 0.15;
        let (black, white): ([f32; 3], [f32; 3]) =
            (PresetColors::BLACK.into(), PresetColors::WHITE.into());
        let strip_colors = BoundaryKind::ALL.map(boundary_color);

        // Whatever raises a planet, it has plates to show.
        let noise = MapMesh::new(&PLANETS[0], Look::new(View::Plates, true));
        assert!(
            !noise.layers.is_empty(),
            "nothing of the plates of a planet"
        );

        let planets = (1..=20).map(|seed| (seed, 64)).chain([(1, 128)]);
        let planets: Vec<Map> = std::thread::scope(|scope| {
            let planets: Vec<_> = planets
                .map(|(seed, size)| scope.spawn(move || plate_planet(seed, size)))
                .collect();
            planets.into_iter().map(|p| p.join().unwrap()).collect()
        });
        let (mut edges, mut sides, mut held, mut arrows) = (0, 0, 0, 0);
        let (mut facing, mut crossed) = (0, 0);
        for map in &planets {
            let name = name(map);
            let graph = map.graph();
            let mesh = MapMesh::new(map, Look::new(View::Plates, true));
            let ground = Surface::new(&mesh.ground.unrolled());

            // Everything lies on the ground and faces the sky, each shape in one colour.
            assert_eq!(mesh.layers.len() % 3, 0, "{name}");
            for triangle in mesh.layers.chunks(3) {
                let points = [0, 1, 2].map(|i| position(&triangle[i]));
                ground.assert_holds(&points, &format!("{name}: plate layer"));
                let [a, b, c] = points;
                let outwards = (b - a).cross(&(c - a)).dot(&(a + b + c).normalize()) / 2.;
                assert!(
                    outwards > -1e-5,
                    "{name}: seen from inside the planet, {outwards} at {a:?}"
                );
                let color = triangle[0].color;
                assert!(triangle.iter().all(|vertex| vertex.color == color));
            }
            // The strips first, the black lines over them, the arrows over everything:
            // told apart by their place, as the strip of a transform is as white as an
            // arrow.
            let is_black = |vertex: &VertexColor| vertex.color == black;
            let first = mesh.layers.iter().position(is_black);
            let first = first.unwrap_or_else(|| panic!("{name}: no line between the plates"));
            let last = mesh.layers.iter().rposition(is_black).unwrap() + 1;
            let (below, above) = (&mesh.layers[..first], &mesh.layers[last..]);
            assert!(
                mesh.layers[first..last].iter().all(is_black),
                "{name}: lines"
            );
            for vertex in below {
                let color = vertex.color;
                assert!(
                    strip_colors.contains(&color),
                    "{name}: {color:?} under the lines is no kind of boundary"
                );
            }
            assert!(above.iter().all(|v| v.color == white), "{name}: arrows");
            let lines = levelled(&mesh.layers[first..last]);
            let (strips, tips) = (levelled(below), levelled(above));
            let covered = |surface: &Surface, point: Vec3| surface.gap(level(point)).abs() < 0.02;

            // The straight edges between two plates, and both of their sides.
            let ends_of = |corners: [usize; 2]| corners.map(|id| graph.corners[id].pos);
            let chords: Vec<[Vec3; 2]> = graph.plate_edges().map(|e| ends_of(e.corners)).collect();
            assert!(chords.len() > 300, "{name}: {} edges", chords.len());
            let line = Surface::new(&lines);
            let strip_of = strip_colors.map(|color| {
                let same: Vec<_> = strips
                    .iter()
                    .filter(|v| v.color == color)
                    .copied()
                    .collect();
                Surface::new(&same)
            });
            for edge in graph.plate_edges() {
                let [from, to] = ends_of(edge.corners);
                let middle = (from + to) / 2.;
                let along = (to - from).normalize();
                let across = along.cross(&middle.normalize());
                // The black line: all along the straight edge, at its whole width, which
                // a line following the irregular edge of the cells would leave.
                for share in [0.1, 0.3, 0.5, 0.7, 0.9] {
                    let point = from + (to - from) * share;
                    for side in [-0.4, 0., 0.4] {
                        assert!(
                            covered(&line, point + across * (side * LINE)),
                            "{name}: no line at {point:?}, {side} of its width aside"
                        );
                    }
                }
                edges += 1;
                // The strips: on each side, the kind of the boundary of its cell.
                for id in edge.regions {
                    let region = &graph.regions[id];
                    let kind = region.boundary.expect("a cell by another plate").kind;
                    let inwards = across * across.dot(&(region.site - middle)).signum();
                    let strip_for = |kind: BoundaryKind| {
                        &strip_of[BoundaryKind::ALL.iter().position(|&k| k == kind).unwrap()]
                    };
                    let inside = middle + inwards * (STRIP / 4.);
                    sides += 1;
                    held += usize::from(covered(strip_for(kind), inside));
                    // Never the kind of the cell of the other side.
                    for other in edge.regions.into_iter().filter(|&other| other != id) {
                        let other = graph.regions[other].boundary.expect("a boundary").kind;
                        if other != kind {
                            facing += 1;
                            crossed += usize::from(covered(strip_for(other), inside));
                        }
                    }
                }
            }
            // Nothing of them away from these edges: the corners of a line reach half its
            // width past both ends, and a strip is as deep as wide.
            let far = |vertices: &[VertexColor]| {
                let far = vertices.iter().map(|vertex| {
                    let point = position(vertex);
                    let nearest = chords.iter().map(|&chord| away(point, chord));
                    nearest.fold(f32::MAX, f32::min)
                });
                far.fold(0., f32::max)
            };
            let (line_reach, strip_reach) = (far(&lines), far(&strips));
            assert!(
                line_reach < LINE / 2. * 2f32.sqrt() + 0.02,
                "{name}: a line {line_reach} away from the edges"
            );
            assert!(
                strip_reach < STRIP + 0.03,
                "{name}: a strip {strip_reach} away from the edges"
            );

            // The arrows: one per plate, from its centre, the way it goes there, which
            // touches the planet: the flat arrow of the plane touching the planet at the
            // centre, seen from the centre of the planet.
            assert_eq!(graph.plates.len(), 12, "{name}");
            let arrow = Surface::new(&tips);
            for plate in &graph.plates {
                let (center, velocity) = (plate.center, plate.velocity);
                let up = center.normalize();
                let speed = velocity.norm();
                assert!(speed > 0.1, "{name}: a still plate");
                assert!(
                    velocity.dot(&up).abs() < 1e-3,
                    "{name}: an arrow in the sky"
                );
                for share in [0.05, 0.5, 0.9] {
                    let point = center + velocity * (ARROW * share);
                    assert!(
                        covered(&arrow, point),
                        "{name}: no arrow {share} of the way from {center:?}"
                    );
                }
                arrows += 1;
            }
            for vertex in &tips {
                let point = position(vertex);
                let on_an_arrow = graph.plates.iter().any(|plate| {
                    let (center, velocity) = (plate.center, plate.velocity);
                    let (up, speed) = (center.normalize(), velocity.norm());
                    let ahead = velocity / speed;
                    // Where the plane touching the planet at the centre is seen there.
                    let seen = point * (PLANET_RADIUS / point.dot(&up).max(1.));
                    let (along, aside) = ((seen - center).dot(&ahead), up.cross(&ahead));
                    let length = ARROW * speed;
                    let width = HALF_BASE * (length - along);
                    (-0.03..=length + 0.03).contains(&along)
                        && (seen - center).dot(&aside).abs() <= width + 0.03
                });
                assert!(
                    on_an_arrow,
                    "{name}: white away from any arrow at {point:?}"
                );
            }

            // Another view of the same globe: its colours alone bring the same plates.
            let colors = MapColors::new(map, Look::new(View::Plates, true));
            let raw = |vertices: &[VertexColor]| -> Vec<_> {
                vertices.iter().map(|v| (v.position, v.color)).collect()
            };
            assert!(raw(&colors.layers) == raw(&mesh.layers), "{name}: colours");
            assert_eq!(colors.ground.len(), mesh.ground.vertices.len(), "{name}");
            // The other views keep their rivers, and nothing of the plates.
            let rivers = MapMesh::new(map, Look::new(View::Biomes, true)).layers;
            let water: [f32; 3] = FRESH_WATER_COLOR.into();
            assert!(!rivers.is_empty(), "{name}: no river");
            assert!(rivers.iter().all(|vertex| vertex.color == water), "{name}");
        }
        let share = held as f32 / sides as f32;
        println!(
            "{edges} edges, {arrows} arrows, {held} sides of {sides} under their strip: {share:.4}"
        );
        assert!(
            edges > 8000 && arrows == 21 * 12,
            "{edges} edges, {arrows} arrows"
        );
        // Small cells zigzag within the strip, which thins it here and there.
        assert!(share >= 0.9, "{held} sides of {sides} under their strip");
        println!("{crossed} sides of {facing} under the strip of the other side");
        assert!(facing > 2000, "{facing} sides facing another kind");
        assert!(
            crossed * 20 <= facing,
            "{crossed} sides of {facing} under the other strip"
        );
    }

    /// Color of the last triangle of `layers` drawn over a `place: Vec3` of the planet, seen
    /// from its center: the one that shows there, as the layers are painted in their order.
    fn shown_at(layers: &[VertexColor], place: Vec3) -> Option<[f32; 3]> {
        let mut covering = layers.chunks(3).filter(|triangle| {
            let [a, b, c] = [0, 1, 2].map(|i| position(&triangle[i]));
            let normal = (b - a).cross(&(c - a));
            let area = normal.norm_squared();
            // The cuts leave splinters without any area, which show nothing, and so do the
            // pieces seen edge-on.
            let facing = normal.dot(&place);
            if area < 1e-12 || facing < 1e-3 * area.sqrt() * place.norm() {
                return false;
            }
            // Where the place is seen on the triangle, then its share of each side: a
            // splinter only covers what lies on it, however thin.
            let seen = place * (a.dot(&normal) / facing);
            let share = |from: Vec3, to: Vec3| (to - from).cross(&(seen - from)).dot(&normal);
            // The place is often the corner of several pieces.
            [share(a, b), share(b, c), share(c, a)]
                .iter()
                .all(|share| share / area >= -1e-3)
        });
        covering.next_back().map(|triangle| triangle[0].color)
    }

    /// Two directions touching the planet at a `place: Vec3`, at a right angle.
    fn tangents(place: Vec3) -> [Vec3; 2] {
        let up = place.normalize();
        let helper = if up.x.abs() < 0.9 {
            Vec3::x()
        } else {
            Vec3::y()
        };
        let east = up.cross(&helper).normalize();
        [east, up.cross(&east)]
    }

    /// Checks the marks of the volcanoes among the layers of the plates of a globe: a disc
    /// in the color of each volcano out of the water, 0.65 wide around its site and ringed
    /// with white up to 0.95, on the `ground`; nothing over the others, nor anywhere else.
    /// Returns the numbers of marks of active and of extinct volcanoes.
    fn assert_marks(
        graph: &MapGraph,
        layers: &[VertexColor],
        ground: &Surface,
        name: &str,
    ) -> [usize; 2] {
        let white: [f32; 3] = PresetColors::WHITE.into();
        let marks = [true, false].map(volcano_color);
        let site = |volcano: &Volcano| graph.regions[volcano.region].site;
        let (sunk, shown): (Vec<&Volcano>, Vec<&Volcano>) = graph
            .volcanoes
            .iter()
            .partition(|v| graph.regions[v.region].water);
        for volcano in &shown {
            let place = site(volcano);
            let color = shown_at(layers, place);
            let expected = Some(volcano_color(volcano.active));
            assert_eq!(color, expected, "{name}: no mark over {volcano:?}");
            let [east, north] = tangents(place);
            for turn in 0..8 {
                let (sin, cos) = (std::f32::consts::TAU * turn as f32 / 8.).sin_cos();
                let aside = east * cos + north * sin;
                let color = shown_at(layers, place + aside * 0.5);
                assert_eq!(color, expected, "{name}: thin mark over {volcano:?}");
                let ring = shown_at(layers, place + aside * 0.8);
                assert_eq!(ring, Some(white), "{name}: no ring around {volcano:?}");
            }
        }
        for volcano in &sunk {
            let color = shown_at(layers, site(volcano));
            assert!(
                color.is_none_or(|color| !marks.contains(&color)),
                "{name}: a mark over the water of {volcano:?}"
            );
        }
        // Every piece of a mark lies on the ground, faces the sky and stays within its disc.
        let mut pieces = 0;
        for triangle in layers.chunks(3) {
            if !marks.contains(&triangle[0].color) {
                continue;
            }
            pieces += 1;
            let points = [0, 1, 2].map(|i| position(&triangle[i]));
            ground.assert_holds(&points, &format!("{name}: mark"));
            let [a, b, c] = points;
            let outwards = (b - a).cross(&(c - a)).dot(&(a + b + c).normalize());
            assert!(
                outwards > -1e-5,
                "{name}: a mark seen from inside, at {a:?}"
            );
            let of = shown.iter().find(|volcano| {
                let reach = |point: Vec3| (level(point) - site(volcano)).norm();
                volcano_color(volcano.active) == triangle[0].color
                    && points.iter().all(|&point| reach(point) < 0.65 + 0.02)
            });
            assert!(
                of.is_some(),
                "{name}: a mark away from any volcano at {a:?}"
            );
        }
        assert!(
            pieces >= 12 * shown.len(),
            "{name}: {pieces} pieces of marks"
        );
        [true, false].map(|active| shown.iter().filter(|v| v.active == active).count())
    }

    /// A planet as the app generates it, with every volcano of its boundaries.
    fn volcanic_planet(seed: u64, size: u32) -> Map {
        let settings = MapSettings {
            seed,
            size,
            shape: MapShape::Planet,
            relief: ReliefSource::Tectonic,
            erosion: 1.,
            volcano_share: 1.,
            hotspot_count: 3,
            wind: 0.7,
            ..MapSettings::default()
        };
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        new_map(boundary, settings)
    }

    #[test]
    fn the_volcanoes_show_on_the_globe() {
        let planets = (1..=20).map(|seed| (seed, 64)).chain([(1, 128)]);
        let planets: Vec<Map> = std::thread::scope(|scope| {
            let planets: Vec<_> = planets
                .map(|(seed, size)| scope.spawn(move || volcanic_planet(seed, size)))
                .collect();
            planets.into_iter().map(|p| p.join().unwrap()).collect()
        });
        let lava: [f32; 3] = Biome::Lava.color().into();
        let marks = [true, false].map(volcano_color);
        let (mut craters, mut active, mut extinct, mut hidden) = (0, 0, 0, 0);
        for map in &planets {
            let name = name(map);
            let graph = map.graph();

            // The craters of lava of the view of the biomes: over every active volcano away
            // from the water, and never on the coast.
            let biomes = MapMesh::new(map, Look::new(View::Biomes, true));
            let cells = graph.regions.iter().zip(fans(map, &biomes.ground));
            for (id, (region, fan)) in cells.enumerate() {
                let mut around = region.neighbors.iter().map(|&i| &graph.regions[i]);
                let volcano = graph.volcanoes.iter().find(|v| v.region == id);
                let expected = volcano.is_some_and(|v| v.active)
                    && !region.water
                    && !around.any(|other| other.water);
                let crater = region.biome == Biome::Lava;
                assert_eq!(crater, expected, "{name}: crater at {:?}", region.site);
                if !crater {
                    continue;
                }
                assert!(!region.coast, "{name}: a crater on the coast");
                craters += 1;
                // Flat, and above the sea: the light leaves the color of the lava.
                let gap = Vec3::from(fan[0].color) - Vec3::from(lava);
                assert!(gap.amax() < 0.01, "{name}: a crater of {:?}", fan[0].color);
                let height = position(&fan[0]).norm() - PLANET_RADIUS;
                assert!(height > 0.05, "{name}: a crater {height} over the sea");
                let rim = fan[1..].iter().map(|v| position(v).norm() - PLANET_RADIUS);
                let rim = rim.fold(0f32, |gap, corner| gap.max((corner - height).abs()));
                assert!(rim < 5e-3, "{name}: a crater {rim} out of level");
            }

            // The marks of the view of the plates, over everything else.
            let plates = MapMesh::new(map, Look::new(View::Plates, true));
            let ground = Surface::new(&plates.ground.unrolled());
            let [lit, out] = assert_marks(graph, &plates.layers, &ground, &name);
            active += lit;
            extinct += out;
            hidden += graph.volcanoes.len() - lit - out;
            // Another view of the same globe: its colours alone bring the same marks.
            let colors = MapColors::new(map, Look::new(View::Plates, true));
            let raw = |vertices: &[VertexColor]| -> Vec<_> {
                vertices.iter().map(|v| (v.position, v.color)).collect()
            };
            assert!(
                raw(&colors.layers) == raw(&plates.layers),
                "{name}: colours"
            );
            // The other views keep their rivers, and no mark.
            for view in [View::Biomes, View::Elevation] {
                let layers = MapMesh::new(map, Look::new(view, true)).layers;
                assert!(!layers.is_empty(), "{name}: no river in {view:?}");
                let marked = layers.iter().any(|v| marks.contains(&v.color));
                assert!(!marked, "{name}: a mark in {view:?}");
            }
        }
        println!("{craters} craters, {active} active and {extinct} extinct marks, {hidden} sunk");
        assert!(craters >= 20, "{craters} craters on 21 planets");
        assert!(
            active >= 20 && extinct >= 20,
            "{active} and {extinct} marks"
        );
        assert!(hidden > 0, "every volcano is out of the water");
    }

    #[test]
    fn the_ice_shows_on_the_globe() {
        let planet = |seed, temperature, tilt| {
            let settings = MapSettings {
                temperature,
                tilt,
                ..*volcanic_planet(seed, 64).settings()
            };
            let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
            new_map(boundary, settings)
        };
        let ice: [f32; 3] = Biome::Ice.color().into();
        let gap = |color: [f32; 3], other: [f32; 3]| (Vec3::from(color) - Vec3::from(other)).amax();
        let (mut frozen, mut craters) = (0, 0);
        for (seed, temperature, tilt) in [(1, 0.5, 23.), (2, 0.5, 23.), (3, 0.2, 90.)] {
            let map = planet(seed, temperature, tilt);
            let name = name(&map);
            let regions = &map.graph().regions;
            let mesh = MapMesh::new(&map, Look::new(View::Biomes, true));
            for (region, fan) in regions.iter().zip(fans(&map, &mesh.ground)) {
                let cold = region.water && region.temperature < FREEZING;
                // The light leaves the color of the ice on its site, whatever its depth.
                let shown = gap(fan[0].color, ice) < 0.01;
                assert_eq!(shown, cold, "{name}: {:?}, {region:?}", fan[0].color);
                if !cold {
                    continue;
                }
                frozen += 1;
                for vertex in &fan {
                    let above = position(vertex).norm() - PLANET_RADIUS;
                    assert!(above.abs() < 1e-3, "{name}: ice {above} over the sea");
                }
            }
            // The climate leaves the rivers, the craters and the layers of the plates alone.
            let warm = planet(seed, 1., tilt);
            let raw = |map: &Map, view| -> Vec<_> {
                let layers = MapMesh::new(map, Look::new(view, true)).layers;
                layers.iter().map(|v| (v.position, v.color)).collect()
            };
            for view in [View::Biomes, View::Plates] {
                assert!(!raw(&map, view).is_empty(), "{name}: {view:?}");
                assert!(raw(&map, view) == raw(&warm, view), "{name}: {view:?}");
            }
            for (region, warm) in regions.iter().zip(&warm.graph().regions) {
                let crater = region.biome == Biome::Lava;
                assert_eq!(crater, warm.biome == Biome::Lava, "{name}: {region:?}");
                craters += usize::from(crater);
            }
        }
        println!("AC-12: {frozen} cells of ice, {craters} craters");
        assert!(frozen > 1000 && craters > 2, "{frozen}, {craters}");

        // Told apart from every other biome, the snow and the lakes above all.
        for biome in Biome::ALL.into_iter().filter(|&b| b != Biome::Ice) {
            let gap = gap(biome.color().into(), ice);
            assert!(gap > 0.15, "the ice looks like {biome:?}: {gap}");
        }
        let gap = gap(temperature_color(FREEZING), ice);
        assert!(gap > 0.15, "the ice looks like the freezing point: {gap}");
    }

    #[test]
    fn the_ground_knows_its_seasons() {
        let bytes = |color: Vec3| <[f32; 3]>::from(color).map(|c| (255. * c).round() as u8);
        let color_of = |biome: Biome| Vec3::from(<[f32; 3]>::from(biome.color()));
        let (mut ice, mut snow, mut tundra, mut slopes) = (0, 0, 0, 0);
        let (mut greener, mut drier) = (0, 0);
        for (seed, tilt) in [(1, 23.), (2, 60.)] {
            let settings = MapSettings {
                tilt,
                ..*volcanic_planet(seed, 64).settings()
            };
            let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
            let map = new_map(boundary, settings);
            let mesh = MapMesh::new(&map, Look::new(View::Biomes, false));
            assert_eq!(mesh.seasons.len(), mesh.ground.vertices.len());
            // The same in every view: only the colors of another one are sent.
            for view in [View::Plates, View::Temperature] {
                let other = MapMesh::new(&map, Look::new(view, false));
                assert!(other.seasons == mesh.seasons, "{view:?}");
            }
            let mut start = 0;
            for region in &map.graph().regions {
                let case = format!("{}, {tilt}°: {region:?}", name(&map));
                let end = start + 1 + 4 * region.corners.len();
                let frozen_now = region.temperature < FREEZING;
                let [cold, warm] = [true, false].map(|frozen| region.biome_when(frozen));
                // The deeper the darker, as over the year.
                let depth = (region.elevation / settings.sea_level).clamp(0., 1.);
                let color = |biome| match biome {
                    Biome::Ocean => color_of(biome) * depth,
                    _ => color_of(biome),
                };
                let vertices = mesh.seasons[start..end].iter();
                let vertices = vertices.zip(&mesh.ground.vertices[start..end]);
                for (place, (season, vertex)) in vertices.enumerate() {
                    // Around its site, a cell follows those by it too.
                    if place == 0 {
                        assert_eq!(season.waves, region.seasonal_waves(), "{case}");
                    }
                    assert!(!region.water || season.light == 1., "{case}: lit water");
                    slopes += usize::from((season.light - 1.).abs() > 0.05);
                    // Around its site, a biome fades into the others: the cells of this size are
                    // too large for any smoothing.
                    if place > 0 && is_soft(region) {
                        continue;
                    }
                    assert_eq!(season.frozen[..3], bytes(color(cold)), "{case}");
                    assert_eq!(season.thawed[..3], bytes(color(warm)), "{case}");
                    let gap = region.rain_gap;
                    for (rain, gap) in [(season.summer, gap), (season.winter, -gap)] {
                        let expected = match region.water {
                            true => bytes(color(warm)),
                            false => bytes(Vec3::from(<[f32; 3]>::from(warm.color_after(gap)))),
                        };
                        assert_eq!(rain[..3], expected, "{case}");
                    }
                    // In the light, the color of the year is that of the ground.
                    let year = if frozen_now {
                        season.frozen
                    } else {
                        season.thawed
                    };
                    for channel in 0..3 {
                        let lit = (year[channel] as f32 / 255. * season.light).min(1.);
                        let gap = (vertex.color[channel] - lit).abs();
                        assert!(gap < 3e-3, "{case}: {:?}, not {lit}", vertex.color);
                    }
                }
                ice += usize::from(cold == Biome::Ice && warm == Biome::Ocean);
                snow += usize::from(cold == Biome::Snow);
                let vertex = &mesh.seasons[start];
                greener += usize::from(vertex.summer != vertex.thawed && region.rain_gap > 0.);
                drier += usize::from(vertex.summer != vertex.thawed && region.rain_gap < 0.);
                tundra += usize::from(cold == Biome::Snow && warm == Biome::Tundra);
                start = end;
            }
            assert_eq!(start, mesh.seasons.len());
        }
        println!("{ice} oceans, {snow} snowy lands, {tundra} of tundra, {slopes} slopes");
        for count in [ice, snow, tundra, slopes, greener, drier] {
            assert!(count > 20, "{count} cells of a kind");
        }

        // A flat map has none.
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        let flat = new_map(boundary, MapSettings::default());
        for in_relief in [false, true] {
            let mesh = MapMesh::new(&flat, Look::new(View::Biomes, in_relief));
            assert!(mesh.seasons.is_empty());
        }
    }

    /// The land fades from a biome to another, without any seam between two cells, and nothing
    /// else does.
    #[test]
    fn the_biomes_fade_into_each_other() {
        let colors = |season: &VertexSeason| {
            let colors = [season.frozen, season.thawed, season.summer, season.winter];
            colors.map(|color| [0, 1, 2].map(|channel| f32::from(color[channel])))
        };
        let gap = |a: [[f32; 3]; 4], b: [[f32; 3]; 4]| {
            let pairs = a.into_iter().flatten().zip(b.into_iter().flatten());
            pairs.map(|(a, b)| (a - b).abs()).fold(0., f32::max)
        };
        let mean = |colors: &[[[f32; 3]; 4]]| -> [[f32; 3]; 4] {
            let sum = |i: usize, j: usize| colors.iter().map(|color| color[i][j]).sum::<f32>();
            std::array::from_fn(|i| std::array::from_fn(|j| sum(i, j) / colors.len() as f32))
        };
        // The colors at the sites are those of the biomes on the first planet, and smoothed once
        // on the second one, whose cells are smaller, but for the narrow biomes.
        let narrow = [Biome::Oasis, Biome::Beach, Biome::Scorched];
        let mut lava = 0;
        for (size, smoothed) in [(128, false), (192, true)] {
            let map = &volcanic_planet(3, size);
            let graph = map.graph();
            let seasons = MapMesh::new(map, Look::new(View::Biomes, false)).seasons;
            let segments = EdgeLines::new(map).segments();
            let starts = starts(graph, segments);
            assert_eq!(starts[graph.regions.len()], seasons.len());
            // Those of a cell alone, as the shader has them.
            let own = |id: usize| {
                let region = &graph.regions[id];
                let thawed = region.biome_when(false);
                let gap = region.rain_gap;
                let colors = [
                    region.biome_when(true).color(),
                    thawed.color(),
                    thawed.color_after(gap),
                    thawed.color_after(-gap),
                ];
                colors.map(|color| <[f32; 3]>::from(color).map(|channel| 255. * channel))
            };
            let site = |id: usize| colors(&seasons[starts[id]]);

            let (mut shared, mut faded, mut changed) = (0, 0, 0);
            let mut fading = vec![];
            for (id, region) in graph.regions.iter().enumerate() {
                let case = format!("{size}: {region:?}");
                let vertices = &seasons[starts[id]..starts[id + 1]];
                let sharp = region.water || region.biome == Biome::Lava;
                assert_eq!(is_soft(region), !sharp, "{case}");
                if !is_soft(region) {
                    assert!(vertices.iter().all(|v| colors(v) == site(id)), "{case}");
                    if region.is_land() {
                        assert!(gap(site(id), own(id)) <= 0.51, "{case}: {:?}", site(id));
                        lava += 1;
                    }
                    continue;
                }
                let mut around = vec![own(id)];
                if smoothed && !narrow.contains(&region.biome) {
                    let soft = region.neighbors.iter().copied();
                    around.extend(soft.filter(|&r| is_soft(&graph.regions[r])).map(own));
                }
                let expected = mean(&around);
                assert!(gap(site(id), expected) <= 0.51, "{case}: {:?}", site(id));
                changed += usize::from(gap(site(id), own(id)) > 1.);
                let outline = &vertices[1..];
                for (i, ends) in edge_corners(region).enumerate() {
                    // At a corner, as much of each of the cells that fade.
                    let around = graph.corners[ends[0]].touches.into_iter();
                    let around = around.filter(|&r| is_soft(&graph.regions[r])).map(site);
                    let expected = mean(&around.collect::<Vec<_>>());
                    let at = |step: usize| colors(&outline[(segments * i + step) % outline.len()]);
                    let corner = at(0);
                    assert!(
                        gap(corner, expected) <= 1.01,
                        "{case}: {corner:?}, not {expected:?}"
                    );
                    // Then evenly to the next one.
                    for step in 1..segments {
                        let mut ends = vec![corner; segments - step];
                        ends.extend(vec![at(segments); step]);
                        let expected = mean(&ends);
                        assert!(gap(at(step), expected) <= 1.01, "{case}: not {expected:?}");
                    }
                    if gap(corner, site(id)) > 10. {
                        faded += 1;
                        fading.push(region.biome);
                    }

                    let (other, far) = other_side(graph, (id, i), segments);
                    if !is_soft(&graph.regions[other]) {
                        continue;
                    }
                    for (step, vertex) in far.into_iter().enumerate() {
                        let there = &seasons[starts[other] + vertex];
                        let seam = gap(at(step), colors(there));
                        assert!(seam <= 1., "{case}: a seam of {seam}");
                    }
                    shared += 1;
                }
            }
            println!("{size}: {shared} shared edges, {faded} faded corners, {changed} sites");
            assert!(shared > 1000 && faded > 1000, "{size}");
            assert_eq!(changed > 1000, smoothed, "{size}: {changed} smoothed sites");
            for biome in narrow {
                let count = fading.iter().filter(|&&other| other == biome).count();
                assert!(count > 20, "{size}: {count} faded corners of {biome:?}");
            }
        }
        assert!(lava > 0, "no lava");
    }

    /// The region on the other side of the edge `i` of a region, both given as `(id, i)`, then its
    /// vertices along this edge, from the first corner to the second one as this region has them:
    /// the site of a region is its vertex 0.
    fn other_side(
        graph: &MapGraph,
        (id, i): (usize, usize),
        segments: usize,
    ) -> (usize, Vec<usize>) {
        let region = &graph.regions[id];
        let ends = edge_corners(region).nth(i).unwrap();
        let other = region.neighbors[(i + 1) % region.neighbors.len()];
        let there = &graph.regions[other];
        // The same line, the other way round.
        let mut edges = edge_corners(there);
        let j = edges.position(|[from, to]| [to, from] == ends).unwrap();
        let count = segments * there.corners.len();
        let vertices = (0..=segments).map(|step| 1 + (segments * (j + 1) - step) % count);
        (other, vertices.collect())
    }

    /// The limit of the frost crosses the land, and the water, without any seam between two cells,
    /// but never from one to the other: the coast stays sharp.
    #[test]
    fn the_frost_crosses_the_cells() {
        let gap = |a: [f32; 3], b: [f32; 3]| {
            let pairs = a.into_iter().zip(b);
            pairs.map(|(a, b)| (a - b).abs()).fold(0., f32::max)
        };
        let volcanic = |region: &Region| matches!(region.biome, Biome::Scorched | Biome::Lava);
        for (seed, size) in [(1, 64), (3, 128), (3, 192)] {
            let map = &volcanic_planet(seed, size);
            let graph = map.graph();
            let seasons = MapMesh::new(map, Look::new(View::Biomes, false)).seasons;
            let segments = EdgeLines::new(map).segments();
            let starts = starts(graph, segments);
            // Mean of the waves of the cells around a corner, the land or the water ones.
            let around = |corner: usize, water: bool| {
                let touches = graph.corners[corner].touches.iter();
                let same = touches.map(|&id| &graph.regions[id]);
                let same = same.filter(|r| r.water == water && !volcanic(r));
                let waves: Vec<_> = same.map(|r| r.seasonal_waves()).collect();
                [0, 1, 2].map(|i| waves.iter().map(|w| w[i]).sum::<f32>() / waves.len() as f32)
            };
            let (mut shared, mut coasts, mut crossed) = ([0; 2], 0, 0);
            let (mut rocks, mut craters) = (0, 0);
            for (id, region) in graph.regions.iter().enumerate() {
                let case = format!("{seed}, {size}: {region:?}");
                let vertices = &seasons[starts[id]..starts[id + 1]];
                // The middle of a cell freezes when the cell does.
                assert_eq!(vertices[0].waves, region.seasonal_waves(), "{case}");
                // Only the rock of the volcanoes is not crossed.
                let rock = region.biome == Biome::Scorched;
                assert!(
                    vertices.iter().all(|v| (v.frozen[3] == 0) == rock),
                    "{case}"
                );
                rocks += usize::from(rock);
                let outline = &vertices[1..];
                for (i, ends) in edge_corners(region).enumerate() {
                    let at = |step: usize| outline[(segments * i + step) % outline.len()].waves;
                    if !volcanic(region) {
                        let [from, to] = ends.map(|corner| around(corner, region.water));
                        for step in 0..segments {
                            let ratio = step as f32 / segments as f32;
                            let expected = [0, 1, 2].map(|i| from[i] + ratio * (to[i] - from[i]));
                            assert!(gap(at(step), expected) < 1e-5, "{case}: {:?}", at(step));
                        }
                        crossed += usize::from(gap(from, region.seasonal_waves()) > 1e-3);
                    }

                    let (other, far) = other_side(graph, (id, i), segments);
                    let there = &graph.regions[other];
                    let far = far.into_iter().enumerate();
                    let seams = far
                        .map(|(step, vertex)| gap(at(step), seasons[starts[other] + vertex].waves));
                    let seam = seams.fold(0., f32::max);
                    craters += usize::from(volcanic(region) && volcanic(there));
                    if there.water == region.water {
                        assert!(seam < 1e-5, "{case}: a seam of {seam}");
                        shared[usize::from(region.water)] += 1;
                    } else {
                        coasts += usize::from(seam > 1e-3);
                    }
                }
            }
            println!("{seed}, {size}: {shared:?} shared edges, {coasts} coasts, {crossed} corners");
            assert!(shared.iter().all(|&count| count > 1000), "{shared:?}");
            println!("{rocks} rocks, {craters} edges between two cells of a volcano");
            assert!(
                coasts > 100 && crossed > 1000 && rocks > 5 && craters > 5,
                "{coasts}, {crossed}, {rocks}, {craters}"
            );
        }
    }

    /// First vertex of each region of the ground, then their number, with `segments` per edge.
    fn starts(graph: &MapGraph, segments: usize) -> Vec<usize> {
        let mut starts = vec![0];
        for region in &graph.regions {
            starts.push(starts[starts.len() - 1] + 1 + segments * region.corners.len());
        }
        starts
    }

    /// The rock of the volcanoes, whose temperature is not that of the land around, shows the
    /// snow of this land when there is some, and only then.
    #[test]
    fn the_volcanic_rock_freezes_with_the_land_around() {
        // Dates at which a point around the rock would freeze too late, then too soon.
        let mut apart = [0; 2];
        for (seed, size) in [(1, 64), (2, 64), (3, 128)] {
            let map = &volcanic_planet(seed, size);
            let graph = map.graph();
            let seasons = MapMesh::new(map, Look::new(View::Biomes, false)).seasons;
            let segments = EdgeLines::new(map).segments();
            let starts = starts(graph, segments);
            let rocks = graph.regions.iter().enumerate();
            for (id, rock) in rocks.filter(|(_, region)| region.biome == Biome::Scorched) {
                for (i, ends) in edge_corners(rock).enumerate() {
                    for step in 0..segments {
                        let waves = seasons[starts[id] + 1 + segments * i + step].waves;
                        // The land by this point: at the corner, or at both ends of the edge.
                        let ends = if step == 0 { &ends[..1] } else { &ends[..] };
                        let touches = ends.iter().flat_map(|&end| &graph.corners[end].touches);
                        let land = touches.map(|&id| &graph.regions[id]);
                        let land = land.filter(|r| is_soft(r) && r.biome != Biome::Scorched);
                        let land: Vec<_> = land.collect();
                        for date in (0..24).map(|date| date as f32 / 24.) {
                            let [cos, sin] = sun_of(date);
                            let frozen = waves[0] + waves[1] * cos + waves[2] * sin < FREEZING;
                            let around = land.iter().map(|r| r.temperature_at(date) < FREEZING);
                            let count = around.filter(|&frozen| frozen).count();
                            // Between a land with snow and another without, either will do.
                            if land.is_empty() || (count > 0 && count < land.len()) {
                                continue;
                            }
                            assert_eq!(frozen, count > 0, "{seed}, {date}, {step}: {rock:?}");
                            let own = rock.temperature_at(date) < FREEZING;
                            apart[usize::from(own)] += usize::from(own != frozen);
                        }
                    }
                }
            }
        }
        println!("{apart:?} dates at which the rock itself freezes late, or soon");
        assert!(apart.iter().all(|&count| count > 100), "{apart:?}");
    }

    /// The marks do not depend on where the plates raise their volcanoes: at both poles,
    /// by the sea or over the water, each volcano of a graph gets its own.
    #[test]
    fn the_volcanoes_show_on_the_globe_wherever_they_are() {
        let map = &PLANETS[0];
        let mut graph = map.graph().clone();
        assert!(graph.volcanoes.is_empty(), "the noise raises no volcano");
        // The land nearest to each end of the three axes, both poles included.
        let ends = [Vec3::x(), Vec3::y(), Vec3::z()].into_iter();
        let ends = ends.flat_map(|axis| [axis, -axis]);
        let nearest = |end: Vec3, water: bool| {
            let regions = graph.regions.iter().enumerate();
            let regions = regions.filter(|(_, region)| region.water == water);
            let closest = regions.max_by(|a, b| a.1.site.dot(&end).total_cmp(&b.1.site.dot(&end)));
            closest.expect("a planet of land and water").0
        };
        let mut regions: Vec<usize> = ends.map(|end| nearest(end, false)).collect();
        // Then some of the water, away from them, which shows no volcano.
        let between = [(1., 1., 1.), (-1., 1., -1.), (1., -1., -1.)];
        let between = between.map(|(x, y, z)| Vec3::new(x, y, z));
        regions.extend(between.map(|end| nearest(end, true)));
        let volcanoes = regions.iter().enumerate().map(|(i, &region)| Volcano {
            region,
            radius: 1.6,
            height: 3.,
            active: i % 2 == 0,
            hotspot: (i % 3 == 0).then_some(0),
        });
        graph.volcanoes = volcanoes.collect();
        let sites: Vec<Vec3> = regions.iter().map(|&id| graph.regions[id].site).collect();
        for (i, site) in sites.iter().enumerate() {
            let apart = sites[..i].iter().all(|other| (other - site).norm() > 2.5);
            assert!(apart, "two of the volcanoes of the test overlap");
        }
        let poles = sites[4..6].iter().map(|site| site.z.abs() / PLANET_RADIUS);
        assert!(
            poles.clone().all(|z| z > 0.9),
            "{:?}",
            poles.collect::<Vec<_>>()
        );

        let globe = Globe::new(EdgeLines::new(map).on(&graph), map.settings().sea_level);
        let ground = Surface::new(&globe.ground(&globe.lights(), |_| [0.5; 3]).unrolled());
        let layers = globe.layers(View::Plates, map.cell_side());
        let counts = assert_marks(&graph, &layers, &ground, "volcanoes all around");
        assert_eq!(counts, [3, 3]);
        // The rivers of the other views run alone.
        let marks = [true, false].map(volcano_color);
        for view in [View::Biomes, View::Elevation] {
            let layers = globe.layers(view, map.cell_side());
            assert!(layers.iter().all(|v| !marks.contains(&v.color)), "{view:?}");
        }
    }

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
    fn an_edge_without_length_leaves_the_light_of_its_cells() {
        // Two corners of a cell may share their place: the triangle between them is empty.
        let (site, corner) = (Vec3::new(0., 0., 18.05), Vec3::new(1., 0., 18.));
        let level = [site, corner, corner];
        let mut slope = super::Slope::of(level.map(|point| point * 1.1), level);
        assert_eq!((slope.along, slope.up), (Vec3::zeros(), 0.));
        // The other triangles of the cell still light its site.
        let level = [site, corner, Vec3::new(0., 1., 18.)];
        slope.add(super::Slope::of(level, level));
        let normal = slope.direction().normal_at(site);
        assert!((normal - Vec3::z()).norm() < 1e-6, "{normal:?}");
    }

    /// Height of the land drawn on a globe, from its share of the way between the sea and
    /// the highest elevation.
    fn softened(above: f32) -> f32 {
        let above = above.clamp(0., 1.);
        1.7 * 1.75 * above / (above + 0.75)
    }

    #[test]
    fn the_summits_are_softened_on_the_globe() {
        let maps = std::thread::scope(|scope| {
            let maps = [1, 2, 3].map(|seed| scope.spawn(move || plate_planet(seed, 128)));
            maps.map(|map| map.join().unwrap())
        });
        // Height of each land if it followed its elevation, as on a flat map, then as drawn.
        let mut heights = vec![];
        for map in &maps {
            let sea_level = map.settings().sea_level;
            let mesh = MapMesh::new(map, Look::new(View::Biomes, true));
            for (region, site) in map.graph().regions.iter().zip(&mesh.sites) {
                if !region.water {
                    let above = (region.elevation - sea_level) / (1. - sea_level);
                    heights.push((
                        MAX_HEIGHT * above.clamp(0., 1.),
                        position(site).norm() - PLANET_RADIUS,
                    ));
                }
            }
        }
        heights.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (highest, drawn) = heights[heights.len() - 1];
        let (plain, drawn_plain) = heights[heights.len() / 2];
        println!("plain {plain} drawn {drawn_plain}, highest {highest} drawn {drawn}");
        assert!(highest > 2.5, "no high mountain: {highest}");
        assert!(drawn < 1.75, "a summit still stands at {drawn}");
        assert!(
            drawn / drawn_plain < 8.,
            "{drawn} over plains at {drawn_plain}"
        );
        // The plains stay about as high, and what is higher is still drawn higher.
        for &(height, drawn) in heights.iter().filter(|(height, _)| *height < 0.5) {
            assert!((drawn - height).abs() < 0.08, "{height} drawn at {drawn}");
        }
        let order = heights.windows(2).all(|pair| pair[1].1 >= pair[0].1 - 1e-4);
        assert!(order, "a higher land is drawn lower");
    }

    #[test]
    fn the_globe_is_closed_and_faces_outwards() {
        let mut raised = 0;
        for map in PLANETS.iter() {
            let name = name(map);
            let graph = map.graph();
            let sea_level = map.settings().sea_level;
            let shown = MapMesh::new(map, Look::new(View::Biomes, false));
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
                    let expected = PLANET_RADIUS + softened(above);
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
                    false => PLANET_RADIUS + softened(above),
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
                    let other = MapMesh::new(map, Look::new(view, in_relief));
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

    /// Planets with the settings of the app, of seeds 1 to 20 at size 64, then one of each
    /// other tested size, with the arrows of their wind: that of the bands alone.
    static WINDY: LazyLock<Vec<(Map, MapMesh)>> = LazyLock::new(|| {
        let planets = (1..=20).map(|seed| (seed, 64)).chain([(1, 128), (1, 192)]);
        std::thread::scope(|scope| {
            let build = |(seed, size)| {
                let settings = MapSettings {
                    seed,
                    size,
                    shape: MapShape::Planet,
                    local_wind_count: 0,
                    ..State::default().settings
                };
                assert_eq!(settings.wind, 0.7);
                let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
                let map = new_map(boundary, settings);
                let mesh = MapMesh::new(&map, Look::new(View::Biomes, true));
                (map, mesh)
            };
            let planets: Vec<_> = planets
                .map(|planet| scope.spawn(move || build(planet)))
                .collect();
            planets.into_iter().map(|p| p.join().unwrap()).collect()
        })
    });

    /// How far from its place an arrow of the wind reaches, with its background: half its length,
    /// then a margin of 0.1 around a head 0.75 long and 0.66 wide, up to its tip.
    const ARROW_REACH: f32 = 1.15;

    /// An arrow as it is drawn: its background, then its shape over it, both as triangles, and
    /// where the shape starts and ends on the sphere of the planet.
    struct DrawnArrow<'a> {
        background: &'a [VertexColor],
        shape: &'a [VertexColor],
        tail: Vec3,
        tip: Vec3,
    }

    /// Tells arrows apart, whatever they show: each one is of two colors, one over the other.
    fn drawn_arrows<'a>(vertices: &'a [VertexColor], name: &str) -> Vec<DrawnArrow<'a>> {
        let runs: Vec<_> = vertices.chunk_by(|a, b| a.color == b.color).collect();
        assert_eq!(runs.len() % 2, 0, "{name}: an arrow without its background");
        let arrows = runs.chunks(2).map(|pair| {
            let [background, shape] = [pair[0], pair[1]];
            assert_eq!((background.len() % 3, shape.len() % 3), (0, 0), "{name}");

            let points: Vec<Vec3> = shape.iter().map(|v| level(position(v))).collect();
            let farthest = |from: Vec3| {
                let away = |point: &Vec3| (point - from).norm();
                *points
                    .iter()
                    .max_by(|a, b| away(a).total_cmp(&away(b)))
                    .unwrap()
            };
            // From one end to the other: the tip is a point, the tail has a width.
            let one = farthest(points[0]);
            let other = farthest(one);
            let end = |from: Vec3, to: Vec3| {
                let length = (to - from).norm();
                let end = points.iter().filter(|p| (*p - from).norm() > length - 0.02);
                let across = |point: &&Vec3| (*point - to).norm();
                let opposite = end.max_by(|a, b| across(a).total_cmp(&across(b)));
                // The middle of its two corners, however the ground cuts it between them.
                let opposite = *opposite.unwrap();
                ((opposite - to).norm(), (opposite + to) / 2.)
            };
            let (ends, others) = (end(other, one), end(one, other));
            let ((sharp, tip), (blunt, tail)) = match ends.0 < others.0 {
                true => (ends, others),
                false => (others, ends),
            };
            assert!(sharp < 0.03 && blunt > 0.06, "{name}: {sharp}, {blunt}");
            DrawnArrow {
                background,
                shape,
                tail,
                tip,
            }
        });
        arrows.collect()
    }

    #[test]
    fn the_arrows_of_the_wind_are_all_over_the_globe() {
        for (map, mesh) in WINDY.iter() {
            let name = name(map);
            // As many at every size.
            assert_eq!(mesh.winds.places.len(), 400, "{name}");
            assert!(
                mesh.winds.winds == PlanetWinds::new(map.settings()),
                "{name}"
            );
            let places: Vec<Vec3> = mesh.winds.places.iter().copied().map(level).collect();
            for (id, up) in mesh.winds.places.iter().enumerate() {
                assert!((up.norm() - 1.).abs() < 1e-5, "{name}: {id} is {up:?}");
            }
            // Evenly all over the globe: never far from an arrow, the poles included, nor two
            // of them so close that they would touch each other, whichever way they point.
            let nearest = |place: Vec3, skipped: Option<usize>| {
                let others = places.iter().enumerate();
                let others = others.filter(|(id, _)| Some(*id) != skipped);
                others.fold(f32::MAX, |near, (_, m)| near.min((m - place).norm()))
            };
            for (id, &place) in places.iter().enumerate() {
                let gap = nearest(place, Some(id));
                assert!(
                    (2. * ARROW_REACH + 0.2..3.6).contains(&gap),
                    "{name}: {gap} between two arrows"
                );
            }
            let sites = map.graph().regions.iter().map(|region| region.site);
            for place in sites.chain([Vec3::z(), -Vec3::z()].map(level)) {
                let gap = nearest(place, None);
                assert!(gap < 2.6, "{name}: no arrow {gap} around {place:?}");
            }
        }
        // With their local winds.
        let settings = MapSettings {
            seed: 4,
            size: 64,
            shape: MapShape::Planet,
            ..State::default().settings
        };
        assert_eq!(settings.local_wind_count, 6);
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        let map = new_map(boundary, settings);
        let mesh = MapMesh::new(&map, Look::new(View::Biomes, true));
        assert!(mesh.winds.winds == PlanetWinds::new(&settings));
    }

    #[test]
    fn the_arrows_of_the_wind_lie_on_the_ground() {
        let (mut sea, mut plains, mut summits) = (0, 0, 0);
        for (map, mesh) in WINDY.iter() {
            let name = name(map);
            let bits = |points: [Vec3; 3]| points.map(|p| [p.x, p.y, p.z].map(f32::to_bits));
            let ground = mesh.ground.unrolled();
            let ground = ground.chunks(3);
            let ground: HashSet<_> = ground
                .map(|t| bits([0, 1, 2].map(|i| position(&t[i]))))
                .collect();
            // Triangles around each place.
            let mut around = vec![vec![]; mesh.winds.places.len()];
            assert_eq!(mesh.winds.indices.len() % 3, 0, "{name}");
            for triangle in mesh.winds.indices.chunks(3) {
                let vertices = [0, 1, 2].map(|i| &mesh.winds.vertices[triangle[i] as usize]);
                let place = vertices[0].place;
                assert!(vertices.iter().all(|v| v.place == place), "{name}");
                let points = vertices.map(|v| Vec3::from(v.position));
                // One of the ground, turned the same way.
                assert!(ground.contains(&bits(points)), "{name}: {points:?}");
                around[place as usize].push(points);
                match points.iter().map(Vec3::norm).fold(0., f32::max) - PLANET_RADIUS {
                    height if height < 1e-3 => sea += 1,
                    height if height < 0.5 => plains += 1,
                    _ => summits += 1,
                }
            }
            for (&up, triangles) in mesh.winds.places.iter().zip(&around) {
                let once: HashSet<_> = triangles.iter().copied().map(bits).collect();
                assert_eq!(once.len(), triangles.len(), "{name}: twice at {up:?}");
                // No hole under the arrow, whichever way it points.
                let drawn = triangles.iter().flatten();
                let drawn: Vec<_> = drawn
                    .map(|p| VertexColor::new(p.x, p.y, p.z, [1.; 3]))
                    .collect();
                let [side, other] = tangents(up);
                for away in [0., 0.4, 0.8, ARROW_REACH] {
                    for angle in (0..24).map(|i| i as f32 * TAU / 24.) {
                        let aside = (side * angle.cos() + other * angle.sin()) * away;
                        let place = level(up * PLANET_RADIUS + aside);
                        assert!(
                            shown_at(&drawn, place).is_some(),
                            "{name}: hole at {place:?}"
                        );
                    }
                }
            }
        }
        println!("triangles over the sea {sea}, the plains {plains}, the summits {summits}");
        assert!(
            sea > 1000 && plains > 1000 && summits > 1000,
            "{sea}, {plains}, {summits}"
        );
    }

    /// Vertices of the arrows of the currents of a planet: what its rivers leave of the layers
    /// of the view of the temperature.
    fn current_layers(map: &Map, mesh: &MapMesh) -> Vec<VertexColor> {
        let raw = |vertices: &[VertexColor]| -> Vec<_> {
            vertices.iter().map(|v| (v.position, v.color)).collect()
        };
        let name = name(map);
        let rivers = MapMesh::new(map, Look::new(View::Biomes, true)).layers;
        let (below, arrows) = mesh.layers.split_at(rivers.len());
        assert!(raw(below) == raw(&rivers), "{name}: other rivers");
        // Another view of the same globe: its colours alone bring the same arrows.
        let colors = MapColors::new(map, Look::new(View::Temperature, true));
        assert!(raw(&colors.layers) == raw(&mesh.layers), "{name}: colours");
        // The other views show none of them.
        let dark = arrows.last().map(|vertex| vertex.color);
        for view in [View::Biomes, View::Elevation, View::Plates] {
            let layers = MapMesh::new(map, Look::new(view, true)).layers;
            let mut colors = layers.iter().map(|vertex| Some(vertex.color));
            assert!(colors.all(|color| color != dark), "{name}: {view:?}");
        }
        arrows.to_vec()
    }

    #[test]
    fn the_currents_show_on_the_globe() {
        let white: [f32; 3] = PresetColors::WHITE.into();
        let planet = |seed, size, sea_level| {
            let settings = MapSettings {
                seed,
                size,
                shape: MapShape::Planet,
                sea_level,
                ..State::default().settings
            };
            let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
            new_map(boundary, settings)
        };
        let check = |seed, size| {
            let map = planet(seed, size, 0.5);
            let name = name(&map);
            let mesh = MapMesh::new(&map, Look::new(View::Temperature, true));
            let layers = current_layers(&map, &mesh);
            let arrows = drawn_arrows(&layers, &name);
            assert!(arrows.len() > 100, "{name}: {} arrows", arrows.len());

            // On the ground, turned outwards, and away from any land or lake.
            let graph = map.graph();
            let ground = Surface::new(&mesh.ground.unrolled());
            let cells = graph.regions.iter().zip(fans(&map, &mesh.ground));
            let dry = cells.filter(|(region, _)| !region.ocean);
            let dry = dry.flat_map(|(_, fan)| {
                let count = fan.len() - 1;
                (0..count).flat_map(move |i| [fan[0], fan[1 + i], fan[1 + (i + 1) % count]])
            });
            let dry = Surface::new(&dry.collect::<Vec<_>>());
            for triangle in layers.chunks(3) {
                let points = [0, 1, 2].map(|i| position(&triangle[i]));
                ground.assert_holds(&points, &format!("{name}: arrow of a current"));
                let [a, b, c] = points;
                let outwards = (b - a).cross(&(c - a)).dot(&(a + b + c).normalize()) / 2.;
                assert!(outwards > -1e-5, "{name}: seen from inside, at {a:?}");
                for point in [a, b, c, (a + b + c) / 3.] {
                    // On the ground, and yet off its land: a slope may face it from afar.
                    let gap = dry.gap(point);
                    assert!(gap.abs() > 0.01, "{name}: on the land, {gap} at {point:?}");
                }
            }

            // The way of the water, the longer the faster.
            let middles: Vec<Vec3> = arrows.iter().map(|a| level(a.tail + a.tip)).collect();
            let mut lengths = vec![];
            for (arrow, middle) in arrows.iter().zip(&middles) {
                assert!(arrow.background[0].color == white, "{name}: background");
                assert!(arrow.shape[0].color.iter().all(|&c| c < 0.2), "{name}");
                let away = |current: &&Current| (current.site - middle).norm();
                let currents = graph.currents.iter();
                let current = currents.min_by(|a, b| away(a).total_cmp(&away(b)));
                let current = current.unwrap();
                assert!(
                    away(&current) < 0.05,
                    "{name}: an arrow between two currents"
                );
                let along = arrow.tip - arrow.tail;
                let off = along.normalize().dot(&current.velocity.normalize());
                assert!(off > 0.998, "{name}: {off} at {middle:?}");
                lengths.push((current.velocity.norm(), along.norm()));
            }
            lengths.sort_by(|a, b| a.0.total_cmp(&b.0));
            for pair in lengths.windows(2) {
                assert!(pair[1].1 > pair[0].1 - 0.03, "{name}: {pair:?}");
            }
            let (slowest, fastest) = (lengths[0], lengths[lengths.len() - 1]);
            assert!(
                fastest.1 > 1.5 * slowest.1,
                "{name}: {slowest:?}, {fastest:?}"
            );

            // None touches another one.
            let shapes = arrows.iter().map(|arrow| Surface::new(arrow.background));
            let shapes: Vec<_> = shapes.collect();
            for (id, arrow) in arrows.iter().enumerate() {
                for (other, shape) in shapes.iter().enumerate() {
                    if other == id || (middles[other] - middles[id]).norm() > 4. {
                        continue;
                    }
                    for triangle in arrow.background.chunks(3) {
                        let points = [0, 1, 2].map(|i| position(&triangle[i]));
                        let middle = points.iter().sum::<Vec3>() / 3.;
                        for point in points.into_iter().chain([middle]) {
                            let gap = shape.gap(point);
                            assert!(gap == f32::MAX, "{name}: {id} touches {other}");
                        }
                    }
                }
            }
            (arrows.len(), slowest.1, fastest.1)
        };

        let check = &check;
        let shown = std::thread::scope(|scope| {
            let planets = (1..=20).map(|seed| (seed, 64));
            let planets = planets.chain([(1, 128), (2, 128), (3, 128), (1, 192), (2, 192)]);
            let shown: Vec<_> = planets
                .map(|(seed, size)| scope.spawn(move || (seed, size, check(seed, size))))
                .collect();
            let shown = shown.into_iter().map(|planet| planet.join().unwrap());
            shown.collect::<Vec<_>>()
        });
        println!("AC-6: {shown:.2?}");
        // About as many at every size.
        for &(seed, size, (count, ..)) in &shown[20..] {
            let small = shown[seed as usize - 1].2 .0;
            let ratio = count as f32 / small as f32;
            assert!(
                (0.9..=1.1).contains(&ratio),
                "seed {seed}, size {size}: {count} arrows, {small} at 64"
            );
        }

        // Without any ocean, only the rivers are left.
        let dry = planet(1, 64, 0.);
        let mesh = MapMesh::new(&dry, Look::new(View::Temperature, true));
        assert!(current_layers(&dry, &mesh).is_empty(), "arrows on the land");
    }

    #[test]
    fn rivers_lie_on_the_globe() {
        let mut flowing = 0;
        for map in PLANETS.iter() {
            let name = name(map);
            let graph = map.graph();
            let mesh = MapMesh::new(map, Look::new(View::Biomes, true));
            let ground = Surface::new(&mesh.ground.unrolled());
            let lines = edge_lines(map, &mesh.ground);

            // The rivers: on the ground, turned outwards, and along the edges they flow down.
            assert_eq!(mesh.layers.len() % 3, 0);
            for triangle in mesh.layers.chunks(3) {
                let points = [0, 1, 2].map(|i| position(&triangle[i]));
                ground.assert_holds(&points, &format!("{name}: river"));
                let [a, b, c] = points;
                let outwards = (b - a).cross(&(c - a)).dot(&(a + b + c).normalize()) / 2.;
                // As for the ground: nothing is left of a triangle between two close corners.
                assert!(
                    outwards > -1e-5,
                    "{name}: a river seen from inside the planet, {outwards} at {a:?}"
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
                let colors = MapColors::new(map, Look::new(view, true));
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

    /// Planets with seasons of the rain and many rivers, the last one of cells so small that its
    /// large rivers fill them.
    static RAINY_PLANETS: LazyLock<Vec<Map>> = LazyLock::new(|| {
        let planets = [(1, 64, 23.), (2, 64, 23.), (3, 64, 40.), (4, 192, 23.)];
        std::thread::scope(|scope| {
            let planets = planets.map(|(seed, size, tilt)| {
                scope.spawn(move || {
                    let settings = MapSettings {
                        seed,
                        size,
                        tilt,
                        shape: MapShape::Planet,
                        relief: ReliefSource::Tectonic,
                        erosion: 1.,
                        river_count: 50,
                        wind: 0.7,
                        ..MapSettings::default()
                    };
                    let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
                    new_map(boundary, settings)
                })
            });
            planets.map(|p| p.join().unwrap()).into()
        })
    });

    /// What a width is multiplied by when the sun is at `sun: f32`, from -1 on the winter solstice
    /// of the north to 1 on its summer one, as the shader does.
    fn width_at([summer, winter]: [f32; 2], sun: f32) -> f32 {
        1. + sun.abs() * (if sun > 0. { summer } else { winter } - 1.)
    }

    #[test]
    fn the_rivers_freeze_with_the_ground_under_them() {
        let ice = Vec3::from(<[f32; 3]>::from(Biome::Ice.color()));
        let (mut crossed, mut in_lakes, mut skipped, mut checked) = (0, 0, 0, 0);
        for map in RAINY_PLANETS.iter() {
            let name = name(map);
            let mesh = MapMesh::new(map, Look::new(View::Biomes, true));
            assert_eq!(mesh.rivers.len(), mesh.layers.len(), "{name}");
            // The same in every view: only the colors of another one are sent.
            let other = MapMesh::new(map, Look::new(View::Plates, true));
            assert!(other.rivers == mesh.rivers, "{name}");

            // The triangles of the ground around each of its points: what each one follows.
            let mut around: HashMap<[u32; 3], Vec<[u32; 3]>> = HashMap::new();
            for triangle in mesh.ground.indices.chunks(3) {
                let triangle = [triangle[0], triangle[1], triangle[2]];
                for vertex in triangle {
                    let place = position(&mesh.ground.vertices[vertex as usize]);
                    around.entry(bits(place)).or_default().push(triangle);
                }
            }
            let water: Vec<_> = {
                let fans = map
                    .graph()
                    .regions
                    .iter()
                    .map(|r| (r.water, r.corners.len()));
                let counts = fans.map(|(water, n)| (water, 1 + segments(map) * n));
                counts.flat_map(|(water, n)| vec![water; n]).collect()
            };
            for (vertices, rivers) in mesh.layers.chunks(3).zip(mesh.rivers.chunks(3)) {
                // All three points on the same triangle of the ground: that of their cell.
                let middle = vertices.iter().map(position).sum::<Vec3>() / 3.;
                let candidates = &around[&bits(Vec3::from(rivers[0].middle))];
                let shares = |triangle: &[u32; 3], point: Vec3| {
                    let [a, b, c] = triangle.map(|v| position(&mesh.ground.vertices[v as usize]));
                    let normal = (b - a).cross(&(c - a));
                    let area = normal.norm_squared();
                    let share = |from: Vec3, to: Vec3| {
                        (to - from).cross(&(point - from)).dot(&normal) / area
                    };
                    [share(b, c), share(c, a), share(a, b)]
                };
                let inside = |triangle: &&[u32; 3]| {
                    shares(triangle, middle)
                        .iter()
                        .copied()
                        .fold(f32::MAX, f32::min)
                };
                let under = candidates
                    .iter()
                    .filter(|triangle| inside(triangle).is_finite())
                    .max_by(|a, b| inside(a).total_cmp(&inside(b)));
                // Nothing is left of a triangle between two close corners.
                let Some(under) = under.filter(|under| inside(under) > 1e-3) else {
                    skipped += 1;
                    continue;
                };
                checked += 1;
                for (vertex, river) in vertices.iter().zip(rivers) {
                    let shares = shares(under, position(vertex));
                    let seasons = under.map(|v| mesh.seasons[v as usize]);
                    let at = |value: fn(&VertexSeason) -> Vec3| -> Vec3 {
                        let values = seasons.iter().map(value).zip(shares);
                        values.map(|(value, share)| value * share).sum()
                    };
                    let waves = at(|season| Vec3::from(season.waves));
                    let gap = (waves - Vec3::from(river.waves)).amax();
                    assert!(
                        gap < 1e-3,
                        "{name}: {gap} away from the ground at {vertex:?}"
                    );
                    let light = at(|season| Vec3::repeat(season.light));
                    let lit = (ice.component_mul(&light) * 255.).map(|c| c.min(255.));
                    for (actual, expected) in river.ice.iter().zip(lit.iter()) {
                        let gap = (f32::from(*actual) - expected).abs();
                        assert!(gap < 1.5, "{name}: ice {:?}, not {lit:?}", river.ice);
                    }
                    let [mean, with_sun, after_sun] = river.waves;
                    crossed += usize::from((mean - FREEZING).abs() < with_sun.hypot(after_sun));
                }
                in_lakes += usize::from(water[under[0] as usize]);
            }
        }
        println!(
            "{crossed} points freeze and thaw, {in_lakes} triangles in lakes, {skipped} empty"
        );
        assert!(crossed > 1000 && in_lakes > 50);
        assert!(
            skipped * 50 < checked,
            "{skipped} not checked, {checked} checked"
        );
    }

    #[test]
    fn the_width_of_a_river_follows_its_rain() {
        let corner = |downhill, river_flow, flow_gap| math::graph::Corner {
            downhill,
            river_flow,
            flow_gap,
            ..math::graph::Corner::default()
        };
        let widths = |corners: Vec<math::graph::Corner>| {
            let graph = MapGraph {
                corners,
                regions: vec![],
                plates: vec![],
                volcanoes: vec![],
                currents: vec![],
            };
            super::seasonal_widths(&graph, 1.)
        };
        let assert_near = |actual: &[[f32; 2]], expected: &[[f32; 2]]| {
            assert_eq!(actual.len(), expected.len());
            let gaps = actual.iter().flatten().zip(expected.iter().flatten());
            let widest = gaps.map(|(a, b)| (a - b).abs()).fold(0., f32::max);
            assert!(widest < 1e-5, "{actual:?}, not {expected:?}");
        };
        // Without any season, then half of the way, all of it, and no further.
        for (gap, expected) in [
            (0., [1., 1.]),
            (0.175, [1.25, 0.775]),
            (0.35, [1.5, 0.55]),
            (0.7, [1.5, 0.55]),
            (-0.35, [0.55, 1.5]),
        ] {
            let chain = vec![corner(Some(1), 1, gap), corner(None, 1, gap)];
            assert_near(&widths(chain), &[expected; 2]);
        }
        // The rivers of corners 0 and 1 have opposite seasons, and meet at corner 2. Corners 2 and 3
        // have the season of corner 1 and twice the width of corner 0: in their dry season, they
        // are as wide as corner 0, then in its wet one. No river flows through corner 4, which
        // changes nothing.
        let rivers = vec![
            corner(Some(2), 1, 0.35),
            corner(Some(2), 3, -0.35),
            corner(Some(3), 4, -0.35),
            corner(None, 4, -0.35),
            corner(Some(2), 0, 0.35),
        ];
        let least = 1.5 / 2.;
        let own = [0.55, 1.5];
        let met = [least, 1.5];
        assert_near(&widths(rivers), &[[1.5, 0.55], own, met, met, [1.5, 0.55]]);
    }

    #[test]
    fn a_river_is_never_thinner_than_those_that_flow_into_it() {
        let (mut meetings, mut raised, mut narrow, mut smooth) = (0, 0, 0, 0);
        for map in RAINY_PLANETS.iter() {
            let (name, graph, cell_side) = (name(map), map.graph(), map.cell_side());
            let widths = super::seasonal_widths(graph, cell_side);
            let base = |c: usize| river_width(graph.corners[c].river_flow, cell_side);
            let flows = |c: &usize| graph.corners[*c].river_flow > 0;
            // As wide as the widest of all the places upstream, that one included.
            let mut expected = vec![[0f32; 2]; widths.len()];
            for first in (0..widths.len()).filter(flows) {
                let gap = (graph.corners[first].flow_gap / 0.35).clamp(-1., 1.);
                let own = [gap, -gap].map(|g| if g < 0. { 1. + 0.45 * g } else { 1. + 0.5 * g });
                let mut next = Some(first);
                while let Some(c) = next {
                    expected[c] = [0, 1].map(|i| expected[c][i].max(own[i] * base(first)));
                    next = graph.corners[c].downhill;
                }
                raised += usize::from(expected[first][0] > own[0] * base(first) + 1e-3);
            }
            for c in (0..widths.len()).filter(flows) {
                for i in [0, 1] {
                    let gap = widths[c][i] * base(c) - expected[c][i];
                    assert!(gap.abs() < 1e-4, "{name}: {gap} at {c}");
                }
            }

            // And as they are drawn, in the cells on both sides of each place a river goes
            // through: the last width of what comes, then the first one of what leaves.
            let globe = super::Globe::new(EdgeLines::new(map), map.settings().sea_level);
            let mesh = MapMesh::new(map, Look::new(View::Biomes, true));
            // The middle of the river and its site tell a place from the others.
            let count = 6 * segments(map) + 6;
            let mut starts: HashMap<([u32; 3], usize), [f32; 3]> = HashMap::new();
            let mut ends = vec![];
            let mut banks = mesh.layers.chunks(count).zip(mesh.rivers.chunks(count));
            let suns = [1., 0.4, -1.];
            for (id, corner) in graph.corners.iter().enumerate().filter(|(id, _)| flows(id)) {
                let Some(next) = corner.downhill else {
                    continue;
                };
                let other = &graph.corners[next];
                for &region in corner.touches.iter().filter(|r| other.touches.contains(r)) {
                    let (vertices, rivers) = banks.next().unwrap();
                    // Its points towards the site: the third one and the last one of each segment.
                    let widths_at = |place: Vec3| {
                        let towards = [2, 5].into_iter().flat_map(|i| (i..count - 6).step_by(6));
                        let mut found = towards
                            .filter(|&v| (Vec3::from(rivers[v].middle) - place).norm() < 1e-6);
                        let v = found.next().unwrap();
                        let whole = (position(&vertices[v]) - Vec3::from(rivers[v].middle)).norm();
                        suns.map(|sun| whole * width_at(rivers[v].widths, sun))
                    };
                    let [start, end] = [id, next].map(|c| widths_at(globe.corners[c]));
                    // It gets no thinner on its way to a confluence, unless it fills its cell on
                    // that solstice: the widths of the other dates are between those.
                    let whole = (globe.sites[region] - globe.corners[next]).norm();
                    for i in [0, 2] {
                        let (start, end) = (start[i], end[i]);
                        assert!(
                            end > start.min(whole) - 1e-4,
                            "{name}: from {start} to {end} between {id} and {next}"
                        );
                    }
                    starts.insert((bits(globe.corners[id]), region), start);
                    ends.push((id, next, region, end));
                    narrow += usize::from(rivers[2].widths.iter().any(|&width| width < 0.7));
                }
            }
            assert!(banks.next().is_none(), "{name}");
            for (id, next, region, end) in ends {
                let Some(start) = starts.get(&(bits(globe.corners[next]), region)) else {
                    continue;
                };
                let alone = graph.corners[id].river_flow == graph.corners[next].river_flow;
                for (end, start) in end.into_iter().zip(start) {
                    assert!(
                        *start > end - 1e-4,
                        "{name}: from {end} to {start} at {next}"
                    );
                    // Nothing jumps where no other river comes.
                    assert!(
                        !alone || *start < end + 1e-4,
                        "{name}: {end}, {start} at {next}"
                    );
                }
                meetings += usize::from(!alone);
                smooth += usize::from(alone);
            }
        }
        println!("{meetings} meetings, {smooth} other places, {raised} raised, {narrow} narrow");
        assert!(meetings > 50 && smooth > 1000 && raised > 50 && narrow > 200);
    }

    #[test]
    fn the_rivers_lie_on_the_globe_all_year_and_never_dry_up() {
        let mut changed = 0;
        for map in RAINY_PLANETS.iter() {
            let name = name(map);
            let mesh = MapMesh::new(map, Look::new(View::Biomes, true));
            let ground = Surface::new(&mesh.ground.unrolled());
            for sun in [-1., 0.5, 1.] {
                let moved = mesh.layers.iter().zip(&mesh.rivers).map(|(vertex, river)| {
                    let middle = Vec3::from(river.middle);
                    let width = width_at(river.widths, sun);
                    changed += usize::from((width - 1.).abs() > 0.1);
                    // Half as wide as over the year at least, and never wider than wanted.
                    assert!((0.5..1.51).contains(&width), "{name}: {width}");
                    middle + (position(vertex) - middle) * width
                });
                let moved: Vec<_> = moved.collect();
                for triangle in moved.chunks(3) {
                    // Past the site of its cell, it would leave the ground.
                    ground.assert_holds(triangle, &format!("{name}, {sun}: river"));
                }
            }
        }
        assert!(changed > 10_000, "{changed} points moved");
    }

    #[test]
    fn a_river_stops_at_the_site_of_its_cells() {
        let mut full = 0;
        for map in RAINY_PLANETS.iter() {
            let globe = super::Globe::new(EdgeLines::new(map), map.settings().sea_level);
            for point in globe.river_points(map.cell_side()) {
                for width in point.widths {
                    let reached = point.ratio * width;
                    assert!(reached < 1. + 1e-6, "{}: {reached}", name(map));
                    full += usize::from(reached > 0.999);
                }
            }
        }
        assert!(full > 100, "{full} points at a site");
    }

    #[test]
    fn the_rivers_keep_their_width_without_seasons() {
        for (tilt, wind) in [(0., 0.7), (23., 0.)] {
            let settings = MapSettings {
                tilt,
                wind,
                ..*RAINY_PLANETS[0].settings()
            };
            let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
            let map = new_map(boundary, settings);
            let rivers = MapMesh::new(&map, Look::new(View::Biomes, true)).rivers;
            assert!(!rivers.is_empty());
            let still = rivers.iter().all(|river| river.widths == [1.; 2]);
            assert!(still, "tilt {tilt}, wind {wind}");
        }
    }

    #[test]
    fn the_edges_are_irregular_on_the_globe() {
        let mut middles = 0;
        for map in PLANETS.iter() {
            let name = name(map);
            let graph = map.graph();
            let segments = segments(map);
            let mesh = MapMesh::new(map, Look::new(View::Biomes, true));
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
            let globe = Globe::new(edges, 0.5);
            globe.ground(&globe.lights(), |_| COLOR).vertices
        };

        // A plateau all around the planet keeps its color, both poles included.
        let plateau = ground_of(&|_| 0.8);
        let height = PLANET_RADIUS + softened(0.6);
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
            // Elevation drawn at a height, the inverse of `softened`: the slopes are even ones
            // on the globe, of 0.3 per map unit.
            let drawn_at = |height: f32| 0.5 + 0.375 * height / (1.7 * 1.75 - height);
            // A slope around the spot, going down towards `towards`: turned to it.
            let slope = |towards: Vec3| {
                let vertices = ground_of(&|place: Vec3| {
                    let offset = (place.normalize() - spot) * PLANET_RADIUS;
                    match offset.norm() < 4. {
                        true => drawn_at((0.85 - 0.3 * offset.dot(&towards)).clamp(0., 1.7)),
                        false => drawn_at(0.85),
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
            let mesh = MapMesh::new(map, Look::new(View::Biomes, true));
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
