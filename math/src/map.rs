use std::collections::{BTreeSet, HashMap};
use std::f32::consts::FRAC_PI_2;

use crate::spade::{InsertionError, Triangulation};
use crate::voronoi::VoronoiCorner;
use crate::{
    color::RGB,
    delaunay::{NormalTriangulation, VertexType},
    graph::MapGraph,
    voronoi::{VoronoiRegion, VoronoiVertex},
    Boundary,
};
use bracket_noise::prelude::*;
use nalgebra_glm::Vec2;
use rand::{rngs::StdRng, RngExt, SeedableRng};
use spade::handles::VoronoiVertex::{Inner, Outer};

type CsTriangulation = NormalTriangulation;

/// Half the map side: dividing a site by it maps the map area to `[-1, 1]`,
/// the domain expected by `DistanceFn`.
const MAP_HALF_EXTENT: f32 = 32.0;

pub struct Map {
    triangulation: CsTriangulation,
    boundary: Boundary,
    regions: Vec<MapRegion>,
    graph: MapGraph,
}
impl Map {
    /// Returns the `MapGraph` linking the regions and corners of the map.
    pub fn graph(&self) -> &MapGraph {
        &self.graph
    }

    pub fn get_regions(&self) -> &Vec<MapRegion> {
        &self.regions
    }

    pub fn get_boundary(&self) -> &Boundary {
        &self.boundary
    }

    pub fn regenerate(&self, seed: u64, distance_fn: DistanceFn, reshape_fn: ReshapingFn) -> Self {
        new_map(self.boundary.clone(), seed, distance_fn, reshape_fn)
    }
}

pub struct MapRegion {
    pub site: Vec2,
    pub vertices: Vec<VoronoiVertex>,
    pub color: [f32; 3],
}

pub fn new_map(
    boundary: Boundary,
    seed: u64,
    distance_fn: DistanceFn,
    reshape_fn: ReshapingFn,
) -> Map {
    let points = generate_random_points(seed);
    let triangulation = init_triangulation_points(points).unwrap();
    let triangulation = init_triangulation_points(relax_sites(triangulation)).unwrap();
    let graph = MapGraph::from_triangulation(&triangulation, &boundary);
    let mut regions = extract_voronoi_regions(&triangulation, &boundary);

    let elevation_map = assign_elevation_map(&regions, seed, distance_fn, reshape_fn);
    let moisture_map = assign_moisture_map(&regions, seed);
    let mut map_regions = vec![];
    for (i, region) in regions.into_iter().enumerate() {
        let color = get_biome_color(elevation_map[i], moisture_map[i]);
        let mapr = MapRegion {
            site: region.site,
            vertices: region.vertices,
            color: color.into(),
        };
        map_regions.push(mapr);
    }

    Map {
        triangulation,
        boundary,
        regions: map_regions,
        graph,
    }
}

fn generate_random_points(seed: u64) -> Vec<Vec2> {
    let GRID_SIZE = 66;
    let HALF_GRID = GRID_SIZE / 2;
    let JITTER = 0.5f32;

    let mut rng = StdRng::seed_from_u64(seed);
    let mut points = vec![];

    for x in -HALF_GRID..HALF_GRID {
        for y in -HALF_GRID..HALF_GRID {
            let x = x as f32;
            let y = y as f32;
            let x_displace = JITTER * (rng.random::<f32>() - rng.random::<f32>());
            let y_displace = JITTER * (rng.random::<f32>() - rng.random::<f32>());
            points.push(Vec2::new(x + x_displace, y + y_displace));
        }
    }
    points
}

fn init_triangulation_points(points: Vec<Vec2>) -> Result<CsTriangulation, InsertionError> {
    let mut result = CsTriangulation::new();
    for pt in points {
        result.insert(VertexType::new(pt.x, pt.y))?;
    }
    Ok(result)
}

fn relax_sites(triangulation: CsTriangulation) -> Vec<Vec2> {
    let mut relaxed_sites = vec![];
    for site in triangulation.vertices() {
        let region = site.as_voronoi_face();
        let mut region_vertices = vec![];
        let mut skip_relax = false;
        for edge in region.adjacent_edges() {
            match [edge.from(), edge.to()] {
                [Inner(from), Inner(to)] => {
                    let from = from.circumcenter();
                    let from = Vec2::new(from.x, from.y);
                    let to = to.circumcenter();
                    let to = Vec2::new(to.x, to.y);
                    let dir = from - to;
                    if dir.norm_squared() > 4.0 {
                        skip_relax = true;
                    }

                    region_vertices.push(to);
                    region_vertices.push(from);
                }
                [Inner(from), Outer(edge)] | [Outer(edge), Inner(from)] => {
                    let from = from.circumcenter();
                    let from = Vec2::new(from.x, from.y);
                    let dir = edge.direction_vector();
                    let dir = Vec2::new(dir.x, dir.y);
                    if dir.norm_squared() > 4.0 {
                        skip_relax = true;
                    }

                    let outerv = from + dir;
                    region_vertices.push(outerv);
                    region_vertices.push(from);
                }
                [_, _] => {}
            };
        }
        if !skip_relax {
            let mut sum_x = 0.;
            let mut sum_y = 0.;
            let vertice_count = region_vertices.len() as f32;
            for i in 0..region_vertices.len() {
                sum_x += region_vertices[i].x;
                sum_y += region_vertices[i].y;
            }
            relaxed_sites.push(Vec2::new(sum_x / vertice_count, sum_y / vertice_count));
        } else {
            relaxed_sites.push(Vec2::new(site.position().x, site.position().y));
        }
    }
    relaxed_sites
}

fn extract_voronoi_regions(
    triangulation: &CsTriangulation,
    boundary: &Boundary,
) -> Vec<VoronoiRegion> {
    let (upper, lower) = {
        let upper = boundary.top_right();
        let upper = spade::Point2::new(upper.x, upper.y);
        let lower = boundary.bottom_left();
        let lower = spade::Point2::new(lower.x, lower.y);
        (upper, lower)
    };
    let mut regions = vec![];
    let mut corners = BTreeSet::new();
    // let mut regions_neighbors = HashMap::new();

    // for vertex in triangulation.get_vertices_in_rectangle(lower, upper) {
    for vertex in triangulation.vertices() {
        let region_site = vertex.data().position;

        let region = vertex.as_voronoi_face();
        let mut region_vertices = vec![];

        for edge in vertex.out_edges() {
            let voronoi_edge = edge.as_voronoi_edge();
            let neighbor = edge.to().position();
            match [voronoi_edge.from(), voronoi_edge.to()] {
                [Inner(from), Inner(to)] => {
                    let from = from.circumcenter();
                    let to = to.circumcenter();
                    let dir = voronoi_edge.direction_vector();
                    let dir = Vec2::new(dir.x, dir.y);
                    // if dir.norm_squared() > 4.0 {
                    //     println!("inner/inner length > 2");
                    // }
                    // let neighbor = edge.to().position();

                    corners.insert(VoronoiCorner::new(from.x, from.y));
                    corners.insert(VoronoiCorner::new(to.x, to.y));
                    region_vertices.push(VoronoiVertex::Inner(Vec2::new(to.x, to.y)));
                    region_vertices.push(VoronoiVertex::Inner(Vec2::new(from.x, from.y)));
                }
                [Inner(from), Outer(edge)] | [Outer(edge), Inner(from)] => {
                    let from = from.circumcenter();
                    let from = Vec2::new(from.x, from.y);
                    let dir = edge.direction_vector();
                    let dir = Vec2::new(dir.x, dir.y);

                    let dir = if dir.norm_squared() > 2.0 {
                        dir.normalize()
                    } else {
                        dir
                    };
                    let outer_pt = from + dir;

                    corners.insert(VoronoiCorner::new(from.x, from.y));
                    corners.insert(VoronoiCorner::new(outer_pt.x, outer_pt.y));
                    region_vertices.push(VoronoiVertex::Inner(outer_pt));
                    region_vertices.push(VoronoiVertex::Inner(Vec2::new(from.x, from.y)));
                }
                [_, _] => {}
            };
        }
        // regions_neighbors.insert(regions.len(), neighbors);
        regions.push(VoronoiRegion::new(
            Vec2::new(region_site.x, region_site.y),
            region_vertices,
        ));
    }
    println!("count corners: {}", corners.len());
    regions
}

/// Builds the fractal noise shared by the elevation and moisture maps.
fn fractal_noise(seed: u64) -> FastNoise {
    let mut noise = FastNoise::seeded(seed);
    noise.set_noise_type(NoiseType::Simplex);
    noise.set_fractal_type(FractalType::FBM);
    noise.set_fractal_octaves(5);
    noise.set_fractal_gain(0.5);
    noise.set_fractal_lacunarity(2.0);
    noise.set_frequency(1.0);
    noise
}

fn assign_elevation_map(
    regions: &[VoronoiRegion],
    seed: u64,
    distance_fn: DistanceFn,
    reshape_fn: ReshapingFn,
) -> Vec<f32> {
    let noise = fractal_noise(seed);
    regions
        .iter()
        .map(|region| {
            let pos = region.site() / MAP_HALF_EXTENT;
            let elevation = 1. + noise.get_noise(pos.x, pos.y);
            let d = distance_fn.apply(pos.x, pos.y);
            (1. + elevation - 1.5 * reshape_fn.apply(d, elevation)) / 2.
        })
        .collect()
}

fn assign_moisture_map(regions: &[VoronoiRegion], seed: u64) -> Vec<f32> {
    // A distinct seed keeps moisture independent from elevation.
    let noise = fractal_noise(seed.wrapping_add(1));
    regions
        .iter()
        .map(|region| {
            let pos = region.site() / MAP_HALF_EXTENT;
            (1. - noise.get_noise(pos.x, pos.y)) / 2.
        })
        .collect()
}

#[derive(PartialEq, Eq, PartialOrd, Ord, Clone, Copy)]
pub enum Biome {
    Abyss,
    Ocean,
    Coast,
    Beach,
    Mountain,
    SnowyMountain,
    GrassLand,
    Desert,
    Forest,
    Volcan,
}
impl Biome {
    pub fn from(e: f32, m: f32) -> Self {
        if e < 0.08 {
            Self::Ocean
        } else if e < 0.1 {
            Self::Coast
        } else if e < 0.15 {
            Self::Beach
        } else if e > 0.6 {
            if m > 0.6 {
                Self::SnowyMountain
            } else {
                Self::Mountain
            }
        } else if e <= 0.6 {
            if m < 0.3 {
                Self::Desert
            } else if m < 0.6 {
                Self::GrassLand
            } else {
                Self::Forest
            }
        } else {
            Self::GrassLand
        }
    }

    pub fn to_color(&self) -> RGB {
        match self {
            Biome::Abyss => RGB::new(10, 11, 37),
            Biome::Ocean => RGB::new(52, 57, 168),
            Biome::Coast => RGB::new(104, 106, 187),
            Biome::Beach => RGB::new(162, 169, 120),
            Biome::Mountain => RGB::new(56, 46, 46),
            Biome::SnowyMountain => RGB::new(255, 255, 255),
            Biome::GrassLand => RGB::new(105, 184, 119),
            Biome::Desert => RGB::new(184, 168, 105),
            Biome::Forest => RGB::new(36, 85, 37),
            Biome::Volcan => RGB::new(115, 27, 27),
        }
    }
}

fn get_biome_color(elevation: f32, moisture: f32) -> RGB {
    // return Biome::from(elevation, moisture).to_color();
    let elevation = (elevation - 0.5) * 2.;
    if elevation < 0. {
        let r = 48. + 48. * elevation;
        let g = 64. + 64. * elevation;
        let b = 127. + 127. * elevation;
        RGB::new_f32(r / 255., g / 255., b / 255.)
    } else {
        let moisture = moisture * (1. - elevation);
        let elevation = elevation.powi(4);
        let (r, g, b) = {
            let r = 210. - 100. * moisture;
            let g = 185. - 45. * moisture;
            let b = 139. - 45. * moisture;
            let r = 255. * elevation + r * (1. - elevation);
            let g = 255. * elevation + g * (1. - elevation);
            let b = 255. * elevation + b * (1. - elevation);
            (r, g, b)
        };
        RGB::new_f32(r / 255., g / 255., b / 255.)
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord, Clone, Copy)]
pub enum DistanceFn {
    Euclidean,
    Euclidean2,
    Hyperboloid,
    Squircle,
    SquareBump,
    TrigProduct,
    Diagonal,
    Manhattan,
}
impl DistanceFn {
    pub fn apply(&self, x: f32, y: f32) -> f32 {
        match self {
            DistanceFn::Euclidean => x.hypot(y) / (2f32).sqrt(),
            DistanceFn::Euclidean2 => (x * x + y * y) / (2f32).sqrt(),
            DistanceFn::Hyperboloid => {
                (x.hypot(y).hypot(0.2) - 0.2) / ((1f32).hypot(1.0).hypot(0.2) - 0.2)
            }
            DistanceFn::Squircle => (x.powi(4) + y.powi(4)).sqrt() / (2f32).sqrt(),
            DistanceFn::SquareBump => 1.0 - (1.0 - x * x) * (1.0 - y * y),
            DistanceFn::TrigProduct => 1.0 - (x * FRAC_PI_2).cos() * (y * FRAC_PI_2).cos(),
            DistanceFn::Diagonal => x.abs().max(y.abs()),
            DistanceFn::Manhattan => (x.abs() + y.abs()) / 2.0,
        }
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord, Clone, Copy)]
pub enum ReshapingFn {
    Input,
    Flat,
    Linear,
    LinearSteep,
    Clamped,
    Smooth,
    Smooth2,
    Smooth3,
    ClampedLess,
    SmoothLow,
    Smooth3Low,
    Archipelago,
}
impl ReshapingFn {
    pub fn apply(&self, d: f32, e: f32) -> f32 {
        match self {
            ReshapingFn::Input => e,
            ReshapingFn::Flat => d,
            ReshapingFn::Linear => (e + d) / 2.0,
            ReshapingFn::LinearSteep => {
                let low = (d - 0.5).clamp(0.0, 1.0);
                let high = (d + 0.5).clamp(0.0, 1.0);
                (1.0 - e) * low + e * high
            }
            ReshapingFn::Clamped => e.clamp(d - 0.49, d + 0.49),
            ReshapingFn::Smooth => bezier3((d - 0.5).max(0.0), 0.5, (d + 0.5).min(1.0), e),
            ReshapingFn::Smooth2 => bezier3(
                (d.powi(2) - 0.5).max(0.0),
                0.5,
                ((1.0 - (1.0 - d).powi(2)) + 0.5).min(1.0),
                e,
            ),
            ReshapingFn::Smooth3 => bezier3(
                (d.powi(3) - 0.5).max(0.0),
                0.5,
                ((1.0 - (1.0 - d).powi(3)) + 0.5).min(1.0),
                e,
            ),
            //  clamp(e, d**2 - 0.45, (1-(1-d)**2)+0.45)],
            ReshapingFn::ClampedLess => e.clamp(d.powi(2) - 0.45, (1.0 - (1.0 - d).powi(2)) + 0.45),
            ReshapingFn::SmoothLow => bezier3(0.0, 0.5, (d + 0.5).min(1.0), e),
            ReshapingFn::Smooth3Low => {
                bezier3(0.0, 0.5, ((1.0 - (1.0 - d).powi(3)) + 0.5).min(1.0), e)
            }
            ReshapingFn::Archipelago => {
                let d = 1.0 - 2.0 * (d - 0.5).abs();
                bezier3((d - 0.75).max(0.0), 5.0 / 12.0, (d + 0.5).min(1.0), e)
            }
        }
    }
}

pub fn bezier3(p0: f32, p1: f32, p2: f32, t: f32) -> f32 {
    p1 + (1.0 - t).powi(2) * (p0 - p1) + t.powi(2) * (p2 - p1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn regions(seed: u64) -> Vec<VoronoiRegion> {
        generate_random_points(seed)
            .into_iter()
            .map(|site| VoronoiRegion::new(site, vec![]))
            .collect()
    }

    fn mean(values: &[f32]) -> f32 {
        values.iter().sum::<f32>() / values.len() as f32
    }

    fn correlation(a: &[f32], b: &[f32]) -> f32 {
        let (mean_a, mean_b) = (mean(a), mean(b));
        let (mut cov, mut var_a, mut var_b) = (0., 0., 0.);
        for (x, y) in a.iter().zip(b) {
            cov += (x - mean_a) * (y - mean_b);
            var_a += (x - mean_a).powi(2);
            var_b += (y - mean_b).powi(2);
        }
        cov / (var_a * var_b).sqrt()
    }

    #[test]
    fn test_same_seed_gives_same_map() {
        let generate = |seed| {
            let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
            let map = new_map(boundary, seed, DistanceFn::Diagonal, ReshapingFn::Flat);
            let regions = map.get_regions().iter();
            regions.map(|r| (r.site, r.color)).collect::<Vec<_>>()
        };
        assert!(generate(42) == generate(42));
        assert!(generate(42) != generate(43));
    }

    #[test]
    fn test_moisture_is_not_derived_from_elevation() {
        // `Input` ignores the distance, leaving elevation as a function of noise only.
        for seed in 1..=10 {
            let regions = regions(seed);
            let elevation =
                assign_elevation_map(&regions, seed, DistanceFn::Diagonal, ReshapingFn::Input);
            let moisture = assign_moisture_map(&regions, seed);
            let r = correlation(&elevation, &moisture);
            assert!(r.abs() < 0.8, "seed {seed}: correlation {r}");
        }
    }

    #[test]
    fn test_flat_reshaping_lowers_the_edges() {
        let regions = regions(42);
        let elevation = assign_elevation_map(&regions, 42, DistanceFn::Diagonal, ReshapingFn::Flat);
        let mean_where = |keep: fn(f32) -> bool| {
            let kept = regions.iter().zip(&elevation);
            let kept = kept.filter(|(r, _)| keep(r.site().x.abs().max(r.site().y.abs())));
            mean(&kept.map(|(_, e)| *e).collect::<Vec<_>>())
        };
        // The falloff alone accounts for 0.75 between the center and the border.
        assert!(mean_where(|d| d < 8.) - mean_where(|d| d > 28.) > 0.4);
    }
}
