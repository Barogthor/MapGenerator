//! Currents of the ocean of a planet: the wind turns the water into gyres, one per basin and
//! band of latitude, pressed by the rotation of the planet against the coasts lying to their west.
//!
//! This is the model of Stommel, the simplest one with these gyres, over the cells of a
//! coarse grid whatever the size of the map: on small cells, the water takes far too long to
//! settle.

use std::ops::Range;

use nalgebra_glm::Vec3;

use crate::climate::sin_latitude;
use crate::graph::{MapGraph, Region};
use crate::map::{MapSettings, MAP_SIZES};
use crate::sphere::planet_graph;
use crate::wind::{east, PlanetWinds};

/// Size of the planet whose cells are those of the coarse grid.
const GRID_SIZE: u32 = MAP_SIZES[0];

/// Width of the fast currents along the coasts, in map units.
const COAST_WIDTH: f32 = 1.5;

/// Passes over the grid until the water has settled.
const PASSES: usize = 150;

/// What flows at a place of the ocean of a planet, see `MapGraph::currents`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Current {
    /// Middle of a cell of the coarse grid, in map units.
    pub site: Vec3,
    /// Along the sphere, in a unit of its own: only its direction and the ratio of two of
    /// them mean something.
    pub velocity: Vec3,
}

/// Sets the currents of the `MapGraph` of a planet whose water is final, from the winds of its
/// `MapSettings`: they push the ocean whatever the share of the rain they bring.
pub(crate) fn assign_currents(graph: &mut MapGraph, settings: &MapSettings) {
    let ocean = Ocean::of(graph, settings);
    let stream = ocean.stream(&PlanetWinds::new(settings), PASSES);
    graph.currents = ocean.currents(&stream);
}

/// Ocean of a planet over its coarse grid. An island or a strait smaller than its cells is lost.
struct Ocean {
    grid: MapGraph,
    /// Whether each region of the grid is ocean, like most of the map over it.
    wet: Vec<bool>,
}

/// What holds the stream of a region of the ocean to those around it.
struct Balance {
    region: usize,
    /// Its neighbors, among the links of all the balances: their ids and their weights,
    /// whose sum is 1.
    around: Range<usize>,
    /// How much the wind turns the water there, counterclockwise.
    push: f32,
}

impl Ocean {
    /// Reads the ocean of the `MapGraph` of a planet over the grid of its seed.
    fn of(graph: &MapGraph, settings: &MapSettings) -> Self {
        let grid = planet_graph(&MapSettings {
            size: GRID_SIZE,
            ..*settings
        });
        let mut most = vec![0; grid.regions.len()];
        let mut closest = 0;
        for region in &graph.regions {
            closest = nearest(&grid.regions, closest, region.site);
            most[closest] += if region.ocean { 1 } else { -1 };
        }
        let wet = most.iter().map(|&most| most > 0).collect();
        Self { grid, wet }
    }

    /// Stream of the water at every corner of the grid, after a number of `passes: usize`:
    /// the water follows its level lines, the higher ones on its right, faster where they are
    /// closer. Null along the coasts, which nothing then crosses.
    fn stream(&self, winds: &PlanetWinds, passes: usize) -> Vec<f32> {
        let (balances, links) = self.balances(winds);
        let mut stream = vec![0.; self.wet.len()];
        for _ in 0..passes {
            for balance in &balances {
                let around = links[balance.around.clone()].iter();
                let around: f32 = around.map(|&(n, weight)| weight * stream[n]).sum();
                stream[balance.region] = around - balance.push;
            }
        }
        let corners = self.grid.corners.iter().map(|corner| {
            let open = corner.touches.iter().all(|&region| self.wet[region]);
            let sum: f32 = corner.touches.iter().map(|&region| stream[region]).sum();
            if open {
                sum / 3.
            } else {
                0.
            }
        });
        corners.collect()
    }

    /// Balances of all the regions of the ocean, from the east to the west as the rotation of
    /// the planet carries the gyres, and the links between them: the friction ties a region to
    /// all its neighbors, the rotation to those of its east only.
    fn balances(&self, winds: &PlanetWinds) -> (Vec<Balance>, Vec<(usize, f32)>) {
        let (regions, corners) = (&self.grid.regions, &self.grid.corners);
        let longitude = |region: usize| regions[region].site.y.atan2(regions[region].site.x);
        let mut order: Vec<_> = (0..regions.len()).filter(|&r| self.wet[r]).collect();
        order.sort_by(|&a, &b| longitude(b).total_cmp(&longitude(a)));

        let mut links = vec![];
        let mut balances = Vec::with_capacity(order.len());
        for id in order {
            let region = &regions[id];
            let east = east(region.site);
            // The rotation of the planet counts most at the equator, and not at the poles.
            let rotation = (1. - sin_latitude(region).powi(2)).max(0.).sqrt() / COAST_WIDTH;
            let first = links.len();
            let (mut weights, mut push) = (0., 0.);
            for (neighbor, ends) in sides(region) {
                let [from, to] = ends.map(|corner| corners[corner].pos);
                let offset = regions[neighbor].site - region.site;
                let distance = offset.norm();
                let eastwards = (offset.dot(&east) / distance).max(0.);
                let weight = (to - from).norm() * (1. / distance + eastwards * rotation);
                weights += weight;
                push += winds.at(from + to).dot(&(to - from));
                links.push((neighbor, weight));
            }
            for (_, weight) in &mut links[first..] {
                *weight /= weights;
            }
            balances.push(Balance {
                region: id,
                around: first..links.len(),
                push: push / weights,
            });
        }
        (balances, links)
    }

    /// The `Current` of every region of the ocean, from the stream at the corners of the grid.
    fn currents(&self, stream: &[f32]) -> Vec<Current> {
        let (regions, corners) = (&self.grid.regions, &self.grid.corners);
        let wet = regions.iter().zip(&self.wet).filter(|(_, &wet)| wet);
        let currents = wet.map(|(region, _)| {
            let site = region.site;
            // The mean velocity over a region is what leaves it, times how far it goes.
            let (mut sum, mut area) = (Vec3::zeros(), 0.);
            for (_, ends) in sides(region) {
                let [from, to] = ends.map(|corner| corners[corner].pos - site);
                sum += outflow(stream, ends) * (from + to) / 2.;
                area += from.cross(&to).norm() / 2.;
            }
            let (up, velocity) = (site.normalize(), sum / area);
            Current {
                site,
                velocity: velocity - velocity.dot(&up) * up,
            }
        });
        currents.collect()
    }
}

/// Sides of a `Region` of a planet: the id of the neighbor beyond each one, then those of the
/// corners at both ends, counterclockwise around the region.
fn sides(region: &Region) -> impl Iterator<Item = (usize, [usize; 2])> + '_ {
    let count = region.corners.len();
    // The first side is shared with the second neighbor, see `Region::corners`.
    (0..count).map(move |i| {
        let next = (i + 1) % count;
        let ends = [region.corners[i], region.corners[next]];
        (region.neighbors[next], ends)
    })
}

/// Water leaving a region of the ocean by one of its `sides`, from the stream at every corner:
/// negative when it comes in.
fn outflow(stream: &[f32], [from, to]: [usize; 2]) -> f32 {
    stream[from] - stream[to]
}

/// Id of the region of a planet whose site is the nearest to a `place: Vec3`, walking from one
/// neighbor to the next: the closer the region it starts from, the faster.
fn nearest(regions: &[Region], start: usize, place: Vec3) -> usize {
    let closeness = |region: usize| regions[region].site.dot(&place);
    let mut closest = start;
    loop {
        let around = regions[closest].neighbors.iter().copied();
        let next = around.max_by(|&a, &b| closeness(a).total_cmp(&closeness(b)));
        match next.filter(|&next| closeness(next) > closeness(closest)) {
            Some(next) => closest = next,
            None => return closest,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::climate::tests::{generate, settings, PLANETS};
    use crate::map::MapShape;

    /// Local winds of the app.
    const LOCAL_WINDS: usize = 6;

    /// The same settings with another number of local winds.
    fn blown(settings: &MapSettings, local_wind_count: usize) -> MapSettings {
        MapSettings {
            local_wind_count,
            ..*settings
        }
    }

    /// Currents of a planet already generated, under other local winds.
    fn currents(graph: &MapGraph, settings: &MapSettings) -> Vec<Current> {
        let mut graph = graph.clone();
        assign_currents(&mut graph, settings);
        assert!(fastest(&graph.currents) > 0., "no current");
        graph.currents
    }

    fn fastest(currents: &[Current]) -> f32 {
        let speeds = currents.iter().map(|current| current.velocity.norm());
        speeds.fold(0., f32::max)
    }

    #[test]
    fn a_flat_map_has_no_current() {
        for seed in 1..=5 {
            let flat = generate(MapSettings {
                shape: MapShape::Flat,
                ..blown(&settings(seed), LOCAL_WINDS)
            });
            assert!(flat.regions.iter().any(|r| r.ocean), "seed {seed}");
            assert_eq!(flat.currents, [], "seed {seed}");
            let planet = &PLANETS[seed as usize - 1].1;
            assert!(fastest(&planet.currents) > 0., "seed {seed}: no current");
        }
    }

    /// Mean current over the ocean between two latitudes in degrees, both hemispheres
    /// together: to the east, then to the closest pole. `None` where there is none.
    fn mean<'a>(currents: impl Iterator<Item = &'a Current>, band: [f32; 2]) -> Option<[f32; 2]> {
        let (mut count, mut sum) = (0, [0.; 2]);
        for Current { site, velocity } in currents {
            let up = site.normalize();
            let latitude = up.z.asin().to_degrees();
            if (band[0]..=band[1]).contains(&latitude.abs()) {
                let east = Vec3::z().cross(&up).normalize();
                let pole = up.cross(&east) * latitude.signum();
                count += 1;
                sum[0] += velocity.dot(&east);
                sum[1] += velocity.dot(&pole);
            }
        }
        (count > 0).then(|| sum.map(|sum| sum / count as f32))
    }

    /// Whether a land of the map lies less than 2 units to the east (1) or to the west (-1).
    fn by_the_coast(graph: &MapGraph, place: Vec3, side: f32) -> bool {
        let east = Vec3::z().cross(&place).normalize();
        let mut region = 0;
        (1..=4).any(|step| {
            region = nearest(
                &graph.regions,
                region,
                place + side * 0.5 * step as f32 * east,
            );
            graph.regions[region].is_land()
        })
    }

    /// Means of the currents of a planet times the way they should go: along the parallels in
    /// three bands, then towards the pole along both coasts in two bands.
    fn gyres(graph: &MapGraph, currents: &[Current]) -> [f32; 7] {
        let along = |band, way: f32| way * mean(currents.iter(), band).expect("no ocean")[0];
        let coast = |side, band, way: f32| {
            let near = currents
                .iter()
                .filter(|c| by_the_coast(graph, c.site, side));
            way * mean(near, band).expect("no coast")[1]
        };
        // The eastern coast of a land has it to its west.
        let (eastern, western) = (-1., 1.);
        [
            along([5., 20.], -1.),
            along([38., 52.], 1.),
            along([68., 82.], -1.),
            coast(eastern, [15., 40.], 1.),
            coast(western, [15., 40.], -1.),
            coast(eastern, [50., 70.], -1.),
            coast(western, [50., 70.], 1.),
        ]
    }

    #[test]
    fn the_currents_turn_around_the_oceans() {
        for count in [0, LOCAL_WINDS] {
            let mut lowest = [f32::MAX; 7];
            for (settings, graph) in PLANETS.iter() {
                let currents = currents(graph, &blown(settings, count));
                let gyres = gyres(graph, &currents);
                lowest = std::array::from_fn(|i| lowest[i].min(gyres[i]));
                let case = format!("seed {}, {count} local winds", settings.seed);
                assert!(gyres.iter().all(|&way| way > 0.), "{case}: {gyres:.3?}");
                // The rotation of the planet presses the gyres against the eastern coasts.
                assert!(gyres[3] > gyres[4], "{case}: {gyres:.3?}");
            }
            println!("AC-3: {count} local winds: at least {lowest:.3?}");
        }
    }

    #[test]
    fn the_currents_neither_cross_the_coasts_nor_pile_up() {
        let (mut coasts, mut least) = (0, 1f32);
        for (settings, graph) in PLANETS.iter() {
            for count in [0, LOCAL_WINDS] {
                let case = format!("seed {}, {count} local winds", settings.seed);
                let settings = blown(settings, count);
                let ocean = Ocean::of(graph, &settings);
                let stream = ocean.stream(&PlanetWinds::new(&settings), PASSES);
                let largest = stream.iter().fold(0f32, |most, s| most.max(s.abs()));
                assert!(largest > 0., "{case}: no current");
                let currents = ocean.currents(&stream);
                let mut velocities = vec![Vec3::zeros(); ocean.wet.len()];
                let wet = (0..ocean.wet.len()).filter(|&region| ocean.wet[region]);
                for (region, current) in wet.clone().zip(&currents) {
                    velocities[region] = current.velocity;
                }
                // What the velocities on both sides of a side tell of its flow.
                let (mut both, mut told, mut flows) = (0., 0., 0.);
                for region in wet {
                    let mut left = 0.;
                    for (neighbor, ends) in sides(&ocean.grid.regions[region]) {
                        let flow = outflow(&stream, ends);
                        left += flow;
                        if !ocean.wet[neighbor] {
                            assert_eq!(flow, 0., "{case}: {region} flows on the land");
                            coasts += 1;
                            continue;
                        }
                        let mut back = sides(&ocean.grid.regions[neighbor]);
                        let (_, ends) = back.find(|side| side.0 == region).unwrap();
                        assert_eq!(outflow(&stream, ends), -flow, "{case}: {region}");
                        let [from, to] = ends.map(|corner| ocean.grid.corners[corner].pos);
                        let across = (from + to).normalize().cross(&(to - from));
                        let velocity = (velocities[region] + velocities[neighbor]) / 2.;
                        let velocity = velocity.dot(&across);
                        both += velocity * flow;
                        told += velocity * velocity;
                        flows += flow * flow;
                    }
                    assert!(left.abs() < 1e-5 * largest, "{case}: {left} in {region}");
                }
                let agreement = both / (told * flows).sqrt();
                assert!(agreement > 0.8, "{case}: {agreement}");
                least = least.min(agreement);
            }
        }
        println!("AC-4: {coasts} sides on the coasts, agreement of {least:.3} at least");
        assert!(coasts > 10_000, "{coasts} coasts");
    }

    /// Largest change of a current between two numbers of passes, as a share of the fastest.
    fn unsettled(graph: &MapGraph, settings: &MapSettings) -> f32 {
        let ocean = Ocean::of(graph, settings);
        let winds = PlanetWinds::new(settings);
        let [once, twice] =
            [1, 2].map(|times| ocean.currents(&ocean.stream(&winds, times * PASSES)));
        assert!(fastest(&once) > 0., "no current");
        let changes = once.iter().zip(&twice);
        let changes = changes.map(|(a, b)| (a.velocity - b.velocity).norm());
        changes.fold(0., f32::max) / fastest(&once)
    }

    #[test]
    fn the_currents_settle() {
        for count in [0, LOCAL_WINDS] {
            let changes = PLANETS.iter().map(|(settings, graph)| {
                let change = unsettled(graph, &blown(settings, count));
                println!("seed {}, {count} local winds: {change}", settings.seed);
                change
            });
            let largest = changes.fold(0., f32::max);
            println!("AC-5: {count} local winds: {largest:.4} of the fastest");
            assert!(largest < 0.04, "{count} local winds: {largest}");
        }
    }

    #[test]
    fn a_planet_without_ocean_or_without_land_has_sound_currents() {
        for seed in 1..=5 {
            let [dry, drowned] = [0., 1.].map(|sea_level| {
                let settings = blown(&settings(seed), LOCAL_WINDS);
                generate(MapSettings {
                    sea_level,
                    // Some would still stand out of the highest sea.
                    volcano_share: 0.,
                    hotspot_count: 0,
                    ..settings
                })
            });
            assert!(dry.regions.iter().all(|r| !r.ocean), "seed {seed}");
            assert_eq!(dry.currents, [], "seed {seed}");

            assert!(drowned.regions.iter().all(|r| r.ocean), "seed {seed}");
            assert_eq!(drowned.currents.len(), 4002, "seed {seed}");
            for Current { site, velocity } in &drowned.currents {
                let finite = velocity.iter().all(|v| v.is_finite());
                assert!(finite, "seed {seed}: {velocity:?} at {site:?}");
                let up = velocity.dot(&site.normalize()).abs();
                assert!(up < 1e-5 * fastest(&drowned.currents), "seed {seed}: {up}");
            }
            // As fast as those between the coasts, not running away.
            let planet = &PLANETS[seed as usize - 1].1;
            let ratio = fastest(&drowned.currents) / fastest(&planet.currents);
            println!("AC-5: seed {seed}, drowned: {ratio:.2} times the usual speed");
            assert!((0.1..10.).contains(&ratio), "seed {seed}: {ratio}");
        }
    }

    #[test]
    fn the_grid_reads_the_ocean_of_the_map() {
        // The cells of a map of the size of the grid are those of the grid.
        for (settings, graph) in PLANETS.iter() {
            let ocean = Ocean::of(graph, settings);
            let regions = graph.regions.iter().zip(&ocean.grid.regions);
            for ((region, cell), wet) in regions.zip(&ocean.wet) {
                assert_eq!(region.site, cell.site, "seed {}", settings.seed);
                assert_eq!(region.ocean, *wet, "seed {}", settings.seed);
            }
        }
        // Those of a larger map each count for the closest one.
        let settings = MapSettings {
            size: 128,
            ..settings(1)
        };
        let graph = generate(settings);
        let ocean = Ocean::of(&graph, &settings);
        let mut most = vec![0; ocean.wet.len()];
        for region in &graph.regions {
            let closeness = |id: &usize| ocean.grid.regions[*id].site.dot(&region.site);
            let closest = (0..most.len()).max_by(|a, b| closeness(a).total_cmp(&closeness(b)));
            most[closest.unwrap()] += if region.ocean { 1 } else { -1 };
        }
        let wet: Vec<_> = most.iter().map(|&most| most > 0).collect();
        assert!(wet == ocean.wet, "another ocean");
    }
}
