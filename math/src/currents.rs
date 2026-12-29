//! Currents of the ocean of a planet: the wind turns the water into gyres, one per basin and
//! band of latitude, pressed by the rotation of the planet against the coasts lying to their west.
//! They carry the warmth of one latitude to another, and to the lands by the coasts.
//!
//! This is the model of Stommel, the simplest one with these gyres, over the cells of a
//! coarse grid whatever the size of the map: on small cells, the water takes far too long to
//! settle.
//!
//! What the water carries is not its temperature but the square of the sine of the latitude
//! it comes from: the temperature is linear in it, and any climate can then be read from it.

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

/// Passes over the grid until the water has settled, then until its warmth has.
const PASSES: usize = 150;

/// How far the water carries its warmth: the stronger, the longer it takes to get that of the
/// latitude it flows through.
const STRENGTH: f32 = 10.;

/// How much the water also mixes with the one next to it, without flowing there, in the unit of
/// the stream.
const MIXING: f32 = 0.3;

/// Distance over which the land forgets the warmth of the ocean, in map units.
const LAND_REACH: f32 = 3.;

/// Distance to the cells of the grid that a cell of the map reads, in map units: those around
/// the closest one.
const GRID_REACH: f32 = 1.7;

/// What flows at a place of the ocean of a planet, see `MapGraph::currents`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Current {
    /// Middle of a cell of the coarse grid, in map units.
    pub site: Vec3,
    /// Along the sphere, in a unit of its own: only its direction and the ratio of two of
    /// them mean something.
    pub velocity: Vec3,
}

/// Sets the currents of the `MapGraph` of a planet whose water is final, and the latitudes they
/// bring their warmth from, from the winds of its `MapSettings`: they push the ocean whatever
/// the share of the rain they bring.
pub fn assign_currents(graph: &mut MapGraph, settings: &MapSettings) {
    let ocean = Ocean::of(graph, settings);
    let stream = ocean.stream(&PlanetWinds::new(settings), PASSES);
    graph.currents = ocean.currents(&stream);
    let shifts = ocean.latitude_shifts(&stream, PASSES);
    for (region, &cell) in graph.regions.iter_mut().zip(&ocean.closest) {
        region.latitude_shift = ocean.read(&shifts, cell, region.site);
    }
}

/// Ocean of a planet over its coarse grid. An island or a strait smaller than its cells is lost.
struct Ocean {
    grid: MapGraph,
    /// Id of the region of the grid that is the closest to each region of the map.
    closest: Vec<usize>,
    /// Whether each region of the grid is ocean, like most of the map over it.
    wet: Vec<bool>,
}

/// Values of some regions of the grid, each one held to those around it.
#[derive(Default)]
struct Balances {
    /// Each one is balanced after those before it.
    list: Vec<Balance>,
    /// Ids of the neighbors of all these regions, and their weights.
    links: Vec<(usize, f32)>,
}

/// What holds the value of a region to those around it.
struct Balance {
    region: usize,
    /// Its neighbors, among `Balances::links`.
    around: Range<usize>,
    /// What it gets besides the values around it.
    push: f32,
}

impl Balances {
    /// Adds the balance of a `region: usize`: its value is the mean of those `around` it, from
    /// their ids and their weights, and of 0 with the weight `rest: f32`, moved by a
    /// `push: f32` which counts the less the heavier they all are.
    fn hold(
        &mut self,
        region: usize,
        around: impl IntoIterator<Item = (usize, f32)>,
        rest: f32,
        push: f32,
    ) {
        let first = self.links.len();
        self.links.extend(around);
        let links = &mut self.links[first..];
        let weights = links.iter().fold(rest, |sum, (_, weight)| sum + weight);
        for (_, weight) in links {
            *weight /= weights;
        }
        self.list.push(Balance {
            region,
            around: first..self.links.len(),
            push: push / weights,
        });
    }

    /// Values of the `count: usize` regions of the grid after a number of `passes: usize`,
    /// null for those that nothing holds.
    fn settle(&self, count: usize, passes: usize) -> Vec<f32> {
        let mut values = vec![0.; count];
        for _ in 0..passes {
            for balance in &self.list {
                let around = self.links[balance.around.clone()].iter();
                let around: f32 = around.map(|&(n, weight)| weight * values[n]).sum();
                values[balance.region] = around + balance.push;
            }
        }
        values
    }
}

impl Ocean {
    /// Reads the ocean of the `MapGraph` of a planet over the grid of its seed.
    fn of(graph: &MapGraph, settings: &MapSettings) -> Self {
        let grid = planet_graph(&MapSettings {
            size: GRID_SIZE,
            ..*settings
        });
        let mut most = vec![0; grid.regions.len()];
        let mut closest = Vec::with_capacity(graph.regions.len());
        let mut cell = 0;
        for region in &graph.regions {
            cell = nearest(&grid.regions, cell, region.site);
            closest.push(cell);
            most[cell] += if region.ocean { 1 } else { -1 };
        }
        let wet = most.iter().map(|&most| most > 0).collect();
        Self { grid, closest, wet }
    }

    /// Stream of the water at every corner of the grid, after a number of `passes: usize`:
    /// the water follows its level lines, the higher ones on its right, faster where they are
    /// closer. Null along the coasts, which nothing then crosses.
    fn stream(&self, winds: &PlanetWinds, passes: usize) -> Vec<f32> {
        let stream = self.stream_balances(winds).settle(self.wet.len(), passes);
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

    /// Ids of the regions of the grid, from the east to the west.
    fn westwards(&self) -> Vec<usize> {
        let regions = &self.grid.regions;
        let longitude = |region: usize| regions[region].site.y.atan2(regions[region].site.x);
        let mut order: Vec<_> = (0..regions.len()).collect();
        order.sort_by(|&a, &b| longitude(b).total_cmp(&longitude(a)));
        order
    }

    /// Balances of the stream of all the regions of the ocean, from the east to the west as the
    /// rotation of the planet carries the gyres: the friction ties a region to all its
    /// neighbors, the rotation to those of its east only, and the wind turns the water.
    fn stream_balances(&self, winds: &PlanetWinds) -> Balances {
        let (regions, corners) = (&self.grid.regions, &self.grid.corners);
        let mut balances = Balances::default();
        for id in self.westwards().into_iter().filter(|&id| self.wet[id]) {
            let region = &regions[id];
            let east = east(region.site);
            // The rotation of the planet counts most at the equator, and not at the poles.
            let rotation = (1. - sin_latitude(region).powi(2)).max(0.).sqrt() / COAST_WIDTH;
            // Counterclockwise.
            let mut push = 0.;
            let around = sides(region).map(|(neighbor, ends)| {
                let [from, to] = ends.map(|corner| corners[corner].pos);
                let offset = regions[neighbor].site - region.site;
                let distance = offset.norm();
                let eastwards = (offset.dot(&east) / distance).max(0.);
                let weight = (to - from).norm() * (1. / distance + eastwards * rotation);
                push += winds.at(from + to).dot(&(to - from));
                (neighbor, weight)
            });
            let around: Vec<_> = around.collect();
            balances.hold(id, around, 0., -push);
        }
        balances
    }

    /// How far the warmth of every region of the grid comes from, after a number of
    /// `passes: usize`, see `Region::latitude_shift`: the water mixes what flows in, a little of
    /// what lies around, and the warmth of its own latitude. The land takes the shift of what
    /// lies around and forgets it on the way inland.
    fn latitude_shifts(&self, stream: &[f32], passes: usize) -> Vec<f32> {
        let (regions, corners) = (&self.grid.regions, &self.grid.corners);
        let own = |region: usize| sin_latitude(&regions[region]).powi(2);
        let mut balances = Balances::default();
        for id in self.westwards() {
            let site = regions[id].site;
            let (mut area, mut push) = (0., 0.);
            let mut around = vec![];
            for (neighbor, ends) in sides(&regions[id]) {
                let [from, to] = ends.map(|corner| corners[corner].pos);
                area += (from - site).cross(&(to - site)).norm() / 2.;
                let contact = (to - from).norm() / (regions[neighbor].site - site).norm();
                if !self.wet[id] {
                    around.push((neighbor, contact));
                } else if self.wet[neighbor] {
                    let weight = (-outflow(stream, ends)).max(0.) + MIXING * contact;
                    push += weight * (own(neighbor) - own(id));
                    around.push((neighbor, weight));
                }
            }
            let rest = if self.wet[id] {
                area / STRENGTH
            } else {
                area / LAND_REACH.powi(2)
            };
            balances.hold(id, around, rest, push);
        }
        balances.settle(regions.len(), passes)
    }

    /// Reads values of the regions of the grid at a `place: Vec3` of the planet, from the
    /// closest one and its neighbors: the closer, the more they count.
    fn read(&self, values: &[f32], closest: usize, place: Vec3) -> f32 {
        let regions = &self.grid.regions;
        let around = regions[closest].neighbors.iter().copied().chain([closest]);
        let (sum, weights) = around.fold((0., 0.), |(sum, weights), cell| {
            let distance = ((regions[cell].site - place).norm() / GRID_REACH).min(1.);
            let weight = (1. - distance * distance).powi(2);
            (sum + weight * values[cell], weights + weight)
        });
        sum / weights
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
    use crate::climate::tests::{generate, latitude, settings, PLANETS};
    use crate::climate::{assign_temperature, TEMPERATURE_SCALE};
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

    /// Whether such a region of the map lies less than 2 units to the east (1) or to the west
    /// (-1) of a place.
    fn reaches(graph: &MapGraph, place: Vec3, side: f32, such: impl Fn(&Region) -> bool) -> bool {
        let east = Vec3::z().cross(&place).normalize();
        let mut region = 0;
        (1..=4).any(|step| {
            region = nearest(
                &graph.regions,
                region,
                place + side * 0.5 * step as f32 * east,
            );
            such(&graph.regions[region])
        })
    }

    /// Means of the currents of a planet times the way they should go: along the parallels in
    /// three bands, then towards the pole along both coasts in two bands.
    fn gyres(graph: &MapGraph, currents: &[Current]) -> [f32; 7] {
        let along = |band, way: f32| way * mean(currents.iter(), band).expect("no ocean")[0];
        let coast = |side, band, way: f32| {
            let near = currents
                .iter()
                .filter(|c| reaches(graph, c.site, side, Region::is_land));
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

    /// The same planet with the warmth of its currents under other local winds, then without
    /// any: only the temperature is assigned again.
    fn with_and_without(graph: &MapGraph, settings: &MapSettings) -> [MapGraph; 2] {
        let mut carried = graph.clone();
        assign_currents(&mut carried, settings);
        let mut still = graph.clone();
        for region in &mut still.regions {
            region.latitude_shift = 0.;
        }
        for graph in [&mut carried, &mut still] {
            assign_temperature(graph, settings);
        }
        [carried, still]
    }

    /// How much warmer the currents make each region of a planet.
    fn warmth(graph: &MapGraph, settings: &MapSettings) -> Vec<f32> {
        let [carried, still] = with_and_without(graph, settings);
        let pairs = carried.regions.iter().zip(&still.regions);
        pairs.map(|(a, b)| a.temperature - b.temperature).collect()
    }

    fn largest(values: impl IntoIterator<Item = f32>) -> f32 {
        let sizes = values.into_iter().map(f32::abs);
        sizes.fold(0., f32::max)
    }

    #[test]
    fn the_currents_bring_the_warmth_of_another_latitude() {
        for (settings, graph) in PLANETS.iter() {
            for count in [0, LOCAL_WINDS] {
                let case = format!("seed {}, {count} local winds", settings.seed);
                let settings = blown(settings, count);
                let largest = largest(warmth(graph, &settings));
                assert!(largest > 0.02, "{case}: {largest}, nothing changed");

                // Each water comes from the latitudes of the ocean, and keeps nothing else.
                let ocean = Ocean::of(graph, &settings);
                let stream = ocean.stream(&PlanetWinds::new(&settings), PASSES);
                let shifts = ocean.latitude_shifts(&stream, PASSES);
                let wet = (0..ocean.wet.len()).filter(|&region| ocean.wet[region]);
                let own = |region: usize| sin_latitude(&ocean.grid.regions[region]).powi(2);
                let (low, high) = wet.clone().map(own).fold((1f32, 0f32), |(low, high), own| {
                    (low.min(own), high.max(own))
                });
                for region in wet {
                    let from = own(region) + shifts[region];
                    let known = (low - 1e-5..=high + 1e-5).contains(&from);
                    assert!(known, "{case}: {from} out of {low}..{high}");
                }

                // Whatever the climate, between the equator and the pole at the same height.
                let mut graph = graph.clone();
                assign_currents(&mut graph, &settings);
                for (sunlight, temperature, tilt) in
                    [(1., 0.5, 23.), (0.5, 0., 0.), (1.5, 1., 0.), (1.5, 1., 90.)]
                {
                    let climate = MapSettings {
                        sunlight,
                        temperature,
                        tilt,
                        ..settings
                    };
                    let at = |graph: &MapGraph, settings: &MapSettings| {
                        let mut graph = graph.clone();
                        assign_temperature(&mut graph, settings);
                        let regions = graph.regions.iter();
                        regions.map(|r| r.temperature).collect::<Vec<_>>()
                    };
                    let moved = |site: Vec3| {
                        let mut graph = graph.clone();
                        for region in &mut graph.regions {
                            region.site = site;
                            region.latitude_shift = 0.;
                        }
                        at(&graph, &climate)
                    };
                    let here = at(&graph, &climate);
                    let (equator, pole) = (moved(Vec3::x()), moved(Vec3::z()));
                    for (region, here) in here.iter().enumerate() {
                        let (a, b) = (equator[region], pole[region]);
                        let between = (a.min(b)..=a.max(b)).contains(here);
                        assert!(between, "{case}: {here} out of {a}..{b}");
                        assert!(TEMPERATURE_SCALE.contains(here), "{case}: {here}");
                    }

                    let mut higher = graph.clone();
                    for region in &mut higher.regions {
                        region.elevation = region.elevation.max(settings.sea_level) + 0.1;
                    }
                    for (region, (high, low)) in at(&higher, &climate).iter().zip(&here).enumerate()
                    {
                        let land = !graph.regions[region].ocean;
                        assert!(!land || high < low, "{case}: {high} over {low}");
                    }
                    for warmer in [
                        MapSettings {
                            sunlight: sunlight + 0.1,
                            ..climate
                        },
                        MapSettings {
                            temperature: temperature + 0.1,
                            ..climate
                        },
                    ] {
                        let warmer = at(&graph, &warmer);
                        let warmed = warmer.iter().zip(&here).all(|(warm, cold)| warm > cold);
                        assert!(warmed, "{case}: a colder cell");
                    }
                }
            }
        }
    }

    /// How much warmer the currents make the eastern coasts of the lands than their western
    /// ones between two latitudes in degrees, both hemispheres together: less than 2 units
    /// away in the sea, then on the land.
    fn contrast(graph: &MapGraph, warmth: &[f32], band: [f32; 2]) -> [f32; 2] {
        let mean = |at_sea: bool, side: f32| {
            let regions = graph.regions.iter().zip(warmth).filter(|(region, _)| {
                (band[0]..=band[1]).contains(&latitude(region))
                    && if at_sea {
                        region.ocean
                    } else {
                        region.is_land()
                    }
                    && reaches(graph, region.site, side, |r| {
                        if at_sea {
                            r.is_land()
                        } else {
                            r.ocean
                        }
                    })
            });
            let values: Vec<_> = regions.map(|(_, warmth)| warmth).collect();
            assert!(!values.is_empty(), "no coast");
            values.iter().copied().sum::<f32>() / values.len() as f32
        };
        // The sea of an eastern coast has the land to its west, and the land has the sea to
        // its east.
        [
            mean(true, -1.) - mean(true, 1.),
            mean(false, 1.) - mean(false, -1.),
        ]
    }

    #[test]
    fn both_coasts_of_a_continent_differ() {
        // At sea then on the land, where the eastern coasts are the warmer ones, then the
        // colder ones.
        let contrasts = |graph: &MapGraph, settings: &MapSettings| {
            let warmth = warmth(graph, settings);
            let [sea, land] = contrast(graph, &warmth, [15., 40.]);
            let [cold_sea, cold_land] = contrast(graph, &warmth, [50., 70.]);
            [sea, land, -cold_sea, -cold_land]
        };
        for count in [0, LOCAL_WINDS] {
            let all: Vec<_> = PLANETS
                .iter()
                .map(|(settings, graph)| contrasts(graph, &blown(settings, count)))
                .collect();
            let mean: [f32; 4] =
                std::array::from_fn(|i| all.iter().map(|c| c[i]).sum::<f32>() / all.len() as f32);
            let least: [f32; 4] =
                std::array::from_fn(|i| all.iter().map(|c| c[i]).fold(f32::MAX, f32::min));
            println!("AC-8: {count} local winds: {mean:.4?} on average, {least:.4?} at least");
            for (i, bound) in [0.008, 0.005, 0.008, 0.005].into_iter().enumerate() {
                assert!(mean[i] >= bound, "{count} local winds: {mean:?}");
            }
            for (contrasts, (settings, _)) in all.iter().zip(PLANETS.iter()) {
                let right = contrasts.iter().all(|&contrast| contrast > 0.);
                let seed = settings.seed;
                assert!(right, "seed {seed}, {count} local winds: {contrasts:?}");
            }
        }
        // The larger maps read the same grid.
        for (seed, size) in [(1, 128), (2, 128), (3, 128), (1, 192)] {
            let settings = MapSettings {
                size,
                ..blown(&settings(seed), LOCAL_WINDS)
            };
            let contrasts = contrasts(&generate(settings), &settings);
            println!("AC-8: seed {seed}, size {size}: {contrasts:.4?}");
            let right = contrasts.iter().all(|&contrast| contrast > 0.);
            assert!(right, "seed {seed}, size {size}: {contrasts:?}");
        }
    }

    #[test]
    fn the_currents_only_reach_the_coasts() {
        for count in [0, LOCAL_WINDS] {
            let (mut inland, mut farthest, mut coasts) = (0, 0f32, vec![]);
            for (settings, graph) in PLANETS.iter() {
                let warmth = warmth(graph, &blown(settings, count));
                let ocean: Vec<_> = graph.regions.iter().filter(|r| r.ocean).collect();
                let lands = graph.regions.iter().zip(&warmth);
                let lands: Vec<_> = lands.filter(|(r, _)| r.is_land()).collect();
                let coast = lands.iter().filter(|(r, _)| r.coast);
                coasts.push(largest(coast.map(|(_, &warmth)| warmth)));
                for (region, warmth) in lands {
                    if ocean.iter().all(|o| (o.site - region.site).norm() > 6.) {
                        inland += 1;
                        farthest = farthest.max(warmth.abs());
                    }
                }
            }
            println!("AC-10: {count} local winds: {inland} lands far from the ocean, {farthest:.4} at most, {coasts:.3?} on the coasts");
            let mean = coasts.iter().sum::<f32>() / coasts.len() as f32;
            assert!(mean > 0.025, "{count} local winds: {mean} on the coasts");
            let still = coasts.iter().any(|&coast| coast < 0.015);
            assert!(!still, "{count} local winds: {coasts:?} on the coasts");
            assert!(inland > 500, "{inland} lands");
            assert!(farthest < 0.01, "{count} local winds: {farthest}");
        }
    }

    #[test]
    fn the_tilt_reverses_the_currents_warmth() {
        for count in [0, LOCAL_WINDS] {
            let (mut least, mut level) = ([f32::MAX; 2], 0f32);
            for (settings, graph) in PLANETS.iter() {
                let case = format!("seed {}, {count} local winds", settings.seed);
                let tilted = |tilt| {
                    let settings = MapSettings {
                        tilt,
                        ..blown(settings, count)
                    };
                    warmth(graph, &settings)
                };
                let contrast = contrast(graph, &tilted(90.), [15., 40.]);
                assert!(contrast.iter().all(|&c| c < 0.), "{case}: {contrast:?}");
                least = [0, 1].map(|i| least[i].min(-contrast[i]));
                level = level.max(largest(tilted(55.)));
            }
            println!("AC-11: {count} local winds: {least:.4?} at least at 90°, {level:.5} at 55°");
            assert!(level <= 0.005, "{count} local winds: {level} at 55°");
        }
    }

    #[test]
    fn the_warmth_of_the_currents_settles() {
        for count in [0, LOCAL_WINDS] {
            let changes = PLANETS.iter().map(|(settings, graph)| {
                let ocean = Ocean::of(graph, settings);
                let winds = PlanetWinds::new(&blown(settings, count));
                let stream = ocean.stream(&winds, PASSES);
                let [once, twice] =
                    [1, 2].map(|times| ocean.latitude_shifts(&stream, times * PASSES));
                assert!(largest(once.iter().copied()) > 0.1, "nothing carried");
                largest(once.iter().zip(&twice).map(|(a, b)| a - b))
            });
            let largest = largest(changes);
            println!("{count} local winds: {largest:.6} of the square of a sine");
            assert!(largest < 1e-3, "{count} local winds: {largest}");
        }
    }

    #[test]
    fn a_planet_without_ocean_or_without_land_has_a_sound_warmth() {
        for seed in 1..=3 {
            let [dry, drowned] = [0., 1.].map(|sea_level| {
                generate(MapSettings {
                    sea_level,
                    volcano_share: 0.,
                    hotspot_count: 0,
                    ..blown(&settings(seed), LOCAL_WINDS)
                })
            });
            let still = dry.regions.iter().all(|r| r.latitude_shift == 0.);
            assert!(still, "seed {seed}: warmth from no ocean");
            let shifts = drowned.regions.iter().map(|r| r.latitude_shift);
            let largest = largest(shifts);
            println!("seed {seed}, drowned: {largest:.4}");
            assert!(largest > 0. && largest < 0.5, "seed {seed}: {largest}");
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
