//! Rain carried by the wind: the air fills up over the water, then loses its moisture over
//! the land, faster where the ground rises. Behind a relief, little is left. A single wind
//! crosses a flat map; those of a planet blow around it in bands of latitude, turned aside
//! here and there by local winds.

use std::f32::consts::TAU;
use std::ops::{Range, RangeInclusive};

use nalgebra_glm::{vec3, Vec3};
use rand::{rngs::StdRng, RngExt, SeedableRng};

use crate::climate::{sin_latitude, sun_of, FREEZING};
use crate::graph::{MapGraph, Region};
use crate::map::MapSettings;
use crate::plates::draw_on_planet;

/// Changes the seed: the local winds share nothing with what else it draws.
const SEED_MASK: u64 = 0x10CA_1A12;

/// Shares of the moisture offered to the user, see `MapSettings::wind`.
pub const WINDS: RangeInclusive<f32> = 0.0..=1.0;

/// Directions offered to the user, in degrees, see `MapSettings::wind_angle`.
pub const WIND_ANGLES: RangeInclusive<f32> = 0.0..=360.0;

/// Numbers of local winds offered to the user, see `MapSettings::local_wind_count`.
pub const LOCAL_WIND_COUNTS: RangeInclusive<usize> = 0..=12;

/// Rate at which the air loses its moisture over flat land, per map unit.
const RAIN: f32 = 0.03;

/// Rate at which the air loses its moisture per unit of elevation it climbs.
const LIFT: f32 = 4.;

/// Rate at which the air fills up over the water, per map unit.
const EVAPORATION: f32 = 0.1;

/// Returns the rain falling on every region of a `MapGraph` whose elevation and water are
/// assigned, per map unit crossed by the air: null on the water and the ghosts. The wind
/// blows towards `angle: f32`, in degrees counterclockwise from the positive x axis. The
/// relief only counts above `sea_level: f32`.
pub(crate) fn rainfall(graph: &MapGraph, angle: f32, sea_level: f32) -> Vec<f32> {
    let (sin, cos) = angle.to_radians().sin_cos();
    let wind = vec3(cos, sin, 0.);
    let regions = &graph.regions;
    let height = |r: usize| {
        if regions[r].in_map {
            regions[r].elevation.max(sea_level)
        } else {
            sea_level
        }
    };
    // Upwind first: the air of a region comes from those already crossed.
    let mut order: Vec<_> = (0..regions.len()).collect();
    order.sort_by(|&a, &b| {
        regions[a]
            .site
            .dot(&wind)
            .total_cmp(&regions[b].site.dot(&wind))
    });

    // The air enters the map full, from the ocean around it.
    let mut air = vec![1f32; regions.len()];
    let mut rain = vec![0.; regions.len()];
    for r in order {
        // Means over the upwind neighbors, weighted by how much they face the wind.
        let (mut weights, mut air_in, mut height_in, mut distance) = (0., 0., 0., 0.);
        for &n in &regions[r].neighbors {
            let offset = regions[r].site - regions[n].site;
            let length = offset.norm();
            let weight = offset.dot(&wind) / length;
            if length > 0. && weight > 0. {
                weights += weight;
                air_in += weight * air[n];
                height_in += weight * height(n);
                distance += weight * length;
            }
        }
        if weights == 0. {
            continue;
        }
        let (air_in, height_in, distance) =
            (air_in / weights, height_in / weights, distance / weights);
        if regions[r].is_land() {
            let climb = (height(r) - height_in).max(0.);
            let left = (-RAIN * distance - LIFT * climb).exp();
            rain[r] = air_in * (1. - left) / distance;
            air[r] = air_in * left;
        } else {
            air[r] = 1. - (1. - air_in) * (-EVAPORATION * distance).exp();
        }
    }
    rain
}

/// Sines of the latitudes between which the wind of a planet blows to the east, 30° and 60°:
/// closer to the equator and to the poles, it blows to the west.
const WESTERLIES: Range<f32> = 0.5..0.866_025_4;

/// Passes of the air around a planet without local winds: at any size, one more changes the
/// rain by about 0.2 %.
const PASSES: usize = 15;

/// Change of the air in a pass under which it has settled, with local winds. Some of it hardly
/// ever leaves the ice it circles over: still far from its limit, it already barely changes,
/// by less than 1e-10 a pass on some planets.
const SETTLED: f64 = 1e-12;

/// Most steps towards the settled air, each about as long as two passes: 30 are enough on most
/// planets of size 64, 130 on the slowest, and 180 at size 512.
const MAX_STEPS: usize = 500;

/// Share of the lengths of two vectors under which their product counts as null, where the
/// method of the settled air divides by it, and starts again: about a planet in a hundred
/// goes under it at size 64.
const BREAKDOWN: f64 = 1e-14;

/// Change of the air in a pass over which the method of the settled air has failed.
const UNSETTLED: f64 = 1e-9;

/// Distance from its center at which a local wind has died out, in degrees around the planet.
const LOCAL_REACH: f32 = 40.;

/// Share of the latitude of the sun that the bands of the winds follow: on a planet tilted like
/// the Earth, about 9° on each side of the year.
const SUN_SHARE: f32 = 0.4;

/// Strength of a local wind at its center, that of the bands being 1: alone, it turns the wind
/// there to within 30° of its own direction.
const LOCAL_STRENGTH: f32 = 2.;

/// A wind of a planet blowing around a place, on top of those of the bands.
#[derive(Clone, Debug, PartialEq)]
struct LocalWind {
    /// Direction of its center from that of the planet, as a unit vector.
    center: Vec3,
    /// Axis of the planet it turns around, a quarter of a turn away from its center.
    axis: Vec3,
}

impl LocalWind {
    /// Draws a wind evenly all over the planet, blowing in any direction.
    fn draw(rng: &mut StdRng) -> Self {
        let center = draw_on_planet(rng).normalize();
        // Any direction to turn from will do: that of the bands is defined everywhere.
        let from = band_wind(center, center.z);
        let (sin, cos) = rng.random_range(0.0..TAU).sin_cos();
        Self {
            center,
            axis: cos * from + sin * center.cross(&from),
        }
    }

    /// What it adds to the wind in a direction `up: Vec3` from the center of the planet:
    /// `None` out of its reach.
    fn at(&self, up: Vec3) -> Option<Vec3> {
        let distance = up.dot(&self.center).clamp(-1., 1.).acos().to_degrees() / LOCAL_REACH;
        let strength = LOCAL_STRENGTH * (1. - distance * distance).powi(2);
        (distance < 1.).then(|| strength * self.axis.cross(&up))
    }
}

/// Winds of a planet: those of the bands of latitude, and the local ones.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlanetWinds {
    local: Vec<LocalWind>,
    /// Sine of the latitude where the winds of both hemispheres meet: 0 over the year.
    meeting: f32,
    /// The same on the summer solstice of the north, the farthest it goes.
    farthest: f32,
}

impl PlanetWinds {
    /// Returns the `PlanetWinds` that the seed of some `MapSettings` draws, one after the
    /// other: another one keeps those before it.
    pub fn new(settings: &MapSettings) -> Self {
        let mut rng = StdRng::seed_from_u64(settings.seed ^ SEED_MASK);
        let local = (0..settings.local_wind_count).map(|_| LocalWind::draw(&mut rng));
        Self {
            local: local.collect(),
            meeting: 0.,
            farthest: (SUN_SHARE * settings.tilt).to_radians().sin(),
        }
    }

    /// Returns the `PlanetWinds` of a time of the year, from the first number of
    /// `climate::sun_of`, a `f32` from -1 to 1: the bands follow the sun, up to a share of the
    /// tilt of the axis, and the local winds stay. Those of the year are those of 0.
    pub fn under(&self, sun: f32) -> Self {
        Self {
            meeting: sun * self.farthest,
            ..self.clone()
        }
    }

    /// Returns what the arrow of a `site: Vec3` shows under a `sun: f32`, see `under`: a `Vec3`
    /// along the wind, whose length is the size of the arrow, 1 away from the limits of the bands.
    /// The wind itself turns at once where a limit goes by; its arrow goes little by little from
    /// the wind before to the wind after, through their mean: it turns between two that are close,
    /// and shrinks away between two that face each other.
    pub fn shown(&self, site: Vec3, sun: f32) -> Vec3 {
        /// How far from a limit the arrow starts to change, as a value of `sun`: too little for
        /// two limits to meet over a place, however tilted the axis.
        const REACH: f32 = 0.25;

        let sin_latitude = site.normalize().z;
        let limits = [
            -WESTERLIES.end,
            -WESTERLIES.start,
            0.,
            WESTERLIES.start,
            WESTERLIES.end,
        ];
        // The sun that brings each limit there, even out of the year: the inverse of `band`.
        // Without any tilt, it is infinite or not even a number, and no limit goes by.
        let turns = limits
            .map(|limit| (sin_latitude - limit) / (1. - limit * sin_latitude) / self.farthest);
        let near = turns.into_iter().find(|turn| (turn - sun).abs() < REACH);
        let Some(turn) = near else {
            return self.under(sun).at(site);
        };
        let [before, after] = [turn - REACH, turn + REACH].map(|sun| self.under(sun).at(site));
        let share = (sun - turn + REACH) / (2. * REACH);
        before.lerp(&after, share * share * (3. - 2. * share))
    }

    /// Sine of the latitude whose wind blows over a place, from that of its own one: the poles
    /// keep theirs. On the map of Mercator, all the bands slide by the same length.
    fn band(&self, sin_latitude: f32) -> f32 {
        (sin_latitude - self.meeting) / (1. - self.meeting * sin_latitude)
    }

    /// Returns the direction the wind blows towards at a `site: Vec3` of the planet, as a
    /// unit `Vec3` tangent to the sphere: exactly that of the bands out of reach of the
    /// local winds, and where they cancel it out.
    pub fn at(&self, site: Vec3) -> Vec3 {
        /// Length under which the sum of the winds has no direction left.
        const CALM: f32 = 1e-3;

        let up = site.normalize();
        let band = band_wind(up, self.band(up.z));
        let local = self.local.iter().filter_map(|wind| wind.at(up));
        // Without any, the wind of the bands is not even rounded.
        match local.reduce(|sum, wind| sum + wind) {
            Some(local) => {
                let wind = band + local;
                // Next to nothing, what the rounding lifts off the ground would count.
                let wind = wind - wind.dot(&up) * up;
                wind.try_normalize(CALM).unwrap_or(band)
            }
            None => band,
        }
    }
}

/// The east in a direction `up: Vec3` from the center of a planet, as a unit `Vec3`. The very
/// poles have none: any direction leads away from them.
pub(crate) fn east(up: Vec3) -> Vec3 {
    let east = vec3(-up.y, up.x, 0.).try_normalize(0.);
    east.unwrap_or_else(Vec3::y)
}

/// Wind of the bands of latitude in a direction `up: Vec3` from the center of the planet,
/// as a unit vector tangent to the sphere: as much along the parallel as along the meridian,
/// to the east and the pole between 30° and 60°, to the west and the equator elsewhere. The band
/// is that of a `sin_latitude: f32`, which is `up.z` over the year.
fn band_wind(up: Vec3, sin_latitude: f32) -> Vec3 {
    let east = east(up);
    // On the equator, neither pole is closer.
    let hemisphere = if sin_latitude == 0. {
        0.
    } else {
        sin_latitude.signum()
    };
    let wind = (east + hemisphere * up.cross(&east)).normalize();
    if WESTERLIES.contains(&sin_latitude.abs()) {
        wind
    } else {
        -wind
    }
}

/// What the air goes through over a region of a planet.
struct Crossing {
    region: usize,
    /// Its upwind neighbors, among the links of all the crossings.
    upwind: Range<usize>,
    /// Mean distance from these neighbors.
    distance: f32,
    /// Share of its moisture that the air keeps, then what it takes from the water.
    kept: f32,
    gained: f32,
}

/// Returns the rain falling on every region of the `MapGraph` of a planet whose elevation,
/// water and temperature are assigned, at the rates of `rainfall`: null on the water. The
/// frozen water leaves the air as it is.
pub(crate) fn planet_rainfall(graph: &MapGraph, sea_level: f32, winds: &PlanetWinds) -> Vec<f32> {
    rainfall_when(graph, sea_level, winds, |region| region.temperature)
}

/// Returns the rain of the year on every region of the `MapGraph` of a planet, see
/// `planet_rainfall`, and that of its solstices, the summer one of the north first: both follow
/// their winds and the ice of that day. Without any tilt, the year has no season: `None`.
pub(crate) fn seasonal_rainfall(
    graph: &MapGraph,
    settings: &MapSettings,
) -> (Vec<f32>, Option<[Vec<f32>; 2]>) {
    let winds = PlanetWinds::new(settings);
    let year = || planet_rainfall(graph, settings.sea_level, &winds);
    if settings.tilt == 0. {
        return (year(), None);
    }
    // Each one takes long on a large planet, and they share nothing.
    std::thread::scope(|scope| {
        let solstices = [0.5, 0.].map(|date| {
            let winds = winds.under(sun_of(date)[0]);
            let temperature = move |region: &Region| region.temperature_at(date);
            scope.spawn(move || rainfall_when(graph, settings.sea_level, &winds, temperature))
        });
        let year = year();
        (year, Some(solstices.map(|rain| rain.join().unwrap())))
    })
}

/// `planet_rainfall` at another time of the year, given by the winds and by the `temperature`
/// of the water.
fn rainfall_when(
    graph: &MapGraph,
    sea_level: f32,
    winds: &PlanetWinds,
    temperature: impl Fn(&Region) -> f32,
) -> Vec<f32> {
    let open_water = |r: &Region| r.water && temperature(r) >= FREEZING;
    let around = crossings(graph, sea_level, winds, open_water);
    let air = first_air(graph, open_water);
    let air = if winds.local.is_empty() {
        air_after(&around, air, PASSES)
    } else {
        settled_air(&around, &air)
    };
    rain_from(graph, &around, &air)
}

/// Air of a planet before its first pass, close to where the passes lead: it circles over the
/// water where the winds part, at 30°, and takes long to fill up. Without open water, no
/// moisture at all.
fn first_air(graph: &MapGraph, open_water: impl Fn(&Region) -> bool) -> Vec<f32> {
    let regions = graph.regions.iter();
    regions
        .map(|r| if open_water(r) { 1. } else { 0. })
        .collect()
}

/// Air coming over a region from its upwind neighbors.
fn air_in(links: &[(usize, f32)], air: &[f32], crossing: &Crossing) -> f32 {
    let upwind = links[crossing.upwind.clone()].iter();
    upwind.map(|&(n, weight)| weight * air[n]).sum()
}

/// Air of a planet once it went around for a number of `passes: usize`. The wind has neither
/// a start nor an end there: each pass begins with the air of the previous one.
fn air_after((crossings, links): &Crossings, mut air: Vec<f32>, passes: usize) -> Vec<f32> {
    for _ in 0..passes {
        for crossing in crossings {
            air[crossing.region] = crossing.gained + crossing.kept * air_in(links, &air, crossing);
        }
    }
    air
}

/// Air of a planet that one more pass leaves as it is, from the `air: &[f32]` of the first
/// one: where endless passes would lead, more than 20,000 of them over some ice. A pass being
/// linear, this air is the solution of a linear system, found by the method of the stabilized
/// biconjugate gradients (BiCGSTAB), which starts again from the air it reached whenever it
/// breaks down, or nearly. The ice that no other air reaches keeps its own. Should a pass
/// still change the air it found, the air is that of the usual passes.
fn settled_air(around: &Crossings, first: &[f32]) -> Vec<f32> {
    let (crossings, links) = around;
    // Only what a pass reads, side by side in memory: for each crossing its region, the end of
    // its upwind neighbors, what it keeps and gains, then apart the ids of these neighbors.
    let mut steps = Vec::with_capacity(crossings.len());
    let mut upwind = Vec::with_capacity(links.len());
    // Their shares add up to 1 again in double precision: over the ice, the error of the single
    // one would count as a leak.
    let mut shares = Vec::with_capacity(links.len());
    for crossing in crossings {
        let links = &links[crossing.upwind.clone()];
        let sum: f64 = links.iter().map(|&(_, weight)| f64::from(weight)).sum();
        upwind.extend(links.iter().map(|&(n, _)| n as u32));
        shares.extend(links.iter().map(|&(_, weight)| f64::from(weight) / sum));
        let end = upwind.len() as u32;
        steps.push((crossing.region as u32, end, crossing.kept, crossing.gained));
    }
    // What a pass adds to some air, the water giving its moisture or not: left in `change`.
    let pass = |air: &[f64], evaporation: f64, change: &mut [f64]| {
        change.copy_from_slice(air);
        let mut start = 0;
        for &(region, end, kept, gained) in &steps {
            let links = start..end as usize;
            start = links.end;
            let links = upwind[links.clone()].iter().zip(&shares[links]);
            let air_in: f64 = links.map(|(&n, share)| share * change[n as usize]).sum();
            change[region as usize] = evaporation * f64::from(gained) + f64::from(kept) * air_in;
        }
        for (change, air) in change.iter_mut().zip(air) {
            *change -= air;
        }
    };
    // Products of a vector with another one and with itself, in the order of the regions: both
    // at once take no longer than one. In another order, their rounding would change, and a few
    // biomes with it, where the air hardly leaves the ice.
    let products = |a: &[f64], b: &[f64]| {
        let both = a.iter().zip(b).map(|(a, b)| (a * b, a * a));
        both.fold((-0., -0.), |sum, both| (sum.0 + both.0, sum.1 + both.1))
    };
    // Whether the method cannot divide by the product of two vectors, given those of each one
    // with itself.
    let null = |product: f64, a: f64, b: f64| {
        !product.is_normal() || product.abs() < BREAKDOWN * (a * b).sqrt()
    };

    let mut air: Vec<_> = first.iter().map(|&air| f64::from(air)).collect();
    // What a pass would still change; the other names are those of the method.
    let mut left = vec![0.; air.len()];
    pass(&air, 1., &mut left);
    let (mut along, mut across) = (vec![0.; air.len()], vec![0.; air.len()]);
    let mut shadow = left.clone();
    let mut direction = left.clone();
    let (mut rho, mut left_squared) = products(&left, &shadow);
    let mut shadow_squared = left_squared;
    for _ in 0..MAX_STEPS {
        if left.iter().all(|left| left.abs() < SETTLED) {
            break;
        }
        pass(&direction, 0., &mut along);
        let (pivot, along_squared) = products(&along, &shadow);
        if null(rho, shadow_squared, left_squared) || null(pivot, shadow_squared, along_squared) {
            // The method broke down: it starts again from the air it reached.
            shadow.clone_from(&left);
            direction.clone_from(&left);
            rho = left_squared;
            shadow_squared = left_squared;
            if !rho.is_normal() {
                break;
            }
            continue;
        }
        let alpha = -rho / pivot;
        for (left, along) in left.iter_mut().zip(&along) {
            *left += alpha * along;
        }
        pass(&left, 0., &mut across);
        let (slope, across_squared) = products(&across, &left);
        let omega = -slope / across_squared.max(f64::MIN_POSITIVE);
        for (i, air) in air.iter_mut().enumerate() {
            *air += alpha * direction[i] + omega * left[i];
            left[i] += omega * across[i];
        }
        let next;
        (next, left_squared) = products(&left, &shadow);
        let beta = next / rho * alpha / omega;
        rho = next;
        for (i, direction) in direction.iter_mut().enumerate() {
            *direction = left[i] + beta * (*direction + omega * along[i]);
        }
    }
    // What a pass really changes, which the method only follows: a number that is not one
    // counts as a change.
    pass(&air, 1., &mut left);
    if !left.iter().all(|left| left.abs() < UNSETTLED) {
        return air_after(around, first.to_vec(), PASSES);
    }
    // Over the ice that the air hardly leaves, it may end up slightly out of its bounds.
    air.iter().map(|&air| air.clamp(0., 1.) as f32).collect()
}

/// Rain that the `air: &[f32]` of a planet leaves on its land.
fn rain_from(graph: &MapGraph, (crossings, links): &Crossings, air: &[f32]) -> Vec<f32> {
    let regions = &graph.regions;
    let mut rain = vec![0.; regions.len()];
    for crossing in crossings.iter().filter(|c| regions[c.region].is_land()) {
        rain[crossing.region] =
            air_in(links, air, crossing) * (1. - crossing.kept) / crossing.distance;
    }
    rain
}

/// Crossings of all the regions of a planet in the order of a pass, with the links to their
/// upwind neighbors: their ids and their weights, whose sum is 1.
type Crossings = (Vec<Crossing>, Vec<(usize, f32)>);

/// Crossings of all the regions of a planet, upwind first as far as the loops of the air and
/// the local winds allow.
fn crossings(
    graph: &MapGraph,
    sea_level: f32,
    winds: &PlanetWinds,
    open_water: impl Fn(&Region) -> bool,
) -> Crossings {
    let regions = &graph.regions;
    let height = |r: usize| regions[r].elevation.max(sea_level);
    // On the map of Mercator, where the wind of a whole band blows along one diagonal: only
    // the edge of the map, the limits of the bands and the local winds need another pass.
    let along = |region: &Region| {
        let sin_latitude = winds.band(sin_latitude(region)).abs();
        let diagonal = region.site.y.atan2(region.site.x) + sin_latitude.atanh();
        if WESTERLIES.contains(&sin_latitude) {
            diagonal
        } else {
            -diagonal
        }
    };
    let along: Vec<_> = regions.iter().map(along).collect();
    let mut order: Vec<_> = (0..regions.len()).collect();
    order.sort_by(|&a, &b| along[a].total_cmp(&along[b]));

    let mut links = Vec::with_capacity(4 * regions.len());
    let mut crossings = Vec::with_capacity(regions.len());
    for r in order {
        let region = &regions[r];
        let wind = winds.at(region.site);
        let first = links.len();
        // Means over the upwind neighbors, weighted by how much they face the wind.
        let (mut weights, mut height_in, mut distance) = (0., 0., 0.);
        for &n in &region.neighbors {
            let offset = region.site - regions[n].site;
            let length = offset.norm();
            let weight = offset.dot(&wind) / length;
            if weight > 0. {
                weights += weight;
                height_in += weight * height(n);
                distance += weight * length;
                links.push((n, weight));
            }
        }
        for (_, weight) in &mut links[first..] {
            *weight /= weights;
        }
        let (height_in, distance) = (height_in / weights, distance / weights);
        let (kept, gained) = if region.is_land() {
            let climb = (height(r) - height_in).max(0.);
            ((-RAIN * distance - LIFT * climb).exp(), 0.)
        } else if open_water(region) {
            let kept = (-EVAPORATION * distance).exp();
            (kept, 1. - kept)
        } else {
            (1., 0.)
        };
        crossings.push(Crossing {
            region: r,
            upwind: first..links.len(),
            distance,
            kept,
            gained,
        });
    }
    (crossings, links)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::climate::tests::{generate, settings, under, PLANETS};
    use crate::map::MapShape;
    use crate::sphere::PLANET_RADIUS;
    use std::sync::LazyLock;

    const SEA: f32 = 0.5;

    /// Winds of a planet without any local one.
    const BANDS: PlanetWinds = PlanetWinds {
        local: vec![],
        meeting: 0.,
        farthest: 0.,
    };

    /// Regions in a row along the x axis, `spacing: f32` apart, each next to the previous
    /// and the next one: land at the given elevation, or ocean for `None`.
    fn row(elevations: &[Option<f32>], spacing: f32) -> MapGraph {
        let regions = elevations.iter().enumerate().map(|(i, elevation)| Region {
            site: vec3(i as f32 * spacing, 0., 0.),
            in_map: true,
            neighbors: (i.saturating_sub(1)..=i + 1)
                .filter(|&n| n != i && n < elevations.len())
                .collect(),
            elevation: elevation.unwrap_or(0.1),
            water: elevation.is_none(),
            ocean: elevation.is_none(),
            ..Region::default()
        });
        MapGraph {
            regions: regions.collect(),
            ..MapGraph::default()
        }
    }

    fn assert_close(actual: f32, expected: f32, context: &str) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "{context}: {actual}, not {expected}"
        );
    }

    #[test]
    fn flat_land_dries_away_from_the_ocean() {
        let graph = row(&[None, Some(SEA), Some(SEA), Some(SEA), Some(SEA)], 1.);
        let rain = rainfall(&graph, 0., SEA);
        // The ocean holds no rain, and the sea floor is no slope to climb.
        assert_eq!(rain[0], 0.);
        let fallen = 1. - (-RAIN).exp();
        for (i, &rain) in rain.iter().enumerate().skip(1) {
            let expected = fallen * (-RAIN * (i - 1) as f32).exp();
            assert_close(rain, expected, &format!("region {i}"));
        }
    }

    #[test]
    fn a_relief_takes_the_rain_and_leaves_a_shadow() {
        let flat = [None, Some(0.6), Some(0.6), Some(0.6), Some(0.6), Some(0.6)];
        let ridge = [None, Some(0.6), Some(0.8), Some(1.), Some(0.8), Some(0.6)];
        let [flat, ridge] = [flat, ridge].map(|row| rainfall(&self::row(&row, 1.), 0., SEA));
        assert_eq!(flat[1], ridge[1]);
        // Up the slope, the rain exceeds that of the plain; behind it, less than half is left.
        for i in [2, 3] {
            assert!(ridge[i] > 2. * flat[i], "region {i}: {ridge:?}");
        }
        for i in [4, 5] {
            assert!(ridge[i] < 0.5 * flat[i], "region {i}: {ridge:?}");
        }
        // Air left behind the ridge: it climbed 0.5 in all, over five units.
        let left = (-5. * RAIN - 0.5 * LIFT).exp();
        let lee = rainfall(
            &row(
                &[
                    None,
                    Some(0.6),
                    Some(0.8),
                    Some(1.),
                    Some(0.8),
                    Some(0.6),
                    Some(0.6),
                ],
                1.,
            ),
            0.,
            SEA,
        );
        assert_close(lee[6], left * (1. - (-RAIN).exp()), "behind the ridge");
    }

    #[test]
    fn the_shadow_follows_the_wind() {
        let slope = [None, Some(0.6), Some(0.9), Some(0.7), Some(0.6), None];
        let mirrored: Vec<_> = slope.iter().rev().copied().collect();
        let east = rainfall(&row(&slope, 1.), 0., SEA);
        let mut west = rainfall(&row(&mirrored, 1.), 180., SEA);
        west.reverse();
        for (i, (east, west)) in east.iter().zip(&west).enumerate() {
            assert_close(*east, *west, &format!("region {i}"));
        }
        // The other way, the wet side of the same relief is the other one.
        let west = rainfall(&row(&slope, 1.), 180., SEA);
        assert!(east[1] > east[3] && west[3] > west[1], "{east:?}, {west:?}");
    }

    #[test]
    fn the_air_fills_up_over_the_water() {
        let mut profile = vec![None, Some(0.6), Some(1.), Some(0.6)];
        profile.extend([None; 10]);
        profile.push(Some(SEA));
        let rain = rainfall(&row(&profile, 1.), 0., SEA);
        assert!(rain[14] > 3. * rain[3], "{rain:?}");
        let dry = (-3. * RAIN - 0.5 * LIFT).exp();
        let air = 1. - (1. - dry) * (-10. * EVAPORATION).exp();
        assert_close(rain[14], air * (1. - (-RAIN).exp()), "after the sea");
    }

    #[test]
    fn the_rain_does_not_depend_on_the_spacing() {
        // The same relief, sampled every unit then every half unit.
        let relief = |x: f32| (x > 0.).then(|| 0.5 + 0.5 * (-(x - 6.).powi(2) / 8.).exp());
        let coarse: Vec<_> = (0..12).map(|i| relief(i as f32)).collect();
        let fine: Vec<_> = (0..24).map(|i| relief(i as f32 / 2.)).collect();
        let coarse = rainfall(&row(&coarse, 1.), 0., SEA);
        let fine = rainfall(&row(&fine, 0.5), 0., SEA);
        // A region holds the rain fallen since the previous one: half a step upwind.
        for i in 2..12 {
            let (wide, narrow) = (coarse[i], (fine[2 * i] + fine[2 * i - 1]) / 2.);
            assert!(
                (wide - narrow).abs() < 0.1 * wide.max(narrow),
                "{i}: {wide}, {narrow}"
            );
        }
    }

    #[test]
    fn the_ghosts_hold_no_relief_and_no_rain() {
        let mut graph = row(&[None, Some(0.9), Some(0.9), Some(0.9)], 1.);
        graph.regions[1].in_map = false;
        let rain = rainfall(&graph, 0., SEA);
        assert_eq!(rain[1], 0.);
        // The land behind climbs from the sea level, not from the height of the ghost.
        let left = (-RAIN - 0.4 * LIFT).exp();
        assert_close(rain[2], 1. - left, "behind the ghost");
    }

    /// Unit vectors to the east and to the north of a place, in degrees, with its site.
    fn frame(latitude: f32, longitude: f32) -> [Vec3; 3] {
        let (sin, cos) = latitude.to_radians().sin_cos();
        let (y, x) = longitude.to_radians().sin_cos();
        [
            vec3(-y, x, 0.),
            vec3(-sin * x, -sin * y, cos),
            PLANET_RADIUS * vec3(cos * x, cos * y, sin),
        ]
    }

    /// Wind of the design at the site of a region, apart from the code under test.
    fn design_wind(region: &Region) -> Vec3 {
        let site = region.site;
        let latitude = (site.z / site.norm()).asin().to_degrees();
        let [east, north, _] = frame(latitude, site.y.atan2(site.x).to_degrees());
        let wind = east + latitude.signum() * north;
        let westerly = (30. ..60.).contains(&latitude.abs());
        (if westerly { wind } else { -wind }).normalize()
    }

    #[test]
    fn the_winds_of_a_planet_blow_in_bands() {
        let bands = [
            (vec![0.1, 10., 20., 29.99], -1.),
            (vec![30.01, 40., 50., 59.99], 1.),
            (vec![60.01, 70., 80., 89., 89.99], -1.),
        ];
        for (latitudes, side) in bands {
            for latitude in latitudes {
                for longitude in (0..36).map(|i| 10. * i as f32) {
                    let case = format!("{latitude}°, {longitude}°");
                    let [east, north, site] = frame(latitude, longitude);
                    let wind = BANDS.at(site);
                    assert_close(wind.norm(), 1., &case);
                    assert_close(wind.dot(&site) / PLANET_RADIUS, 0., &case);
                    // To the west and the equator, or to the east and the pole.
                    assert!(side * wind.dot(&east) > 0.3, "{case}: {wind:?}");
                    assert!(side * wind.dot(&north) > 0.3, "{case}: {wind:?}");
                    // The other hemisphere is its reflection in the plane of the equator.
                    let south = BANDS.at(vec3(site.x, site.y, -site.z));
                    let gap = south - vec3(wind.x, wind.y, -wind.z);
                    assert!(gap.norm() < 1e-5, "{case}: {wind:?}, {south:?}");
                }
            }
        }
        // On the equator, neither hemisphere: right to the west.
        for longitude in [0., 77., 180., 301.] {
            let [east, _, site] = frame(0., longitude);
            let gap = BANDS.at(site) + east;
            assert!(gap.norm() < 1e-5, "equator, {longitude}°: {gap:?}");
        }
        // Every way leads to the equator from the very poles, which have no east.
        for pole in [PLANET_RADIUS, -PLANET_RADIUS] {
            let wind = BANDS.at(vec3(0., 0., pole));
            assert_close(wind.norm(), 1., "pole");
            assert_close(wind.z, 0., "pole");
        }
    }

    /// Winds of the bands of a planet with a given tilt of its axis, in degrees.
    fn tilted(tilt: f32) -> PlanetWinds {
        PlanetWinds::new(&MapSettings {
            tilt,
            ..settings(1)
        })
    }

    #[test]
    fn the_bands_follow_the_sun() {
        // Worked out by hand, from the latitude the sun leads them to, 0.4 * 23 = 9.2°, whose
        // sine is s: a limit of sine l goes to (l + s) / (1 + l s).
        let summer = [-55.05, -21.70, 9.2, 37.66, 64.30];
        let winter = summer.map(|limit: f32| -limit);
        let year = [-60f32, -30., 0., 30., 60.];
        // The same for a tilt of 60°: 24°.
        let steep = [-45.16, -6.72, 24., 48.90, 70.25];
        for (tilt, sun, limits) in [
            (23., 1., summer),
            (23., 0., year),
            (23., -1., winter),
            (60., 1., steep),
        ] {
            let winds = tilted(tilt).under(sun);
            let mut limits = limits.to_vec();
            limits.sort_by(f32::total_cmp);
            let ends = [&[-90.], &limits[..], &[90.]].concat();
            for (band, ends) in ends.windows(2).enumerate() {
                // From the south pole: to the west, to the east, then again to the west.
                let side = [-1., 1., -1., -1., 1., -1.][band];
                let pole = if band < 3 { -1. } else { 1. };
                for latitude in [ends[0] + 0.05, (ends[0] + ends[1]) / 2., ends[1] - 0.05] {
                    let [east, north, site] = frame(latitude, 77.);
                    let wind = winds.at(site);
                    let case = format!("sun {sun}, {latitude}°: {wind:?}");
                    assert!(side * wind.dot(&east) > 0.7, "{case}");
                    assert!(side * pole * wind.dot(&north) > 0.7, "{case}");
                }
            }
        }
        assert_eq!(tilted(23.).under(0.), tilted(23.));
        // Without any tilt, the sun does not leave the equator.
        for latitude in (-89..90).map(|latitude| latitude as f32 + 0.5) {
            let [_, _, site] = frame(latitude, 12.);
            assert_eq!(tilted(0.).under(1.).at(site), BANDS.at(site), "{latitude}°");
        }
    }

    #[test]
    fn an_arrow_fades_between_two_winds() {
        let winds = tilted(23.);
        // At 30°, the limit goes by at the equinoxes: from the wind to the east and the pole to
        // the opposite one. A smooth step a quarter of the way is 0.15625.
        let [east, north, site] = frame(30., 77.);
        let poleward = (east + north).normalize();
        for (sun, along) in [
            (-0.5, 1.),
            (-0.25, 1.),
            (-0.125, 0.6875),
            (0., 0.),
            (0.125, -0.6875),
            (0.25, -1.),
            (0.5, -1.),
        ] {
            let gap = winds.shown(site, sun) - along * poleward;
            assert!(gap.norm() < 1e-4, "30°, sun {sun}: {gap:?}");
        }
        // On the equator, from the southwest to the northwest: it turns through the west.
        let [east, north, site] = frame(0., 77.);
        for (sun, to_the_north) in [(-0.25, -1.), (-0.125, -0.6875), (0., 0.), (0.25, 1.)] {
            let expected = (to_the_north * north - east) / 2f32.sqrt();
            let gap = winds.shown(site, sun) - expected;
            assert!(gap.norm() < 1e-4, "equator, sun {sun}: {gap:?}");
        }
        // Next to the farthest place a limit goes to, it only starts to fade.
        let [.., site] = frame(38.6, 77.);
        let size = winds.shown(site, 1.).norm();
        assert!((0.2..0.8).contains(&size), "{size} on the solstice");
    }

    #[test]
    fn the_arrows_never_turn_at_once() {
        /// Between two dates looked at, and the farthest an arrow changes meanwhile: the steepest
        /// smooth step, over half a unit of `sun`, between two opposite winds.
        const STEP: f32 = 0.005;
        const MOST: f32 = 2. * 1.5 * STEP / 0.5 + 1e-3;

        let (mut still, mut changing) = (0, 0);
        for (tilt, count) in [(23., 0), (23., 6), (60., 12), (90., 6)] {
            let settings = MapSettings {
                tilt,
                ..with_local_winds(settings(4), count)
            };
            let winds = PlanetWinds::new(&settings);
            for (latitude, longitude) in
                (-59..=59).flat_map(|i| (0..5).map(move |j| (1.5 * i as f32, 72. * j as f32)))
            {
                let [_, _, site] = frame(latitude, longitude);
                let case = format!("tilt {tilt}, {count} winds, {latitude}°, {longitude}°");
                // The wind itself, from before the year to after it.
                let blowing: Vec<_> = (-260..=260)
                    .map(|i| winds.under(i as f32 * STEP).at(site))
                    .collect();
                let mut before: Option<Vec3> = None;
                for i in -200i32..=200 {
                    let sun = i as f32 * STEP;
                    let shown = winds.shown(site, sun);
                    assert!(shown.norm() < 1. + 1e-5, "{case}, sun {sun}: {shown:?}");
                    assert!(
                        shown.dot(&site).abs() < 1e-4,
                        "{case}, sun {sun}: {shown:?}"
                    );
                    let change = before.map_or(0., |before| (shown - before).norm());
                    assert!(change < MOST, "{case}, sun {sun}: {change} at once");
                    before = Some(shown);
                    // Exactly the wind, as long as it does not turn 0.25 around.
                    let at = (i + 260) as usize;
                    let wind = blowing[at];
                    if blowing[at - 51..=at + 51]
                        .iter()
                        .all(|other| *other == wind)
                    {
                        assert_eq!(shown, wind, "{case}, sun {sun}");
                        still += 1;
                    } else if blowing[at - 45] != blowing[at + 45] {
                        assert!(shown != wind, "{case}, sun {sun}: nothing fades");
                        changing += 1;
                    }
                }
            }
        }
        println!("{still} arrows with the wind, {changing} changing");
        assert!(still > 100_000 && changing > 100_000, "{still}, {changing}");
    }

    #[test]
    fn the_arrows_beside_each_other_change_together() {
        /// Between two places looked at, in degrees.
        const STEP: f32 = 0.005;

        // The bands alone: the wind itself never jumps from a place to the next with local ones.
        for tilt in [2f32, 5., 23., 60., 90.] {
            let winds = tilted(tilt);
            // Where the sun leads the bands, by the share of the design.
            let farthest = (0.4 * tilt).to_radians().sin();
            for sun in [-1., -0.3, 0., 0.1, 0.8, 1.] {
                let mut south: Option<Vec3> = None;
                for latitude in (-15_000..=15_000).map(|i| STEP * i as f32) {
                    let shown = winds.shown(frame(latitude, 12.)[2], sun);
                    let gap = south.map_or(0., |south| (shown - south).norm());
                    // The steepest smooth step between two opposite winds, where a degree counts
                    // for as much as on the map of Mercator.
                    let step = STEP.to_radians() / latitude.to_radians().cos();
                    let most = 2. * 1.5 * step / farthest / 0.5 + 1e-3;
                    assert!(
                        gap < most,
                        "tilt {tilt}, sun {sun}, {latitude}°: {gap} at once"
                    );
                    south = Some(shown);
                }
            }
        }
    }

    #[test]
    fn the_arrows_stay_without_any_tilt() {
        let winds = tilted(0.);
        // The limits of the bands too.
        for latitude in (-17..=17).map(|i| 5. * i as f32) {
            let [_, _, site] = frame(latitude, 12.);
            for sun in [-1., 0., 0.1, 1.] {
                assert_eq!(winds.shown(site, sun), BANDS.at(site), "{latitude}°, {sun}");
            }
        }
        let equator = vec3(PLANET_RADIUS, 0., 0.);
        assert_eq!(winds.shown(equator, 0.), BANDS.at(equator));
    }

    #[test]
    fn the_local_winds_stay_over_the_year() {
        let still = PlanetWinds::new(&with_local_winds(settings(3), 6));
        for sun in [-1., 0.5, 1.] {
            assert_eq!(still.under(sun).local, still.local);
        }
    }

    #[test]
    fn the_solstices_have_their_own_rain() {
        let (settings, graph) = &PLANETS[0];
        let winds = PlanetWinds::new(settings);
        let (year, solstices) = seasonal_rainfall(graph, settings);
        assert_eq!(year, planet_rainfall(graph, SEA, &winds));
        // On a planet as warm as it is on that day all the year long.
        for (rain, (sun, date)) in solstices.unwrap().iter().zip([(1., 0.5), (-1., 0.)]) {
            let mut that_day = graph.clone();
            for region in &mut that_day.regions {
                region.temperature = region.temperature_at(date);
            }
            assert!(
                *rain == planet_rainfall(&that_day, SEA, &winds.under(sun)),
                "{date}"
            );
            assert!(*rain != year, "{date}");
        }
        let upright = MapSettings {
            tilt: 0.,
            ..*settings
        };
        assert!(seasonal_rainfall(graph, &upright).1.is_none());
    }

    /// Planets of the app of seeds 1 to 20, with no river and no other moisture than the
    /// rain of the wind, and this rain.
    static WINDY: LazyLock<Vec<(MapGraph, Vec<f32>)>> = LazyLock::new(|| {
        std::thread::scope(|scope| {
            let planets: Vec<_> = (1..=20)
                .map(|seed| {
                    scope.spawn(move || {
                        let graph = generate(MapSettings {
                            river_count: 0,
                            wind: 1.,
                            ..settings(seed)
                        });
                        let rain = planet_rainfall(&graph, SEA, &BANDS);
                        (graph, rain)
                    })
                })
                .collect();
            planets.into_iter().map(|p| p.join().unwrap()).collect()
        })
    });

    fn mean(values: impl IntoIterator<Item = f32>) -> f32 {
        let (count, sum) = values
            .into_iter()
            .fold((0, 0.), |(count, sum), v| (count + 1, sum + v));
        assert!(count > 0, "nothing to measure");
        sum / count as f32
    }

    /// Neighbors a region gets its air from, with how much they face the wind.
    fn upwind(graph: &MapGraph, id: usize) -> Vec<(usize, f32)> {
        let region = &graph.regions[id];
        let wind = design_wind(region);
        let facing = region.neighbors.iter().map(|&n| {
            let offset = region.site - graph.regions[n].site;
            (n, offset.normalize().dot(&wind))
        });
        facing.filter(|&(_, weight)| weight > 0.).collect()
    }

    #[test]
    fn the_ocean_wets_the_windward_coasts() {
        let (mut windward, mut sheltered) = (vec![], vec![]);
        for (seed, (graph, rain)) in (1..).zip(WINDY.iter()) {
            for (region, &rain) in graph.regions.iter().zip(rain) {
                assert!(rain.is_finite() && rain >= 0., "seed {seed}: {rain}");
                assert!(region.is_land() || rain == 0., "seed {seed}: rain at sea");
            }
            // The rain is the moisture of the land, which has no other one.
            let land = graph.regions.iter().filter(|r| r.is_land());
            let dry = land.clone().filter(|r| r.moisture == 0.).count();
            assert!(dry * 20 < land.count(), "seed {seed}: {dry} dry lands");

            let (mut wet, mut dry) = (vec![], vec![]);
            for (id, region) in graph.regions.iter().enumerate().filter(|(_, r)| r.coast) {
                let upwind = upwind(graph, id);
                let total: f32 = upwind.iter().map(|u| u.1).sum();
                let ocean = upwind.iter().filter(|u| graph.regions[u.0].ocean);
                let share = ocean.map(|u| u.1).sum::<f32>() / total;
                if share > 0.5 {
                    wet.push((rain[id], region.moisture));
                } else if share == 0. {
                    dry.push((rain[id], region.moisture));
                }
            }
            assert!(wet.len() > 50 && dry.len() > 50, "seed {seed}");
            let moistures = [&wet, &dry].map(|coast| mean(coast.iter().map(|c| c.1)));
            assert!(
                moistures[0] > moistures[1] + 0.1,
                "seed {seed}: {moistures:?}"
            );
            windward.extend(wet.iter().map(|c| c.0));
            sheltered.extend(dry.iter().map(|c| c.0));
        }
        let (windward, sheltered) = (mean(windward), mean(sheltered));
        println!("AC-14: {windward:.4} to windward, {sheltered:.4} sheltered");
        assert!(windward >= 1.5 * sheltered && sheltered > 0.);
    }

    #[test]
    fn a_relief_of_a_planet_leaves_a_dry_side() {
        const CLIMB: f32 = 0.15;
        let (mut foot, mut slope, mut behind) = (vec![], vec![], vec![]);
        for (graph, rain) in WINDY.iter() {
            let from = |id: usize| {
                let upwind = upwind(graph, id);
                upwind
                    .into_iter()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap()
                    .0
            };
            let regions = &graph.regions;
            let rises = |low: usize, high: usize| {
                regions[low].is_land() && regions[low].elevation < regions[high].elevation
            };
            // From the first land behind a summit, back up the wind to the foot of the climb.
            for id in (0..regions.len()).filter(|&id| regions[id].is_land()) {
                let summit = from(id);
                if !rises(id, summit) || !regions[summit].is_land() {
                    continue;
                }
                let mut climb = vec![summit];
                let mut start = from(summit);
                while rises(start, *climb.last().unwrap()) {
                    climb.push(start);
                    start = from(start);
                }
                let before = climb.pop().unwrap();
                if regions[summit].elevation - regions[before].elevation >= CLIMB {
                    foot.push(rain[before]);
                    slope.push(mean(climb.iter().map(|&id| rain[id])));
                    behind.push(rain[id]);
                }
            }
        }
        let count = behind.len();
        let [foot, slope, behind] = [foot, slope, behind].map(mean);
        println!(
            "AC-15: {count} climbs, {foot:.4} at the foot, {slope:.4} on the slope, \
             {behind:.4} behind"
        );
        assert!(count > 200, "{count} climbs");
        // Drier than the land before the climb, and than the slope facing the wind.
        assert!(behind < 0.5 * foot && behind < 0.5 * slope);
    }

    #[test]
    fn only_the_open_water_fills_the_air_of_a_planet() {
        let mut lakes = 0;
        for (graph, rain) in WINDY.iter() {
            let under = |freezes: fn(&Region) -> bool| {
                let mut graph = graph.clone();
                for region in &mut graph.regions {
                    region.temperature = if freezes(region) {
                        FREEZING - 1e-4
                    } else {
                        FREEZING
                    };
                }
                planet_rainfall(&graph, SEA, &BANDS)
            };
            let open = under(|_| false);
            assert!(open.iter().zip(rain).all(|(open, rain)| open >= rain));
            assert!(under(|r| r.water).iter().all(|&rain| rain == 0.));
            assert_eq!(open, under(|r| r.is_land()), "the frozen land counts");
            // The lakes alone, then the ocean alone: less rain than from both.
            let from_lakes = under(|r| r.ocean);
            let from_ocean = under(|r| !r.ocean);
            let total = |rain: &[f32]| rain.iter().sum::<f32>();
            assert!(total(&from_ocean) < total(&open) || total(&from_lakes) == 0.);
            lakes += usize::from(total(&from_lakes) > 0.);
        }
        assert!(lakes > 5, "{lakes} planets with lakes");
    }

    /// Mean gap between two rains, as a share of the first one.
    fn gap(rain: &[f32], other: &[f32]) -> f32 {
        let gaps = rain.iter().zip(other).map(|(a, b)| (a - b).abs());
        gaps.sum::<f32>() / rain.iter().sum::<f32>()
    }

    #[test]
    fn the_rain_of_a_planet_settles_at_any_size() {
        for (size, seeds) in [(64, 1..=5), (192, 1..=2)] {
            for seed in seeds {
                let graph = generate(MapSettings {
                    size,
                    ..settings(seed)
                });
                // Over the year, then with the bands of a solstice.
                for winds in [BANDS, tilted(23.).under(1.), tilted(60.).under(-1.)] {
                    let rain = planet_rainfall(&graph, SEA, &winds);
                    let next = gap(&rain, &rain_after(&graph, SEA, &winds, PASSES + 1));
                    let limit = gap(&rain, &rain_after(&graph, SEA, &winds, 300));
                    let case = format!("size {size}, seed {seed}, {winds:?}");
                    println!("{case}: {next:.4} a pass, {limit:.4} to the limit");
                    assert!(next < 0.005 && limit < 0.05, "{case}: {next}, {limit}");
                }
            }
        }
    }

    #[test]
    fn the_rain_of_a_planet_does_not_depend_on_its_size() {
        /// Mean rain on the land of each part of the planet: 15° of latitude by 45°.
        fn by_part(size: u32) -> Vec<Option<f32>> {
            let mut graph = generate(MapSettings {
                size,
                ..settings(1)
            });
            // The same relief whatever the size: that of the plates has its own details.
            for region in &mut graph.regions {
                let at = region.site / PLANET_RADIUS;
                let elevation = 0.5
                    + 0.35 * (3. * at.x + 2.).sin() * (2.5 * at.y + 0.5).cos()
                    + 0.25 * (4. * at.z + 2. * at.x).sin() * (3. * at.y - 2. * at.z).cos();
                region.elevation = elevation.clamp(0., 1.);
                region.water = elevation < SEA;
                region.ocean = region.water;
            }
            let rain = planet_rainfall(&graph, SEA, &BANDS);
            let mut parts = vec![vec![]; 12 * 8];
            for (region, rain) in graph.regions.iter().zip(rain) {
                if region.is_land() {
                    let at = region.site / PLANET_RADIUS;
                    let latitude = (at.z.asin().to_degrees() + 90.) / 15.;
                    let longitude = (at.y.atan2(at.x).to_degrees() + 180.) / 45.;
                    parts[8 * (latitude as usize).min(11) + (longitude as usize).min(7)].push(rain);
                }
            }
            let enough = (size * size / 400) as usize;
            let parts = parts.into_iter();
            parts.map(|p| (p.len() > enough).then(|| mean(p))).collect()
        }
        let (coarse, fine) = (by_part(64), by_part(192));
        let both: Vec<_> = coarse
            .iter()
            .zip(&fine)
            .filter_map(|(a, b)| a.zip(*b))
            .collect();
        assert!(both.len() > 20, "{} parts", both.len());
        let [coarse, fine]: [Vec<f32>; 2] = [
            both.iter().map(|p| p.0).collect(),
            both.iter().map(|p| p.1).collect(),
        ];
        let gap = gap(&fine, &coarse);
        println!("{} parts, {gap:.3} between sizes 64 and 192", both.len());
        assert!(gap < 0.15, "{gap}");
    }

    /// Angle between two unit vectors, in degrees.
    fn angle(a: Vec3, b: Vec3) -> f32 {
        a.cross(&b).norm().atan2(a.dot(&b)).to_degrees()
    }

    fn local_winds(seed: u64, count: usize) -> PlanetWinds {
        PlanetWinds::new(&with_local_winds(settings(seed), count))
    }

    fn with_local_winds(settings: MapSettings, local_wind_count: usize) -> MapSettings {
        MapSettings {
            local_wind_count,
            ..settings
        }
    }

    /// Direction a local wind blows towards at its own center.
    fn at_center(wind: &LocalWind) -> Vec3 {
        wind.axis.cross(&wind.center)
    }

    #[test]
    fn a_local_wind_fades_away_from_its_center() {
        /// Winds taken one by one, and places in each ring around them.
        const WINDS: u64 = 2000;
        const PLACES: usize = 8;

        let mut turns = [const { vec![] }; 4];
        let mut centers = [0; 3];
        for seed in 1..=WINDS {
            let winds = local_winds(seed, 1);
            let [wind] = &winds.local[..] else {
                panic!("seed {seed}: {} winds", winds.local.len());
            };
            let (center, towards) = (wind.center, at_center(wind));
            // At its center it leads, whatever the band.
            let off = angle(winds.at(PLANET_RADIUS * center), towards);
            assert!(off < 30.01, "seed {seed}: {off}° away from the local wind");
            centers[(center.z.abs().asin().to_degrees() / 30.) as usize] += 1;

            let side = center.cross(&towards);
            let around = |distance: f32, i: usize| {
                let turn = std::f32::consts::TAU * (i as f32 + 0.5) / PLACES as f32;
                let aside = turn.cos() * towards + turn.sin() * side;
                let (sin, cos) = distance.to_radians().sin_cos();
                PLANET_RADIUS * (cos * center + sin * aside)
            };
            for i in 0..PLACES {
                for (ring, turns) in turns.iter_mut().enumerate() {
                    for step in [2.5, 7.5] {
                        let place = around(10. * ring as f32 + step, i);
                        turns.push(angle(winds.at(place), BANDS.at(place)));
                    }
                }
                // Farther, nothing of it is left: not even in the last bit.
                for distance in [40.01, 45., 90., 135., 179.] {
                    let place = around(distance, i);
                    let (wind, band) = (winds.at(place), BANDS.at(place));
                    assert_eq!(wind, band, "seed {seed}, at {distance}°");
                }
            }
        }
        assert!(centers.iter().all(|&count| count > 100), "{centers:?}");
        let turns = turns.map(mean);
        println!("AC-7: turned by {turns:.1?}° from ring to ring");
        assert!(turns.is_sorted_by(|a, b| a > b), "{turns:?}");
        for (turn, expected) in turns.into_iter().zip([70., 62., 28.5, 4.4]) {
            assert!((turn - expected).abs() < 3., "{turn}°, not {expected}°");
        }
    }

    #[test]
    fn the_winds_of_a_planet_are_defined_everywhere() {
        let check = |winds: &PlanetWinds, place: Vec3, case: &str| {
            let wind = winds.at(place);
            assert_close(wind.norm(), 1., case);
            assert_close(wind.dot(&place.normalize()), 0., case);
            wind
        };
        let grid = (-17..=17).flat_map(|i| (0..36).map(move |j| (5. * i as f32, 10. * j as f32)));
        let grid: Vec<_> = grid.map(|(lat, lon)| frame(lat, lon)[2]).collect();
        for seed in 1..=20 {
            for count in LOCAL_WIND_COUNTS {
                let winds = local_winds(seed, count);
                assert_eq!(winds.local.len(), count, "seed {seed}");
                let poles = [PLANET_RADIUS, -PLANET_RADIUS].map(|z| vec3(0., 0., z));
                let centers = winds.local.iter().map(|w| PLANET_RADIUS * w.center);
                for place in grid.iter().copied().chain(poles).chain(centers) {
                    check(&winds, place, &format!("seed {seed}, {count} at {place:?}"));
                }
            }
        }

        // Two local winds around the same place, whose sum is right against the band.
        for latitude in [-80., -45., -10., 10., 45., 80.] {
            let [_, _, place] = frame(latitude, 25.);
            let (up, band) = (place.normalize(), BANDS.at(place));
            let side = up.cross(&band);
            let local = [-1f32, 1.].map(|way| {
                let towards = -0.25 * band + way * (1f32 - 0.0625).sqrt() * side;
                LocalWind {
                    center: up,
                    axis: up.cross(&towards),
                }
            });
            let [one, both] = [&local[..1], &local[..]].map(|local| PlanetWinds {
                local: local.to_vec(),
                ..BANDS
            });
            let case = format!("{latitude}°");
            assert!(angle(check(&one, place, &case), band) > 30., "{case}");
            assert_eq!(check(&both, place, &case), band, "{case}: not the band");
            // All around, they nearly cancel out.
            for step in [1e-4, 1e-3, 1e-2, 0.1] {
                for aside in [band, side, -band, -side] {
                    let place = (up + step * aside).normalize() * PLANET_RADIUS;
                    check(&both, place, &format!("{case}, {step} aside"));
                }
            }
        }
    }

    #[test]
    fn the_local_winds_only_blow_on_a_planet() {
        assert_eq!(MapSettings::default().local_wind_count, 0);
        assert_eq!(LOCAL_WIND_COUNTS, 0..=12);
        std::thread::scope(|scope| {
            for seed in 1..=20 {
                scope.spawn(move || {
                    let flat = MapSettings {
                        shape: MapShape::Flat,
                        wind_angle: 30.,
                        ..settings(seed)
                    };
                    let base = generate(flat);
                    for count in [1, 6, 12] {
                        let other = generate(with_local_winds(flat, count));
                        assert!(other == base, "seed {seed}: {count} change a flat map");
                    }
                    let planet = &PLANETS[seed as usize - 1].1;
                    let windy = generate(with_local_winds(settings(seed), 6));
                    assert!(windy != *planet, "seed {seed}: the same planet");
                });
            }
        });
    }

    #[test]
    fn the_seed_draws_the_local_winds() {
        // Each one is drawn after the others, whatever the other settings.
        for seed in 1..=20 {
            let all = local_winds(seed, 12);
            for count in LOCAL_WIND_COUNTS {
                let fewer = local_winds(seed, count);
                assert_eq!(fewer.local, all.local[..count], "seed {seed}, {count}");
            }
            let other = MapSettings {
                size: 128,
                sea_level: 0.3,
                wind: 0.2,
                ..with_local_winds(settings(seed), 12)
            };
            assert_eq!(PlanetWinds::new(&other), all, "seed {seed}");
            let next = local_winds(seed + 1, 12);
            let same = next.local.iter().filter(|wind| all.local.contains(wind));
            assert_eq!(same.count(), 0, "seed {seed}: winds of the next one");
        }

        std::thread::scope(|scope| {
            for seed in 1..=20 {
                scope.spawn(move || {
                    let bands = &PLANETS[seed as usize - 1].1;
                    let windy = generate(with_local_winds(settings(seed), 6));
                    let again = generate(with_local_winds(settings(seed), 6));
                    assert!(windy == again, "seed {seed}: another planet");
                    let more = generate(with_local_winds(settings(seed), 7));
                    let moistures = |graph: &MapGraph| -> Vec<f32> {
                        graph.regions.iter().map(|r| r.moisture).collect()
                    };
                    assert_ne!(moistures(&windy), moistures(&more), "seed {seed}");
                    for (count, mut other) in [(6, windy), (7, more)] {
                        let case = format!("seed {seed}, {count} winds");
                        assert_ne!(moistures(&other), moistures(bands), "{case}");
                        assert_ne!(other.currents, bands.currents, "{case}");
                        // The currents and their warmth, the moisture, the biomes and their
                        // colors: nothing else.
                        other.currents = bands.currents.clone();
                        for (region, band) in other.regions.iter_mut().zip(&bands.regions) {
                            region.latitude_shift = band.latitude_shift;
                            region.temperature = band.temperature;
                            region.moisture = band.moisture;
                            region.rain_gap = band.rain_gap;
                            region.biome = band.biome;
                            region.color = band.color;
                        }
                        for (corner, band) in other.corners.iter_mut().zip(&bands.corners) {
                            corner.moisture = band.moisture;
                            corner.flow_gap = band.flow_gap;
                        }
                        assert!(other == *bands, "{case}: more than the climate");
                    }
                    // Without any wind, no local one either.
                    let calm = MapSettings {
                        wind: 0.,
                        ..settings(seed)
                    };
                    let [calm, still] =
                        [0, 12].map(|count| under(bands, with_local_winds(calm, count)));
                    assert!(calm == still, "seed {seed}: a local wind without wind");
                });
            }
        });
    }

    #[test]
    fn the_local_winds_change_the_biomes() {
        let (mut lands, mut changed) = (0, 0);
        let mut shares = vec![];
        for (settings, bands) in PLANETS.iter() {
            let windy = under(bands, with_local_winds(*settings, 6));
            let both = bands.regions.iter().zip(&windy.regions);
            let land: Vec<_> = both.filter(|(band, _)| band.is_land()).collect();
            let other = land.iter().filter(|(band, wind)| band.biome != wind.biome);
            let other = other.count();
            assert!(other > 0, "seed {}: the same biomes", settings.seed);
            lands += land.len();
            changed += other;
            shares.push(100. * other as f32 / land.len() as f32);
        }
        let share = 100. * changed as f32 / lands as f32;
        println!("AC-10: {share:.1} % of the lands, {shares:.0?} % by planet");
        assert!(share >= 10., "{share} % of the lands");
    }

    #[test]
    fn the_rain_settles_with_local_winds() {
        let large: Vec<_> = std::thread::scope(|scope| {
            let planets: Vec<_> = (1..=6)
                .map(|seed| {
                    scope.spawn(move || {
                        let settings = MapSettings {
                            size: 192,
                            ..settings(seed)
                        };
                        (settings, generate(settings))
                    })
                })
                .collect();
            planets.into_iter().map(|p| p.join().unwrap()).collect()
        });
        std::thread::scope(|scope| {
            for (settings, graph) in PLANETS.iter().chain(&large) {
                scope.spawn(move || {
                    for count in [6, 12] {
                        let winds = PlanetWinds::new(&with_local_winds(*settings, count));
                        let around = crossings(graph, SEA, &winds, open_water);
                        let air = settled_air(&around, &first_air(graph, open_water));
                        // From an empty air, the passes only rise towards the limit, and from
                        // a full one they only fall: on every region, it lies between both.
                        let bounds = [0., 1.]
                            .map(|air| air_after(&around, vec![air; graph.regions.len()], 1500));
                        let case =
                            format!("{}, seed {}, {count} winds", settings.size, settings.seed);
                        let mut narrow = 0;
                        for (r, air) in air.iter().enumerate() {
                            let (low, high) = (bounds[0][r], bounds[1][r]);
                            assert!(
                                (low - 0.01..=high + 0.01).contains(air),
                                "{case}, region {r}: {air}, not from {low} to {high}"
                            );
                            narrow += usize::from(high - low < 0.01);
                        }
                        // Only some ice holds its air longer than that.
                        let share = narrow as f32 / air.len() as f32;
                        println!("AC-11: {case}: settled within 0.01 over {share:.3}");
                        assert!(share > 0.7, "{case}: {share}");
                    }
                });
            }
        });
    }

    /// Whether a region gives moisture to the air over the year.
    fn open_water(region: &Region) -> bool {
        region.water && region.temperature >= FREEZING
    }

    /// Rain of a planet after a number of passes, whatever its winds.
    fn rain_after(graph: &MapGraph, sea: f32, winds: &PlanetWinds, passes: usize) -> Vec<f32> {
        let around = crossings(graph, sea, winds, open_water);
        let air = air_after(&around, first_air(graph, open_water), passes);
        rain_from(graph, &around, &air)
    }

    /// Lands of a planet whose rain is more than a tenth away from a `limit: &[f32]`, by band
    /// of 30° of latitude from the equator. Under a thousandth of the rain of full air, a gap
    /// counts against that thousandth.
    fn unsettled(graph: &MapGraph, rain: &[f32], limit: &[f32]) -> [usize; 3] {
        let mut lands = [0; 3];
        for (region, (rain, limit)) in graph.regions.iter().zip(rain.iter().zip(limit)) {
            if region.is_land() && (rain - limit).abs() > 0.1 * limit.max(1e-3 * RAIN) {
                let latitude = sin_latitude(region).abs().asin().to_degrees();
                lands[((latitude / 30.) as usize).min(2)] += 1;
            }
        }
        lands
    }

    #[test]
    fn the_rain_settles_on_every_land() {
        // Planets where the air takes long to mix over the ice, but where enough passes
        // still lead to its limit.
        std::thread::scope(|scope| {
            for (size, seed) in [(64, 3), (128, 41)] {
                scope.spawn(move || {
                    let settings = MapSettings {
                        size,
                        ..settings(seed)
                    };
                    let graph = generate(settings);
                    let winds = PlanetWinds::new(&with_local_winds(settings, 6));
                    let rain = planet_rainfall(&graph, SEA, &winds);
                    let limit = rain_after(&graph, SEA, &winds, 6000);
                    let lands = unsettled(&graph, &rain, &limit);
                    assert_eq!(lands, [0; 3], "size {size}, seed {seed}");
                });
            }
        });
    }

    #[test]
    fn the_rain_settles_where_no_passes_would() {
        // Over the ice of these planets, 20,000 passes are not enough: the rain is the same
        // whether the air of the first one is empty or full. Those of size 64 need the air
        // to settle within 1e-11 a pass.
        std::thread::scope(|scope| {
            for (size, seed) in [(128, 7), (64, 11), (64, 15), (64, 21)] {
                scope.spawn(move || {
                    let settings = MapSettings {
                        size,
                        ..settings(seed)
                    };
                    let graph = generate(settings);
                    let winds = PlanetWinds::new(&with_local_winds(settings, 6));
                    let around = crossings(&graph, SEA, &winds, open_water);
                    let rain = planet_rainfall(&graph, SEA, &winds);
                    for air in [0., 1.] {
                        let settled = settled_air(&around, &vec![air; graph.regions.len()]);
                        let other = rain_from(&graph, &around, &settled);
                        let lands = unsettled(&graph, &rain, &other);
                        assert_eq!(lands, [0; 3], "size {size}, seed {seed}, from {air}");
                    }
                    let passes = rain_after(&graph, SEA, &winds, 6000);
                    let far = unsettled(&graph, &passes, &rain).iter().sum::<usize>();
                    println!("size {size}, seed {seed}: {far} lands far after 6000 passes");
                    assert!(far > 30, "size {size}, seed {seed}: {far} lands, too easy");
                });
            }
        });
    }

    #[test]
    fn the_air_settles_when_the_method_breaks_down() {
        // Small loops of ice, water and land drawn at random: on some of them the method
        // divides zero by zero after a step, and starts again.
        use rand::{rngs::StdRng, RngExt, SeedableRng};
        let mut rng = StdRng::seed_from_u64(7);
        for case in 0..50_000 {
            let count = rng.random_range(2..8_usize);
            let (mut crossings, mut links) = (vec![], vec![]);
            let mut first = vec![0.; count];
            for (region, first) in first.iter_mut().enumerate() {
                let start = links.len();
                for _ in 0..rng.random_range(1..=3.min(count - 1)) {
                    let upwind = (region + rng.random_range(1..count)) % count;
                    links.push((upwind, rng.random_range(0.05_f32..1.)));
                }
                let sum: f32 = links[start..].iter().map(|(_, weight)| weight).sum();
                links[start..].iter_mut().for_each(|link| link.1 /= sum);
                let (kept, gained) = match rng.random_range(0..3) {
                    0 => (1., 0.),
                    1 => {
                        *first = 1.;
                        let kept = rng.random_range(0.3_f32..0.9);
                        (kept, 1. - kept)
                    }
                    _ => (rng.random_range(0.3_f32..0.9), 0.),
                };
                crossings.push(Crossing {
                    region,
                    upwind: start..links.len(),
                    distance: 1.,
                    kept,
                    gained,
                });
            }
            let around = (crossings, links);
            let air = settled_air(&around, &first);
            // Finite air proves nothing: it has settled once a pass more leaves it as it is.
            let next = air_after(&around, air.clone(), 1);
            let change = next.iter().zip(&air).map(|(next, air)| (next - air).abs());
            let change = change.fold(0., f32::max);
            assert!(change < 1e-4, "case {case}: {air:?} changes by {change}");
        }
    }

    #[test]
    fn the_air_settles_near_a_breakdown() {
        // A loop where the method divides by nearly nothing at its 25th step, without breaking
        // down: the air went up to 2e17 there, and came back wrong.
        let crossing = |region, kept, gained, upwind| Crossing {
            region,
            upwind,
            distance: 1.,
            kept,
            gained,
        };
        let crossings = vec![
            crossing(0, 1., 0., 0..1),
            crossing(1, 0.549_819_8, 0., 1..3),
            crossing(2, 0.856_179_2, 0., 3..5),
            crossing(3, 1., 0., 5..6),
            crossing(4, 1., 0., 6..7),
            crossing(5, 0.604_527_35, 0.395_472_65, 7..9),
        ];
        let links = vec![
            (1, 1.),
            (2, 0.682_749_87),
            (0, 0.317_250_13),
            (5, 0.408_843_5),
            (5, 0.591_156_54),
            (5, 1.),
            (0, 1.),
            (2, 0.470_001_58),
            (2, 0.529_998_4),
        ];
        let around = (crossings, links);
        let first = [0., 0., 0., 0., 0., 1.];
        let air = settled_air(&around, &first);
        let passes = air_after(&around, first.to_vec(), 200_000);
        for (air, passes) in air.iter().zip(&passes) {
            // The usual passes alone, where the method would give way, are 3e-5 away.
            assert!((air - passes).abs() < 1e-6, "{air:?}, not {passes:?}");
        }
    }

    #[test]
    fn the_air_settles_in_a_trap() {
        // A loop of ice that a little of the air of the sea reaches, and that loses as little
        // over a land: half full in the end, after hundreds of thousands of passes. Then a closed loop.
        let leak = 1e-5;
        let crossing = |region, upwind, kept, gained| Crossing {
            region,
            upwind,
            distance: 1.,
            kept,
            gained,
        };
        let crossings = vec![
            crossing(0, 0..1, 0., 1.),
            crossing(1, 1..3, 1., 0.),
            crossing(2, 3..4, 1. - leak, 0.),
            crossing(3, 4..5, 1., 0.),
            crossing(4, 5..6, 1., 0.),
            crossing(5, 6..7, 1., 0.),
        ];
        let links = vec![(0, 1.), (0, leak), (3, 1. - leak), (1, 1.), (2, 1.)];
        let links = [links, vec![(5, 1.), (4, 1.)]].concat();
        let around = (crossings, links);
        let first = [1., 0., 0., 0., 0., 0.];
        let slow = air_after(&around, first.to_vec(), 1500);
        assert!(slow[1] < 0.05, "{slow:?}");
        let air = settled_air(&around, &first);
        assert_eq!(air[0], 1.);
        for (region, &air) in air.iter().enumerate().take(4).skip(1) {
            assert!((air - 0.5).abs() < 0.02, "region {region}: {air}");
        }
        assert_eq!(air[4..], [0., 0.]);
    }
}
