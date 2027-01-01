//! Climate of a planet: the temperature of its cells, from the latitude their warmth comes
//! from, which the currents of the ocean move, their height above the sea, the sunlight, the
//! tilt of the axis and the global temperature. Its axis is that of z. The tilt also makes the
//! seasons, along with the eccentricity of the orbit, softened and delayed by the sea.

use std::collections::VecDeque;
use std::f32::consts::TAU;
use std::ops::RangeInclusive;

use crate::graph::{MapGraph, Region};
use crate::map::MapSettings;

/// Global temperatures offered to the user, see `MapSettings::temperature`.
pub const TEMPERATURES: RangeInclusive<f32> = 0.0..=1.0;

/// Tilts of the axis offered to the user, in degrees, see `MapSettings::tilt`.
pub const TILTS: RangeInclusive<f32> = 0.0..=90.0;

/// Shares of the light of the Sun offered to the user, see `MapSettings::sunlight`.
pub const SUNLIGHTS: RangeInclusive<f32> = 0.5..=1.5;

/// Eccentricities of the orbit offered to the user, see `MapSettings::eccentricity`.
pub const ECCENTRICITIES: RangeInclusive<f32> = 0.0..=0.3;

/// Temperatures of the cells of a planet, at any height and with any setting of its climate:
/// they stay inside it, from 0.12 on the coldest summit to 1.15 on the warmest sea.
pub const TEMPERATURE_SCALE: RangeInclusive<f32> = 0.1..=1.2;

/// Temperature under which the water freezes, on the scale of `Region::temperature`: at sea
/// level with the default settings, that of a latitude of about 65°.
pub const FREEZING: f32 = 0.64;

// Even the most extreme climates stay on `TEMPERATURE_SCALE` without being cut, for an
// elevation up to 1 and any sea level from 0 to 1: warming the planet or climbing always changes the
// temperature.

/// Temperature without any sun nor global temperature, at sea level.
const COLDEST: f32 = 0.32;

/// Temperature brought by the mean insolation of the planet, in full sunlight.
const SUN: f32 = 0.28;

/// Temperature between both ends of the global temperature.
const GLOBAL: f32 = 0.28;

/// Temperature lost per unit of elevation above the sea.
const LAPSE: f32 = 0.25;

/// Share of the seasons that the ocean follows: its water is slow to warm up and to cool down.
/// Low enough for the ice of the poles to last through the summer.
const SEA_RESPONSE: f32 = 0.05;

/// Share of the seasons that the land follows, far from the ocean.
const LAND_RESPONSE: f32 = 0.6;

/// Distance over which the land loses the mildness of the ocean, in map units.
const SEA_REACH: f32 = 3.;

/// Half the range of temperatures over which the water freezes, around `FREEZING`: the ice and
/// the snow of the seasons come and go over it instead of all at once.
pub const MELTING: f32 = 0.004;

/// Returns where the sun is at a `date: f32` of the year, as the cosine and the sine of its
/// way since the summer solstice of the north, in a `[f32; 2]`. The year goes from 0 to 1, both
/// the winter solstice of the north, through its summer one at 0.5.
pub fn sun_of(date: f32) -> [f32; 2] {
    let (sin, cos) = (TAU * (date - 0.5)).sin_cos();
    [cos, sin]
}

/// Returns the sunlight, as a `f32` in `SUNLIGHTS`, that a planet gets at a `distance: f32` from
/// its star, that of the Earth being 1. It never leaves the range, even by the rounding of the
/// distance of its ends.
pub fn sunlight_at(distance: f32) -> f32 {
    distance
        .powi(-2)
        .clamp(*SUNLIGHTS.start(), *SUNLIGHTS.end())
}

/// Returns the distance from its star, as a `f32`, that gives a planet its `sunlight: f32`: the
/// inverse of `sunlight_at`.
pub fn distance_of(sunlight: f32) -> f32 {
    sunlight.sqrt().recip()
}

/// Insolation over the year, as a `f32` whose mean over the planet is 1, from the sine of
/// the latitude and the `tilt: f32` of the axis in degrees. This is the usual approximation
/// to the second order: the poles get more sun than the equator beyond a tilt of 54.7°.
fn insolation(sin_latitude: f32, tilt: f32) -> f32 {
    /// Legendre polynomial of degree 2, from the square of its variable.
    fn legendre(square: f32) -> f32 {
        (3. * square - 1.) / 2.
    }
    let tilt = legendre(tilt.to_radians().cos().powi(2));
    1. - 0.625 * tilt * legendre(sin_latitude.powi(2))
}

/// Returns the sine of the latitude of a `Region` of a planet, as a `f32`: negative in the
/// south.
pub(crate) fn sin_latitude(region: &Region) -> f32 {
    region.site.z / region.site.norm()
}

/// Returns the sine of the latitude the warmth of a `Region` of a planet comes from, as a
/// `f32`: its own one, moved by the currents within its hemisphere.
fn sin_warm_latitude(region: &Region) -> f32 {
    let own = sin_latitude(region);
    let square = own.powi(2) + region.latitude_shift;
    square.clamp(0., 1.).sqrt().copysign(own)
}

/// Temperature of a place, as a `f32` in `TEMPERATURE_SCALE`, from the sine of its latitude and its
/// `height: f32` above the sea, in units of elevation.
fn temperature(sin_latitude: f32, height: f32, settings: &MapSettings) -> f32 {
    let sun = SUN * settings.sunlight * insolation(sin_latitude, settings.tilt);
    let sea_level = COLDEST + sun + GLOBAL * settings.temperature;
    sea_level - LAPSE * height
}

/// What the summer solstice of the north adds to the temperature of a place that would follow
/// the sun at once, as a `f32`, from the sine of its latitude. The tilt gives the first order of
/// the approximation whose second one is the `insolation` of the year. The planet is then the
/// farthest from its star: an eccentricity `e` takes away a share `2e` of that insolation, and
/// gives it back on the winter solstice. The mean of the year is kept, where that of a real
/// orbit would get up to 5 % more sunlight.
fn solstice(sin_latitude: f32, settings: &MapSettings) -> f32 {
    let sun = SUN * settings.sunlight * 2.;
    let tilt = sun * settings.tilt.to_radians().sin() * sin_latitude;
    tilt - sun * settings.eccentricity * insolation(sin_latitude, settings.tilt)
}

/// Distance from every region of a planet to the ocean, in map units: a whole
/// `cell_side: f32` per cell on the way. Infinite without any ocean.
fn distances_to_ocean(graph: &MapGraph, cell_side: f32) -> Vec<f32> {
    let mut distances = vec![f32::INFINITY; graph.regions.len()];
    let mut queue = VecDeque::new();
    for (id, _) in graph.regions.iter().enumerate().filter(|(_, r)| r.ocean) {
        distances[id] = 0.;
        queue.push_back(id);
    }
    while let Some(id) = queue.pop_front() {
        for &next in &graph.regions[id].neighbors {
            // The closest ocean comes first.
            if distances[next].is_infinite() {
                distances[next] = distances[id] + cell_side;
                queue.push_back(next);
            }
        }
    }
    distances
}

/// Sets the temperature of every region of the `MapGraph` of a planet whose elevation, water
/// and currents are final, and its gap with that of the seasons. The ocean is at sea level,
/// whatever its depth. The currents move the warmth of the year, not the height of the sun: the
/// seasons follow the latitude of the region itself.
pub(crate) fn assign_temperature(graph: &mut MapGraph, settings: &MapSettings) {
    let distances = distances_to_ocean(graph, settings.cell_side());
    for (region, distance) in graph.regions.iter_mut().zip(distances) {
        let height = if region.ocean {
            0.
        } else {
            (region.elevation - settings.sea_level).max(0.)
        };
        region.temperature = temperature(sin_warm_latitude(region), height, settings);
        let mildness = (LAND_RESPONSE - SEA_RESPONSE) * (-distance / SEA_REACH).exp();
        let response = LAND_RESPONSE - mildness;
        region.seasonal_gap = solstice(sin_latitude(region), settings) * response;
        // What warms up slowly follows the sun late, by a quarter of a year at most.
        region.seasonal_lag = response.acos();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::biomes::{assign_biomes, assign_moisture};
    use crate::map::{new_map, region_color, MapShape, ReliefSource};
    use crate::Boundary;
    use nalgebra_glm::Vec2;
    use std::sync::LazyLock;

    /// Settings of the app, for a planet of size 64.
    pub(crate) fn settings(seed: u64) -> MapSettings {
        MapSettings {
            seed,
            shape: MapShape::Planet,
            relief: ReliefSource::Tectonic,
            erosion: 1.,
            volcano_share: 0.5,
            hotspot_count: 3,
            wind: 0.7,
            ..MapSettings::default()
        }
    }

    pub(crate) fn generate(settings: MapSettings) -> MapGraph {
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        new_map(boundary, settings).graph().clone()
    }

    /// Planets of seeds 1 to 20 as the app generates them, once for all the tests.
    pub(crate) static PLANETS: LazyLock<Vec<(MapSettings, MapGraph)>> = LazyLock::new(|| {
        std::thread::scope(|scope| {
            let planets: Vec<_> = (1..=20)
                .map(|seed| scope.spawn(move || (settings(seed), generate(settings(seed)))))
                .collect();
            planets.into_iter().map(|p| p.join().unwrap()).collect()
        })
    });

    /// The same planet under another climate: only the temperature is assigned again, then the
    /// moisture, as the ice gives no rain, the biomes and their colors.
    pub(crate) fn under(graph: &MapGraph, settings: MapSettings) -> MapGraph {
        let mut graph = graph.clone();
        assign_temperature(&mut graph, &settings);
        assign_moisture(&mut graph, &settings);
        assign_biomes(&mut graph, &settings);
        for region in &mut graph.regions {
            region.color = region_color(region, region.biome, settings.sea_level).into();
        }
        graph
    }

    /// Sine of the latitude of a region: the axis of the planet is that of z.
    fn sin_latitude(region: &Region) -> f32 {
        region.site.z / region.site.norm()
    }

    /// Sine of the latitude the warmth of a region comes from, whatever the hemisphere.
    fn sin_warm_latitude(region: &Region) -> f32 {
        let square = sin_latitude(region).powi(2) + region.latitude_shift;
        square.clamp(0., 1.).sqrt()
    }

    /// Latitude of a region in degrees, both hemispheres together.
    pub(crate) fn latitude(region: &Region) -> f32 {
        sin_latitude(region).abs().asin().to_degrees()
    }

    /// Height above the sea level of the app: the ocean has none, whatever its depth.
    pub(crate) fn height(region: &Region) -> f32 {
        if region.ocean {
            0.
        } else {
            (region.elevation - settings(1).sea_level).max(0.)
        }
    }

    /// Temperatures at sea level between two latitudes, in degrees.
    fn band(graph: &MapGraph, from: f32, to: f32) -> Vec<f32> {
        let cells = graph.regions.iter();
        let cells = cells.filter(|r| (from..=to).contains(&latitude(r)) && height(r) < 0.02);
        let band: Vec<_> = cells.map(|r| r.temperature).collect();
        assert!(band.len() > 10, "{} cells from {from} to {to}", band.len());
        band
    }

    fn mean(values: &[f32]) -> f32 {
        values.iter().sum::<f32>() / values.len() as f32
    }

    /// How much warmer the poles are than the equator, at sea level.
    fn poles_minus_equator(graph: &MapGraph) -> f32 {
        mean(&band(graph, 75., 90.)) - mean(&band(graph, 0., 15.))
    }

    fn coldest(values: impl IntoIterator<Item = f32>) -> f32 {
        values.into_iter().fold(f32::MAX, f32::min)
    }

    fn warmest(values: impl IntoIterator<Item = f32>) -> f32 {
        values.into_iter().fold(f32::MIN, f32::max)
    }

    #[test]
    fn the_defaults_are_those_of_the_earth() {
        let defaults = MapSettings::default();
        assert_eq!((defaults.temperature, defaults.tilt), (0.5, 23.));
        assert_eq!((TEMPERATURES, TILTS), (0.0..=1.0, 0.0..=90.0));
    }

    #[test]
    fn the_insolation_follows_the_tilt() {
        let pole_minus_equator = |tilt| insolation(1., tilt) - insolation(0., tilt);
        // Worked out by hand: 1 - 5/8 P2(cos tilt) P2(sin latitude).
        for (sin_latitude, tilt, expected) in [
            (0., 0., 1.3125),
            (1., 0., 0.375),
            (0., 90., 0.84375),
            (1., 90., 1.3125),
            (0.5, 60., 0.990_234_4),
        ] {
            let actual = insolation(sin_latitude, tilt);
            assert!(
                (actual - expected).abs() < 1e-5,
                "{sin_latitude}, {tilt}: {actual}"
            );
        }
        // The second harmonic of the Earth, about -0.477 in the usual models.
        assert!((pole_minus_equator(23.5) / 1.5 + 0.4759).abs() < 1e-4);
        // Poles and equator get as much sun when the square of the cosine is a third.
        assert!(pole_minus_equator(54.7356).abs() < 1e-5);
    }

    #[test]
    fn every_cell_of_a_planet_has_a_temperature() {
        let (mut lowest, mut highest) = (f32::MAX, f32::MIN);
        for (settings, graph) in PLANETS.iter() {
            let seed = settings.seed;
            for region in &graph.regions {
                let actual = region.temperature;
                assert!((0. ..=1.).contains(&actual), "seed {seed}: {actual}");
                // The latitude of its warmth, its height and the settings, and nothing else.
                let expected = temperature(sin_warm_latitude(region), height(region), settings);
                assert!((actual - expected).abs() < 1e-6, "seed {seed}: {region:?}");
                (lowest, highest) = (lowest.min(actual), highest.max(actual));
            }
            // The other side of the planet, the other hemisphere, a deeper ocean and
            // another history change nothing.
            let mut other = graph.clone();
            for region in &mut other.regions {
                region.site = -region.site;
                if region.ocean {
                    region.elevation *= 0.3;
                }
                region.moisture = 1. - region.moisture;
                region.plate = 0;
            }
            for (region, other) in graph.regions.iter().zip(&under(&other, *settings).regions) {
                assert_eq!(region.temperature, other.temperature, "seed {seed}");
            }
            // The cells of the ocean whose water comes from about the same latitude are at the
            // same temperature, one from the shallows and the other from the abyss.
            let mut ocean: Vec<_> = graph.regions.iter().filter(|r| r.ocean).collect();
            ocean.sort_by(|a, b| sin_warm_latitude(a).total_cmp(&sin_warm_latitude(b)));
            let deeper = ocean.windows(2).filter(|pair| {
                let gap = (pair[0].temperature - pair[1].temperature).abs();
                assert!(gap < 0.01, "seed {seed}: {gap} between {pair:?}");
                (pair[0].elevation - pair[1].elevation).abs() > 0.1
            });
            assert!(deeper.count() > 100, "seed {seed}: the ocean is flat");
        }
        println!("AC-2: temperatures from {lowest:.3} to {highest:.3}");
        assert!(highest - lowest > 0.2, "from {lowest} to {highest}");

        // The most extreme climates stay on the scale without being cut to it: two heights
        // or two global temperatures would then give the same one.
        for tilt in [0., 23., 90.] {
            for sin_latitude in [0., 0.5, 1.] {
                for (global, height) in [(0., 0.), (0., 1.), (1., 0.), (1., 1.)] {
                    let extreme = MapSettings {
                        temperature: global,
                        tilt,
                        ..settings(1)
                    };
                    let actual = temperature(sin_latitude, height, &extreme);
                    assert!(
                        actual > 0. && actual < 1.,
                        "{tilt}°, {sin_latitude}, {global}, {height}: {actual}"
                    );
                    assert_eq!(actual, temperature(-sin_latitude, height, &extreme));
                }
            }
        }
    }

    #[test]
    fn the_warmth_comes_from_the_same_hemisphere() {
        for sin_latitude in [-1f32, -0.7, -0.1, 0.1, 0.7, 1.] {
            let at = |latitude_shift| {
                let cosine = (1. - sin_latitude * sin_latitude).sqrt();
                super::sin_warm_latitude(&Region {
                    site: 18. * nalgebra_glm::vec3(cosine, 0., sin_latitude),
                    latitude_shift,
                    ..Region::default()
                })
            };
            assert!((at(0.) - sin_latitude).abs() < 1e-6, "{sin_latitude}");
            // Up to the pole, or down to the equator, and not beyond.
            assert_eq!(at(1.), sin_latitude.signum());
            assert_eq!(at(-1.), 0.);
        }
        // Worked out by hand: 0.6² + 0.28 = 0.8².
        let south = super::sin_warm_latitude(&Region {
            site: nalgebra_glm::vec3(8., 0., -6.),
            latitude_shift: 0.28,
            ..Region::default()
        });
        assert!((south + 0.8).abs() < 1e-6, "{south}");
    }

    #[test]
    fn full_sunlight_changes_no_temperature() {
        // The temperature before the sunlight was a setting, whose clamp cut no climate.
        let former = |sin_latitude: f32, height: f32, settings: &MapSettings| {
            let sun = SUN * insolation(sin_latitude, settings.tilt);
            let sea_level = COLDEST + sun + GLOBAL * settings.temperature;
            let uncut = sea_level - LAPSE * height;
            assert_eq!(uncut.to_bits(), uncut.clamp(0., 1.).to_bits(), "{uncut}");
            uncut
        };
        let (mut lowest, mut highest) = (f32::MAX, f32::MIN);
        for tilt in 0..=90 {
            for global in 0..=20 {
                let settings = MapSettings {
                    tilt: tilt as f32,
                    temperature: global as f32 / 20.,
                    ..settings(1)
                };
                for (latitude, height) in (0..=20).flat_map(|i| (0..=20).map(move |j| (i, j))) {
                    let (sin_latitude, height) = (latitude as f32 / 20., height as f32 / 20.);
                    let expected = former(sin_latitude, height, &settings);
                    let actual = temperature(sin_latitude, height, &settings);
                    assert_eq!(actual.to_bits(), expected.to_bits(), "{settings:?}");
                    (lowest, highest) = (lowest.min(actual), highest.max(actual));
                }
            }
        }
        println!("AC-20: climates from {lowest:.4} to {highest:.4}");
        for (settings, graph) in PLANETS.iter() {
            for region in &graph.regions {
                assert!((0. ..=1.).contains(&region.elevation), "{region:?}");
                let expected = former(sin_warm_latitude(region), height(region), settings);
                assert_eq!(region.temperature.to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn the_generation_reads_both_settings_of_the_climate() {
        let (first, graph) = &PLANETS[0];
        let other = MapSettings {
            temperature: 0.8,
            tilt: 70.,
            ..*first
        };
        let generated = generate(other);
        assert!(generated == under(graph, other), "more than the climate");
        assert!(generated != *graph, "the settings change nothing");
    }

    #[test]
    fn the_generation_reads_the_sunlight() {
        assert_eq!(MapSettings::default().sunlight, 1.);
        assert_eq!(SUNLIGHTS, 0.5..=1.5);
        let (first, graph) = &PLANETS[0];
        let other = MapSettings {
            sunlight: 0.8,
            ..*first
        };
        let generated = generate(other);
        assert!(generated == under(graph, other), "more than the climate");
        assert!(generated != *graph, "the sunlight changes nothing");

        // A flat map has no star.
        let flat = |sunlight| {
            generate(MapSettings {
                shape: MapShape::Flat,
                sunlight,
                ..settings(1)
            })
        };
        let map = flat(1.);
        for sunlight in [0.5, 1.5] {
            assert!(map == flat(sunlight), "{sunlight} changed a flat map");
        }
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "the climate is out of range")]
    fn the_generation_refuses_a_sunlight_out_of_range() {
        generate(MapSettings {
            sunlight: 1.6,
            ..settings(1)
        });
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "the climate is out of range")]
    fn the_generation_refuses_a_temperature_out_of_range() {
        generate(MapSettings {
            temperature: 1.1,
            ..settings(1)
        });
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "the climate is out of range")]
    fn the_generation_refuses_a_tilt_out_of_range() {
        generate(MapSettings {
            tilt: 91.,
            ..settings(1)
        });
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "the climate is out of range")]
    fn the_generation_refuses_an_eccentricity_out_of_range() {
        generate(MapSettings {
            eccentricity: 0.31,
            ..settings(1)
        });
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "the climate is out of range")]
    fn the_generation_refuses_a_negative_eccentricity() {
        generate(MapSettings {
            eccentricity: -0.01,
            ..settings(1)
        });
    }

    #[test]
    fn the_distance_gives_the_sunlight() {
        // Worked out by hand: the light fades as the square of the distance.
        for (distance, sunlight) in [
            (1., 1.),
            (1.25, 0.64),
            (0.816_496_6, 1.5),
            (std::f32::consts::SQRT_2, 0.5),
        ] {
            let actual = sunlight_at(distance);
            assert!((actual - sunlight).abs() < 1e-6, "{distance}: {actual}");
            let actual = distance_of(sunlight);
            assert!((actual - distance).abs() < 1e-6, "{sunlight}: {actual}");
        }
        assert_eq!((sunlight_at(1.), distance_of(1.)), (1., 1.));
        // Every distance offered gives a sunlight the generation takes, ends included.
        for end in [*SUNLIGHTS.start(), *SUNLIGHTS.end()] {
            let back = sunlight_at(distance_of(end));
            assert!(SUNLIGHTS.contains(&back), "{end}: {back}");
        }
        // No distance leaves it.
        assert_eq!((sunlight_at(0.5), sunlight_at(2.)), (1.5, 0.5));
    }

    #[test]
    fn the_heights_start_from_the_sea_level() {
        let (first, graph) = &PLANETS[0];
        let land = graph.regions.iter().position(|r| r.is_land()).unwrap();
        let ocean = graph.regions.iter().position(|r| r.ocean).unwrap();
        for sea_level in [0.1, 0.3, 0.8] {
            let settings = MapSettings {
                sea_level,
                ..*first
            };
            let at = |id: usize, elevation| {
                let mut graph = graph.clone();
                graph.regions[id].elevation = elevation;
                under(&graph, settings).regions[id].temperature
            };
            let expected = |id: usize, height| {
                temperature(sin_warm_latitude(&graph.regions[id]), height, &settings)
            };
            let above = at(land, sea_level + 0.2);
            assert!((above - expected(land, 0.2)).abs() < 1e-6, "{sea_level}");
            assert!(above < expected(land, 0.), "{sea_level}: {above}");
            // Neither a land lower than the sea, nor an ocean over it, gets a height.
            assert_eq!(at(land, sea_level - 0.1), expected(land, 0.));
            for elevation in [sea_level - 0.1, sea_level + 0.1] {
                assert_eq!(at(ocean, elevation), expected(ocean, 0.));
            }
        }
    }

    #[test]
    fn a_flat_map_has_no_climate() {
        let flat = |temperature, tilt| {
            generate(MapSettings {
                shape: MapShape::Flat,
                temperature,
                tilt,
                ..settings(1)
            })
        };
        let map = flat(0.5, 23.);
        assert!(map.regions.iter().all(|r| r.temperature == 0.));
        assert!(map == flat(1., 90.), "the climate changed a flat map");
    }

    #[test]
    fn a_planet_is_colder_towards_its_poles() {
        let mut means = vec![];
        for (settings, graph) in PLANETS.iter() {
            let seed = settings.seed;
            let bands = [(0., 15.), (30., 45.), (60., 75.), (75., 90.)];
            let bands = bands.map(|(from, to)| band(graph, from, to));
            let by_band = bands.each_ref().map(|band| mean(band));
            assert!(
                by_band.is_sorted_by(|a, b| a > b),
                "seed {seed}: {by_band:?}"
            );
            // Not only their means: no ice at the equator, no water at the poles. The currents
            // may thaw a little of it down from 80°.
            let equator = &bands[0];
            assert!(coldest(equator.iter().copied()) > FREEZING, "seed {seed}");
            let poles = warmest(band(graph, 80., 90.));
            println!("AC-3: seed {seed}, at most {poles:.3} at the poles");
            assert!(poles < FREEZING, "seed {seed}: {poles}");
            means.push(by_band);
        }
        let over_all = [0, 1, 2, 3].map(|i| mean(&means.iter().map(|m| m[i]).collect::<Vec<_>>()));
        println!("AC-3: means {over_all:.3?}, freezing {FREEZING}");
    }

    #[test]
    fn the_tilt_moves_the_cold() {
        const LEVEL: f32 = 55.;
        let mut measures = vec![];
        for (settings, graph) in PLANETS.iter() {
            let seed = settings.seed;
            let gap = |tilt| poles_minus_equator(&under(graph, MapSettings { tilt, ..*settings }));
            let tilts = (0..=18).map(|i| 5. * i as f32);
            let gaps: Vec<_> = tilts.map(gap).collect();
            assert!(gaps.is_sorted_by(|a, b| a < b), "seed {seed}: {gaps:?}");
            assert!(gaps[18] > 0., "seed {seed}: {gaps:?}");
            assert!(gaps[0] < -0.03, "seed {seed}: {gaps:?}");
            assert!(gap(LEVEL).abs() < 0.03, "seed {seed}: {}", gap(LEVEL));
            measures.push([gaps[0], gap(23.), gap(LEVEL), gaps[18]]);
        }
        let widest = warmest(measures.iter().map(|m| m[2].abs()));
        println!("AC-4: seed 1 at 0, 23, 55, 90: {:.4?}", measures[0]);
        println!("AC-4: widest gap at 55: {widest:.4}");
    }

    #[test]
    fn high_land_is_colder() {
        let defaults = settings(1);
        for step in 0..=20 {
            let sin_latitude = step as f32 / 20.;
            let heights = (0..=20).map(|i| temperature(sin_latitude, i as f32 / 20., &defaults));
            let heights: Vec<_> = heights.collect();
            assert!(heights.is_sorted_by(|a, b| a > b), "{heights:?}");
        }
        // A summit of elevation 1, over a sea level of 0.5, at 45°: frozen over an open sea.
        let sin_latitude = 0.5_f32.sqrt();
        let summit = temperature(sin_latitude, 1. - defaults.sea_level, &defaults);
        let sea = temperature(sin_latitude, 0., &defaults);
        println!("AC-5: summit of 45° at {summit:.3}, sea at {sea:.3}, freezing {FREEZING}");
        assert!(summit < FREEZING && FREEZING < sea, "{summit}, {sea}");

        let mut pairs = 0;
        for (settings, graph) in PLANETS.iter() {
            let mut land: Vec<_> = graph.regions.iter().filter(|r| r.is_land()).collect();
            let warm_latitude = |region| sin_warm_latitude(region).asin().to_degrees();
            land.sort_by(|a, b| warm_latitude(a).total_cmp(&warm_latitude(b)));
            for pair in land.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                if warm_latitude(b) - warm_latitude(a) > 0.1 || (height(a) - height(b)).abs() < 0.05
                {
                    continue;
                }
                let a_is_higher = height(a) > height(b);
                let a_is_colder = a.temperature < b.temperature;
                assert_eq!(a_is_higher, a_is_colder, "seed {}: {pair:?}", settings.seed);
                pairs += 1;
            }
        }
        println!("AC-5: {pairs} pairs of lands compared");
        assert!(pairs > 1000, "{pairs} pairs");

        // The summit of a real planet, moved to 45°.
        let mut graph = PLANETS[0].1.clone();
        let id = graph.regions.iter().position(|r| r.is_land()).unwrap();
        let side = graph.regions[id].site.norm() * sin_latitude;
        graph.regions[id].site = nalgebra_glm::vec3(side, 0., side);
        graph.regions[id].elevation = 1.;
        let summit = under(&graph, defaults).regions[id].temperature;
        assert!(summit > 0. && summit < FREEZING, "{summit}");
    }

    #[test]
    fn the_global_temperature_warms_every_cell() {
        let (mut margin_max, mut margin_min) = (f32::MAX, f32::MAX);
        for (settings, graph) in PLANETS.iter() {
            let seed = settings.seed;
            let at = |temperature| {
                under(
                    graph,
                    MapSettings {
                        temperature,
                        ..*settings
                    },
                )
            };
            let mut colder = at(0.);
            for step in 1..=10 {
                let warmer = at(step as f32 / 10.);
                for (cold, warm) in colder.regions.iter().zip(&warmer.regions) {
                    assert!(warm.temperature > cold.temperature, "seed {seed}: {step}");
                }
                colder = warmer;
            }
            let coldest = coldest(band(&at(1.), 0., 90.));
            assert!(coldest >= FREEZING, "seed {seed}: ice at {coldest}");
            margin_max = margin_max.min(coldest - FREEZING);
            let beyond = at(0.);
            let thawed = beyond.regions.iter().filter(|r| r.temperature >= FREEZING);
            let thawed = warmest(thawed.map(latitude));
            println!("AC-6: seed {seed}, thawed up to {thawed:.1}° at the lowest");
            let beyond = beyond.regions.iter().filter(|r| latitude(r) > 35.);
            let warmest = warmest(beyond.map(|r| r.temperature));
            assert!(warmest < FREEZING, "seed {seed}: no ice at {warmest}");
            margin_min = margin_min.min(FREEZING - warmest);
        }
        println!("AC-6: margins {margin_max:.3} at the highest, {margin_min:.3} at the lowest");
    }

    #[test]
    fn the_sunlight_widens_the_gap_between_the_equator_and_the_poles() {
        let (mut widest, mut errors) = (vec![], vec![]);
        for (settings, graph) in PLANETS.iter() {
            let seed = settings.seed;
            assert_eq!(settings.tilt, 23.);
            let gap = |sunlight, temperature| {
                let settings = MapSettings {
                    sunlight,
                    temperature,
                    ..*settings
                };
                -poles_minus_equator(&under(graph, settings))
            };
            let full = gap(1., 0.5);
            assert!((0.17..0.2).contains(&full), "seed {seed}: {full}");
            for step in 5..=15 {
                let sunlight = step as f32 / 10.;
                let actual = gap(sunlight, 0.5);
                let error = (actual - sunlight * full).abs();
                assert!(error < 0.005, "seed {seed}, {sunlight}: {actual}, {full}");
                errors.push(error);
            }
            widest.push([gap(0.5, 0.5), full, gap(1.5, 0.5)]);
            // The global temperature warms the poles as much as the equator.
            for temperature in [0., 0.25, 0.75, 1.] {
                let actual = gap(1., temperature);
                assert!(
                    (actual - full).abs() < 1e-4,
                    "seed {seed}: {actual}, {full}"
                );
            }
        }
        println!("AC-22: gaps of seed 1 at 50, 100, 150 %: {:.4?}", widest[0]);
        println!("AC-22: farthest from the share: {:.5}", warmest(errors));
    }

    /// Number of cells between each one and the closest ocean: 0 on the ocean itself.
    fn steps_to_the_ocean(graph: &MapGraph) -> Vec<usize> {
        let regions = &graph.regions;
        let sea = regions.iter().map(|r| if r.ocean { 0 } else { usize::MAX });
        let mut steps: Vec<_> = sea.collect();
        for step in 0.. {
            let reached = |id: &usize| steps[*id] == step;
            let next = (0..steps.len())
                .filter(|&id| steps[id] == usize::MAX && regions[id].neighbors.iter().any(reached));
            let next: Vec<_> = next.collect();
            if next.is_empty() {
                break;
            }
            for id in next {
                steps[id] = step + 1;
            }
        }
        steps
    }

    /// The same planet under other settings, with the temperatures alone.
    fn warmed(graph: &MapGraph, settings: MapSettings) -> MapGraph {
        let mut graph = graph.clone();
        assign_temperature(&mut graph, &settings);
        graph
    }

    /// The warmest date of the north in a region, on a round orbit, half a year away from its
    /// coldest one: later than the solstice, by as much as its warmth is late.
    pub(crate) fn summer_of(region: &Region) -> f32 {
        0.5 + region.seasonal_lag / TAU
    }

    #[test]
    fn the_year_goes_round_from_a_winter_solstice_to_the_next() {
        for (date, expected) in [
            (0., [-1., 0.]),
            (0.25, [0., -1.]),
            (0.5, [1., 0.]),
            (0.75, [0., 1.]),
            (1., [-1., 0.]),
        ] {
            for (actual, expected) in sun_of(date).into_iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-6, "{date}: {actual}");
            }
        }
    }

    #[test]
    fn the_seasons_come_after_the_sun() {
        let mut days = (f32::MAX, f32::MIN);
        for (settings, graph) in PLANETS.iter() {
            let seed = settings.seed;
            // Closer to the equator, the seasons are too weak to tell a day from the next.
            for region in graph.regions.iter().filter(|r| latitude(r) > 10.) {
                // The warmest and the coldest of 365 days, found one by one.
                let north = region.site.z.signum();
                let day = |day: usize| north * region.temperature_at(day as f32 / 365.);
                let by_warmth = |a: &usize, b: &usize| day(*a).total_cmp(&day(*b));
                let warmest = (0..365).max_by(by_warmth).unwrap() as f32;
                let coldest = (0..365).min_by(by_warmth).unwrap() as f32;
                // The solstices are on the days 0 and 182.5.
                let late = warmest - 182.5;
                assert!(
                    (late - coldest).abs() <= 2.,
                    "seed {seed}: {late}, {coldest}"
                );
                let bounds = if region.ocean { 86. ..=90. } else { 52. ..=90. };
                assert!(
                    bounds.contains(&late),
                    "seed {seed}: {late} days, {region:?}"
                );
                days = (days.0.min(late), days.1.max(late));
            }
        }
        println!(
            "the seasons come {} to {} days after the sun",
            days.0, days.1
        );
        assert!(days.0 < 60. && days.1 > 86., "{days:?}");
    }

    #[test]
    fn the_ice_takes_weeks_to_come() {
        let mut days = vec![];
        for (_, graph) in PLANETS.iter() {
            for region in graph.regions.iter().filter(|r| r.ocean) {
                let [least, most] = [-1., 1.]
                    .map(|side| region.temperature + side * region.seasonal_gap.abs() - FREEZING);
                // The seas that freeze in winter, and thaw in summer.
                if least < -MELTING && most > MELTING {
                    let year = (0..365).map(|day| region.temperature_at(day as f32 / 365.));
                    let between = year.filter(|t| (t - FREEZING).abs() < MELTING).count();
                    days.push(between as f32 / 2.);
                }
            }
        }
        days.sort_by(f32::total_cmp);
        let middle = days[days.len() / 2];
        println!(
            "{} seas freeze in {middle} days, {:?}",
            days.len(),
            days.last()
        );
        assert!(days.len() > 100, "{} seas", days.len());
        assert!((7. ..=60.).contains(&middle), "{middle} days");
    }

    #[test]
    fn the_hemispheres_have_opposite_seasons() {
        let mut largest = 0f32;
        for (settings, graph) in PLANETS.iter() {
            let seed = settings.seed;
            for region in &graph.regions {
                let year = region.temperature;
                let summer = summer_of(region);
                let [summer, winter] = [summer, summer - 0.5].map(|d| region.temperature_at(d));
                let sin_latitude = sin_latitude(region);
                let (warm, cold) = match sin_latitude > 0. {
                    true => (summer, winter),
                    false => (winter, summer),
                };
                assert!(cold <= year && year <= warm, "seed {seed}: {region:?}");
                let middle = (summer + winter) / 2.;
                assert!(
                    (middle - year).abs() < 1e-5,
                    "seed {seed}: {middle}, {year}"
                );
                // Nothing at the equator, but something away from it, even at sea: 0.011 there
                // under this tilt, too close to 0.01 for the rounding.
                let gap = warm - year;
                assert!(gap > 0.005 * sin_latitude.abs(), "seed {seed}: {gap}");
                largest = largest.max(gap);
                // The mean of the year is that of its dates, all between both.
                let dates = (0..24).map(|i| region.temperature_at(i as f32 / 24.));
                let dates: Vec<_> = dates.collect();
                assert!((mean(&dates) - year).abs() < 1e-5, "seed {seed}: {year}");
                for date in dates {
                    assert!(
                        cold - 1e-5 < date && date < warm + 1e-5,
                        "seed {seed}: {date}"
                    );
                }
                let [first, last] = [0., 1.].map(|date| region.temperature_at(date));
                assert!((first - last).abs() < 1e-5, "seed {seed}: {first}, {last}");
            }
        }
        println!("AC-2: {largest:.3} at most between a summer and its year");

        // A flat map has no season.
        let flat = generate(MapSettings {
            shape: MapShape::Flat,
            ..settings(1)
        });
        assert!(flat.regions.iter().all(|r| r.seasonal_gap == 0.));
        assert!(flat.regions.iter().all(|r| r.temperature_at(0.7) == 0.));
    }

    #[test]
    fn the_tilt_makes_the_seasons() {
        for (settings, graph) in PLANETS.iter() {
            let seed = settings.seed;
            let gaps = |tilt, sunlight| -> Vec<f32> {
                let settings = MapSettings {
                    tilt,
                    sunlight,
                    ..*settings
                };
                let regions = warmed(graph, settings).regions;
                let gaps = regions.iter().map(|region| {
                    let gap = region.temperature_at(summer_of(region)) - region.temperature;
                    assert!((gap - region.seasonal_gap).abs() < 1e-6, "{region:?}");
                    if tilt == 0. {
                        for date in [0., 0.2, 0.5, 0.9] {
                            assert_eq!(region.temperature_at(date), region.temperature);
                        }
                    }
                    region.seasonal_gap.abs()
                });
                gaps.collect()
            };
            let by_tilt: Vec<_> = (0..=9).map(|i| gaps(10. * i as f32, 1.)).collect();
            assert!(by_tilt[0].iter().all(|&gap| gap == 0.), "seed {seed}");
            for (id, region) in graph.regions.iter().enumerate() {
                let by_tilt = by_tilt.iter().map(|gaps| gaps[id]);
                assert!(
                    by_tilt.is_sorted_by(|a, b| a < b),
                    "seed {seed}: {region:?}"
                );
            }
            let full = gaps(settings.tilt, 1.);
            for sunlight in [0.5, 0.8, 1.5] {
                for (actual, full) in gaps(settings.tilt, sunlight).into_iter().zip(&full) {
                    let gap = (actual - sunlight * full).abs();
                    assert!(gap < 1e-6, "seed {seed}, {sunlight}: {actual}, {full}");
                }
            }
            // At the same distance from the sea, the farther from the equator the stronger.
            let steps = steps_to_the_ocean(graph);
            let mut cells: Vec<_> = (0..steps.len()).collect();
            let closeness = |id: usize| sin_latitude(&graph.regions[id]).abs();
            cells.sort_by(|&a, &b| {
                let farther = closeness(a).total_cmp(&closeness(b));
                steps[a].cmp(&steps[b]).then(farther)
            });
            let mut compared = 0;
            for pair in cells.windows(2) {
                let [a, b] = [pair[0], pair[1]];
                if steps[a] == steps[b] && closeness(b) - closeness(a) > 1e-5 {
                    assert!(full[a] < full[b], "seed {seed}: {a}, {b}");
                    compared += 1;
                }
            }
            assert!(compared > 3000, "seed {seed}: {compared} pairs");
        }
    }

    #[test]
    fn the_sea_softens_the_seasons() {
        // Share of the seasons a cell follows, whatever its latitude.
        let share = |region: &Region| region.seasonal_gap / sin_latitude(region);
        let mut ratios = vec![];
        for (settings, graph) in PLANETS.iter() {
            let seed = settings.seed;
            let mean_of = |such: &dyn Fn(&Region) -> bool, value: &dyn Fn(&Region) -> f32| {
                let cells = graph.regions.iter().filter(|r| such(r));
                let values: Vec<_> = cells.map(value).collect();
                assert!(values.len() > 100, "seed {seed}: {} cells", values.len());
                mean(&values)
            };
            let band = |r: &Region| (45. ..=75.).contains(&latitude(r));
            let gap = |r: &Region| r.seasonal_gap.abs();
            let land = mean_of(&|r| r.is_land() && band(r), &gap);
            let ocean = mean_of(&|r| r.ocean && band(r), &gap);
            assert!(land > 2. * ocean, "seed {seed}: {land}, {ocean}");

            let near = |r: &Region| r.neighbors.iter().any(|&id| graph.regions[id].coast);
            let off_equator = |r: &Region| r.is_land() && latitude(r) > 5.;
            let coasts = mean_of(&|r| off_equator(r) && r.coast, &share);
            let inland = mean_of(&|r| off_equator(r) && !r.coast && !near(r), &share);
            assert!(inland > 1.5 * coasts, "seed {seed}: {inland}, {coasts}");
            ratios.push([land / ocean, inland / coasts]);

            // The lakes are too small to soften anything: they follow the land around them.
            let steps = steps_to_the_ocean(graph);
            let by_steps = |lake: bool| {
                let cells = graph.regions.iter().zip(&steps);
                let cells = cells.filter(move |(r, _)| latitude(r) > 5. && !r.ocean);
                cells.filter(move |(r, _)| r.water == lake)
            };
            for (lake, step) in by_steps(true) {
                let mut lands = by_steps(false).filter(|(_, other)| *other == step);
                if let Some((land, _)) = lands.next() {
                    assert!((share(lake) - share(land)).abs() < 1e-5, "seed {seed}");
                }
            }
        }
        for (i, name) in ["land to ocean", "inland to coasts"].iter().enumerate() {
            let ratios = || ratios.iter().map(|ratio| ratio[i]);
            println!(
                "AC-4: {name}, from {:.2} to {:.2}",
                coldest(ratios()),
                warmest(ratios())
            );
        }

        // Without any ocean, the whole planet has the seasons of the middle of a continent.
        let (settings, graph) = &PLANETS[0];
        let mut dry = graph.clone();
        for region in &mut dry.regions {
            region.ocean = false;
        }
        let farthest = warmest(graph.regions.iter().map(share));
        for region in &warmed(&dry, *settings).regions {
            let share = share(region);
            assert!(
                share.is_finite() && share >= farthest,
                "{share}, {farthest}"
            );
        }
    }

    #[test]
    fn only_extreme_seasons_leave_the_scale() {
        let ends = |tilt, sunlight, temperature| {
            let (mut lowest, mut highest) = (f32::MAX, f32::MIN);
            for (settings, graph) in PLANETS.iter() {
                let settings = MapSettings {
                    tilt,
                    sunlight,
                    temperature,
                    ..*settings
                };
                for region in &warmed(graph, settings).regions {
                    let summer = summer_of(region);
                    for date in [summer, summer - 0.5] {
                        let actual = region.temperature_at(date);
                        (lowest, highest) = (lowest.min(actual), highest.max(actual));
                    }
                }
            }
            println!("AC-7: {tilt}°, {sunlight}, {temperature}: {lowest:.3} to {highest:.3}");
            [lowest, highest]
        };
        // With any tilt on a round orbit, the other settings being those of the app.
        for tilt in [0., 23., 45., 60., 90.] {
            for end in ends(tilt, 1., 0.5) {
                assert!(TEMPERATURE_SCALE.contains(&end), "{tilt}°: {end}");
            }
        }
        let [lowest, highest] = ends(90., 1.5, 1.);
        assert!(lowest > *TEMPERATURE_SCALE.start(), "{lowest}");
        assert!(highest > *TEMPERATURE_SCALE.end(), "{highest}");
    }

    #[test]
    fn the_seasons_follow_the_height_of_the_sun() {
        // Worked out by hand: 0.28 x 2 sin(30°) x 0.6 of latitude, 0.6 of it inland, 0.05 at sea.
        let settings = MapSettings {
            tilt: 30.,
            ..settings(1)
        };
        let place = |ocean, latitude_shift| Region {
            site: nalgebra_glm::vec3(8., 0., -6.),
            in_map: true,
            water: ocean,
            ocean,
            latitude_shift,
            ..Region::default()
        };
        let gap = |region| {
            let mut graph = MapGraph {
                regions: vec![region],
                ..MapGraph::default()
            };
            assign_temperature(&mut graph, &settings);
            graph.regions[0].seasonal_gap
        };
        // The currents carry the warmth of another latitude, not its sun.
        for shift in [-0.3, 0., 0.3] {
            let sea = gap(place(true, shift));
            assert!((sea + 0.0084).abs() < 1e-6, "{sea} at sea");
            let land = gap(place(false, shift));
            assert!((land + 0.1008).abs() < 1e-6, "{land} inland");
        }

        // Three units inland, whatever the number of cells on the way: 0.6 - 0.55 / e.
        for (size, cells) in [(64, 3), (128, 6), (192, 9)] {
            let regions = (0..=cells).map(|id: usize| Region {
                neighbors: [
                    id.checked_sub(1),
                    Some(id + 1).filter(|&next| next <= cells),
                ]
                .into_iter()
                .flatten()
                .collect(),
                ..place(id == 0, 0.)
            });
            let mut graph = MapGraph {
                regions: regions.collect(),
                ..MapGraph::default()
            };
            assign_temperature(&mut graph, &MapSettings { size, ..settings });
            let actual = graph.regions[cells].seasonal_gap / -0.168;
            assert!((actual - 0.397_67).abs() < 1e-4, "size {size}: {actual}");
        }
    }

    #[test]
    fn the_eccentricity_only_changes_the_seasons() {
        assert_eq!(MapSettings::default().eccentricity, 0.);
        assert_eq!(ECCENTRICITIES, 0.0..=0.3);
        for (settings, graph) in PLANETS.iter() {
            let seed = settings.seed;
            let settings = MapSettings {
                eccentricity: 0.3,
                ..*settings
            };
            let mut eccentric = under(graph, settings);
            if seed == 1 {
                assert!(generate(settings) == eccentric, "more than the climate");
            }
            for (region, round) in eccentric.regions.iter_mut().zip(&graph.regions) {
                assert!(region.seasonal_gap < round.seasonal_gap, "seed {seed}");
                // The mean of the year is that of its dates.
                let dates = (0..24).map(|i| region.temperature_at(i as f32 / 24.));
                let year = mean(&dates.collect::<Vec<_>>());
                assert!((year - round.temperature).abs() < 1e-5, "seed {seed}");
                region.seasonal_gap = round.seasonal_gap;
                // The ice of the solstices gives no rain.
                region.rain_gap = round.rain_gap;
            }
            for (corner, round) in eccentric.corners.iter_mut().zip(&graph.corners) {
                corner.flow_gap = round.flow_gap;
            }
            // The temperatures, the moisture, the biomes and the currents of the year stay.
            assert!(eccentric == *graph, "seed {seed}: more than the seasons");
        }

        // A flat map has no orbit.
        let flat = |eccentricity| {
            generate(MapSettings {
                shape: MapShape::Flat,
                eccentricity,
                ..settings(1)
            })
        };
        assert!(flat(0.) == flat(0.3), "the orbit changed a flat map");
    }

    #[test]
    fn an_eccentric_orbit_gives_both_hemispheres_the_same_season() {
        for (settings, graph) in PLANETS.iter() {
            let seed = settings.seed;
            let settings = MapSettings {
                tilt: 0.,
                eccentricity: 0.2,
                ..*settings
            };
            for region in &warmed(graph, settings).regions {
                // The closest to the star on the date 0, the warmest as late as any season.
                let late = region.seasonal_lag / TAU;
                let [near, far] = [late, late + 0.5].map(|date| region.temperature_at(date));
                // 0.28 x 0.4 x 0.375 x 0.05 = 0.0021 at least, on the ocean of the poles.
                let year = region.temperature;
                assert!(near > year + 0.002, "seed {seed}: {near}, {region:?}");
                assert!(far < year - 0.002, "seed {seed}: {far}, {region:?}");
                for date in (0..24).map(|i| region.temperature_at(i as f32 / 24.)) {
                    let range = far - 1e-5..near + 1e-5;
                    assert!(range.contains(&date), "seed {seed}: {date}");
                }
            }
        }
    }

    #[test]
    fn an_eccentric_orbit_strengthens_the_seasons_of_the_south() {
        for (settings, graph) in PLANETS.iter() {
            let seed = settings.seed;
            assert_eq!(settings.tilt, 23.);
            // The same planet upside down: each cell at the same latitude of the other side.
            let mut upside_down = graph.clone();
            for region in &mut upside_down.regions {
                region.site.z = -region.site.z;
            }
            let gaps = |eccentricity| {
                let settings = MapSettings {
                    eccentricity,
                    ..*settings
                };
                let sides = [graph, &upside_down].map(|graph| warmed(graph, settings).regions);
                let [here, there] = sides;
                let pairs = here.into_iter().zip(there).map(|(here, there)| {
                    let (north, south) = match here.site.z > 0. {
                        true => (here, there),
                        false => (there, here),
                    };
                    (north.seasonal_gap, south.seasonal_gap)
                });
                pairs.collect::<Vec<_>>()
            };
            for ((north, south), (weaker, stronger)) in gaps(0.).into_iter().zip(gaps(0.1)) {
                assert_eq!(north, -south, "seed {seed}");
                // What the south gains, the north loses: more than its own seasons near the
                // equator, where they turn into those of the south.
                assert!(stronger < south && weaker < north, "seed {seed}");
                assert!(stronger.abs() > weaker.abs(), "seed {seed}");
                let change = (stronger - south) - (weaker - north);
                assert!(change.abs() < 1e-6, "seed {seed}: {change}");
            }
        }
    }

    #[test]
    fn the_eccentricity_follows_the_insolation() {
        let gap = |ocean, [x, z]: [f32; 2], tilt, eccentricity, sunlight| {
            let mut graph = MapGraph {
                regions: vec![Region {
                    site: nalgebra_glm::vec3(x, 0., z),
                    in_map: true,
                    water: ocean,
                    ocean,
                    // The currents carry the warmth of another latitude, not its sun.
                    latitude_shift: 0.3,
                    ..Region::default()
                }],
                ..MapGraph::default()
            };
            let settings = MapSettings {
                tilt,
                eccentricity,
                sunlight,
                ..settings(1)
            };
            assign_temperature(&mut graph, &settings);
            graph.regions[0].seasonal_gap
        };
        let (equator, north, south) = ([10., 0.], [8., 6.], [8., -6.]);
        // Worked out by hand: 0.28 x 2 sin(tilt) x sin(latitude), less 0.28 x 2e x insolation,
        // 0.6 of it inland and 0.05 at sea.
        for (ocean, place, tilt, eccentricity, sunlight, expected) in [
            (false, equator, 0., 0.25, 1., -0.110_25),
            (true, equator, 0., 0.25, 1., -0.009_187_5),
            (false, equator, 0., 0.25, 0.5, -0.055_125),
            (false, north, 30., 0., 1., 0.1008),
            (false, north, 30., 0.1, 1., 0.067_725),
            (false, south, 30., 0.1, 1., -0.133_875),
        ] {
            let actual = gap(ocean, place, tilt, eccentricity, sunlight);
            assert!(
                (actual - expected).abs() < 1e-6,
                "{ocean}, {place:?}, {tilt}°, {eccentricity}, {sunlight}: {actual}"
            );
        }
    }

    #[test]
    fn no_climate_is_cut() {
        let (mut lowest, mut highest) = (f32::MAX, f32::MIN);
        for sunlight in [0.5, 1., 1.5] {
            for (global, tilt) in [0., 0.5, 1.]
                .map(|t| [0., 23., 90.].map(|a| (t, a)))
                .concat()
            {
                let extreme = MapSettings {
                    sunlight,
                    temperature: global,
                    tilt,
                    ..settings(1)
                };
                for sin_latitude in (0..=20).map(|i| i as f32 / 20.) {
                    let heights = (0..=100).map(|i| i as f32 / 100.);
                    let heights = heights.map(|height| temperature(sin_latitude, height, &extreme));
                    let heights: Vec<_> = heights.collect();
                    let case = format!("{sunlight}, {global}, {tilt}°, {sin_latitude}");
                    assert!(heights.is_sorted_by(|a, b| a > b), "{case}: {heights:?}");
                    let (summit, sea) = (heights[100], heights[0]);
                    for end in [summit, sea] {
                        assert!(TEMPERATURE_SCALE.contains(&end), "{case}: {end}");
                    }
                    (lowest, highest) = (lowest.min(summit), highest.max(sea));
                }
            }
        }
        println!("AC-24: climates from {lowest:.4} to {highest:.4}");
        // Worked out by hand, on the poles then on the equator of an axis without any tilt.
        assert!((lowest - 0.1225).abs() < 1e-5, "{lowest}");
        assert!((highest - 1.151_25).abs() < 1e-5, "{highest}");

        // The cells of a planet are not cut either.
        for (settings, graph) in PLANETS.iter() {
            let settings = MapSettings {
                sunlight: 1.5,
                temperature: 1.,
                ..*settings
            };
            let hottest = under(graph, settings);
            let hottest = warmest(hottest.regions.iter().map(|r| r.temperature));
            assert!(hottest > 1.05, "seed {}: {hottest}", settings.seed);
        }
    }
}
