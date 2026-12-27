//! Rain carried by the wind: the air fills up over the water, then loses its moisture over
//! the land, faster where the ground rises. Behind a relief, little is left. A single wind
//! crosses a flat map; those of a planet blow around it in bands of latitude.

use std::ops::{Range, RangeInclusive};

use nalgebra_glm::{vec3, Vec3};

use crate::climate::{sin_latitude, FREEZING};
use crate::graph::{MapGraph, Region};

/// Shares of the moisture offered to the user, see `MapSettings::wind`.
pub const WINDS: RangeInclusive<f32> = 0.0..=1.0;

/// Directions offered to the user, in degrees, see `MapSettings::wind_angle`.
pub const WIND_ANGLES: RangeInclusive<f32> = 0.0..=360.0;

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

/// Passes of the air around a planet: at any size, one more changes the rain by about 0.2 %.
const PASSES: usize = 15;

/// Returns the direction the wind of a planet blows towards at a `site: Vec3`, as a unit
/// `Vec3` tangent to the sphere: as much along the parallel as along the meridian, to the
/// east and the pole between 30° and 60°, to the west and the equator elsewhere.
pub fn planet_wind(site: Vec3) -> Vec3 {
    let up = site.normalize();
    // The very poles have no east: any direction leads away from them.
    let east = vec3(-up.y, up.x, 0.).try_normalize(0.);
    let east = east.unwrap_or_else(Vec3::y);
    // On the equator, neither pole is closer.
    let hemisphere = if up.z == 0. { 0. } else { up.z.signum() };
    let wind = (east + hemisphere * up.cross(&east)).normalize();
    if WESTERLIES.contains(&up.z.abs()) {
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
pub(crate) fn planet_rainfall(graph: &MapGraph, sea_level: f32) -> Vec<f32> {
    rain_after(graph, sea_level, PASSES)
}

/// Rain of a planet once the air went around it for a number of `passes: usize`. The wind
/// has neither a start nor an end there: each pass begins with the air of the previous one.
fn rain_after(graph: &MapGraph, sea_level: f32, passes: usize) -> Vec<f32> {
    let regions = &graph.regions;
    let open_water = |r: &Region| r.water && r.temperature >= FREEZING;
    let (crossings, links) = crossings(graph, sea_level);
    // Close to where the passes lead: the air circles over the water where the winds part, at
    // 30°, and takes long to fill up. Without open water, no moisture at all.
    let start = |r: &Region| if open_water(r) { 1. } else { 0. };
    let mut air: Vec<f32> = regions.iter().map(start).collect();
    let air_in = |air: &[f32], crossing: &Crossing| -> f32 {
        let upwind = links[crossing.upwind.clone()].iter();
        upwind.map(|&(n, weight)| weight * air[n]).sum()
    };
    for _ in 0..passes {
        for crossing in &crossings {
            air[crossing.region] = crossing.gained + crossing.kept * air_in(&air, crossing);
        }
    }
    let mut rain = vec![0.; regions.len()];
    for crossing in crossings.iter().filter(|c| regions[c.region].is_land()) {
        rain[crossing.region] = air_in(&air, crossing) * (1. - crossing.kept) / crossing.distance;
    }
    rain
}

/// Crossings of all the regions of a planet, upwind first as far as a loop allows, with the
/// links to their upwind neighbors: their ids and their weights, whose sum is 1.
fn crossings(graph: &MapGraph, sea_level: f32) -> (Vec<Crossing>, Vec<(usize, f32)>) {
    let regions = &graph.regions;
    let height = |r: usize| regions[r].elevation.max(sea_level);
    // On the map of Mercator, where the wind of a whole band blows along one diagonal: only
    // the edge of the map and the limits of the bands need another pass.
    let along = |region: &Region| {
        let sin_latitude = sin_latitude(region).abs();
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
        let wind = planet_wind(region.site);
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
        } else if region.temperature < FREEZING {
            (1., 0.)
        } else {
            let kept = (-EVAPORATION * distance).exp();
            (kept, 1. - kept)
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
    use crate::climate::tests::{generate, settings};
    use crate::map::MapSettings;
    use crate::sphere::PLANET_RADIUS;
    use std::sync::LazyLock;

    const SEA: f32 = 0.5;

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
                    let wind = planet_wind(site);
                    assert_close(wind.norm(), 1., &case);
                    assert_close(wind.dot(&site) / PLANET_RADIUS, 0., &case);
                    // To the west and the equator, or to the east and the pole.
                    assert!(side * wind.dot(&east) > 0.3, "{case}: {wind:?}");
                    assert!(side * wind.dot(&north) > 0.3, "{case}: {wind:?}");
                    // The other hemisphere is its reflection in the plane of the equator.
                    let south = planet_wind(vec3(site.x, site.y, -site.z));
                    let gap = south - vec3(wind.x, wind.y, -wind.z);
                    assert!(gap.norm() < 1e-5, "{case}: {wind:?}, {south:?}");
                }
            }
        }
        // On the equator, neither hemisphere: right to the west.
        for longitude in [0., 77., 180., 301.] {
            let [east, _, site] = frame(0., longitude);
            let gap = planet_wind(site) + east;
            assert!(gap.norm() < 1e-5, "equator, {longitude}°: {gap:?}");
        }
        // Every way leads to the equator from the very poles, which have no east.
        for pole in [PLANET_RADIUS, -PLANET_RADIUS] {
            let wind = planet_wind(vec3(0., 0., pole));
            assert_close(wind.norm(), 1., "pole");
            assert_close(wind.z, 0., "pole");
        }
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
                        let rain = planet_rainfall(&graph, SEA);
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
                planet_rainfall(&graph, SEA)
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
                let rain = planet_rainfall(&graph, SEA);
                let next = gap(&rain, &rain_after(&graph, SEA, PASSES + 1));
                let limit = gap(&rain, &rain_after(&graph, SEA, 300));
                println!("size {size}, seed {seed}: {next:.4} a pass, {limit:.4} to the limit");
                assert!(
                    next < 0.005 && limit < 0.05,
                    "{size}, {seed}: {next}, {limit}"
                );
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
            let rain = planet_rainfall(&graph, SEA);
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
}
