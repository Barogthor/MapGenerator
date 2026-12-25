//! Rain carried by the prevailing wind: the air fills up over the water, then loses its
//! moisture over the land, faster where the ground rises. Behind a relief, little is left.

use std::ops::RangeInclusive;

use nalgebra_glm::Vec2;

use crate::biomes::is_land;
use crate::graph::MapGraph;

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
    let wind = Vec2::new(cos, sin);
    let regions = &graph.regions;
    let height = |r: usize| match regions[r].in_map {
        true => regions[r].elevation.max(sea_level),
        false => sea_level,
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
        if is_land(&regions[r]) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Region;

    const SEA: f32 = 0.5;

    /// Regions in a row along the x axis, `spacing: f32` apart, each next to the previous
    /// and the next one: land at the given elevation, or ocean for `None`.
    fn row(elevations: &[Option<f32>], spacing: f32) -> MapGraph {
        let regions = elevations.iter().enumerate().map(|(i, elevation)| Region {
            site: Vec2::new(i as f32 * spacing, 0.),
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
}
