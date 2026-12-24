//! Views of the map: what the color of a region stands for.

use std::f32::consts::TAU;

use math::graph::Region;

/// What the map shows, chosen by the user.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum View {
    #[default]
    Biomes,
    Elevation,
    Plates,
}

impl View {
    /// Every view, in the order of the interface.
    pub const ALL: [Self; 3] = [Self::Biomes, Self::Elevation, Self::Plates];

    /// Color of a `Region` in this view, as a `[f32; 3]`. The `sea_level: f32`
    /// is that of the generation of the map.
    pub fn color(self, region: &Region, sea_level: f32) -> [f32; 3] {
        match self {
            Self::Biomes => region.color,
            Self::Elevation => elevation_color(region.elevation, sea_level),
            Self::Plates => plate_color(region.plate, region.continental),
        }
    }
}

/// From dark to light blue under the sea, then from green to white above it.
fn elevation_color(elevation: f32, sea_level: f32) -> [f32; 3] {
    const ABYSS: [f32; 3] = [0., 0.05, 0.25];
    const SHORE: [f32; 3] = [0.45, 0.7, 0.95];
    const PLAIN: [f32; 3] = [0.25, 0.5, 0.2];
    const HILL: [f32; 3] = [0.75, 0.65, 0.35];
    const SUMMIT: [f32; 3] = [1., 1., 1.];

    if elevation < sea_level {
        return mix(ABYSS, SHORE, elevation / sea_level);
    }
    // Avoids 0 / 0 when the sea level is the highest elevation.
    let height = (elevation - sea_level) / (1. - sea_level).max(f32::EPSILON);
    if height < 0.5 {
        mix(PLAIN, HILL, 2. * height)
    } else {
        mix(HILL, SUMMIT, 2. * height - 1.)
    }
}

/// One hue per plate, light on its continents and dark in its oceans.
fn plate_color(plate: usize, continental: bool) -> [f32; 3] {
    /// Turn between two plates: multiples of the golden ratio never overlap.
    const HUE_STEP: f32 = 0.618_034;
    /// Tells apart the plates whose hues are the closest.
    const ODD_SHADE: f32 = 0.07;

    let lightness = if continental { 0.65 } else { 0.25 };
    let lightness = lightness + ODD_SHADE * (plate % 2) as f32;
    [0., 1., 2.].map(|channel| {
        let angle = TAU * (plate as f32 * HUE_STEP + channel / 3.);
        lightness + 0.24 * angle.sin()
    })
}

/// Color between two others, `ratio: f32` going from 0 to 1.
fn mix(from: [f32; 3], to: [f32; 3], ratio: f32) -> [f32; 3] {
    let ratio = ratio.clamp(0., 1.);
    std::array::from_fn(|i| from[i] + (to[i] - from[i]) * ratio)
}

#[cfg(test)]
mod tests {
    use super::*;
    use math::plates::PLATE_COUNTS;

    fn luminance(color: [f32; 3]) -> f32 {
        color.iter().sum()
    }

    fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
        let squares = a.iter().zip(b).map(|(a, b)| (a - b).powi(2));
        squares.sum::<f32>().sqrt()
    }

    #[test]
    fn the_biomes_view_keeps_the_color_of_the_regions() {
        let region = Region {
            color: [0.1, 0.2, 0.3],
            plate: 3,
            continental: true,
            elevation: 0.7,
            ..Region::default()
        };
        assert_eq!(View::default(), View::Biomes);
        assert_eq!(View::Biomes.color(&region, 0.5), region.color);
    }

    #[test]
    fn the_elevation_view_shows_the_height_above_the_sea() {
        let color = |elevation, sea_level| {
            let region = Region {
                elevation,
                ..Region::default()
            };
            View::Elevation.color(&region, sea_level)
        };
        let is_sea = |[r, _, b]: [f32; 3]| b > r + 0.1;
        for sea_level in [0.3, 0.5, 0.8] {
            let steps =
                |from: f32, to: f32| (0..=10).map(move |i| from + (to - from) * i as f32 / 10.);
            let sea: Vec<_> = steps(0., sea_level - 0.001)
                .map(|e| color(e, sea_level))
                .collect();
            let land: Vec<_> = steps(sea_level + 0.001, 1.)
                .map(|e| color(e, sea_level))
                .collect();
            assert!(sea.iter().all(|&c| is_sea(c)), "{sea:?}");
            assert!(land.iter().all(|&c| !is_sea(c)), "{land:?}");
            // The higher, the lighter, on each side of the coast.
            for side in [&sea, &land] {
                let lights = side.iter().map(|&c| luminance(c));
                assert!(lights.is_sorted_by(|a, b| a < b), "{side:?}");
            }
        }
        // The sea level may be at either end, and an elevation go beyond.
        for (elevation, sea_level) in [(0., 0.), (1., 1.), (-0.5, 0.5), (1.5, 0.5)] {
            let color = color(elevation, sea_level);
            assert!(color.iter().all(|c| (0.0..=1.0).contains(c)), "{color:?}");
        }
    }

    #[test]
    fn the_plates_view_tells_the_plates_and_their_crust_apart() {
        let color = |plate, continental| {
            let region = Region {
                plate,
                continental,
                ..Region::default()
            };
            View::Plates.color(&region, 0.5)
        };
        for a in 0..*PLATE_COUNTS.end() {
            for b in 0..*PLATE_COUNTS.end() {
                let (land, sea) = (color(a, true), color(b, false));
                assert!(land.iter().chain(&sea).all(|c| (0.0..=1.0).contains(c)));
                assert!(luminance(land) > luminance(sea) + 0.6, "{a}, {b}");
                if a != b {
                    let (lands, seas) = (color(b, true), color(a, false));
                    assert!(distance(land, lands) > 0.1, "land of {a} and {b}");
                    assert!(distance(seas, sea) > 0.1, "sea of {a} and {b}");
                }
            }
        }
    }
}
