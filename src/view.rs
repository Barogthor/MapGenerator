//! Views of the map: what the color of a region stands for.

use std::f32::consts::TAU;

use math::biomes::Biome;
use math::boundaries::BoundaryKind;
use math::climate::{Season, FREEZING, TEMPERATURE_SCALE};
use math::graph::Region;
use math::map::{region_color, MapSettings, MapShape};

/// What the map shows, chosen by the user.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum View {
    #[default]
    Biomes,
    Elevation,
    Plates,
    /// Only offered on a planet: a flat map has no climate.
    Temperature,
}

impl View {
    /// Every view, in the order of the interface.
    pub const ALL: [Self; 4] = [
        Self::Biomes,
        Self::Elevation,
        Self::Plates,
        Self::Temperature,
    ];

    /// Views offered while a map of a given `MapShape` is on display, in the order of the
    /// interface.
    pub fn offered(shape: MapShape) -> impl Iterator<Item = Self> {
        let climate = shape == MapShape::Planet;
        let views = Self::ALL.into_iter();
        views.filter(move |&view| climate || view != Self::Temperature)
    }

    /// This view when a map of a given `MapShape` offers it, or the default `View`.
    pub fn on(self, shape: MapShape) -> Self {
        let mut offered = Self::offered(shape);
        offered.find(|&view| view == self).unwrap_or_default()
    }

    /// Tells whether the `Season` changes the colors of a map of a given `MapShape` in this
    /// view, as a `bool`: a flat map has none.
    pub fn follows_seasons(self, shape: MapShape) -> bool {
        shape == MapShape::Planet && matches!(self, Self::Biomes | Self::Temperature)
    }

    /// Color of a `Region` in this view at a `Season`, as a `[f32; 3]`, with the
    /// `MapSettings` the map was generated from.
    pub fn color(self, region: &Region, season: Season, settings: &MapSettings) -> [f32; 3] {
        match self {
            Self::Biomes => match season {
                Season::Year => region.color,
                _ => region_color(region, season, settings.sea_level).into(),
            },
            Self::Elevation => elevation_color(region, settings.sea_level),
            Self::Plates => plate_color(region, settings.plate_count),
            Self::Temperature => temperature_color(region.temperature_at(season)),
        }
    }
}

/// How a map is drawn: what the user changes without generating it again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Look {
    /// What the colors of the map stand for.
    pub view: View,
    /// Whether a flat map is drawn in relief (3D) or from above (2D). A planet is always a
    /// globe.
    pub in_relief: bool,
    /// When a planet is seen: `Season::Year` wherever it changes nothing, see
    /// `View::follows_seasons`.
    pub season: Season,
}

impl Look {
    /// Returns the `Look` of a `View` over the year, in relief when `in_relief: bool`.
    pub fn new(view: View, in_relief: bool) -> Self {
        Self {
            view,
            in_relief,
            season: Season::Year,
        }
    }
}

/// From dark to light blue on the water, then from green to white on the land. The
/// `Region` tells which one it is, not its elevation: a cell whose corners are mostly
/// under the sea is water even with a mean elevation above it, and the coast is the
/// same as in the other views.
fn elevation_color(region: &Region, sea_level: f32) -> [f32; 3] {
    const ABYSS: [f32; 3] = [0., 0.05, 0.25];
    const SHORE: [f32; 3] = [0.45, 0.7, 0.95];
    const PLAIN: [f32; 3] = [0.25, 0.5, 0.2];
    const HILL: [f32; 3] = [0.75, 0.65, 0.35];
    const SUMMIT: [f32; 3] = [1., 1., 1.];

    let elevation = region.elevation;
    if region.water {
        // Avoids 0 / 0 when the sea level is the lowest elevation.
        return mix(ABYSS, SHORE, elevation / sea_level.max(f32::EPSILON));
    }
    // Avoids 0 / 0 when the sea level is the highest elevation.
    let height = (elevation - sea_level) / (1. - sea_level).max(f32::EPSILON);
    if height < 0.5 {
        mix(PLAIN, HILL, 2. * height)
    } else {
        mix(HILL, SUMMIT, 2. * height - 1.)
    }
}

/// Color of a `temperature: f32` in `TEMPERATURE_SCALE`, as a `[f32; 3]`: from violet to blue
/// under the freezing point, white on it, then from yellow to red, and to magenta over 1.
pub fn temperature_color(temperature: f32) -> [f32; 3] {
    const STOPS: [(f32, [f32; 3]); 8] = [
        (*TEMPERATURE_SCALE.start(), [0.16, 0.06, 0.36]),
        (0.35, [0.1, 0.25, 0.75]),
        (0.55, [0.35, 0.65, 0.95]),
        (FREEZING, [0.95, 0.97, 0.97]),
        (0.72, [1., 0.85, 0.4]),
        (0.82, [0.9, 0.4, 0.1]),
        (1., [0.45, 0., 0.05]),
        (*TEMPERATURE_SCALE.end(), [0.7, 0., 0.4]),
    ];
    let next = STOPS.partition_point(|&(stop, _)| stop < temperature);
    let next = next.clamp(1, STOPS.len() - 1);
    let [(low, cold), (high, hot)] = [STOPS[next - 1], STOPS[next]];
    mix(cold, hot, (temperature - low) / (high - low))
}

/// One hue per plate, evenly spread, light on its continents and dark in its oceans.
fn plate_color(region: &Region, plate_count: usize) -> [f32; 3] {
    /// Tells apart the plates whose hues are the closest.
    const ODD_SHADE: f32 = 0.07;

    let lightness = if region.continental { 0.65 } else { 0.25 };
    let lightness = lightness + ODD_SHADE * (region.plate % 2) as f32;
    [0., 1., 2.].map(|channel| {
        let angle = TAU * (region.plate as f32 / plate_count as f32 + channel / 3.);
        lightness + 0.24 * angle.sin()
    })
}

/// Color of a `BoundaryKind` in the view of the plates, as a `[f32; 3]`: more vivid
/// than any plate.
pub fn boundary_color(kind: BoundaryKind) -> [f32; 3] {
    match kind {
        BoundaryKind::Collision => [1., 0., 1.],
        BoundaryKind::Cordillera => [1., 0., 0.],
        BoundaryKind::Arc => [1., 0.5, 0.],
        BoundaryKind::Trench => [0., 0.2, 1.],
        BoundaryKind::Rift => [1., 1., 0.],
        BoundaryKind::Ridge => [0., 1., 1.],
        BoundaryKind::Transform => [1., 1., 1.],
    }
}

/// Name of a `Biome`, in a few words: the `&str` of the legend.
pub fn biome_label(biome: Biome) -> &'static str {
    match biome {
        Biome::Ocean => "Ocean",
        Biome::Lake => "Lake, river",
        Biome::Ice => "Ice",
        Biome::Beach => "Beach",
        Biome::Snow => "Snow",
        Biome::Tundra => "Tundra",
        Biome::Bare => "Bare rock",
        Biome::Scorched => "Scorched rock",
        Biome::Taiga => "Taiga",
        Biome::Shrubland => "Shrubland",
        Biome::TemperateDesert => "Temperate desert",
        Biome::TemperateRainForest => "Temperate rainforest",
        Biome::TemperateDeciduousForest => "Temperate forest",
        Biome::Grassland => "Grassland",
        Biome::TropicalRainForest => "Tropical rainforest",
        Biome::TropicalSeasonalForest => "Tropical forest",
        Biome::SubtropicalDesert => "Subtropical desert",
        Biome::Lava => "Lava",
    }
}

/// Name of a `Season`, in a few words: the `&str` of the interface.
pub fn season_label(season: Season) -> &'static str {
    match season {
        Season::Year => "Year",
        Season::NorthernSummer => "N. summer",
        Season::NorthernWinter => "N. winter",
    }
}

/// What a `BoundaryKind` stands for, in a few words: the `&str` of the legend.
pub fn boundary_label(kind: BoundaryKind) -> &'static str {
    match kind {
        BoundaryKind::Collision => "Collision: continents crash",
        BoundaryKind::Cordillera => "Cordillera: ocean sinks under it",
        BoundaryKind::Arc => "Island arc: ocean sinks under it",
        BoundaryKind::Trench => "Trench: sinks under the other plate",
        BoundaryKind::Rift => "Rift: continent splits",
        BoundaryKind::Ridge => "Ridge: ocean spreads",
        BoundaryKind::Transform => "Transform: plates slide",
    }
}

/// Color of an active or extinct volcano in the view of the plates, as a `[f32; 3]`.
pub fn volcano_color(active: bool) -> [f32; 3] {
    if active {
        Biome::Lava.color().into()
    } else {
        [0.12, 0.1, 0.1]
    }
}

/// What the mark of a volcano stands for: the `&str` of the legend.
pub fn volcano_label(active: bool) -> &'static str {
    if active {
        "Active volcano"
    } else {
        "Extinct volcano"
    }
}

/// Color between two others, `ratio: f32` going from 0 to 1.
fn mix(from: [f32; 3], to: [f32; 3], ratio: f32) -> [f32; 3] {
    let ratio = ratio.clamp(0., 1.);
    std::array::from_fn(|i| from[i] + (to[i] - from[i]) * ratio)
}

#[cfg(test)]
mod tests {
    use super::*;
    use math::glm::Vec2;
    use math::map::{new_map, ReliefSource};
    use math::plates::PLATE_COUNTS;
    use math::Boundary;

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
        let settings = MapSettings::default();
        assert_eq!(
            View::Biomes.color(&region, Season::Year, &settings),
            region.color
        );
    }

    #[test]
    fn the_elevation_view_shows_the_height_above_the_sea() {
        let color = |elevation, sea_level| {
            let region = Region {
                elevation,
                water: elevation < sea_level,
                ..Region::default()
            };
            let settings = MapSettings {
                sea_level,
                ..MapSettings::default()
            };
            View::Elevation.color(&region, Season::Year, &settings)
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
    fn the_elevation_view_has_the_coast_of_the_map() {
        let is_sea = |[r, _, b]: [f32; 3]| b > r + 0.1;
        // The mean elevation of a cell may be on the other side of the sea level.
        for (water, elevation) in [(true, 0.6), (false, 0.4), (true, 0.5), (false, 0.5)] {
            let region = Region {
                water,
                elevation,
                ..Region::default()
            };
            let color = View::Elevation.color(&region, Season::Year, &MapSettings::default());
            assert_eq!(is_sea(color), water, "{elevation}: {color:?}");
            assert!(color.iter().all(|c| (0.0..=1.0).contains(c)), "{color:?}");
        }

        for relief in [ReliefSource::Noise, ReliefSource::Tectonic] {
            let settings = MapSettings {
                relief,
                ..MapSettings::default()
            };
            let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
            let map = new_map(boundary, settings);
            let regions = map.graph().regions.iter().filter(|region| region.in_map);
            let mut across = 0;
            for region in regions {
                let color = View::Elevation.color(region, Season::Year, &settings);
                assert_eq!(is_sea(color), region.water, "{relief:?}: {region:?}");
                across += usize::from(region.water != (region.elevation < settings.sea_level));
            }
            assert!(across > 0, "{relief:?}: no cell across the sea level");
        }
    }

    #[test]
    fn the_planet_offers_its_climate_among_its_views() {
        let offered = |shape| View::offered(shape).collect::<Vec<_>>();
        let flat = [View::Biomes, View::Elevation, View::Plates];
        assert_eq!(offered(MapShape::Flat), flat);
        assert_eq!(offered(MapShape::Planet), View::ALL);
        assert_eq!(View::ALL[..3], flat);
        assert_eq!(View::ALL[3..], [View::Temperature]);
    }

    #[test]
    fn the_planet_offers_its_climate_from_cold_to_hot() {
        // From the coldest of the scale, at 10 %.
        let colors: Vec<_> = (10..=100)
            .map(|i| temperature_color(i as f32 / 100.))
            .collect();
        for (i, color) in colors.iter().enumerate() {
            assert!(color.iter().all(|c| (0.0..=1.0).contains(c)), "{color:?}");
            // A gradient: no step stands out, and no color comes back.
            if let Some(next) = colors.get(i + 1) {
                let gap = distance(*color, *next);
                assert!(gap > 0. && gap < 0.1, "{gap} at step {i}");
            }
            for (j, other) in colors.iter().enumerate().skip(i + 10) {
                assert!(distance(*color, *other) > 0.1, "step {i} looks like {j}");
            }
        }
        // Blue under the freezing point, red over it, and light in between.
        let [r, _, b] = temperature_color(FREEZING - 0.1);
        assert!(b > r + 0.1, "the ice is not blue");
        let [r, _, b] = temperature_color(FREEZING + 0.1);
        assert!(r > b + 0.1, "the heat is not red");
        for other in [*TEMPERATURE_SCALE.start(), 1.] {
            let gap = luminance(temperature_color(FREEZING)) - luminance(temperature_color(other));
            assert!(gap > 1., "the freezing point is lost: {gap}");
        }
        // The view reads the temperature of the cell, and nothing else.
        let region = Region {
            temperature: 0.7,
            elevation: 0.9,
            color: [0.1, 0.2, 0.3],
            ..Region::default()
        };
        assert_eq!(
            View::Temperature.color(&region, Season::Year, &MapSettings::default()),
            temperature_color(0.7)
        );
    }

    #[test]
    fn the_temperature_view_covers_every_climate() {
        let (coldest, hottest) = (*TEMPERATURE_SCALE.start(), *TEMPERATURE_SCALE.end());
        assert_eq!((coldest, hottest), (0.1, 1.2));
        // A gradient over the whole scale: no step stands out, and no color comes back.
        let steps = ((hottest - coldest) * 100.).round() as usize;
        let at = |step: usize| temperature_color(coldest + step as f32 / 100.);
        let colors: Vec<_> = (0..=steps).map(at).collect();
        for (i, color) in colors.iter().enumerate() {
            assert!(color.iter().all(|c| (0.0..=1.0).contains(c)), "{color:?}");
            if let Some(next) = colors.get(i + 1) {
                let gap = distance(*color, *next);
                assert!(gap > 0.01 && gap < 0.1, "{gap} at step {i}");
            }
            for (j, other) in colors.iter().enumerate().skip(i + 10) {
                assert!(distance(*color, *other) > 0.1, "step {i} looks like {j}");
            }
        }
        // The colors of the gradient, from the coldest climate.
        for (temperature, color) in [
            (coldest, [0.16, 0.06, 0.36]),
            (0.35, [0.1, 0.25, 0.75]),
            (0.55, [0.35, 0.65, 0.95]),
            (FREEZING, [0.95, 0.97, 0.97]),
            (0.72, [1., 0.85, 0.4]),
            (0.82, [0.9, 0.4, 0.1]),
            (1., [0.45, 0., 0.05]),
        ] {
            let gap = distance(temperature_color(temperature), color);
            assert!(gap < 1e-5, "{gap} at {temperature}");
        }
    }

    #[test]
    fn the_temperature_view_follows_the_season() {
        let region = Region {
            temperature: 0.7,
            seasonal_gap: 0.1,
            color: [0.1, 0.2, 0.3],
            ..Region::default()
        };
        let settings = MapSettings::default();
        for (season, temperature) in [
            (Season::Year, 0.7),
            (Season::NorthernSummer, 0.8),
            (Season::NorthernWinter, 0.6),
        ] {
            let color = View::Temperature.color(&region, season, &settings);
            let gap = distance(color, temperature_color(temperature));
            assert!(gap < 1e-5, "{season:?}: {color:?}");
            for view in [View::Elevation, View::Plates] {
                let [at_season, over_the_year] =
                    [season, Season::Year].map(|season| view.color(&region, season, &settings));
                assert_eq!(at_season, over_the_year, "{view:?}, {season:?}");
            }
        }
        for (view, follows) in [
            (View::Biomes, true),
            (View::Elevation, false),
            (View::Plates, false),
            (View::Temperature, true),
        ] {
            assert_eq!(view.follows_seasons(MapShape::Planet), follows, "{view:?}");
        }
        for view in View::ALL {
            assert!(!view.follows_seasons(MapShape::Flat), "{view:?}");
        }

        // Beyond the scale, the color of its end.
        for (beyond, end) in [
            (1.6, *TEMPERATURE_SCALE.end()),
            (-0.1, *TEMPERATURE_SCALE.start()),
        ] {
            let region = Region {
                temperature: (beyond + end) / 2.,
                seasonal_gap: (beyond - end) / 2.,
                ..Region::default()
            };
            let color = View::Temperature.color(&region, Season::NorthernSummer, &settings);
            assert_eq!(color, temperature_color(end), "{beyond}");
        }
    }

    #[test]
    fn the_biomes_view_follows_the_season() {
        let settings = MapSettings::default();
        let colors = |region: Region| {
            Season::ALL.map(|season| View::Biomes.color(&region, season, &settings))
        };
        // An ocean half as deep as it can be, open then frozen over the year.
        let open = [48., 64., 127.].map(|channel| channel / 255. / 2.);
        let ice: [f32; 3] = Biome::Ice.color().into();
        let ocean = |temperature, biome, color| Region {
            in_map: true,
            water: true,
            ocean: true,
            elevation: settings.sea_level / 2.,
            temperature,
            seasonal_gap: 0.1,
            biome,
            color,
            ..Region::default()
        };
        let [mild, cold] = [
            ocean(FREEZING + 0.05, Biome::Ocean, open),
            ocean(FREEZING - 0.05, Biome::Ice, ice),
        ];
        for (region, expected) in [(mild, [open, open, ice]), (cold, [ice, open, ice])] {
            for (actual, expected) in colors(region).into_iter().zip(expected) {
                assert!(
                    distance(actual, expected) < 1e-3,
                    "{actual:?}, {expected:?}"
                );
            }
        }
    }

    #[test]
    fn the_plates_view_tells_the_plates_and_their_crust_apart() {
        // Fewer plates leave more room between their colors.
        for (count, gap) in [(4, 0.25), (12, 0.18), (*PLATE_COUNTS.end(), 0.1)] {
            let settings = MapSettings {
                plate_count: count,
                ..MapSettings::default()
            };
            let color = |plate, continental| {
                let region = Region {
                    plate,
                    continental,
                    ..Region::default()
                };
                View::Plates.color(&region, Season::Year, &settings)
            };
            for a in 0..count {
                for b in 0..count {
                    let (land, sea) = (color(a, true), color(b, false));
                    assert!(land.iter().chain(&sea).all(|c| (0.0..=1.0).contains(c)));
                    assert!(luminance(land) > luminance(sea) + 0.6, "{a}, {b}");
                    if a != b {
                        let (lands, seas) = (color(b, true), color(a, false));
                        let case = format!("{a} and {b} of {count}");
                        assert!(distance(land, lands) > gap, "land of {case}");
                        assert!(distance(seas, sea) > gap, "sea of {case}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_boundaries_stand_out_from_each_other_and_from_the_plates() {
        let color = boundary_color;
        for (i, a) in BoundaryKind::ALL.into_iter().enumerate() {
            assert!(color(a).iter().all(|c| (0.0..=1.0).contains(c)), "{a:?}");
            // The line between both sides is black.
            assert!(distance(color(a), [0.; 3]) > 0.45, "{a:?}");
            for b in &BoundaryKind::ALL[..i] {
                let gap = distance(color(a), color(*b));
                assert!(gap > 0.45, "{a:?} and {b:?}: {gap}");
                assert_ne!(boundary_label(a), boundary_label(*b));
            }
            // A kind only runs over the crust it changes, except the slides.
            let crusts: &[bool] = match a {
                BoundaryKind::Transform => &[true, false],
                BoundaryKind::Collision | BoundaryKind::Cordillera | BoundaryKind::Rift => &[true],
                BoundaryKind::Trench | BoundaryKind::Arc | BoundaryKind::Ridge => &[false],
            };
            let settings = MapSettings::default();
            for plate in 0..settings.plate_count {
                for &continental in crusts {
                    let region = Region {
                        plate,
                        continental,
                        ..Region::default()
                    };
                    let gap = distance(
                        color(a),
                        View::Plates.color(&region, Season::Year, &settings),
                    );
                    assert!(gap > 0.25, "{a:?} on plate {plate}, {continental}: {gap}");
                }
            }
        }
    }
}
