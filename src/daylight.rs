//! Day and night over a planet: which side its star lights, and how dark the other one is. Only the
//! colors of the view of the biomes follow them, see `season.fs`.

use glium::uniforms::UniformValue;
use math::climate::sun_of;
use math::glm::{vec3, Vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

use crate::UniformStorage;

/// How far to the left of the middle of the view the star is, in radians: on the side the relief is
/// lit from, and far enough for the edge of the night to be in sight.
pub const ASIDE: f32 = 62. * PI / 180.;

/// Longitude of a star which does not follow the camera, in radians: aside of the starting view.
const FIXED: f32 = -FRAC_PI_2 - ASIDE;

/// Which way the star goes around the planet, at a latitude that only the date and the tilt decide.
/// Trial: only one of them is to stay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SunPath {
    /// Always over the same longitude.
    Fixed,
    /// Aside of what the camera looks at.
    #[default]
    Follows,
    /// Once around the planet in a year, to the west.
    Turns,
}

/// How dark the night is. Trial: only one of them is to stay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Night {
    Dark,
    #[default]
    Light,
}

impl Night {
    /// What multiplies the red, the green and the blue of the day, as a `[f32; 3]`: the night is
    /// a little blue.
    pub fn color(self) -> [f32; 3] {
        match self {
            Self::Dark => [0.20, 0.24, 0.34],
            Self::Light => [0.38, 0.43, 0.56],
        }
    }
}

/// Longitude of the star that follows the camera.
#[derive(Clone, Copy, Debug, Default)]
pub struct FollowingSun(Option<f32>);

impl FollowingSun {
    /// Fastest move, in radians per second: where the camera goes over a pole turned on its side, the
    /// longitude it asks for jumps, but not the star.
    const SPEED: f32 = 3.;

    /// Brings the star over the longitude of a direction `aside: Vec3` of the view, see
    /// `PlanetCamera::aside`, in a time of `seconds: f32`. Returns whether it still has some way
    /// to go, as a `bool`.
    pub fn follow(&mut self, aside: Vec3, seconds: f32) -> bool {
        let asked = aside.y.atan2(aside.x);
        let from = self.0.unwrap_or(asked);
        let way = (asked - from + PI).rem_euclid(TAU) - PI;
        let most = Self::SPEED * seconds;
        self.0 = Some(from + way.clamp(-most, most));
        way.abs() > most
    }
}

/// Which side of a planet is lit, and how dark the other one is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Daylight {
    /// Direction from the center of the planet to its star, of length 1.
    pub star: Vec3,
    pub night: Night,
}

impl Daylight {
    /// The `Daylight` at a `date: f32` of the year, see `math::climate::sun_of`, on a planet with
    /// a `tilt: f32` in degrees.
    pub fn new(
        (path, following): (SunPath, FollowingSun),
        night: Night,
        date: f32,
        tilt: f32,
    ) -> Self {
        let longitude = match path {
            SunPath::Fixed => FIXED,
            SunPath::Follows => following.0.unwrap_or(FIXED),
            SunPath::Turns => FIXED - TAU * date,
        };
        let latitude = tilt.to_radians() * sun_of(date)[0];
        let star = vec3(
            latitude.cos() * longitude.cos(),
            latitude.cos() * longitude.sin(),
            latitude.sin(),
        );
        Self { star, night }
    }

    /// Adds to the `uniforms: &mut UniformStorage` what the shaders need: without any `Daylight`,
    /// the day is everywhere.
    pub fn add_to(daylight: Option<Self>, uniforms: &mut UniformStorage) {
        uniforms.add("night_falls", UniformValue::Bool(daylight.is_some()));
        if let Some(Self { star, night }) = daylight {
            uniforms.add("star", UniformValue::Vec3(star.into()));
            uniforms.add("night", UniformValue::Vec3(night.color()));
        }
    }
}
