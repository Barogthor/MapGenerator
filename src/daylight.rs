//! Day and night over a planet: where its star is, then the shader of the ground and of the rivers
//! darkens the side away from it, see `season.fs.glsl`. Only the view of the biomes has a night.

use glium::uniforms::UniformValue;
use math::climate::sun_of;
use math::glm::{vec3, Vec3};
use std::f32::consts::{PI, TAU};

use crate::camera::PlanetCamera;
use crate::UniformStorage;

/// Star of a planet: always beside what the camera looks at, which stays in the day, at a latitude that only the date and the
/// tilt decide.
#[derive(Clone, Copy, Debug)]
pub struct Star {
    /// Longitude the star is over, in radians.
    longitude: f32,
}

impl Star {
    /// How far to the left of the middle of an upright view of the equator the star is, in radians: on
    /// the side the relief is lit from, and far enough for the edge of the night to be in sight.
    const ASIDE: f32 = 62. * PI / 180.;
    /// Fastest move, in radians per second: where the camera goes over a pole turned on its side, the
    /// longitude beside it jumps, but not the star.
    const SPEED: f32 = 3.;

    /// The `Star` beside a `camera: &PlanetCamera`. The more the view is turned on its side, the closer to
    /// the middle the star is: to its east or its west only, never on the other side of a pole, where
    /// it would leave the middle in the night.
    pub fn beside(camera: &PlanetCamera) -> Self {
        let [middle, top] = camera.gaze();
        let aside = f32::atan2(
            top.z * Self::ASIDE.tan(),
            middle.x.powi(2) + middle.y.powi(2),
        );
        Self {
            longitude: middle.y.atan2(middle.x) - aside,
        }
    }

    /// Brings the star back beside a `camera: &PlanetCamera`, in a time of `seconds: f32`. Returns
    /// whether it still has some way to go, as a `bool`.
    pub fn follow(&mut self, camera: &PlanetCamera, seconds: f32) -> bool {
        let asked = Self::beside(camera).longitude;
        // The shortest way around.
        let way = (asked - self.longitude + PI).rem_euclid(TAU) - PI;
        let most = Self::SPEED * seconds;
        self.longitude += way.clamp(-most, most);
        way.abs() > most
    }

    /// Returns the direction of the star from the center of a planet with a `tilt: f32` in degrees,
    /// at a `date: f32` of the year (see `math::climate::sun_of`), as a `Vec3` of length 1.
    pub fn direction(&self, date: f32, tilt: f32) -> Vec3 {
        let latitude = tilt.to_radians() * sun_of(date)[0];
        let (height, radius) = latitude.sin_cos();
        let (sin, cos) = self.longitude.sin_cos();
        vec3(radius * cos, radius * sin, height)
    }
}

/// Adds to the `uniforms: &mut UniformStorage` the direction of the star, as an `Option<Vec3>`: without
/// any, the day is everywhere. To call before every draw: a shader keeps the last ones it was given.
pub fn add_daylight(star: Option<Vec3>, uniforms: &mut UniformStorage) {
    uniforms.add("night_falls", UniformValue::Bool(star.is_some()));
    if let Some(star) = star {
        uniforms.add("star", UniformValue::Vec3(star.into()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use math::glm::{vec2, Vec2};
    use std::f32::consts::FRAC_1_SQRT_2;

    // The sizes below are those of the design: 62 degrees aside, 3 radians per second.

    /// Time of a frame, in seconds.
    const FRAME: f32 = 1. / 60.;

    /// Angle between two directions of length 1, in degrees.
    fn angle(a: Vec3, b: Vec3) -> f32 {
        a.cross(&b).norm().atan2(a.dot(&b)).to_degrees()
    }

    #[test]
    fn the_star_goes_up_and_down_by_the_tilt() {
        let camera = PlanetCamera::default();
        let star = Star::beside(&camera);
        for tilt in [0., 23., 60., 90.] {
            // From one tropic to the other, through the equator at the equinoxes, and halfway in
            // between, as the cosine of an eighth of a turn.
            for (date, share) in [
                (0., -1.),
                (0.125, -FRAC_1_SQRT_2),
                (0.25, 0.),
                (0.5, 1.),
                (0.625, FRAC_1_SQRT_2),
                (0.75, 0.),
                (1., -1.),
            ] {
                let place = star.direction(date, tilt);
                let case = format!("tilt {tilt}, {date}: {place:?}");
                assert!((place.norm() - 1.).abs() < 1e-5, "{case}");
                let latitude = f32::atan2(place.z, place.x.hypot(place.y)).to_degrees();
                assert!((latitude - tilt * share).abs() < 0.01, "{case}: {latitude}");
                // At the left of the starting view, in front of it, and never on the other side of
                // the pole it goes over.
                if latitude.abs() < 89. {
                    let level = vec3(place.x, place.y, 0.).normalize();
                    let aside = vec3(-0.882_948, -0.469_472, 0.);
                    assert!(angle(level, aside) < 0.01, "{case}");
                }
            }
        }
    }

    #[test]
    fn the_star_keeps_beside_the_camera() {
        // All around the planet to the east then to the west, as fast as a user drags it, and across
        // the date line: never late.
        let mut camera = PlanetCamera::default();
        let mut star = Star::beside(&camera);
        for drag in [0.04, -0.04] {
            for frame in 0..400 {
                camera.turn(vec2(drag, 0.));
                assert!(!star.follow(&camera, FRAME), "late at the frame {frame}");
                let apart = angle(star.direction(0.25, 23.), camera.gaze()[0]);
                assert!((apart - 62.).abs() < 0.1, "{apart} at the frame {frame}");
            }
        }
        // Nothing moves any more: no frame is asked for.
        assert!(!star.follow(&camera, 0.));

        // Thrown a radian away, the star needs a third of a second, and asks for its frames.
        camera.turn(vec2(1., 0.));
        let frames = (0..).take_while(|_| star.follow(&camera, FRAME)).count();
        assert!((19..=20).contains(&frames), "{frames} frames late");
        assert!((angle(star.direction(0.25, 23.), camera.gaze()[0]) - 62.).abs() < 0.1);
    }

    #[test]
    fn what_the_camera_looks_at_stays_in_the_day() {
        // At the equinox, from everywhere and whichever way is up: a drag up to a latitude, another
        // one which turns the view on its side there, then a last one to anywhere.
        let (mut turned, mut nearest) = (0, 180f32);
        for (i, j, k) in (0..1000).map(|i| (i % 10, i / 10 % 10, i / 100)) {
            let mut camera = PlanetCamera::default();
            let to = |step: i32| 0.3 * step as f32 - 1.35;
            for drag in [vec2(0., to(i)), vec2(to(j), 0.), vec2(to(k), to(i))] {
                camera.turn(drag);
            }
            let [middle, top] = camera.gaze();
            let star = Star::beside(&camera).direction(0.25, 23.);
            let apart = angle(star, middle);
            assert!(
                apart < 90.1,
                "{middle:?}, {top:?}: {apart} degrees from the star"
            );
            // Never on the right, even upside down.
            let left = middle.cross(&top);
            let level = vec3(-middle.y, middle.x, 0.);
            let (star_side, left_side) = (star.dot(&level), left.dot(&level));
            assert!(
                star_side * left_side > -1e-5,
                "{middle:?}, {top:?}: {star:?}"
            );
            turned += i32::from(top.z.abs() < 0.5 * level.norm());
            nearest = nearest.min(apart);
        }
        // Many of these views are on their side, where the star may come right over the middle.
        assert!(turned > 200 && nearest < 20., "{turned} views, {nearest}");
    }

    #[test]
    fn the_star_never_jumps() {
        /// How far the star goes in a frame at most, in degrees.
        const FARTHEST: f32 = 3. * 180. / PI * FRAME + 0.01;

        // The ways around the planet, from the starting view: the drags that lead there, then the one
        // that goes on. Over both poles, the view upright then turned on its side, or beside them.
        let quarter = PI / 2.;
        let upright: &[Vec2] = &[];
        let on_its_side = &[vec2(0., quarter), vec2(quarter, 0.)];
        let leaning = &[vec2(0., 0.8)];
        for (way, drags, step, jumps) in [
            ("upright", upright, vec2(0., 0.02), false),
            ("on its side", on_its_side, vec2(0.02, 0.), true),
            ("on its side, back", on_its_side, vec2(-0.02, 0.), true),
            ("leaning", leaning, vec2(0.02, 0.), false),
        ] {
            let mut camera = PlanetCamera::default();
            drags.iter().for_each(|drag| camera.turn(*drag));
            let mut star = Star::beside(&camera);
            let (mut farthest, mut asked) = (0f32, 0f32);
            for _ in 0..320 {
                let (place, beside) = (star, Star::beside(&camera));
                camera.turn(step);
                star.follow(&camera, FRAME);
                let gone =
                    |from: Star, to: Star| angle(from.direction(0.25, 0.), to.direction(0.25, 0.));
                farthest = farthest.max(gone(place, star));
                asked = asked.max(gone(beside, Star::beside(&camera)));
            }
            println!("{way}: {farthest} degrees in a frame, {asked} without any limit");
            assert!(farthest < FARTHEST, "{way}: {farthest} degrees in a frame");
            // Where the view is on its side, there is a jump to avoid, and none elsewhere.
            let expected = if jumps { 170. ..=180.1 } else { 0. ..=5. };
            assert!(expected.contains(&asked), "{way}: {asked}");

            // Once the camera stops, the star comes back beside it within half a turn at its speed.
            let frames = (0..).take_while(|_| star.follow(&camera, FRAME)).count();
            assert!(frames <= 64, "{way}: {frames} frames late");
            let left = angle(
                star.direction(0.25, 0.),
                Star::beside(&camera).direction(0.25, 0.),
            );
            assert!(left < 0.01, "{way}: {left} degrees aside");
        }
    }
}
