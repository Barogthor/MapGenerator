//! Cameras over the map, flat or in relief: framing, zoom and movements, independent
//! of any window.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use egui::Rect;
use math::glm::{rotate_vec3, vec3, Vec2, Vec3};
use math::sphere::PLANET_RADIUS;
use math::{Boundary, CameraSystem, Ortho, Perspective, RawMat4, Transform, TransformBuilder};

use crate::relief::MAX_HEIGHT;

/// Scale from the units of the map to those of the camera.
const MAP_SCALE: f32 = 0.5;

/// Empty border left around the map, relative to its size: the cells of the edge
/// slightly stick out of the frame.
const FRAME_MARGIN: f32 = 0.05;

/// Half the height of the view, in camera units, at the closest and farthest zoom.
const ZOOM_RANGE: (f32, f32) = (7., 48.);

/// Orthographic camera looking at the map from above.
pub struct MapCamera {
    system: CameraSystem,
    /// Its `top` is half the height of the view; its sides follow from `aspect`.
    projection: Ortho,
    /// Width of the screen over its height: a unit is as long in both directions.
    aspect: f32,
    /// Middle of the area left free for the map, from -1 to 1 across the screen.
    focus: Vec2,
    /// Half the side of the map, in camera units: the middle of the free area stays
    /// over it.
    half_map: f32,
    /// `true` once the user has zoomed or moved: the framing is now theirs.
    moved: bool,
}

impl Default for MapCamera {
    fn default() -> Self {
        Self {
            system: CameraSystem::default(),
            projection: Ortho::default(),
            aspect: 1.,
            focus: Vec2::zeros(),
            half_map: 0.,
            moved: false,
        }
    }
}

impl MapCamera {
    /// Shows the whole `Boundary`, centered on the origin, in the `free: Rect` area
    /// of the `screen: Rect`, until the user zooms or moves. To call at each frame:
    /// the window and the panels may change.
    pub fn follow(&mut self, map: &Boundary, free: Rect, screen: Rect) {
        if !free.is_positive() {
            return;
        }
        let focus = 2. * (free.center() - screen.center()) / screen.size();
        self.focus = Vec2::new(focus.x, -focus.y);
        self.aspect = screen.aspect_ratio();
        self.half_map = MAP_SCALE * map.top_right().amax();
        if self.moved {
            self.settle();
            return;
        }
        let half_map = self.half_map * (1. + FRAME_MARGIN);
        // The map is square: the tightest side of the free area decides.
        let free_share = free.size() / screen.size();
        self.zoom_to(half_map / free_share.y.min(free_share.x * self.aspect));
        let centered = self.centered();
        self.system.pos.x = centered.x;
        self.system.pos.y = centered.y;
    }

    /// Returns the length on the screen of a map unit, as a `f32` in the unit of the
    /// `screen_height: f32`.
    pub fn pixels_per_unit(&self, screen_height: f32) -> f32 {
        MAP_SCALE * screen_height / (2. * self.projection.top)
    }

    /// Where the camera stands when the middle of the free area shows the center of
    /// the map, as a `Vec2`.
    fn centered(&self) -> Vec2 {
        let half_height = self.projection.top;
        -Vec2::new(
            self.focus.x * half_height * self.aspect,
            self.focus.y * half_height,
        )
    }

    /// Widens the view by `step: f32` on each side, or narrows it when negative,
    /// within `ZOOM_RANGE`. The middle of the free area does not move.
    pub fn zoom(&mut self, step: f32) {
        self.moved = true;
        self.zoom_to(self.projection.top + step);
    }

    fn zoom_to(&mut self, half_view: f32) {
        let step = half_view.clamp(ZOOM_RANGE.0, ZOOM_RANGE.1) - self.projection.top;
        let before = self.centered();
        self.projection.zoom(step);
        let offset = self.centered() - before;
        self.system.pos += vec3(offset.x, offset.y, 0.);
    }

    /// Moves the camera by `offset: Vec2`, as long as the map stays in sight.
    pub fn pan(&mut self, offset: Vec2) {
        self.moved = true;
        self.system.pos += vec3(offset.x, offset.y, 0.);
        self.settle();
    }

    /// Brings the camera back over the map: the middle of the free area never leaves it.
    fn settle(&mut self) {
        let centered = self.centered();
        let bound = self.half_map;
        let pos = &mut self.system.pos;
        pos.x = centered.x + (pos.x - centered.x).clamp(-bound, bound);
        pos.y = centered.y + (pos.y - centered.y).clamp(-bound, bound);
    }

    /// Returns the `Transform` from the map to the world.
    pub fn model(&self) -> Transform {
        TransformBuilder::new()
            .scale(MAP_SCALE, MAP_SCALE, MAP_SCALE)
            .build()
    }

    /// Returns the view and projection matrix, as a `RawMat4`.
    pub fn view_projection(&self) -> RawMat4 {
        let half_width = self.projection.top * self.aspect;
        let projection = Ortho {
            left: -half_width,
            right: half_width,
            ..self.projection
        };
        (projection.get() * self.system.view()).into()
    }
}

/// Perspective camera turning around a point of the map in relief, in map units.
pub struct OrbitCamera {
    /// Point it turns around, at the sea level.
    target: Vec2,
    /// Angle of the horizontal gaze, in radians clockwise from the north.
    heading: f32,
    /// Angle of the gaze under the horizon, in radians.
    pitch: f32,
    /// From the target to the eye.
    distance: f32,
    /// Distance the whole map is seen from, on the starting view.
    whole: f32,
    /// Half the side of the map: the target stays over it.
    half_map: f32,
    projection: Perspective,
    /// Middle of the area left free for the map, from -1 to 1 across the screen.
    focus: Vec2,
    /// `true` once the user has made a gesture: the framing is now theirs.
    moved: bool,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec2::zeros(),
            heading: 0.,
            pitch: Self::START_PITCH,
            distance: Self::CLOSEST,
            whole: Self::CLOSEST,
            half_map: 0.,
            projection: Perspective {
                near: 0.4,
                ..Perspective::default()
            },
            focus: Vec2::zeros(),
            moved: false,
        }
    }
}

impl OrbitCamera {
    const START_PITCH: f32 = 35. * PI / 180.;
    /// Lowest gaze under the horizon, reached only from far enough: see `settle`.
    const LOWEST_PITCH: f32 = 8. * PI / 180.;
    const CLOSEST: f32 = 8.;
    /// Farthest distance, relative to that the whole map is seen from.
    const FARTHEST: f32 = 1.5;
    /// Lowest height of the eye: over the highest summit.
    const LOWEST_EYE: f32 = MAX_HEIGHT + 0.5;

    /// Shows the whole relief of a map, whose `Boundary` is centered on the origin, in
    /// the `free: Rect` area of the `screen: Rect`, until the user makes a gesture. To
    /// call at each frame: the window and the panels may change.
    pub fn follow(&mut self, map: &Boundary, free: Rect, screen: Rect) {
        if !free.is_positive() {
            return;
        }
        let focus = 2. * (free.center() - screen.center()) / screen.size();
        self.focus = Vec2::new(focus.x, -focus.y);
        self.projection.aspect = screen.aspect_ratio();
        self.half_map = map.top_right().amax();
        let free_share = free.size() / screen.size();
        self.whole = self.distance_to_whole(Vec2::new(free_share.x, free_share.y));
        if !self.moved {
            self.distance = self.whole;
        }
        self.settle();
    }

    /// Distance from which the box around the relief fits in a share of the screen, on
    /// the starting view.
    fn distance_to_whole(&self, free_share: Vec2) -> f32 {
        let half = self.half_map * (1. + FRAME_MARGIN);
        let (sin, cos) = Self::START_PITCH.sin_cos();
        let slope = (self.projection.fov / 2.).tan() * free_share;
        let mut distance = 0f32;
        for y in [-half, half] {
            for z in [0., MAX_HEIGHT] {
                // Offsets of a corner of the box from the target, across and along the gaze.
                let (up, ahead) = (y * sin + z * cos, y * cos - z * sin);
                let across = (half / (slope.x * self.projection.aspect)).max(up.abs() / slope.y);
                distance = distance.max(across - ahead);
            }
        }
        distance
    }

    /// Brings the camera back within its bounds, and over the relief.
    fn settle(&mut self) {
        let farthest = (Self::FARTHEST * self.whole).max(Self::CLOSEST);
        self.distance = self.distance.clamp(Self::CLOSEST, farthest);
        let lowest = (Self::LOWEST_EYE / self.distance).asin();
        let lowest = lowest.max(Self::LOWEST_PITCH);
        self.pitch = self.pitch.clamp(lowest, FRAC_PI_2);
        let bound = self.half_map;
        self.target = self.target.map(|x| x.clamp(-bound, bound));
    }

    /// Returns the length on the screen of a map unit lying across the gaze at the target,
    /// as a `f32` in the unit of the `screen_height: f32`.
    pub fn pixels_per_unit(&self, screen_height: f32) -> f32 {
        screen_height / (2. * self.distance * (self.projection.fov / 2.).tan())
    }

    /// Returns the angle of the horizontal gaze, as a `f32` in radians clockwise from the
    /// north.
    pub fn heading(&self) -> f32 {
        self.heading
    }

    /// Turns around the target by `offset: Vec2` in radians: to the right the near side of
    /// the map goes right, and down the map is seen from higher.
    pub fn turn(&mut self, offset: Vec2) {
        self.moved = true;
        self.heading = (self.heading + offset.x).rem_euclid(TAU);
        self.pitch += offset.y;
        self.settle();
    }

    /// Goes closer to the target when `step: f32` is positive, farther when negative: at
    /// each unit, about 2.7 times closer.
    pub fn approach(&mut self, step: f32) {
        self.moved = true;
        self.distance *= (-step).exp();
        self.settle();
    }

    /// Moves over the map by `offset: Vec2`, to the right and forward as seen by the user.
    /// The farther the camera, the longer the move: 1 is about the height of the view.
    pub fn walk(&mut self, offset: Vec2) {
        self.moved = true;
        let ahead = self.ahead();
        let right = Vec2::new(ahead.y, -ahead.x);
        self.target += (right * offset.x + ahead * offset.y) * self.distance;
        self.settle();
    }

    /// Direction of the gaze over the map.
    fn ahead(&self) -> Vec2 {
        Vec2::new(self.heading.sin(), self.heading.cos())
    }

    fn system(&self) -> CameraSystem {
        let ahead = self.ahead();
        let (sin, cos) = self.pitch.sin_cos();
        let front = vec3(ahead.x * cos, ahead.y * cos, -sin);
        CameraSystem {
            pos: vec3(self.target.x, self.target.y, 0.) - self.distance * front,
            front,
            // Even straight down, the gaze has a direction over the map.
            up: vec3(ahead.x * sin, ahead.y * sin, cos),
        }
    }

    /// Returns the view and projection matrix, as a `RawMat4`.
    pub fn view_projection(&self) -> RawMat4 {
        // Slides the image to the free area, without changing the perspective.
        let mut slide = Transform::new();
        slide.translate(self.focus.x, self.focus.y, 0.);
        let projection = Perspective {
            // Every point of the map, wherever the target is.
            far: self.distance + 4. * self.half_map,
            ..self.projection
        };
        (slide.get() * projection.get() * self.system().view()).into()
    }
}

/// Perspective camera turning around a planet, always looking at its center: any point
/// comes in front of it, the poles as well.
pub struct PlanetCamera {
    /// Direction from the center of the planet to the eye, of length 1.
    towards_eye: Vec3,
    /// Top of the view, of length 1, across the gaze.
    up: Vec3,
    /// From the center of the planet to the eye.
    distance: f32,
    /// Distance the whole planet is seen from.
    whole: f32,
    projection: Perspective,
    /// Middle of the area left free for the planet, from -1 to 1 across the screen.
    focus: Vec2,
    /// `true` once the user has made a gesture: the framing is now theirs.
    moved: bool,
}

impl Default for PlanetCamera {
    /// Over the equator, the north up.
    fn default() -> Self {
        Self {
            towards_eye: vec3(0., -1., 0.),
            up: vec3(0., 0., 1.),
            distance: Self::CLOSEST,
            whole: Self::CLOSEST,
            projection: Perspective {
                near: 0.2,
                ..Perspective::default()
            },
            focus: Vec2::zeros(),
            moved: false,
        }
    }
}

impl PlanetCamera {
    /// Radius of a planet whose relief would be the highest everywhere.
    const HIGHEST: f32 = PLANET_RADIUS + MAX_HEIGHT;
    /// Closest distance to the center: over the highest summit.
    const CLOSEST: f32 = Self::HIGHEST + 0.5;
    /// Farthest distance, relative to that the whole planet is seen from.
    const FARTHEST: f32 = 1.5;

    /// Shows the whole planet in the `free: Rect` area of the `screen: Rect`, until the
    /// user makes a gesture. To call at each frame: the window and the panels may change.
    pub fn follow(&mut self, free: Rect, screen: Rect) {
        if !free.is_positive() {
            return;
        }
        let focus = 2. * (free.center() - screen.center()) / screen.size();
        self.focus = Vec2::new(focus.x, -focus.y);
        self.projection.aspect = screen.aspect_ratio();
        // The planet is round: the tightest side of the free area decides.
        let free_share = free.size() / screen.size();
        let tightest = free_share.y.min(free_share.x * self.projection.aspect);
        let slope = (self.projection.fov / 2.).tan() * tightest;
        // Sine of the angle the planet is seen under, from its center to its rim.
        let rim = slope / (1. + slope * slope).sqrt();
        self.whole = Self::HIGHEST * (1. + FRAME_MARGIN) / rim;
        if !self.moved {
            self.distance = self.whole;
        }
        self.settle();
    }

    /// Brings the camera back within its bounds: over the relief, the planet in sight.
    fn settle(&mut self) {
        let farthest = (Self::FARTHEST * self.whole).max(Self::CLOSEST);
        self.distance = self.distance.clamp(Self::CLOSEST, farthest);
    }

    /// Height of the eye over the sea.
    fn height(&self) -> f32 {
        self.distance - PLANET_RADIUS
    }

    /// Returns the length on the screen of a map unit of the sea right under the camera,
    /// as a `f32` in the unit of the `screen_height: f32`.
    pub fn pixels_per_unit(&self, screen_height: f32) -> f32 {
        screen_height / (2. * self.height() * (self.projection.fov / 2.).tan())
    }

    /// Turns the planet by `offset: Vec2`, as dragging it does: its surface in front of the
    /// camera goes to the right, and down the screen. In radians when the whole planet is
    /// in sight, and less from closer: the surface follows the mouse as fast at any distance.
    pub fn turn(&mut self, offset: Vec2) {
        self.moved = true;
        let whole = (self.whole - PLANET_RADIUS).max(f32::EPSILON);
        let offset = offset * (self.height() / whole).min(1.);
        let right = self.up.cross(&self.towards_eye);
        // The eye goes the other way: to the left, and up.
        let turn = -(self.up * offset.x + right * offset.y);
        let Some(axis) = turn.try_normalize(f32::EPSILON) else {
            return;
        };
        let towards_eye = rotate_vec3(&self.towards_eye, turn.norm(), &axis).normalize();
        let up = rotate_vec3(&self.up, turn.norm(), &axis);
        // Keeps the top of the view across the gaze, turn after turn.
        self.up = (up - towards_eye * up.dot(&towards_eye)).normalize();
        self.towards_eye = towards_eye;
    }

    /// Goes closer to the surface when `step: f32` is positive, farther when negative: at
    /// each unit, about 2.7 times closer to the sea. Never under the highest summit.
    pub fn approach(&mut self, step: f32) {
        self.moved = true;
        self.distance = PLANET_RADIUS + self.height() * (-step).exp();
        self.settle();
    }

    fn system(&self) -> CameraSystem {
        CameraSystem {
            pos: self.towards_eye * self.distance,
            front: -self.towards_eye,
            up: self.up,
        }
    }

    /// Returns the direction, from the center of the planet, of what is `angle: f32` radians to the
    /// left of the middle of the view, as a `Vec3` of length 1.
    pub fn aside(&self, angle: f32) -> Vec3 {
        let left = self.towards_eye.cross(&self.up);
        self.towards_eye * angle.cos() + left * angle.sin()
    }

    /// Returns the view and projection matrix, as a `RawMat4`.
    pub fn view_projection(&self) -> RawMat4 {
        // Slides the image to the free area, without changing the perspective.
        let mut slide = Transform::new();
        slide.translate(self.focus.x, self.focus.y, 0.);
        let projection = Perspective {
            // Every point of the planet, the far side as well.
            far: self.distance + Self::HIGHEST + 1.,
            ..self.projection
        };
        (slide.get() * projection.get() * self.system().view()).into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edges::EdgeLines;
    use crate::globe::tests::PLANETS;
    use crate::mesh::{region_outlines, region_triangles, MapMesh};
    use crate::relief::relief_mesh;
    use crate::view::{Look, View};
    use crate::{outlines_fit, show_window, State};
    use egui::{pos2, vec2, Context, RawInput};
    use math::glm::{vec4, Mat4};
    use math::map::{new_map, Map, MapSettings, ReliefSource, TESTED_SIZES};

    /// Windows in points: the default one, a smaller one, and the default one
    /// on a screen scaled to 150 %.
    const WINDOWS: [(f32, f32); 3] = [(1920., 1080.), (1280., 720.), (1280., 680.)];

    fn map(size: u32) -> Map {
        let settings = MapSettings {
            size,
            ..MapSettings::default()
        };
        new_map(
            Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.),
            settings,
        )
    }

    /// Runs the real interface: area it leaves free, and whole screen.
    fn areas((width, height): (f32, f32)) -> (Rect, Rect) {
        let screen = Rect::from_min_size(pos2(0., 0.), vec2(width, height));
        let context = Context::default();
        let mut state = State::default();
        let mut free = Rect::NOTHING;
        for _ in 0..3 {
            let input = RawInput {
                screen_rect: Some(screen),
                ..RawInput::default()
            };
            let _ = context.run(input, |egui| free = show_window(egui, &mut state));
        }
        // The panels do take their place on the left and at the top.
        assert!(free.left() > 150. && free.top() > 10., "{free:?}");
        assert!(free.right() == width && free.bottom() == height, "{free:?}");
        (free, screen)
    }

    /// Smallest `Rect` of the screen holding every vertex drawn for the map.
    fn drawn(camera: &MapCamera, map: &Map, screen: Rect) -> Rect {
        let matrix = Mat4::from(camera.view_projection()) * camera.model().get();
        let mut drawn = Rect::NOTHING;
        let edges = EdgeLines::new(map);
        let mut vertices = region_triangles(&edges, |region| region.color).unrolled();
        vertices.extend(region_outlines(&edges).unrolled());
        for vertex in vertices {
            let [x, y, z] = vertex.position;
            let clip = matrix * vec4(x, y, z, 1.);
            assert!(clip.z.abs() <= clip.w, "clipped by depth: {clip:?}");
            drawn.extend_with(pos2(
                screen.width() * (1. + clip.x / clip.w) / 2.,
                screen.height() * (1. - clip.y / clip.w) / 2.,
            ));
        }
        drawn
    }

    #[test]
    fn the_whole_map_fits_the_view() {
        for map in TESTED_SIZES.map(map) {
            for window in SHAPES {
                let (free, screen) = areas(window);
                let mut camera = MapCamera::default();
                camera.follow(map.get_boundary(), free, screen);
                let drawn = drawn(&camera, &map, screen);
                let case = format!("size {}, window {window:?}", map.settings().size);
                // As large in both directions of the screen: not stretched.
                let matrix = Mat4::from(camera.view_projection()) * camera.model().get();
                let point = |x, y| project(&matrix, vec3(x, y, 0.), screen).unwrap();
                let width = (point(1., 0.) - point(-1., 0.)).length();
                let height = (point(0., 1.) - point(0., -1.)).length();
                assert!(
                    (width / height - 1.).abs() < 1e-3,
                    "{case}: {width}, {height}"
                );
                let unit = camera.pixels_per_unit(screen.height());
                assert!((width / 2. - unit).abs() < 1e-2, "{case}: {width}, {unit}");
                assert!(free.contains_rect(drawn), "{case}: {drawn:?} in {free:?}");
                // It is not lost in the middle of the screen either.
                let filled = (drawn.width() / free.width()).max(drawn.height() / free.height());
                assert!(filled > 0.9, "{case}: fills {filled}");
                let off_center = drawn.center() - free.center();
                assert!(off_center.length() < 10., "{case}: off by {off_center:?}");
            }
        }
    }

    #[test]
    fn the_user_can_leave_the_starting_view() {
        let map = map(64);
        let boundary = map.get_boundary();
        let (free, screen) = areas(WINDOWS[0]);
        let start = || {
            let mut camera = MapCamera::default();
            camera.follow(boundary, free, screen);
            camera
        };
        let whole = drawn(&start(), &map, screen);

        // One notch of the wheel changes the view by 0.3 (see `Binding`).
        let zoomed = |step: f32, notches: usize| {
            let mut camera = start();
            for _ in 0..notches {
                camera.zoom(step);
                // The next frame must not bring the first view back.
                camera.follow(boundary, free, screen);
            }
            drawn(&camera, &map, screen)
        };
        assert!(zoomed(-0.3, 1).width() > whole.width());
        assert!(zoomed(0.3, 1).width() < whole.width());
        // The zoom aims at the middle of the free area, not of the window.
        let off_center = zoomed(-0.3, 20).center() - whole.center();
        assert!(off_center.length() < 1., "off by {off_center:?}");
        // As close as before this framing: 14 units of the camera across the height
        // of the screen.
        let closest = zoomed(-0.3, 1000);
        assert!(
            closest.width() >= 32. / 14.1 * screen.height(),
            "{closest:?}"
        );
        // However long the wheel turns, the map is neither flipped nor lost.
        assert!(closest.width() < 10. * screen.height(), "{closest:?}");
        let farthest = zoomed(0.3, 1000);
        assert!(farthest.width() > 0.2 * screen.height(), "{farthest:?}");

        let mut camera = start();
        camera.pan(Vec2::new(3., -2.));
        camera.follow(boundary, free, screen);
        let moved = drawn(&camera, &map, screen);
        assert!(moved.left() < whole.left() - 10. && moved.top() < whole.top() - 10.);
        assert!((moved.width() - whole.width()).abs() < 0.1);

        // However long the keys are held, the map is not lost.
        for way in [Vec2::new(1000., 1000.), Vec2::new(-1000., 300.)] {
            let mut camera = start();
            for _ in 0..3 {
                camera.pan(way);
                camera.follow(boundary, free, screen);
            }
            let moved = drawn(&camera, &map, screen);
            assert!(
                moved.expand(1.).contains(free.center()),
                "{way:?}: {moved:?}"
            );
        }
    }

    #[test]
    fn the_starting_view_follows_the_window() {
        // Until the user moves: a window may be resized while it opens.
        let map = map(64);
        let mut camera = MapCamera::default();
        for window in WINDOWS {
            let (free, screen) = areas(window);
            camera.follow(map.get_boundary(), free, screen);
            let drawn = drawn(&camera, &map, screen);
            assert!(free.contains_rect(drawn), "{window:?}: {drawn:?}");
        }
    }

    /// Windows of any shape: the usual ones, a very wide one, and a high one.
    const SHAPES: [(f32, f32); 5] = [
        WINDOWS[0],
        WINDOWS[1],
        WINDOWS[2],
        (2560., 600.),
        (700., 1200.),
    ];

    /// Position of a point of the relief on the `screen: Rect`, if it is not clipped by depth.
    fn on_screen(camera: &OrbitCamera, point: Vec3, screen: Rect) -> Option<egui::Pos2> {
        project(&camera.view_projection().into(), point, screen)
    }

    fn project(matrix: &Mat4, point: Vec3, screen: Rect) -> Option<egui::Pos2> {
        let clip = matrix * vec4(point.x, point.y, point.z, 1.);
        let visible = clip.w > 0. && clip.z.abs() <= clip.w;
        visible.then(|| {
            pos2(
                screen.width() * (1. + clip.x / clip.w) / 2.,
                screen.height() * (1. - clip.y / clip.w) / 2.,
            )
        })
    }

    /// An `OrbitCamera` on its starting view, with its areas.
    fn orbit(window: (f32, f32)) -> (OrbitCamera, Rect, Rect) {
        let (free, screen) = areas(window);
        let mut camera = OrbitCamera::default();
        camera.follow(&boundary(), free, screen);
        (camera, free, screen)
    }

    fn boundary() -> Boundary {
        Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.)
    }

    #[test]
    fn the_whole_relief_fits_the_view() {
        for size in TESTED_SIZES {
            let settings = MapSettings {
                seed: 4000,
                size,
                relief: ReliefSource::Tectonic,
                ..MapSettings::default()
            };
            let ground = relief_mesh(&new_map(boundary(), settings), View::Biomes)
                .ground
                .unrolled();
            for window in SHAPES {
                let case = format!("size {size}, window {window:?}");
                let (camera, free, screen) = orbit(window);
                let matrix = camera.view_projection().into();
                let mut drawn = Rect::NOTHING;
                for vertex in &ground {
                    let point = project(&matrix, vertex.position.into(), screen);
                    drawn.extend_with(point.unwrap_or_else(|| panic!("{case}: clipped")));
                }
                assert!(free.contains_rect(drawn), "{case}: {drawn:?} in {free:?}");
                let filled = (drawn.width() / free.width()).max(drawn.height() / free.height());
                // The perspective widens the near side: centered for the user to turn around
                // it, the map leaves room behind it in a very wide window.
                assert!(filled > 0.65, "{case}: fills {filled}");
                let off_center = drawn.center() - free.center();
                assert!(
                    off_center.x.abs() < 0.03 * free.width(),
                    "{case}: {drawn:?}"
                );
                assert!(
                    off_center.y.abs() < 0.2 * free.height(),
                    "{case}: {drawn:?}"
                );

                // As large across the gaze in both directions of the screen: not stretched.
                let eye = camera.system().pos;
                let gaze = -eye.normalize();
                let right = vec3(1., 0., 0.);
                let up = right.cross(&gaze);
                let point = |p| on_screen(&camera, p, screen).unwrap();
                let width = (point(right) - point(-right)).length();
                let height = (point(up) - point(-up)).length();
                assert!(
                    (width / height - 1.).abs() < 1e-2,
                    "{case}: {width}, {height}"
                );
                let unit = camera.pixels_per_unit(screen.height());
                assert!(
                    (width / 2. / unit - 1.).abs() < 1e-2,
                    "{case}: {width}, {unit}"
                );
            }
        }
    }

    #[test]
    fn the_heading_follows_the_turns() {
        let (mut camera, ..) = orbit(WINDOWS[0]);
        assert_eq!(camera.heading(), 0.);
        camera.turn(Vec2::new(0.5, 0.));
        assert!((camera.heading() - 0.5).abs() < 1e-6);
        // Back past the north: the heading stays within a turn.
        camera.turn(Vec2::new(-1., 0.));
        assert!((camera.heading() - (TAU - 0.5)).abs() < 1e-5);
    }

    #[test]
    fn the_orbit_stays_over_the_relief() {
        let window = WINDOWS[0];
        let (start, free, screen) = orbit(window);
        let check = |camera: &OrbitCamera, case: &str| {
            let eye = camera.system().pos;
            assert!(
                eye.z > MAX_HEIGHT + 0.1,
                "{case}: under the relief, {eye:?}"
            );
            assert!(eye.norm() < 1000., "{case}: too far, {eye:?}");
            // Never upside down: what is higher or farther is higher on the screen.
            let target = vec3(camera.target.x, camera.target.y, 0.);
            let at = |p| on_screen(camera, p, screen);
            let middle = at(target).unwrap_or_else(|| panic!("{case}: target out of sight"));
            assert!((middle - free.center()).length() < 1., "{case}: {middle:?}");
            let gaze = vec3(camera.heading.sin(), camera.heading.cos(), 0.);
            let ahead = at(target + 0.1 * gaze).unwrap();
            assert!(ahead.y < middle.y, "{case}: upside down");
            assert!((ahead.x - middle.x).abs() < 0.5, "{case}: tilted");
        };
        check(&start, "start");

        // Dragging turns the near side of the map along with the mouse.
        let mut turned = orbit(window).0;
        turned.turn(Vec2::new(0.2, 0.));
        turned.follow(&boundary(), free, screen);
        let near = vec3(0., -20., 0.);
        let [before, after] = [&start, &turned].map(|c| on_screen(c, near, screen).unwrap());
        assert!(after.x > before.x + 20., "{before:?} to {after:?}");
        // Dragging down shows the map from higher.
        turned.turn(Vec2::new(0., 0.2));
        assert!(turned.system().pos.z > start.system().pos.z + 5.);

        let mut camera = orbit(window).0;
        camera.approach(1.);
        camera.follow(&boundary(), free, screen);
        assert!(camera.system().pos.norm() < 0.99 * start.system().pos.norm());

        // Whatever the order of the gestures, and however long.
        for look in [-100., -0.3, 0.3, 100.] {
            for step in [-1000., -5., 5., 1000.] {
                for walk in [-1000., 3., 1000.] {
                    let mut camera = orbit(window).0;
                    let case = format!("look {look}, step {step}, walk {walk}");
                    for _ in 0..3 {
                        camera.turn(Vec2::new(look, look));
                        check(&camera, &case);
                        camera.approach(step);
                        check(&camera, &case);
                        camera.walk(Vec2::new(walk, walk));
                        check(&camera, &case);
                        camera.follow(&boundary(), free, screen);
                        check(&camera, &case);
                        // The map is never lost.
                        assert!(camera.target.amax() <= 32., "{case}");
                    }
                }
            }
        }
        // Close enough to see the cells, far enough to see the whole map again.
        let mut camera = orbit(window).0;
        camera.approach(1000.);
        assert!(
            camera.system().pos.norm() < 15.,
            "{:?}",
            camera.system().pos
        );
        camera.approach(-1000.);
        assert!(camera.system().pos.norm() > start.system().pos.norm());
        // Low enough to see the mountains from the side.
        camera.turn(Vec2::new(0., -100.));
        assert!(camera.system().pos.z < 0.25 * camera.system().pos.norm());
    }

    #[test]
    fn moves_follow_the_gaze() {
        for quarter in 0..8 {
            let (mut camera, free, screen) = orbit(WINDOWS[0]);
            camera.turn(Vec2::new(quarter as f32 * std::f32::consts::FRAC_PI_4, 0.));
            // Where the old target goes on the screen after a move.
            let mut shift = |offset| {
                let old = vec3(camera.target.x, camera.target.y, 0.);
                camera.walk(offset);
                camera.follow(&boundary(), free, screen);
                on_screen(&camera, old, screen).unwrap() - free.center()
            };
            let ahead = shift(Vec2::new(0., 0.1));
            assert!(ahead.y > 3. && ahead.x.abs() < 0.5, "{quarter}: {ahead:?}");
            let right = shift(Vec2::new(0.1, 0.));
            assert!(right.x < -3. && right.y.abs() < 0.5, "{quarter}: {right:?}");
        }
    }

    /// Radius of a planet whose relief would be the highest everywhere.
    const HIGHEST: f32 = PLANET_RADIUS + MAX_HEIGHT;

    /// A `PlanetCamera` on its starting view, with its areas.
    fn globe_camera(window: (f32, f32)) -> (PlanetCamera, Rect, Rect) {
        let (free, screen) = areas(window);
        let mut camera = PlanetCamera::default();
        camera.follow(free, screen);
        (camera, free, screen)
    }

    /// Directions spread all around a sphere, `count: usize` of them of length 1.
    fn directions(count: usize) -> impl Iterator<Item = Vec3> {
        let golden = PI * (3. - 5f32.sqrt());
        (0..count).map(move |i| {
            let z = 1. - 2. * (i as f32 + 0.5) / count as f32;
            let (sin, cos) = (golden * i as f32).sin_cos();
            let radius = (1. - z * z).sqrt();
            vec3(radius * cos, radius * sin, z)
        })
    }

    /// Smallest `Rect` of the screen holding a sphere around the center of the planet.
    fn sphere_on_screen(camera: &PlanetCamera, radius: f32, screen: Rect) -> Rect {
        let matrix = camera.view_projection().into();
        let mut drawn = Rect::NOTHING;
        for direction in directions(4000) {
            let point = project(&matrix, radius * direction, screen);
            drawn.extend_with(point.expect("a side of the planet is clipped"));
        }
        drawn
    }

    #[test]
    fn the_planet_fits_the_window() {
        for map in [&PLANETS[0], &PLANETS[1], PLANETS.last().unwrap()] {
            let ground = MapMesh::new(map, Look::new(View::Biomes, true))
                .ground
                .vertices;
            for window in SHAPES {
                let case = format!("size {}, window {window:?}", map.settings().size);
                let (camera, free, screen) = globe_camera(window);
                let matrix = camera.view_projection().into();
                let mut drawn = Rect::NOTHING;
                for vertex in &ground {
                    let point = project(&matrix, vertex.position.into(), screen);
                    drawn.extend_with(point.unwrap_or_else(|| panic!("{case}: clipped")));
                }
                assert!(free.contains_rect(drawn), "{case}: {drawn:?} in {free:?}");
                // Whatever its relief: even the highest one everywhere fits, and fills the
                // tightest side of the free area.
                let summits = sphere_on_screen(&camera, HIGHEST, screen);
                assert!(free.contains_rect(summits), "{case}: {summits:?}");
                let filled = (summits.width() / free.width()).max(summits.height() / free.height());
                assert!(filled > 0.9, "{case}: fills {filled}");
                // A disc in the middle of the free area: neither stretched nor aside.
                let sea = sphere_on_screen(&camera, PLANET_RADIUS, screen);
                let stretch = sea.width() / sea.height();
                assert!((stretch - 1.).abs() < 0.01, "{case}: {sea:?}");
                let off_center = sea.center() - free.center();
                assert!(off_center.length() < 2., "{case}: off by {off_center:?}");

                // The unit is that of the sea right under the camera.
                let eye = camera.system();
                let nearest = eye.pos.normalize() * PLANET_RADIUS;
                let right = eye.front.cross(&eye.up);
                let point = |p| project(&matrix, p, screen).unwrap();
                let width = (point(nearest + right / 2.) - point(nearest - right / 2.)).length();
                let height = (point(nearest + eye.up / 2.) - point(nearest - eye.up / 2.)).length();
                assert!(
                    (width / height - 1.).abs() < 1e-2,
                    "{case}: {width}, {height}"
                );
                let unit = camera.pixels_per_unit(screen.height());
                assert!((width / unit - 1.).abs() < 1e-2, "{case}: {width}, {unit}");
            }
        }

        // Until the user moves, the starting view follows the window: it may be resized
        // while it opens. Then the framing is theirs.
        let mut camera = PlanetCamera::default();
        for window in WINDOWS {
            let (free, screen) = areas(window);
            camera.follow(free, screen);
            let summits = sphere_on_screen(&camera, HIGHEST, screen);
            assert!(free.contains_rect(summits), "{window:?}: {summits:?}");
        }
        camera.approach(1.);
        let chosen = camera.system().pos.norm();
        let (free, screen) = areas(WINDOWS[0]);
        camera.follow(free, screen);
        assert!((camera.system().pos.norm() - chosen).abs() < 1e-3);

        // The outlines hide while the cells are smaller than a few pixels, as on a flat map.
        let (mut camera, free, screen) = globe_camera(WINDOWS[0]);
        let whole = camera.pixels_per_unit(screen.height());
        assert!(outlines_fit(64. / 64., whole), "size 64: {whole}");
        assert!(!outlines_fit(64. / 512., whole), "size 512: {whole}");
        camera.approach(1000.);
        camera.follow(free, screen);
        let closest = camera.pixels_per_unit(screen.height());
        assert!(outlines_fit(64. / 512., closest), "size 512: {closest}");
    }

    #[test]
    fn what_is_aside_shows_on_the_left() {
        for turn in directions(40) {
            let (mut camera, free, screen) = globe_camera(WINDOWS[0]);
            camera.turn(3. * Vec2::new(turn.x, turn.y));
            camera.turn(3. * Vec2::new(turn.z, turn.x));
            let shown = |angle: f32| {
                let place = camera.aside(angle);
                assert!((place.norm() - 1.).abs() < 1e-5, "{turn:?}: {place:?}");
                let facing = place.dot(&camera.system().pos.normalize());
                assert!((facing - angle.cos()).abs() < 1e-5, "{turn:?}: {facing}");
                let matrix = camera.view_projection().into();
                project(&matrix, place * PLANET_RADIUS, screen).unwrap() - free.center()
            };
            assert!(shown(0.).length() < 1., "{turn:?}: {:?}", shown(0.));
            for angle in [0.3, 1.] {
                let off = shown(angle);
                assert!(off.x < -50. && off.y.abs() < 1., "{turn:?}: {off:?}");
            }
        }
    }

    #[test]
    fn the_camera_reaches_every_point_of_the_planet() {
        let window = WINDOWS[0];
        let (start, free, screen) = globe_camera(window);
        let whole = start.system().pos.norm();
        let at = |camera: &PlanetCamera, point: Vec3| {
            project(&camera.view_projection().into(), point, screen)
        };
        // The gaze always goes through the center of the planet, shown in the middle.
        let check = |camera: &PlanetCamera, case: &str| {
            let eye = camera.system();
            assert!(eye.pos.iter().all(|x| x.is_finite()), "{case}: {eye:?}");
            let aside = (eye.front + eye.pos.normalize()).norm();
            assert!(aside < 1e-4, "{case}: looks away from the planet");
            let tilt = eye.up.dot(&eye.front).abs() + (eye.up.norm() - 1.).abs();
            assert!(tilt < 1e-4, "{case}: tilted, {eye:?}");
            let nearest = eye.pos.normalize() * PLANET_RADIUS;
            let middle = at(camera, nearest);
            let middle = middle.unwrap_or_else(|| panic!("{case}: surface out of sight"));
            assert!((middle - free.center()).length() < 1., "{case}: {middle:?}");
        };
        check(&start, "start");
        // Over the equator, the north up.
        assert!(start.system().up.dot(&Vec3::z()) > 0.999, "north is not up");

        // Dragging moves the surface along with the mouse: to the right, then down.
        let front = start.system().pos.normalize() * PLANET_RADIUS;
        let before = at(&start, front).unwrap();
        for (drag, x, y) in [(Vec2::new(0.1, 0.), 1., 0.), (Vec2::new(0., 0.1), 0., 1.)] {
            let mut camera = globe_camera(window).0;
            camera.turn(drag);
            camera.follow(free, screen);
            let moved = at(&camera, front).unwrap() - before;
            let (along, across) = (moved.x * x + moved.y * y, moved.x * y - moved.y * x);
            assert!(
                along > 20. && across.abs() < 1.,
                "{drag:?}: moved by {moved:?}"
            );
        }

        // Drags the point of the planet in a direction to the middle of the view, as a user
        // would: towards the middle, by half a radian at most each time.
        let reach = |target: Vec3| {
            let mut camera = globe_camera(window).0;
            for drags in 0.. {
                let eye = camera.system();
                let facing = eye.pos.normalize().dot(&target);
                if facing > 0.99999 {
                    break;
                }
                assert!(drags < 100, "{target:?}: out of reach");
                let right = eye.front.cross(&eye.up);
                let aside = Vec2::new(target.dot(&right), target.dot(&eye.up));
                // Right behind the planet, any way leads there.
                let aside = aside.try_normalize(1e-4).unwrap_or(Vec2::x());
                let angle = facing.clamp(-1., 1.).acos().min(0.5);
                camera.turn(Vec2::new(-aside.x, aside.y) * angle);
                camera.follow(free, screen);
                check(&camera, &format!("towards {target:?}"));
            }
            camera
        };
        let poles = [Vec3::z(), -Vec3::z()];
        for target in poles.into_iter().chain(directions(60)) {
            let camera = reach(target);
            let shown = at(&camera, target * PLANET_RADIUS).unwrap();
            let off = shown - free.center();
            assert!(
                off.length() < 2.,
                "{target:?}: shown {off:?} off the middle"
            );
            let distance = camera.system().pos.norm();
            assert!((distance - whole).abs() < 1e-2, "{target:?}: {distance}");
        }
        // Over a pole, a drag turns the planet as anywhere else: no direction is locked.
        for pole in poles {
            for drag in [(0.1, 0.), (-0.1, 0.), (0., 0.1), (0., -0.1)] {
                let mut camera = reach(pole);
                camera.turn(Vec2::new(drag.0, drag.1));
                check(&camera, &format!("from the pole {pole:?}"));
                let turned = camera.system().pos.normalize().dot(&pole).acos();
                assert!((turned - 0.1).abs() < 2e-3, "{pole:?}, {drag:?}: {turned}");
            }
        }

        // A long drag goes all the way around the planet, neither stopped nor turned over:
        // straight up, it passes over both poles.
        for way in [Vec2::new(0., 1.), Vec2::new(1., 0.), Vec2::new(0.6, 0.8)] {
            const STEPS: usize = 240;
            let mut camera = globe_camera(window).0;
            let first = camera.system();
            let (mut before, mut farthest) = (camera.system(), 1f32);
            let (mut north, mut south) = (0f32, 0f32);
            for _ in 0..STEPS {
                camera.turn(way * TAU / STEPS as f32);
                camera.follow(free, screen);
                check(&camera, &format!("drag {way:?}"));
                let eye = camera.system();
                let turned = before.pos.normalize().dot(&eye.pos.normalize());
                let turned = turned.min(1.).acos();
                assert!(
                    (turned - TAU / STEPS as f32).abs() < 2e-3,
                    "{way:?}: turned by {turned}"
                );
                assert!(eye.up.dot(&before.up) > 0.99, "{way:?}: turned over");
                farthest = farthest.min(eye.pos.normalize().dot(&first.pos.normalize()));
                north = north.max(eye.pos.normalize().z);
                south = south.min(eye.pos.normalize().z);
                before = eye;
            }
            assert!(farthest < -0.999, "{way:?}: never behind, {farthest}");
            if way.x == 0. {
                assert!(north > 0.999 && south < -0.999, "{north}, {south}");
            }
            let back = before.pos.normalize().dot(&first.pos.normalize());
            assert!(back > 0.9999, "{way:?}: not back, {back}");
            assert!(before.up.dot(&first.up) > 0.999, "{way:?}: back askew");
        }

        // The wheel goes from the whole planet down to the surface, never through the
        // ground: one notch is 0.12 (see `handle_orbit_gestures`).
        let mut camera = globe_camera(window).0;
        let mut height = whole;
        for notch in 0..200 {
            camera.approach(0.12);
            camera.follow(free, screen);
            check(&camera, &format!("notch {notch}"));
            let eye = camera.system().pos;
            assert!(eye.norm() <= height + 1e-4, "notch {notch}: backwards");
            height = eye.norm();
            assert!(height > HIGHEST + 0.1, "under the ground: {height}");
            let summit = at(&camera, eye.normalize() * HIGHEST);
            assert!(summit.is_some(), "notch {notch}: the ground is cut open");
        }
        assert!(height < HIGHEST + 1.5, "far from the surface: {height}");
        camera.approach(1000.);
        assert!((camera.system().pos.norm() - height).abs() < 1e-3);
        // At any distance, the surface follows the mouse as fast.
        let shift = |camera: &mut PlanetCamera| {
            let front = camera.system().pos.normalize() * PLANET_RADIUS;
            let before = at(camera, front).unwrap();
            camera.turn(Vec2::new(0.01, 0.));
            camera.follow(free, screen);
            (at(camera, front).unwrap() - before).length()
        };
        let (close, far) = (shift(&mut camera), shift(&mut globe_camera(window).0));
        assert!(far > 1., "{far}");
        assert!((0.5..2.).contains(&(close / far)), "{close}, {far}");
        for notch in 0..200 {
            camera.approach(-0.12);
            camera.follow(free, screen);
            check(&camera, &format!("notch -{notch}"));
            let eye = camera.system().pos.norm();
            assert!(eye >= height - 1e-4, "notch -{notch}: backwards");
            height = eye;
        }
        // Back to the whole planet, and not lost far from it.
        assert!((whole - 1e-3..2. * whole).contains(&height), "{height}");
        let summits = sphere_on_screen(&camera, HIGHEST, screen);
        assert!(screen.contains_rect(summits), "{summits:?}");
        camera.approach(-1000.);
        check(&camera, "farthest");
        assert!((camera.system().pos.norm() - height).abs() < 1e-3);
    }
}
