//! Camera over the map: framing, zoom and movements, independent of any window.

use egui::Rect;
use math::glm::{vec3, Vec2};
use math::{Boundary, CameraSystem, Ortho, RawMat4, Transform, TransformBuilder};

/// Scale from the units of the map to those of the camera.
const MAP_SCALE: f32 = 0.5;

/// Empty border left around the map, relative to its size: the cells of the edge
/// slightly stick out of the frame.
const FRAME_MARGIN: f32 = 0.05;

/// Half the height of the view, in camera units, at the closest and farthest zoom.
const ZOOM_RANGE: (f32, f32) = (7., 48.);

/// Orthographic camera looking at the map from above.
#[derive(Default)]
pub struct MapCamera {
    system: CameraSystem,
    projection: Ortho,
    /// Middle of the area left free for the map, from -1 to 1 across the screen.
    focus: Vec2,
    /// `true` once the user has zoomed or moved: the framing is now theirs.
    moved: bool,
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
        if self.moved {
            return;
        }
        let half_map = MAP_SCALE * map.top_right().amax() * (1. + FRAME_MARGIN);
        // The view is as wide as high, whatever the window: the tightest side decides.
        let free_share = (free.size() / screen.size()).min_elem();
        self.zoom_to(half_map / free_share);
        self.system.pos.x = -self.focus.x * self.projection.top;
        self.system.pos.y = -self.focus.y * self.projection.top;
    }

    /// Widens the view by `step: f32` on each side, or narrows it when negative,
    /// within `ZOOM_RANGE`. The middle of the free area does not move.
    pub fn zoom(&mut self, step: f32) {
        self.moved = true;
        self.zoom_to(self.projection.top + step);
    }

    fn zoom_to(&mut self, half_view: f32) {
        let step = half_view.clamp(ZOOM_RANGE.0, ZOOM_RANGE.1) - self.projection.top;
        self.projection.zoom(step);
        let offset = -step * self.focus;
        self.system.pos += vec3(offset.x, offset.y, 0.);
    }

    /// Moves the camera by `offset: Vec2`.
    pub fn pan(&mut self, offset: Vec2) {
        self.moved = true;
        self.system.pos += vec3(offset.x, offset.y, 0.);
    }

    /// Returns the `Transform` from the map to the world.
    pub fn model(&self) -> Transform {
        TransformBuilder::new()
            .scale(MAP_SCALE, MAP_SCALE, MAP_SCALE)
            .build()
    }

    /// Returns the view and projection matrix, as a `RawMat4`.
    pub fn view_projection(&self) -> RawMat4 {
        (self.projection.get() * self.system.view()).into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{region_outlines, region_triangles};
    use crate::{show_window, State};
    use egui::{pos2, vec2, Context, RawInput};
    use math::glm::{vec4, Mat4};
    use math::map::{new_map, Map, MapSettings, MAP_SIZES};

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
        let mut vertices = region_triangles(map.graph(), |region| region.color);
        vertices.extend(region_outlines(map.graph()));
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
        for map in MAP_SIZES.map(map) {
            for window in WINDOWS {
                let (free, screen) = areas(window);
                let mut camera = MapCamera::default();
                camera.follow(map.get_boundary(), free, screen);
                let drawn = drawn(&camera, &map, screen);
                let case = format!("size {}, window {window:?}", map.settings().size);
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
        // As close as before this framing: 14 units of the camera across the screen.
        let closest = zoomed(-0.3, 1000);
        assert!(
            closest.width() >= 32. / 14.1 * screen.width(),
            "{closest:?}"
        );
        // However long the wheel turns, the map is neither flipped nor lost.
        assert!(closest.width() < 10. * screen.width(), "{closest:?}");
        let farthest = zoomed(0.3, 1000);
        assert!(farthest.width() > 0.2 * screen.width(), "{farthest:?}");

        let mut camera = start();
        camera.pan(Vec2::new(3., -2.));
        camera.follow(boundary, free, screen);
        let moved = drawn(&camera, &map, screen);
        assert!(moved.left() < whole.left() - 10. && moved.top() < whole.top() - 10.);
        assert!((moved.width() - whole.width()).abs() < 0.1);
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
}
