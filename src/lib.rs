use egui::{Color32, Context, Grid, Layout, Rect, SidePanel, TopBottomPanel, Ui, Widget};
use glium::draw_parameters::PolygonOffset;
use glium::uniforms::{UniformValue, Uniforms};
use glium::DrawParameters;
use math::boundaries::BoundaryKind;
use math::color::PresetColors;
use math::erosion::EROSIONS;
use math::map::{DistanceFn, MapSettings, ReliefSource, ReshapingFn, MAP_SIZES};
use math::plates::{CONTINENT_SHARES, PLATE_COUNTS};
use math::tectonics::{EPOCHS, ITERATIONS};
use math::volcanoes::{HOTSPOT_COUNTS, VOLCANO_SHARES};
use math::wind::{WINDS, WIND_ANGLES};
use std::collections::HashMap;
use std::ops::RangeInclusive;
use view::{boundary_color, boundary_label, volcano_color, volcano_label, View};

pub mod camera;
pub mod mesh;
pub mod pipeline;
pub mod relief;
pub mod tick;
pub mod view;

pub fn draw_params() -> DrawParameters<'static> {
    use glium::{BackfaceCullingMode, Depth, DepthTest};
    DrawParameters {
        depth: Depth {
            test: DepthTest::IfLess,
            write: true,
            ..Depth::default()
        },
        point_size: Some(3.),
        backface_culling: BackfaceCullingMode::CullClockwise,
        ..DrawParameters::default()
    }
}

/// `DrawParameters` of the ground of the map in relief: pushed back by more than the
/// depth a pixel spans, it never hides what lies on it.
pub fn relief_ground_params() -> DrawParameters<'static> {
    DrawParameters {
        polygon_offset: PolygonOffset {
            factor: 2.,
            units: 4.,
            fill: true,
            ..PolygonOffset::default()
        },
        ..draw_params()
    }
}

/// `DrawParameters` of what lies on the ground of the map in relief: hidden by the
/// mountains before it, and otherwise covering what was drawn earlier.
pub fn relief_layer_params() -> DrawParameters<'static> {
    let mut params = draw_params();
    params.depth.write = false;
    params
}

#[derive(Copy, Clone, Debug)]
pub struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    tex_coords: [f32; 2],
}

impl Vertex {
    pub fn new(x: f32, y: f32, z: f32, normal: [f32; 3], tex_coords: [f32; 2]) -> Self {
        Self {
            position: [x, y, z],
            normal,
            tex_coords,
        }
    }
}

glium::implement_vertex!(Vertex, position, normal, tex_coords);

#[derive(Copy, Clone, Debug)]
pub struct VertexColor {
    position: [f32; 3],
    color: [f32; 3],
}

impl VertexColor {
    pub fn new(x: f32, y: f32, z: f32, color: [f32; 3]) -> Self {
        Self {
            position: [x, y, z],
            color,
        }
    }
}

glium::implement_vertex!(VertexColor, position, color);

#[derive(Default, Clone)]
pub struct UniformStorage<'a>(HashMap<String, UniformValue<'a>>);

impl<'a> UniformStorage<'a> {
    pub fn add(&mut self, name: &str, value: UniformValue<'a>) {
        self.0.insert(name.to_string(), value);
    }
}

impl Uniforms for UniformStorage<'_> {
    fn visit_values<'a, F: FnMut(&str, UniformValue<'a>)>(&'a self, mut f: F) {
        self.0.iter().for_each(|(name, uniform)| {
            f(name, *uniform);
        })
    }
}

pub struct State {
    pub open_debug: bool,
    pub background_color: [f32; 4],
    pub frame_time: u128,
    pub quit: bool,
    pub show_sites: bool,
    /// Whether the edges of the cells and the frame of the map are drawn.
    pub show_outlines: bool,
    /// What the colors of the map stand for.
    pub view: View,
    /// Whether the map is shown in relief (3D) or from above (2D).
    pub in_relief: bool,
    pub regenerate: bool,
    /// Settings of the next generation.
    pub settings: MapSettings,
}

impl Default for State {
    fn default() -> Self {
        Self {
            open_debug: false,
            background_color: PresetColors::Other(40, 40, 40, 255).into(),
            frame_time: 0,
            quit: false,
            show_sites: false,
            show_outlines: true,
            view: View::default(),
            in_relief: false,
            regenerate: false,
            settings: MapSettings {
                size: 128,
                relief: ReliefSource::Tectonic,
                erosion: 1.,
                volcano_share: 0.5,
                hotspot_count: 3,
                wind: 0.7,
                ..MapSettings::default()
            },
        }
    }
}

/// Inputs the interface keeps for itself: the map must not react to them too.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InterfaceFocus {
    /// `true` while a widget reads the keys, or a list or a picker is open: Escape
    /// closes it, the arrows and the letters go to it.
    pub keyboard: bool,
    /// `true` while the pointer is over a panel or a list: the wheel scrolls it.
    pub pointer: bool,
}

impl InterfaceFocus {
    /// Reads what the interface of an `egui::Context` keeps, as an `InterfaceFocus`.
    /// To call when an event arrives: the interface only handles it at the next frame.
    pub fn of(egui: &Context) -> Self {
        Self {
            keyboard: egui.wants_keyboard_input() || egui.memory(|memory| memory.any_popup_open()),
            pointer: egui.is_pointer_over_area(),
        }
    }
}

fn label<'a>(title: &'a str) -> impl Widget + 'a {
    let label = format!("{title}:");
    move |ui: &mut Ui| ui.label(label)
}

/// Reads a share typed as a percentage, with or without its sign: "40 %" is 0.4.
fn parse_percentage(text: &str) -> Option<f64> {
    let number = text.trim().trim_end_matches('%').trim_end();
    number.parse::<f64>().ok().map(|percent| percent / 100.)
}

/// Slider of a share shown as a percentage, by steps of 1 %.
fn percentage_slider(share: &mut f32, range: RangeInclusive<f32>) -> egui::Slider<'_> {
    egui::Slider::new(share, range)
        .step_by(0.01)
        .custom_formatter(|share, _| format!("{:.0} %", 100. * share))
        .custom_parser(parse_percentage)
}

/// Settings only used by `ReliefSource::Tectonic`.
fn show_growth_widgets(ui: &mut Ui, state: &mut State) {
    ui.add(label("Iterations"));
    ui.add(egui::Slider::new(
        &mut state.settings.iterations,
        ITERATIONS,
    ));
    ui.end_row();
    ui.add(label("Epochs"));
    ui.add(egui::Slider::new(&mut state.settings.epochs, EPOCHS));
    ui.end_row();
    ui.add(label("Erosion"));
    ui.add(percentage_slider(&mut state.settings.erosion, EROSIONS));
    ui.end_row();
    ui.add(label("Volcanoes"));
    ui.add(percentage_slider(
        &mut state.settings.volcano_share,
        VOLCANO_SHARES,
    ));
    ui.end_row();
    ui.add(label("Hotspots"));
    ui.add(egui::Slider::new(
        &mut state.settings.hotspot_count,
        HOTSPOT_COUNTS,
    ));
    ui.end_row();
}

/// Settings only used by `ReliefSource::Noise`.
fn show_noise_widgets(ui: &mut Ui, state: &mut State) {
    ui.add(label("Distance"));
    egui::ComboBox::from_id_salt("distancefn").show_ui(ui, |ui| {
        ui.selectable_value(
            &mut state.settings.distance_fn,
            DistanceFn::Euclidean,
            "Euclidean",
        );
        ui.selectable_value(
            &mut state.settings.distance_fn,
            DistanceFn::Euclidean2,
            "Euclidean2",
        );
        ui.selectable_value(
            &mut state.settings.distance_fn,
            DistanceFn::Hyperboloid,
            "Hyperboloid",
        );
        ui.selectable_value(
            &mut state.settings.distance_fn,
            DistanceFn::Squircle,
            "Squircle",
        );
        ui.selectable_value(
            &mut state.settings.distance_fn,
            DistanceFn::SquareBump,
            "SquareBump",
        );
        ui.selectable_value(
            &mut state.settings.distance_fn,
            DistanceFn::TrigProduct,
            "TrigProduct",
        );
        ui.selectable_value(
            &mut state.settings.distance_fn,
            DistanceFn::Diagonal,
            "Diagonal",
        );
        ui.selectable_value(
            &mut state.settings.distance_fn,
            DistanceFn::Manhattan,
            "Manhattan",
        );
    });
    ui.end_row();
    ui.add(label("Reshaping"));
    egui::ComboBox::from_id_salt("reshapingfn").show_ui(ui, |ui| {
        ui.selectable_value(&mut state.settings.reshape_fn, ReshapingFn::Input, "Input");
        ui.selectable_value(&mut state.settings.reshape_fn, ReshapingFn::Flat, "Flat");
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::Clamped,
            "Clamped",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::Linear,
            "Linear",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::LinearSteep,
            "LinearSteep",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::Smooth,
            "Smooth",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::Smooth2,
            "Smooth2",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::Smooth3,
            "Smooth3",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::ClampedLess,
            "ClampedLess",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::SmoothLow,
            "SmoothLow",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::Smooth3Low,
            "Smooth3Low",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::Archipelago,
            "Archipelago",
        );
    });
    ui.end_row();
}

fn show_widgets(ui: &mut Ui, state: &mut State) {
    ui.add(label("Background"));
    ui.color_edit_button_rgba_unmultiplied(&mut state.background_color);
    ui.end_row();
    ui.add(label("Show sites"));
    ui.checkbox(&mut state.show_sites, "");
    ui.end_row();
    ui.add(label("Outlines"));
    ui.checkbox(&mut state.show_outlines, "");
    ui.end_row();
    ui.add(label("View"));
    ui.horizontal(|ui| {
        for view in View::ALL {
            ui.selectable_value(&mut state.view, view, format!("{view:?}"));
        }
    });
    ui.end_row();
    ui.add(label("Display"));
    ui.horizontal(|ui| {
        ui.selectable_value(&mut state.in_relief, false, "2D");
        ui.selectable_value(&mut state.in_relief, true, "3D");
    });
    ui.end_row();
    ui.add(label("Size"));
    ui.horizontal(|ui| {
        for size in MAP_SIZES {
            ui.selectable_value(&mut state.settings.size, size, size.to_string());
        }
    });
    ui.end_row();
    ui.add(label("Relief"));
    ui.horizontal(|ui| {
        for relief in [ReliefSource::Tectonic, ReliefSource::Noise] {
            ui.selectable_value(&mut state.settings.relief, relief, format!("{relief:?}"));
        }
    });
    ui.end_row();
    match state.settings.relief {
        ReliefSource::Tectonic => show_growth_widgets(ui, state),
        ReliefSource::Noise => show_noise_widgets(ui, state),
    }
    ui.add(label("Sea level"));
    ui.add(egui::Slider::new(&mut state.settings.sea_level, 0.0..=1.0).step_by(0.01));
    ui.end_row();
    ui.add(label("Rivers"));
    ui.add(egui::Slider::new(&mut state.settings.river_count, 0..=50));
    ui.end_row();
    ui.add(label("Plates"));
    ui.add(egui::Slider::new(
        &mut state.settings.plate_count,
        PLATE_COUNTS,
    ));
    ui.end_row();
    ui.add(label("Continents"));
    ui.add(percentage_slider(
        &mut state.settings.continent_share,
        CONTINENT_SHARES,
    ));
    ui.end_row();
    ui.add(label("Wind"));
    ui.add(percentage_slider(&mut state.settings.wind, WINDS));
    ui.end_row();
    ui.add(label("Wind to"));
    ui.add(
        egui::Slider::new(&mut state.settings.wind_angle, WIND_ANGLES)
            .step_by(1.)
            .suffix("°"),
    );
    ui.end_row();
}

/// A color of the map, in the interface.
fn swatch_color(color: [f32; 3]) -> Color32 {
    let [r, g, b] = color.map(|channel| (255. * channel).round() as u8);
    Color32::from_rgb(r, g, b)
}

/// Tells what the colors along the boundaries of the plates stand for.
fn show_boundary_legend(ui: &mut Ui) {
    ui.separator();
    ui.label("Boundaries");
    for kind in BoundaryKind::ALL {
        ui.horizontal(|ui| {
            let (swatch, _) = ui.allocate_exact_size(egui::vec2(16., 10.), egui::Sense::hover());
            ui.painter()
                .rect_filled(swatch, 0., swatch_color(boundary_color(kind)));
            ui.label(boundary_label(kind));
        });
    }
}

/// Tells the marks of the volcanoes apart.
fn show_volcano_legend(ui: &mut Ui) {
    for active in [true, false] {
        ui.horizontal(|ui| {
            let (swatch, _) = ui.allocate_exact_size(egui::vec2(16., 12.), egui::Sense::hover());
            let color = swatch_color(volcano_color(active));
            let outline = egui::Stroke::new(1.5_f32, Color32::WHITE);
            ui.painter().circle(swatch.center(), 5., color, outline);
            ui.label(volcano_label(active));
        });
    }
}

/// Runs the interface: returns the `Rect` its panels leave free for the map.
pub fn show_window(egui: &Context, state: &mut State) -> Rect {
    TopBottomPanel::top("my_top_bar").show(egui, |ui| {
        ui.with_layout(Layout::left_to_right(egui::Align::Center), |ui| {
            if ui.button("Generate").clicked() {
                state.regenerate = true;
            }
            ui.add(label("Seed"));
            ui.add(egui::Slider::new(&mut state.settings.seed, 1..=2u64.pow(16)).logarithmic(true));
        });
    });
    SidePanel::left("my_side_panel")
        .min_width(150.)
        .show(egui, |ui| {
            Grid::new("my_grid")
                .num_columns(2)
                .spacing([40.0, 4.0])
                .striped(true)
                .show(ui, |ui| {
                    show_widgets(ui, state);
                });
            if state.view == View::Plates {
                show_boundary_legend(ui);
                show_volcano_legend(ui);
            }
        });
    egui.available_rect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{pos2, vec2, RawInput, Shape};

    /// Shapes drawn by the real interface in a `View`.
    fn shapes(view: View) -> Vec<Shape> {
        shapes_of(State {
            view,
            ..State::default()
        })
    }

    /// Shapes drawn by the real interface in a given `State`.
    fn shapes_of(mut state: State) -> Vec<Shape> {
        let context = Context::default();
        let mut shapes = vec![];
        // The first frame only measures the interface.
        for _ in 0..3 {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(1280., 680.))),
                ..RawInput::default()
            };
            let output = context.run(input, |egui| {
                show_window(egui, &mut state);
            });
            shapes = output.shapes.into_iter().map(|s| s.shape).collect();
        }
        shapes
    }

    /// Height of the middle of a text on the screen, `None` when it is not written.
    fn height(shapes: &[Shape], label: &str) -> Option<f32> {
        shapes.iter().find_map(|shape| match shape {
            Shape::Text(text) if text.galley.text() == label => {
                Some(shape.visual_bounding_rect().center().y)
            }
            _ => None,
        })
    }

    #[test]
    fn the_interface_keeps_the_inputs_it_uses() {
        let context = Context::default();
        let mut state = State::default();
        let mut free = Rect::NOTHING;
        // An event, then the frame after it: the interface reacts one frame late.
        let mut after = |events: Vec<egui::Event>| {
            for events in [events, vec![]] {
                let input = RawInput {
                    screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(1280., 680.))),
                    events,
                    ..RawInput::default()
                };
                let _ = context.run(input, |egui| free = show_window(egui, &mut state));
            }
            (InterfaceFocus::of(&context), free)
        };
        let (focus, free) = after(vec![]);
        assert_eq!(focus, InterfaceFocus::default());

        // Over the map, the wheel and the keys are for the camera.
        let (focus, _) = after(vec![egui::Event::PointerMoved(free.center())]);
        assert_eq!(focus, InterfaceFocus::default());
        // Over the panel of the settings, the wheel is for the interface.
        let (focus, _) = after(vec![egui::Event::PointerMoved(pos2(20., free.center().y))]);
        assert!(focus.pointer && !focus.keyboard, "{focus:?}");

        // Tab gives the keys to a widget: the arrows then change its value.
        let (focus, _) = after(vec![egui::Event::Key {
            key: egui::Key::Tab,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }]);
        assert!(focus.keyboard, "{focus:?}");
    }

    #[test]
    fn the_plates_view_has_a_legend() {
        let [plates, biomes, elevation] = [View::Plates, View::Biomes, View::Elevation].map(shapes);
        for kind in BoundaryKind::ALL {
            let label = boundary_label(kind);
            let row = height(&plates, label);
            let row = row.unwrap_or_else(|| panic!("no legend for {kind:?}"));
            assert!((0.0..680.).contains(&row), "{kind:?} is out of the window");
            // Its color, on the same row.
            let [r, g, b] = boundary_color(kind).map(|channel| (255. * channel).round() as u8);
            let swatch = plates.iter().any(|shape| match shape {
                Shape::Rect(rect) => {
                    rect.fill == Color32::from_rgb(r, g, b)
                        && (rect.rect.center().y - row).abs() < 4.
                }
                _ => false,
            });
            assert!(swatch, "no color for {kind:?}");
            for other in [&biomes, &elevation] {
                assert!(height(other, "Generate").is_some());
                assert_eq!(height(other, label), None);
            }
        }
    }

    /// Clicks on a text of the real interface, then returns the new `State`.
    fn click(mut state: State, label: &str) -> State {
        let context = Context::default();
        let mut button = None;
        for step in 0..6 {
            let mut input = RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(1280., 680.))),
                ..RawInput::default()
            };
            if let (Some(pos), 3..) = (button, step) {
                input.events.push(egui::Event::PointerMoved(pos));
                if step > 3 {
                    input.events.push(egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed: step == 4,
                        modifiers: egui::Modifiers::default(),
                    });
                }
            }
            let output = context.run(input, |egui| {
                show_window(egui, &mut state);
            });
            button = output.shapes.iter().find_map(|s| match &s.shape {
                Shape::Text(text) if text.galley.text() == label => {
                    Some(s.shape.visual_bounding_rect().center())
                }
                _ => None,
            });
        }
        assert!(button.is_some(), "no {label}");
        state
    }

    #[test]
    fn the_map_switches_between_2d_and_3d_in_every_view() {
        for view in View::ALL {
            let state = State {
                view,
                ..State::default()
            };
            assert!(!state.in_relief, "starts in 2D");
            let state = click(state, "3D");
            assert!(state.in_relief && state.view == view);
            let state = click(state, "2D");
            assert!(!state.in_relief && state.view == view);
            assert!(!state.regenerate, "the map is generated again");
        }
    }

    #[test]
    fn the_settings_of_the_noise_only_show_with_it() {
        assert_eq!(State::default().settings.relief, ReliefSource::Tectonic);
        for (relief, shown) in [(ReliefSource::Tectonic, false), (ReliefSource::Noise, true)] {
            let mut state = State::default();
            state.settings.relief = relief;
            let shapes = shapes_of(state);
            for label in ["Distance:", "Reshaping:"] {
                assert_eq!(
                    height(&shapes, label).is_some(),
                    shown,
                    "{relief:?}: {label}"
                );
            }
            // Those of the growth only show with the plates.
            for label in ["Iterations:", "Epochs:"] {
                assert_eq!(
                    height(&shapes, label).is_some(),
                    !shown,
                    "{relief:?}: {label}"
                );
            }
            for label in ["Relief:", "Tectonic", "Noise", "Sea level:", "Plates:"] {
                assert!(height(&shapes, label).is_some(), "{relief:?}: no {label}");
            }
        }
    }

    #[test]
    fn the_erosion_only_shows_with_the_plates() {
        assert_eq!(State::default().settings.erosion, 1.);
        assert_eq!(EROSIONS, 0.0..=2.0);
        for (erosion, percentage) in [(0., "0 %"), (1., "100 %"), (2., "200 %")] {
            for (relief, shown) in [(ReliefSource::Tectonic, true), (ReliefSource::Noise, false)] {
                let mut state = State::default();
                state.settings.relief = relief;
                state.settings.erosion = erosion;
                let shapes = shapes_of(state);
                let row = height(&shapes, "Erosion:");
                assert_eq!(row.is_some(), shown, "{relief:?}");
                assert_eq!(height(&shapes, percentage).is_some(), shown, "{relief:?}");
                if let (Some(row), Some(value)) = (row, height(&shapes, percentage)) {
                    assert!((row - value).abs() < 4., "{percentage} is on another row");
                }
            }
        }
    }

    #[test]
    fn the_volcanoes_only_show_with_the_plates() {
        assert_eq!(State::default().settings.volcano_share, 0.5);
        assert_eq!(VOLCANO_SHARES, 0.0..=1.0);
        assert_eq!(State::default().settings.hotspot_count, 3);
        assert_eq!(HOTSPOT_COUNTS, 0..=8);
        for (count, text) in [(0, "0"), (3, "3"), (8, "8")] {
            for (relief, shown) in [(ReliefSource::Tectonic, true), (ReliefSource::Noise, false)] {
                let mut state = State::default();
                state.settings.relief = relief;
                state.settings.hotspot_count = count;
                let shapes = shapes_of(state);
                let row = height(&shapes, "Hotspots:");
                assert_eq!(row.is_some(), shown, "{relief:?}");
                let Some(row) = row else { continue };
                // The other rows may hold the same number.
                let value = shapes.iter().any(|shape| match shape {
                    Shape::Text(label) if label.galley.text() == text => {
                        (shape.visual_bounding_rect().center().y - row).abs() < 4.
                    }
                    _ => false,
                });
                assert!(value, "no {text} on the row of the hotspots");
            }
        }
        for (share, percentage) in [(0., "0 %"), (0.43, "43 %"), (1., "100 %")] {
            for (relief, shown) in [(ReliefSource::Tectonic, true), (ReliefSource::Noise, false)] {
                let mut state = State::default();
                state.settings.relief = relief;
                state.settings.volcano_share = share;
                // Tells apart the row of the erosion.
                state.settings.erosion = 1.7;
                let shapes = shapes_of(state);
                let row = height(&shapes, "Volcanoes:");
                assert_eq!(row.is_some(), shown, "{relief:?}");
                assert_eq!(height(&shapes, percentage).is_some(), shown, "{relief:?}");
                if let (Some(row), Some(value)) = (row, height(&shapes, percentage)) {
                    assert!((row - value).abs() < 4., "{percentage} is on another row");
                }
            }
        }
    }

    #[test]
    fn the_wind_shows_with_every_relief() {
        assert_eq!(State::default().settings.wind, 0.7);
        assert_eq!(State::default().settings.wind_angle, 0.);
        assert_eq!((WINDS, WIND_ANGLES), (0.0..=1.0, 0.0..=360.0));
        for (wind, angle, percentage, degrees) in [
            (0., 0., "0 %", "0°"),
            (1., 360., "100 %", "360°"),
            (0.37, 135., "37 %", "135°"),
        ] {
            for relief in [ReliefSource::Tectonic, ReliefSource::Noise] {
                let mut state = State::default();
                state.settings.relief = relief;
                state.settings.wind = wind;
                state.settings.wind_angle = angle;
                // Tells apart the other rows holding a percentage.
                state.settings.erosion = 1.7;
                state.settings.volcano_share = 0.43;
                state.settings.continent_share = 0.21;
                let shapes = shapes_of(state);
                for (label, value) in [("Wind:", percentage), ("Wind to:", degrees)] {
                    let row = height(&shapes, label);
                    let row = row.unwrap_or_else(|| panic!("{relief:?}: no {label}"));
                    let on_row = shapes.iter().any(|shape| match shape {
                        Shape::Text(text) if text.galley.text() == value => {
                            (shape.visual_bounding_rect().center().y - row).abs() < 4.
                        }
                        _ => false,
                    });
                    assert!(on_row, "{relief:?}: no {value} on the row of {label}");
                }
            }
        }
    }

    #[test]
    fn the_legend_of_the_plates_tells_the_volcanoes() {
        let [plates, biomes, elevation] = [View::Plates, View::Biomes, View::Elevation].map(shapes);
        assert_ne!(volcano_label(true), volcano_label(false));
        for active in [true, false] {
            let label = volcano_label(active);
            let row = height(&plates, label);
            let row = row.unwrap_or_else(|| panic!("no legend for {label}"));
            assert!((0.0..680.).contains(&row), "{label} is out of the window");
            // The same disc as on the map, on the same row.
            let [r, g, b] = volcano_color(active).map(|channel| (255. * channel).round() as u8);
            let mark = plates.iter().any(|shape| match shape {
                Shape::Circle(disc) => {
                    disc.fill == Color32::from_rgb(r, g, b)
                        && (shape.visual_bounding_rect().center().y - row).abs() < 5.
                }
                _ => false,
            });
            assert!(mark, "no mark for {label}");
            for other in [&biomes, &elevation] {
                assert_eq!(height(other, label), None);
            }
        }
    }

    #[test]
    fn a_share_is_typed_as_a_percentage() {
        for text in ["40", "40%", " 40 % "] {
            assert_eq!(parse_percentage(text), Some(0.4), "{text:?}");
        }
        assert_eq!(parse_percentage("many"), None);
    }
}
