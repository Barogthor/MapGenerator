//! OpenGL pipelines of the map: its filled regions, those of a planet over the year, its
//! outlines, its sites and its winds.

use glium::glutin::surface::{ResizeableSurface, SurfaceTypeTrait};
use glium::index::{IndicesSource, NoIndices, PrimitiveType};
use glium::texture::{MipmapsOption, Texture1d, UncompressedFloatFormat};
use glium::uniforms::{SamplerBehavior, SamplerWrapFunction, UniformValue};
use glium::{
    Display, DrawError, DrawParameters, Frame, IndexBuffer, Program, Surface, VertexBuffer,
};
use math::climate::{sun_of, FREEZING, MELTING, TEMPERATURE_SCALE};
use math::map::MapShape;

use crate::mesh::{Breezes, IndexedMesh, MapColors, MapMesh};
use crate::view::{temperature_gradient, View};
use crate::{UniformStorage, VertexBreeze, VertexColor, VertexSeason, VertexWind};
use math::glm::Vec3;
use math::wind::{Passage, PlanetWinds};

/// Vertices on the graphics card, with the indices of the shapes drawn from them when
/// they share their vertices.
struct Buffers {
    vertexes: VertexBuffer<VertexColor>,
    /// `None` when every vertex is drawn once, in order.
    indexes: Option<IndexBuffer<u32>>,
    /// Shape drawn from the vertices: points, lines or triangles.
    primitive: PrimitiveType,
    program: Program,
}

impl Buffers {
    /// Compiles the shaders of a pipeline drawing a `PrimitiveType`, without any vertex.
    fn new(
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        primitive: PrimitiveType,
        vertex_src: &str,
        frag_src: &str,
    ) -> Self {
        Self {
            vertexes: VertexBuffer::empty(display, 0).expect("failed to build a vertex buffer"),
            indexes: None,
            primitive,
            program: Program::from_source(display, vertex_src, frag_src, None).unwrap(),
        }
    }

    /// Replaces the vertices, and keeps the indices of the shapes drawn from them.
    fn update(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        vertices: &[VertexColor],
    ) {
        self.vertexes =
            VertexBuffer::new(display, vertices).expect("failed to build a vertex buffer");
    }

    /// Replaces the vertices by those of an `IndexedMesh`, drawn in the order of its indices.
    fn update_indexed(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        mesh: &IndexedMesh,
    ) {
        self.update(display, &mesh.vertices);
        let indexes = IndexBuffer::new(display, self.primitive, &mesh.indices);
        self.indexes = Some(indexes.expect("failed to build an index buffer"));
    }

    /// Which vertices the shapes are drawn from, in order.
    fn indices(&self) -> IndicesSource<'_> {
        match &self.indexes {
            Some(indexes) => indexes.into(),
            None => NoIndices(self.primitive).into(),
        }
    }

    /// Draws the shapes on a `Frame`.
    fn draw(
        &self,
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        frame.draw(
            &self.vertexes,
            self.indices(),
            &self.program,
            uniforms,
            draw_parameters,
        )
    }
}

/// Draws one point per site.
pub struct SitePipeline(Buffers);

impl SitePipeline {
    /// Builds the pipeline of the sites, without any vertex yet.
    pub fn new(display: &Display<impl SurfaceTypeTrait + ResizeableSurface>) -> Self {
        let vertex_src = include_str!("../resources/shaders/voronoi_site.vs.glsl");
        let frag_src = include_str!("../resources/shaders/voronoi_site.fs.glsl");
        Self(Buffers::new(
            display,
            PrimitiveType::Points,
            vertex_src,
            frag_src,
        ))
    }

    /// Replaces the sites by `data: &[VertexColor]`.
    pub fn update_vertexes(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        data: &[VertexColor],
    ) {
        self.0.update(display, data);
    }

    /// Draws the sites on a `Frame`.
    pub fn draw(
        &self,
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        self.0.draw(frame, uniforms, draw_parameters)
    }
}

/// Draws lines between vertices they share.
pub struct WirePipeline(Buffers);

impl WirePipeline {
    /// Builds the pipeline of the lines, without any vertex yet.
    pub fn new(display: &Display<impl SurfaceTypeTrait + ResizeableSurface>) -> Self {
        let vertex_src = include_str!("../resources/shaders/voronoi_wire.vs.glsl");
        let frag_src = include_str!("../resources/shaders/voronoi_wire.fs.glsl");
        Self(Buffers::new(
            display,
            PrimitiveType::LinesList,
            vertex_src,
            frag_src,
        ))
    }

    /// Replaces the lines by those of `data: &IndexedMesh`, two indices each.
    pub fn update_indexed(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        data: &IndexedMesh,
    ) {
        self.0.update_indexed(display, data);
    }

    /// Draws the lines on a `Frame`.
    pub fn draw(
        &self,
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        self.0.draw(frame, uniforms, draw_parameters)
    }
}

/// Draws filled triangles, whether they share their vertices or not.
pub struct RegionPipeline(Buffers);

impl RegionPipeline {
    /// Builds the pipeline of filled triangles, without any vertex yet.
    pub fn new(display: &Display<impl SurfaceTypeTrait + ResizeableSurface>) -> Self {
        let vertex_src = include_str!("../resources/shaders/map.vs.glsl");
        let frag_src = include_str!("../resources/shaders/map.fs.glsl");
        Self(Buffers::new(
            display,
            PrimitiveType::TrianglesList,
            vertex_src,
            frag_src,
        ))
    }

    /// Replaces the vertices by `data: &[VertexColor]`: three per triangle, or as many
    /// as before when the triangles were given by `update_indexed`, whose indices stay.
    pub fn update_vertexes(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        data: &[VertexColor],
    ) {
        self.0.update(display, data);
    }

    /// Replaces the triangles by those of `data: &IndexedMesh`, three indices each.
    pub fn update_indexed(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        data: &IndexedMesh,
    ) {
        self.0.update_indexed(display, data);
    }

    /// Draws the triangles on a `Frame`.
    pub fn draw(
        &self,
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        self.0.draw(frame, uniforms, draw_parameters)
    }
}

/// Draws the ground of a planet at a date of the year, in the views the seasons change: the
/// graphics card works out its colors, so that another date sends it nothing else.
pub struct SeasonPipeline {
    /// What each vertex of the ground follows over the year, in the same order.
    vertexes: VertexBuffer<VertexSeason>,
    /// Colors of `TEMPERATURE_SCALE`, from its start to its end.
    gradient: Texture1d,
    program: Program,
}

impl SeasonPipeline {
    /// Builds the pipeline of the seasons, without any vertex yet.
    pub fn new(display: &Display<impl SurfaceTypeTrait + ResizeableSurface>) -> Self {
        let vertex_src = include_str!("../resources/shaders/season.vs.glsl");
        let frag_src = include_str!("../resources/shaders/season.fs.glsl");
        let colors = temperature_gradient()
            .into_iter()
            .map(|[r, g, b]| (r, g, b));
        let gradient = Texture1d::with_format(
            display,
            colors.collect::<Vec<_>>(),
            UncompressedFloatFormat::F32F32F32,
            MipmapsOption::NoMipmap,
        );
        Self {
            vertexes: VertexBuffer::empty(display, 0).expect("failed to build a vertex buffer"),
            gradient: gradient.expect("failed to build the gradient of the temperatures"),
            program: Program::from_source(display, vertex_src, frag_src, None).unwrap(),
        }
    }

    /// Replaces what the ground follows by `data: &[VertexSeason]`, one per vertex.
    pub fn update_vertexes(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        data: &[VertexSeason],
    ) {
        self.vertexes = VertexBuffer::new(display, data).expect("failed to build a vertex buffer");
    }

    /// Draws the triangles of the `ground: &RegionPipeline` of a planet on a `Frame`, in the
    /// colors of a `View` at a `date: f32` of the year, see `math::climate::sun_of`.
    /// The ground must come from the same `MapMesh`: both have as many vertices.
    pub fn draw(
        &self,
        ground: &RegionPipeline,
        (view, date): (View, f32),
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        // Without this, the graphics card would read past the shorter one.
        assert_eq!(ground.0.vertexes.len(), self.vertexes.len());
        let clamped = SamplerBehavior {
            wrap_function: (
                SamplerWrapFunction::Clamp,
                SamplerWrapFunction::Clamp,
                SamplerWrapFunction::Clamp,
            ),
            ..SamplerBehavior::default()
        };
        let scale = [*TEMPERATURE_SCALE.start(), *TEMPERATURE_SCALE.end()];
        let mut uniforms = uniforms.clone();
        uniforms.add("sun", UniformValue::Vec2(sun_of(date)));
        uniforms.add("freezing", UniformValue::Float(FREEZING));
        uniforms.add("melting", UniformValue::Float(MELTING));
        uniforms.add("scale", UniformValue::Vec2(scale));
        uniforms.add(
            "temperatures",
            UniformValue::Bool(view == View::Temperature),
        );
        uniforms.add(
            "gradient",
            UniformValue::Texture1d(&self.gradient, Some(clamped)),
        );
        frame.draw(
            (&ground.0.vertexes, &self.vertexes),
            ground.0.indices(),
            &self.program,
            &uniforms,
            draw_parameters,
        )
    }
}

/// Draws the arrows of the wind of a planet that are there at a date of the year: the graphics card
/// has those of the whole year, so that another date sends it nothing else.
pub struct WindPipeline {
    vertexes: VertexBuffer<VertexWind>,
    program: Program,
}

impl WindPipeline {
    /// Builds the pipeline of the wind, without any arrow yet.
    pub fn new(display: &Display<impl SurfaceTypeTrait + ResizeableSurface>) -> Self {
        let vertex_src = include_str!("../resources/shaders/wind.vs.glsl");
        let frag_src = include_str!("../resources/shaders/map.fs.glsl");
        Self {
            vertexes: VertexBuffer::empty(display, 0).expect("failed to build a vertex buffer"),
            program: Program::from_source(display, vertex_src, frag_src, None).unwrap(),
        }
    }

    /// Replaces the arrows by `data: &[VertexWind]`, three vertices per triangle.
    pub fn update_vertexes(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        data: &[VertexWind],
    ) {
        self.vertexes = VertexBuffer::new(display, data).expect("failed to build a vertex buffer");
    }

    /// Draws the arrows of a planet on a `Frame`: those of a `date: f32` of the year in a `View`
    /// that follows the seasons, else those of the wind of the year, as the ground.
    pub fn draw(
        &self,
        (view, date): (View, f32),
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        let sun = match view.follows_seasons(MapShape::Planet) {
            true => sun_of(date)[0],
            false => 0.,
        };
        let mut uniforms = uniforms.clone();
        uniforms.add("sun", UniformValue::Float(sun));
        frame.draw(
            &self.vertexes,
            NoIndices(PrimitiveType::TrianglesList),
            &self.program,
            &uniforms,
            draw_parameters,
        )
    }
}

/// Trial: draws the arrows of the wind of a planet at a date of the year, on the ground around
/// their places. Another date only sends the wind of each place.
pub struct BreezePipeline {
    vertexes: VertexBuffer<VertexBreeze>,
    indexes: IndexBuffer<u32>,
    winds: PlanetWinds,
    places: Vec<Vec3>,
    /// What the arrows show while the limit of a band goes by.
    pub passage: Passage,
    program: Program,
}

impl BreezePipeline {
    /// Builds the pipeline of the wind, without any arrow yet.
    pub fn new(display: &Display<impl SurfaceTypeTrait + ResizeableSurface>) -> Self {
        let vertex_src = include_str!("../resources/shaders/breeze.vs.glsl");
        let frag_src = include_str!("../resources/shaders/breeze.fs.glsl");
        Self {
            vertexes: VertexBuffer::empty(display, 0).expect("failed to build a vertex buffer"),
            indexes: IndexBuffer::empty(display, PrimitiveType::TrianglesList, 0)
                .expect("failed to build an index buffer"),
            winds: PlanetWinds::default(),
            places: vec![],
            passage: Passage::Blended,
            program: Program::from_source(display, vertex_src, frag_src, None).unwrap(),
        }
    }

    /// Replaces the ground under the arrows, and their winds.
    pub fn update(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        breezes: &Breezes,
    ) {
        self.vertexes =
            VertexBuffer::new(display, &breezes.vertices).expect("failed to build a vertex buffer");
        self.indexes = IndexBuffer::new(display, PrimitiveType::TrianglesList, &breezes.indices)
            .expect("failed to build an index buffer");
        self.winds = breezes.winds.clone();
        self.places = breezes.places.clone();
    }

    /// Draws the arrows of a planet on a `Frame`: those of a `date: f32` of the year in a `View`
    /// that follows the seasons, else those of the wind of the year, as the ground.
    pub fn draw(
        &self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        (view, date): (View, f32),
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        if self.places.is_empty() {
            return Ok(());
        }
        let (sun, passage) = match view.follows_seasons(MapShape::Planet) {
            true => (sun_of(date)[0], self.passage),
            false => (0., Passage::Sudden),
        };
        // The places, then their winds.
        let shown = self.places.iter();
        let shown = shown.map(|&up| self.winds.shown(up, sun, passage));
        let texels = self.places.iter().copied().chain(shown);
        let arrows = Texture1d::with_format(
            display,
            texels.map(|v| (v.x, v.y, v.z)).collect::<Vec<_>>(),
            UncompressedFloatFormat::F32F32F32,
            MipmapsOption::NoMipmap,
        );
        let arrows = arrows.expect("failed to build the arrows of the wind");
        let mut uniforms = uniforms.clone();
        uniforms.add("arrows", UniformValue::Texture1d(&arrows, None));
        frame.draw(
            &self.vertexes,
            &self.indexes,
            &self.program,
            &uniforms,
            draw_parameters,
        )
    }
}

/// The pipelines drawing a map: what a `MapMesh` is sent to.
pub struct MapPipelines {
    pub ground: RegionPipeline,
    pub seasons: SeasonPipeline,
    pub layers: RegionPipeline,
    pub sites: SitePipeline,
    pub outlines: WirePipeline,
    pub winds: WindPipeline,
    pub breezes: BreezePipeline,
}

impl MapPipelines {
    /// Builds the pipelines of a map, without any vertex yet.
    pub fn new(display: &Display<impl SurfaceTypeTrait + ResizeableSurface>) -> Self {
        Self {
            ground: RegionPipeline::new(display),
            seasons: SeasonPipeline::new(display),
            layers: RegionPipeline::new(display),
            sites: SitePipeline::new(display),
            outlines: WirePipeline::new(display),
            winds: WindPipeline::new(display),
            breezes: BreezePipeline::new(display),
        }
    }

    /// Sends a whole `MapMesh` to the graphics card.
    pub fn upload(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        mesh: &MapMesh,
    ) {
        self.ground.update_indexed(display, &mesh.ground);
        self.layers.update_vertexes(display, &mesh.layers);
        self.sites.update_vertexes(display, &mesh.sites);
        self.outlines.update_indexed(display, &mesh.outlines);
        self.winds.update_vertexes(display, &mesh.winds);
        self.breezes.update(display, &mesh.breezes);
        self.seasons.update_vertexes(display, &mesh.seasons);
    }

    /// Sends what another view changes in the `MapMesh` already there: the rest stays
    /// on the graphics card.
    pub fn upload_colors(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        colors: &MapColors,
    ) {
        self.ground.update_vertexes(display, &colors.ground);
        self.layers.update_vertexes(display, &colors.layers);
    }

    /// Draws the ground of a map of a given `MapShape` on a `Frame`: in the colors of a `date:
    /// f32` of the year where the seasons change the `View` it was built for, else as it is.
    pub fn draw_ground(
        &self,
        shape: MapShape,
        (view, date): (View, f32),
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        match view.follows_seasons(shape) {
            true => {
                let seen = (view, date);
                self.seasons
                    .draw(&self.ground, seen, frame, uniforms, draw_parameters)
            }
            false => self.ground.draw(frame, uniforms, draw_parameters),
        }
    }
}
