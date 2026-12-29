//! OpenGL pipelines of the map: its filled regions, its outlines, its sites and its winds.

use glium::glutin::surface::{ResizeableSurface, SurfaceTypeTrait};
use glium::index::{IndicesSource, NoIndices, PrimitiveType};
use glium::{
    Display, DrawError, DrawParameters, Frame, IndexBuffer, Program, Surface, VertexBuffer,
};

use crate::mesh::{IndexedMesh, MapColors, MapMesh};
use crate::{UniformStorage, VertexColor};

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

    /// Draws the shapes on a `Frame`.
    fn draw(
        &self,
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        let indexes: IndicesSource = match &self.indexes {
            Some(indexes) => indexes.into(),
            None => NoIndices(self.primitive).into(),
        };
        frame.draw(
            &self.vertexes,
            indexes,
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

/// The pipelines drawing a map: what a `MapMesh` is sent to.
pub struct MapPipelines {
    pub ground: RegionPipeline,
    pub layers: RegionPipeline,
    pub sites: SitePipeline,
    pub outlines: WirePipeline,
    pub winds: RegionPipeline,
}

impl MapPipelines {
    /// Builds the pipelines of a map, without any vertex yet.
    pub fn new(display: &Display<impl SurfaceTypeTrait + ResizeableSurface>) -> Self {
        Self {
            ground: RegionPipeline::new(display),
            layers: RegionPipeline::new(display),
            sites: SitePipeline::new(display),
            outlines: WirePipeline::new(display),
            winds: RegionPipeline::new(display),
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
    }

    /// Sends what another view changes in the `MapMesh` already there: the rest stays
    /// on the graphics card. A season alone goes through `upload_ground`.
    pub fn upload_colors(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        colors: &MapColors,
    ) {
        self.upload_ground(display, &colors.ground);
        self.layers.update_vertexes(display, &colors.layers);
    }

    /// Sends what a season changes in the `MapMesh` already there: the vertices of its ground,
    /// as a `&[VertexColor]`.
    pub fn upload_ground(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        ground: &[VertexColor],
    ) {
        self.ground.update_vertexes(display, ground);
    }
}
