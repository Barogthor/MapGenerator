#version 330 core

// Trial: ground around the arrows of the wind of a planet, see `BreezePipeline`.

in vec3 position;
// Which arrow is there.
in uint place;

// Where the point is seen from the center of the planet, in the plane touching it at the middle of
// the arrow: along it, then to its left, both in its own size, once divided by the last number.
out vec3 seen;

uniform mat4 vp;
uniform mat4 model;

// Directions of the arrows from the center of the planet, then their winds: the shorter, the
// smaller the arrow.
uniform sampler1D arrows;

// Radius of the planet.
const float RADIUS = 18.05;

void main() {
    int count = textureSize(arrows, 0) / 2;
    vec3 up = texelFetch(arrows, int(place), 0).xyz;
    vec3 wind = texelFetch(arrows, count + int(place), 0).xyz;
    float size = length(wind);
    // All the vertices of an arrow leave the view together.
    bool there = size > 0.01;
    vec3 along = there ? wind / size : wind;
    gl_Position = there ? vp * model * vec4(position, 1.0) : vec4(0.0, 0.0, 2.0, 1.0);
    seen = vec3(vec2(dot(position, along), dot(position, cross(up, along))) * RADIUS / max(size, 0.01),
                dot(position, up));
}
