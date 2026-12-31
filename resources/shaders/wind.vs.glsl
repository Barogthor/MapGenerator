#version 330 core

// Ground around the arrows of the wind of a planet, see `WindPipeline`.

in vec3 position;
// Which arrow is there.
in uint place;

// Where the point is seen from the center of the planet, in the plane touching it at the middle of
// the arrow: `x / z` along the arrow and `y / z` to its left, in map units for an arrow of size 1.
out vec3 seen;

uniform mat4 vp;
uniform mat4 model;

// Directions of the arrows from the center of the planet, then what each one shows: the shorter,
// the smaller the arrow.
uniform sampler1D arrows;

// Radius of the planet.
uniform float radius;

// Size under which an arrow has no direction left: there is none.
const float NOTHING = 0.01;

void main() {
    int count = textureSize(arrows, 0) / 2;
    vec3 up = texelFetch(arrows, int(place), 0).xyz;
    vec3 wind = texelFetch(arrows, count + int(place), 0).xyz;
    float size = length(wind);
    if (size < NOTHING) {
        // All the vertices of an arrow leave the view together.
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        seen = vec3(0.0);
        return;
    }
    vec3 along = wind / size;
    gl_Position = vp * model * vec4(position, 1.0);
    vec2 plane = vec2(dot(position, along), dot(position, cross(up, along)));
    seen = vec3(plane * radius / size, dot(position, up));
}
