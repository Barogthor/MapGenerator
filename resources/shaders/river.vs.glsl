#version 330 core

// Rivers of a planet at a date of the year, see `RiverPipeline`: their colors are worked out by
// `season.fs`, as those of the ground under them.

in vec3 position;
// Mean temperature, then what follows each of both numbers of `sun`.
in vec3 waves;
in vec4 ice;
// Middle of the river, and what multiplies the distance to it at the summer solstice of the north,
// then at its winter one.
in vec3 middle;
in vec2 widths;

out float oTemperature;
out float oLight;
out vec3 oFrozen;
out vec3 oGround;
out vec3 oPlace;

uniform mat4 vp;
uniform mat4 model;

// `sun_of` the date.
uniform vec2 sun;
// Color of the water, which is not lit.
uniform vec3 water;

void main() {
    float width = mix(1.0, sun.x > 0.0 ? widths.x : widths.y, abs(sun.x));
    oPlace = mix(middle, position, width);
    gl_Position = vp * model * vec4(oPlace, 1.0);

    oTemperature = waves.x + dot(waves.yz, sun);
    oLight = 1.0;
    oFrozen = ice.rgb;
    oGround = water;
}
