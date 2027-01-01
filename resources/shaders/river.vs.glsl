#version 330 core

// Trial: rivers of a planet at a date of the year, `season.vs` with a width that changes.

in vec3 position;
// Middle of the river, and what multiplies the distance from it at both solstices.
in vec3 middle;
in vec2 widths;
// Mean temperature, then what follows each of both numbers of `sun`.
in vec3 waves;
in float light;
// Its last channel is null on a ground that the limit of the frost does not cross.
in vec4 frozen;
in vec4 thawed;
// What the rain makes of the thawed color at the summer solstice of the north, and at its winter one.
in vec4 summer;
in vec4 winter;

out float oTemperature;
out float oLight;
out vec3 oFrozen;
out vec3 oGround;

uniform mat4 vp;
uniform mat4 model;

// `sun_of` the date.
uniform vec2 sun;
// `FREEZING` and `MELTING`.
uniform float freezing;
uniform float melting;

void main() {
    float width = mix(1.0, sun.x > 0.0 ? widths.x : widths.y, abs(sun.x));
    gl_Position = vp * model * vec4(mix(middle, position, width), 1.0);

    oTemperature = waves.x + dot(waves.yz, sun);
    oLight = light;
    oFrozen = frozen.rgb;
    vec3 rain = sun.x > 0.0 ? summer.rgb : winter.rgb;
    oGround = mix(thawed.rgb, rain, abs(sun.x));
    if (frozen.a == 0.0) {
        // The rock of a volcano is often cold in the middle of a thawed land: worked out at each
        // pixel, the snow that both share at their border would show as a ring around it.
        float thaw = smoothstep(freezing - melting, freezing + melting, oTemperature);
        oGround = mix(oFrozen, oGround, thaw);
        oFrozen = oGround;
    }
}
