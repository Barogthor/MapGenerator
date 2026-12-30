#version 330 core

// Ground of a planet at a date of the year, see `SeasonPipeline`.

in vec3 position;
// Mean temperature, then what follows each of both numbers of `sun`.
in vec3 waves;
in float light;
in vec4 frozen;
in vec4 thawed;
// What the rain makes of the thawed color at the summer solstice of the north, and at its winter one.
in vec4 summer;
in vec4 winter;

out vec3 oColor;

uniform mat4 vp;
uniform mat4 model;

// `sun_of` the date.
uniform vec2 sun;
// `FREEZING` and `MELTING`.
uniform float freezing;
uniform float melting;
// Whether the colors are those of the temperatures or those of the biomes.
uniform bool temperatures;
// Colors of the temperatures, evenly spread over the `scale`.
uniform sampler1D gradient;
uniform vec2 scale;

void main() {
    gl_Position = vp * model * vec4(position, 1.0);

    float temperature = waves.x + dot(waves.yz, sun);
    vec3 color;
    if (temperatures) {
        // The first and the last colors are at the middle of their texel.
        float count = float(textureSize(gradient, 0));
        float ratio = clamp((temperature - scale.x) / (scale.y - scale.x), 0.0, 1.0);
        color = textureLod(gradient, (ratio * (count - 1.0) + 0.5) / count, 0.0).rgb;
    } else {
        float thaw = smoothstep(freezing - melting, freezing + melting, temperature);
        vec3 rain = sun.x > 0.0 ? summer.rgb : winter.rgb;
        color = mix(frozen.rgb, mix(thawed.rgb, rain, abs(sun.x)), thaw);
    }
    oColor = min(color * light, 1.0);
}
