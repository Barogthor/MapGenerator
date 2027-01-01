#version 330 core

// Ground of a planet at a date of the year, see `SeasonPipeline`: the limit of the frost crosses
// the cells, so that it is worked out at each pixel.

in float oTemperature;
in float oLight;
in vec3 oFrozen;
// Its color once thawed.
in vec3 oGround;
// Where it is, from the center of the planet.
in vec3 oPlace;

out vec4 FragColor;

// `FREEZING` and `MELTING`.
uniform float freezing;
uniform float melting;
// Whether the colors are those of the temperatures or those of the biomes.
uniform bool temperatures;
// Colors of the temperatures, evenly spread over the `scale`.
uniform sampler1D gradient;
uniform vec2 scale;
// Whether the night falls on the side away from the `star`, whose direction comes from the center of
// the planet, and what the night leaves of the colors, see `Daylight`.
uniform bool night_falls;
uniform vec3 star;
uniform vec3 night;

// Height of the star, as the sine of its angle over the horizon, from which the day is whole. The
// night is, as far under it.
const float TWILIGHT = 0.22;

void main() {
    vec3 color;
    if (temperatures) {
        // The first and the last colors are at the middle of their texel.
        float count = float(textureSize(gradient, 0));
        float ratio = clamp((oTemperature - scale.x) / (scale.y - scale.x), 0.0, 1.0);
        color = textureLod(gradient, (ratio * (count - 1.0) + 0.5) / count, 0.0).rgb;
    } else {
        float thaw = smoothstep(freezing - melting, freezing + melting, oTemperature);
        color = mix(oFrozen, oGround, thaw);
    }
    color = min(color * oLight, 1.0);
    if (night_falls) {
        float day = smoothstep(-TWILIGHT, TWILIGHT, dot(normalize(oPlace), star));
        color *= mix(night, vec3(1.0), day);
    }
    FragColor = vec4(color, 1.0);
}
