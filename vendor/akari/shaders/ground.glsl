// Ground of a land-use mapped terrain (MAT_GROUND): scanned surfaces chosen by a land-use map,
// blended without visible repetition. Ported from SmartImposter's tri.rchit groundMaterial
// (hex-tile stochastic texturing, contrast-preserving weights, height-based layer blending).
//
// The material's fields carry the ground's data (scene.rs Material::ground):
//   baseColor = (x0, z0, cols, rows): world x / z of the land-use map's first texel, its size
//   texBase   = the land-use map (R8 unorm, one code per metre, read with texelFetch)
//   texNormal = the first of the layer textures: 3 per layer (albedo sRGB, normal, ORM)
#ifndef GROUND_GLSL
#define GROUND_GLSL

#define G_LAYERS 13
// Layers (RealisticDrive src/scene.rs GROUND_SCANS), for the Wimmera in summer:
// 0 dry grass, 1 ploughed soil, 2 clay soil, 3 gravel (shoulders), 4 arid red soil, 5 asphalt
// (chip seal), 6 forest floor (gum litter), 7 dead grass, 8 uncut grass, 9 lichened rock
// (granite), 10 sparse grassy soil, 11 pebbles, 12 dry grass (stubble).
// Gains bring the scans' mean albedos to plausible values (they differ several times over).
const float G_GAIN[G_LAYERS] = float[G_LAYERS](1.35, 2.3, 2.0, 3.4, 1.0, 1.35, 2.0, 3.2, 1.3, 1.3, 3.2, 1.4, 1.45);
// Texture repeat in metres: the scans' real size (Megascans surfaces are ~2 x 2 m).
const float G_TILE[G_LAYERS] = float[G_LAYERS](2.0, 2.0, 2.0, 0.8, 2.0, 1.8, 2.0, 2.0, 2.0, 2.0, 2.0, 1.2, 2.0);

float g_hash(vec2 p) { return float(hash2(uvec2(ivec2(floor(p)) + 32768))) * (1.0 / 4294967296.0); }
float g_vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(g_hash(i), g_hash(i + vec2(1, 0)), u.x), mix(g_hash(i + vec2(0, 1)), g_hash(i + vec2(1, 1)), u.x), u.y);
}
float g_fbm(vec2 p, int oct) {
    float s = 0.0, a = 0.5;
    for (int i = 0; i < oct; ++i) { s += a * g_vnoise(p); p = p * 2.03 + 17.1; a *= 0.5; }
    return s / (1.0 - pow(0.5, float(oct)));
}

// fBm on rotated, domain-warped coordinates: value noise on its own shows its square grid as
// soft square patches at large scales (seen from above)
float g_fbmw(vec2 p, int oct) {
    const mat2 R = mat2(0.8, 0.6, -0.6, 0.8);
    vec2 q = R * p;
    vec2 w = vec2(g_fbm(q * 0.5 + 13.1, 2), g_fbm(q * 0.5 + 71.7, 2)) - 0.5;
    return g_fbm(R * (q + w * 1.7) + 3.3, oct);
}

struct GHex { vec2 uv[3]; mat2 rot[3]; vec3 w; };

GHex g_hexTile(vec2 uv) {
    GHex h;
    vec2 st = uv * 1.6;
    vec2 sk = vec2(st.x, -0.57735027 * st.x + 1.15470054 * st.y);
    vec2 base = floor(sk);
    vec3 t = vec3(fract(sk), 0.0);
    t.z = 1.0 - t.x - t.y;
    float s = step(0.0, -t.z), s2 = 2.0 * s - 1.0;
    h.w = vec3(-t.z * s2, s - t.y * s2, s - t.x * s2);
    vec2 v[3] = vec2[3](base + vec2(s, s), base + vec2(s, 1.0 - s), base + vec2(1.0 - s, s));
    for (int i = 0; i < 3; ++i) {
        uint r = hash2(uvec2(ivec2(v[i]) + 32768));
        float ang = float(r & 0xFFFFu) * (6.2831853 / 65536.0);
        vec2 off = vec2(float((r >> 16) & 0xFFu), float(r >> 24)) / 256.0;
        float c = cos(ang), sn = sin(ang);
        mat2 R = mat2(c, sn, -sn, c);
        h.uv[i] = R * uv + off * 7.0;
        h.rot[i] = transpose(R);
    }
    return h;
}

vec3 g_hexWeights(vec3 w, vec3 lum) {
    vec3 W = w * w * w * (0.35 + lum);
    W = W * W;
    return W / max(W.x + W.y + W.z, 1e-6);
}

// One scanned layer at p: albedo, tangent-space normal offset (x along +X, y along +Z), occlusion,
// roughness.
// One planar projection of a layer, hex-tiled: pc = coordinates in the projection plane, gMaj /
// gMin = the ray footprint's axes in that plane (anisotropic filtering).
void g_proj(uint ia, int l, vec2 pc, vec2 gMaj, vec2 gMin, out vec3 alb, out vec2 nxy, out float occ, out float rough) {
    float tile = G_TILE[l];
    GHex hx = g_hexTile(pc / tile + float(l) * 0.37);
    vec2 dx[3], dy[3];
    for (int i = 0; i < 3; ++i) {
        mat2 R = transpose(hx.rot[i]);
        dx[i] = R * (gMaj / tile);
        dy[i] = R * (gMin / tile);
    }
    vec3 a[3];
    vec3 lum;
    for (int i = 0; i < 3; ++i) {
        a[i] = textureGrad(textures[nonuniformEXT(ia)], hx.uv[i], dx[i], dy[i]).rgb;
        lum[i] = dot(a[i], vec3(0.3, 0.5, 0.2));
    }
    vec3 w = g_hexWeights(hx.w, lum);
    alb = (a[0] * w.x + a[1] * w.y + a[2] * w.z) * G_GAIN[l];
    if (l == 10) {
        // sparse grassy soil: its orange taken to the Wimmera's red-brown loam
        float y = dot(alb, vec3(0.2126, 0.7152, 0.0722));
        alb = mix(vec3(y), alb, 0.55) * vec3(1.08, 0.98, 0.88);
    }
    if (l == 4) {
        // the arid soil scan is a deep, saturated red: keep its detail (luminance), give it the
        // red-brown of the dirt along Wimmera roads (orange-brown in the sun)
        float y = dot(alb, vec3(0.2126, 0.7152, 0.0722));
        alb = clamp(y, 0.0, 0.08) * vec3(7.0, 5.4, 3.7); // (duller ochre-buff)
    }
    if (l == 3) {
        // the gravel: crushed, iron-stained rock of the shoulders, warm
        // crushed rock: grey, a touch warm
        float gy = dot(alb, vec3(0.2126, 0.7152, 0.0722));
        alb = mix(vec3(gy), alb, 0.35) * vec3(1.1, 0.96, 0.84);
    }
    if (l == 2) {
        // the clay scan is a saturated mustard: keep only its light and shade, softened, in the
        // dull red-brown of Wimmera clay loam
        float y = dot(alb, vec3(0.2126, 0.7152, 0.0722));
        alb = mix(vec3(0.2), vec3(y), 0.6) * vec3(1.05, 0.8, 0.62);
    }
    if (l == 1) {
        // ploughed soil: red-brown, not the scan's grey-brown
        alb *= vec3(1.0, 0.95, 0.86);
    }
    nxy = vec2(0.0);
    occ = 0.0;
    rough = 0.0;
    float ws = 0.0;
    for (int i = 0; i < 3; ++i) {
        if (w[i] < 0.01) continue;
        vec2 nt = textureGrad(textures[nonuniformEXT(ia + 1u)], hx.uv[i], dx[i], dy[i]).rg * 2.0 - 1.0;
        nxy += (hx.rot[i] * nt) * w[i];
        vec3 orm = textureGrad(textures[nonuniformEXT(ia + 2u)], hx.uv[i], dx[i], dy[i]).rgb;
        occ += orm.r * w[i];
        rough += orm.g * w[i];
        ws += w[i];
    }
    occ /= max(ws, 1e-4);
    rough /= max(ws, 1e-4);
    if (l == 4) nxy *= 0.5;
    if (l == 2) nxy *= 0.1; // (the scan's dune-like ripples: bare clay ground is flat and crusted)
    if (l == 3) nxy *= 0.35; // (crushed rock packed flat by traffic: fine relief, no cobbles)
    // bare dry soil is dead matte (the scan's roughness gave packed earth a sheen against the sun)
    if (l == 10) rough = max(rough, 0.93);
}

// One scanned layer at p: triplanar on slopes (a top-down projection smears down revetments and
// banks), plain top-down on level ground. nofs: the normal map's offset in world space.
void g_layer(uint first, int l, vec3 p, vec3 n, vec3 maj, vec3 mnr, out vec3 alb, out vec3 nofs, out float occ, out float rough) {
    uint ia = first + uint(l) * 3u;
    vec3 tw = pow(abs(n), vec3(4.0));
    tw /= tw.x + tw.y + tw.z;
    alb = vec3(0.0);
    nofs = vec3(0.0);
    occ = 0.0;
    rough = 0.0;
    vec3 a;
    vec2 nx;
    float o, r;
    if (tw.y > 0.02) {
        g_proj(ia, l, p.xz, maj.xz, mnr.xz, a, nx, o, r);
        alb += a * tw.y; nofs += vec3(nx.x, 0.0, nx.y) * tw.y; occ += o * tw.y; rough += r * tw.y;
    }
    if (tw.x > 0.02) {
        g_proj(ia, l, p.zy, maj.zy, mnr.zy, a, nx, o, r);
        alb += a * tw.x; nofs += vec3(0.0, nx.y, nx.x) * tw.x; occ += o * tw.x; rough += r * tw.x;
    }
    if (tw.z > 0.02) {
        g_proj(ia, l, p.xy, maj.xy, mnr.xy, a, nx, o, r);
        alb += a * tw.z; nofs += vec3(nx.x, nx.y, 0.0) * tw.z; occ += o * tw.z; rough += r * tw.z;
    }
    // (the scans' tiling shows as chevrons on a steep cut bank, projected from the side: there
    // the bank is a plain face of earth, its colour the scan's average, a little of its detail)
    float side = 1.0 - smoothstep(0.35, 0.8, tw.y);
    if (side > 0.0) {
        vec3 avg = textureLod(textures[nonuniformEXT(ia)], vec2(0.5), 20.0).rgb * G_GAIN[l];
        alb = mix(alb, avg * mix(0.85, 1.1, g_fbm(p.xz * 0.7 + p.y * 1.3, 3)), side * 0.75);
        nofs *= 1.0 - 0.6 * side;
    }
}

// ---------------------------------------------------------------- grass variance
// Spring flowers in the grass (April): dandelions, white clover, purple henbit. Small dots in a
// jittered grid; where the pixel is wider than a flower they fade to their average colour.
vec3 g_flowers(vec2 xz, float footprint, float density, out float cover) {
    const float CELL = 0.11;
    vec2 c = floor(xz / CELL);
    vec2 f = xz / CELL - c;
    float h = g_hash(c + 71.0);
    float kind = g_hash(c + 13.0);
    vec3 col = kind < 0.55 ? vec3(0.95, 0.72, 0.04) : (kind < 0.85 ? vec3(0.92, 0.92, 0.86) : vec3(0.55, 0.25, 0.55));
    float r = mix(0.12, 0.3, g_hash(c + 5.0));
    vec2 o = vec2(g_hash(c + 2.0), g_hash(c + 9.0)) * (1.0 - 2.0 * r) + r;
    float sharp = 1.0 - smoothstep(r * 0.7, r, length(f - o));
    float avg = 3.14 * r * r;
    float near = smoothstep(CELL * 0.8, CELL * 0.25, footprint);
    cover = step(h, density) * mix(avg, sharp, near);
    return col;
}

// What a land-use code shows: (primary layer, secondary layer, secondary amount, noise scale).
void g_code(uint code, out int a, out int b, out float amt, out float scale) {
    // (RealisticDrive src/world.rs `Code`)
    a = 0; b = 10; amt = 0.3; scale = 0.08;
    if (code == 0u) { a = 0; b = 10; amt = 0.15; scale = 0.025; }      // pasture: dry grass, a little red soil showing through (broad, soft patches)
    else if (code == 1u) { a = 1; b = 4; amt = 0.3; scale = 0.05; }    // fallow, ploughed
    else if (code == 2u) { a = 12; b = 1; amt = 0.18; scale = 0.02; }  // wheat stubble over the soil (broad, soft soil patches)
    else if (code == 3u) { a = 4; b = 3; amt = 0.3; scale = 0.35; }    // shoulder: packed red-brown laterite, crushed rock showing through
    else if (code == 4u) { a = 2; b = 3; amt = 0.35; scale = 0.12; }   // bare red-brown dirt: graded verge, fence lines
    else if (code == 5u) { a = 4; b = 3; amt = 0.3; scale = 0.35; }    // under the seal (the road mesh covers it): its 1 m cells stair-step past the seal edge, so they show as shoulder
    else if (code == 6u) { a = 6; b = 7; amt = 0.45; scale = 0.1; }    // litter of bark and leaves under the gums
    else if (code == 7u) { a = 0; b = 7; amt = 0.45; scale = 0.09; }   // the road reserve's long grass, dead tussocks
    else if (code == 8u) { a = 4; b = 10; amt = 0.5; scale = 0.15; }   // farm track
    else if (code == 9u) { a = 9; b = 10; amt = 0.3; scale = 0.1; }    // granite outcrop
    else if (code == 10u) { a = 10; b = 0; amt = 0.35; scale = 0.1; }  // thin grass on poor soil
    else if (code == 11u) { a = 11; b = 3; amt = 0.25; scale = 0.1; }  // pebbles
    else if (code == 12u) { a = 2; b = 11; amt = 0.3; scale = 0.1; }   // standing water (its bed: shaded over below)
    else if (code == 13u) { a = 11; b = 2; amt = 0.35; scale = 0.12; } // a creek's bed: grey sand and gravel
    else if (code == 14u) { a = 3; b = 11; amt = 0.3; scale = 0.2; }   // a shire road's limestone gravel
}

// The dry grass layer (lawn.glsl) on each code: its amount (0..1) and height (x the baked
// blades). Encoded for hit.rchit as floor(height x 10) + amount x 0.999.
float g_lawnOf(uint code, vec2 xz) {
    float n = g_fbm(xz * 0.05 + 4.0, 3);
    float amount = 0.0, tall = 1.0;
    if (code == 0u) {
        amount = mix(0.82, 0.97, n) * (1.0 - 0.85 * smoothstep(0.58, 0.66, g_fbmw(xz / 22.0 + 1.0, 3))); // (grazed bare patches)
        tall = mix(0.45, 1.1, g_fbm(xz * 0.11 + 9.0, 3));
    }
    else if (code == 7u) { amount = mix(0.75, 1.0, n); tall = mix(0.9, 1.6, g_fbm(xz * 0.09 + 2.0, 3)); }
    else if (code == 2u) { amount = 0.85; tall = 0.4; }
    else if (code == 10u) { amount = 0.45; tall = 0.7; }
    else if (code == 6u) { amount = 0.25; tall = 0.8; }
    else if (code == 4u) { amount = 0.12 * n; tall = 0.7; }
    if (amount <= 0.0) return 0.0;
    return floor(tall * 10.0) + amount * 0.999;
}

// The ground at world point p (normal n, in/out). footprint: the ray cone's width at the hit.
void groundShade(Material mat, vec3 p, inout vec3 n, float footprint, uint seed, out vec3 albedo, out float rough, out float ao, out float lawn) {
    vec4 ex = mat.baseColor;
    // Land-use boundaries: warped by noise (no pixel staircase), and dithered by a fraction of a
    // metre per sample so that DLSS / TAA blends across them.
    vec2 warp = (vec2(g_fbm(p.xz * 0.3, 3), g_fbm(p.xz * 0.3 + 31.7, 3)) - 0.5) * 1.6;
    uint s = seed;
    // a tent of one texel each way: the stochastic equivalent of bilinear filtering of the codes
    vec2 jit = vec2(rnd(s) + rnd(s), rnd(s) + rnd(s)) - 1.0;
    vec2 q = p.xz + warp + jit - ex.xy;
    ivec2 ij = clamp(ivec2(floor(q)), ivec2(0), ivec2(ex.zw) - 1);
    uint code = uint(texelFetch(textures[nonuniformEXT(mat.texBase)], ij, 0).r * 255.0 + 0.5);
    // hard ground (concrete, asphalt, gravel, ballast) keeps a crisp edge: across any boundary
    // that has hard ground on either side, the map is read without the metre of jitter (only a
    // slight warp), so neither side smears over the other as a pale halo
    {
        ivec2 ij0 = clamp(ivec2(floor(p.xz + warp * 0.2 - ex.xy)), ivec2(0), ivec2(ex.zw) - 1);
        uint c0 = uint(texelFetch(textures[nonuniformEXT(mat.texBase)], ij0, 0).r * 255.0 + 0.5);
        bool h0 = c0 == 5u;
        bool h1 = code == 5u; // (the shoulder fades into the verge: only the seal keeps a hard edge)
        if (c0 != code && (h0 || h1)) code = c0;
    }
    // the dry grass layer's blades (lawn.glsl): how much, how tall
    lawn = g_lawnOf(code, p.xz);
    // (nothing grows thick on a steep cut bank: its blades stood out as shelves)
    lawn *= smoothstep(0.88, 0.97, n.y);

    int la, lb;
    float amt, scale;
    g_code(code, la, lb, amt, scale);
    float mixN = g_fbmw(p.xz * scale + 5.3, 4);
    float wb = smoothstep(0.5 - 0.25, 0.5 + 0.25, mixN + (amt - 0.5));
    if (la == lb) wb = 0.0;

    // the footprint on the surface: stretched along the ray's direction by 1 / cos(view angle)
    vec3 D = gl_WorldRayDirectionEXT;
    float cosv = max(abs(dot(n, D)), 0.02);
    vec3 along = D - n * dot(D, n);
    along = dot(along, along) > 1e-8 ? normalize(along) : normalize(cross(n, vec3(0.0, 0.0, 1.0)) + 1e-4);
    vec3 maj = along * footprint / cosv;
    vec3 mnr = cross(n, along) * footprint;
    vec3 aA, aB = vec3(0.0);
    vec3 nA, nB = vec3(0.0);
    float oA, oB = 1.0, rA, rB = 1.0;
    g_layer(mat.texNormal, la, p, n, maj, mnr, aA, nA, oA, rA);
    if (wb > 0.01) g_layer(mat.texNormal, lb, p, n, maj, mnr, aB, nB, oB, rB);
    // height-based blend: the taller (brighter, less occluded) layer wins near the transition
    float hA = dot(aA, vec3(0.3, 0.5, 0.2)) * 3.0 + oA * 0.5;
    float hB = dot(aB, vec3(0.3, 0.5, 0.2)) * 3.0 + oB * 0.5;
    float kA = pow((1.0 - wb) * (hA + 0.4), 3.0), kB = pow(wb * (hB + 0.4), 3.0);
    float k = kB / max(kA + kB, 1e-9);
    albedo = mix(aA, aB, k);
    vec3 nofs = mix(nA, nB, k);
    ao = mix(oA, oB, k);
    rough = mix(rA, rB, k);
    if (code == 0u || code == 2u || code == 7u || code == 10u) {
        // summer in the Wimmera: everything cured to straw, gold, silver-grey and dead brown,
        // drifting over metres and tens of metres; a little green left where water lies (the
        // table drains) and around the gums
        // (the dried-grass scan is an olive green: cured Wimmera grass is straw, so keep its light and
        // shade and give it the straw's colour, a little brighter)
        float lum = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
        albedo = mix(albedo, vec3(lum) * vec3(1.6, 1.35, 0.9), 0.6);
        float t1 = g_fbm(p.xz * 0.35 + 3.0, 3), t2 = g_fbm(p.xz * 0.045 + 11.0, 3), t3 = g_fbm(p.xz * 1.7 + 5.0, 2);
        vec3 gold = vec3(1.10, 0.98, 0.70), silver = vec3(0.92, 0.90, 0.84), dead = vec3(0.70, 0.60, 0.48);
        vec3 tint = mix(gold, silver, smoothstep(0.35, 0.7, t2));
        tint = mix(tint, dead, smoothstep(0.55, 0.8, t1) * 0.7);
        tint *= mix(0.88, 1.1, t3);
        // stands of weathered grey-brown and bleached silver among the gold (tens of metres)
        float zone = g_fbmw(p.xz / 38.0 + 5.0, 3);
        tint = mix(tint, vec3(0.80, 0.74, 0.64), smoothstep(0.55, 0.7, zone) * 0.7);
        tint = mix(tint, vec3(1.0, 0.98, 0.92), smoothstep(0.42, 0.3, zone) * 0.5);
        // and at the scale of whole paddocks (hundreds of metres): grazed-down grey-brown pasture,
        // bleached slopes, so the far land is not one even gold sheet
        float big = g_fbmw(p.xz / 260.0 + 17.0, 3);
        tint = mix(tint, vec3(0.70, 0.62, 0.52), smoothstep(0.5, 0.68, big) * 0.75);
        tint = mix(tint, vec3(1.05, 1.02, 0.96), smoothstep(0.42, 0.28, big) * 0.6);
        // bare, grazed ground showing in patches (seen from afar as darker brown blotches)
        float bare = smoothstep(0.6, 0.7, g_fbmw(p.xz / 70.0 + 3.0, 3)) * (code == 0u ? 1.0 : code == 2u ? 0.7 : 0.4);
        albedo = mix(albedo * tint, vec3(0.20, 0.13, 0.08), bare * 0.55);
        tint = vec3(1.0);
        albedo *= tint;
        // wheat stubble: rows 0.18 m apart along the paddock (x), cut stalks catching the light,
        // and the header's trails of straw every 9 to 12 m
        if (code == 2u) {
            float row = abs(fract(p.x / 0.18) - 0.5) * 2.0;
            float stalks = mix(1.0, mix(0.8, 1.15, smoothstep(0.3, 0.6, row)), smoothstep(0.06, 0.02, footprint));
            // the header's straw trails: streaks along the paddock (z), irregular, not a regular stripe
            float trail = smoothstep(0.62, 0.85, g_fbmw(vec2(p.x * 0.09, p.z * 0.025) + 41.0, 3));
            albedo *= stalks * mix(0.95, 1.15, trail);
            // stubble is pale: cut straw, bleached
            albedo = mix(albedo, vec3(dot(albedo, vec3(0.33))) * vec3(1.25, 1.1, 0.8), 0.45) * 1.25;
        }
        // the road's edge: grazed, dusty, the red soil showing
        if (code == 7u) {
            float worn = smoothstep(0.62, 0.82, g_fbm(p.xz * 0.9 + 7.0, 3));
            albedo = mix(albedo, vec3(0.20, 0.11, 0.06) * mix(0.8, 1.2, g_fbm(p.xz * 6.0, 2)), worn * 0.5);
            rough = mix(rough, 1.0, worn);
        }
    }

    // gravel ground and roadsides: patches of finer pebbles, bare soil, darker damp ground and
    // weeds at the edges, so a strip of gravel never reads as one flat colour
    if (code == 3u || code == 8u) {
        float pat = g_fbm(p.xz * 0.6 + 71.0, 3);
        float big = g_fbm(p.xz * 0.08 + 13.0, 3);
        albedo *= mix(0.78, 1.18, big);
        albedo = mix(albedo, albedo * vec3(1.04, 1.0, 0.9), smoothstep(0.55, 0.75, pat));      // dry, sandy
        float damp = smoothstep(0.62, 0.8, g_fbm(p.xz * 0.25 + 5.0, 3));
        albedo *= 1.0 - 0.12 * damp;                                                             // compacted, darker
        rough = mix(rough, code == 10u ? 0.9 : 0.75, damp);
        float weed = smoothstep(0.7, 0.82, g_fbm(p.xz * 1.7 + 29.0, 3));
        albedo = mix(albedo, vec3(0.20, 0.16, 0.08), weed * 0.5);                                // dry weeds
        float stones = step(0.86, g_hash(floor(p.xz * 9.0) + 3.0)) * smoothstep(footprint * 9.0, 0.0, 0.6);
        albedo = mix(albedo, albedo * mix(0.6, 1.4, g_hash(floor(p.xz * 9.0) + 8.0)), stones * 0.6); // the odd bigger stone
    }

    // ploughed / cultivated fallow: furrows 0.3 m apart along the paddock (z), the cultivator's
    // passes every ~11 m, clods, and wetter/drier and redder/greyer drifts across the paddock
    if (code == 1u) {
        float fur = abs(fract(p.x / 0.3) - 0.5) * 2.0;
        float near = smoothstep(0.08, 0.02, footprint);
        albedo *= mix(1.0, mix(0.72, 1.12, smoothstep(0.2, 0.7, fur)), near);
        nofs.x += (fur - 0.5) * 0.5 * near;
        // the cultivator's passes: narrow, irregular, overlapping streaks along the paddock
        float pass = smoothstep(0.6, 0.8, g_fbmw(vec2(p.x * 0.35, p.z * 0.01) + 17.0, 3));
        albedo *= mix(1.0, 0.86, pass);
        float drift = g_fbmw(p.xz * 0.006 + 3.0, 3);
        albedo *= mix(vec3(0.82, 0.86, 0.9), vec3(1.12, 1.0, 0.88), drift);
        albedo *= mix(0.85, 1.1, g_fbmw(p.xz * 0.04 + 8.0, 3));
    }
    // large-scale variation so the ground does not read as one flat colour from a distance
    float big = g_fbmw(p.xz * 0.012 + 9.0, 3);
    albedo *= mix(0.86, 1.12, big);
    nofs -= n * dot(nofs, n);
    n = normalize(n * sqrt(max(1.0 - dot(nofs, nofs), 0.05)) + nofs);
    // standing water (a creek's pool, a dam): brown with the clay it holds, still, a mirror for
    // the sky and the trees; a ruffle on it in the breeze, rings in the rain
    // (under the water (its own surface, scene.rs): soft wet clay, dark; at the margins where
    // the level has dropped, cracked mud drying pale)
    if (code == 12u) {
        float sh = g_fbm(p.xz * 0.6, 2);
        // (lighter than it looks through deep water: in the shallows it shows through, and
        // the edge pales; the deep is the water's own colour, its absorption)
        albedo = vec3(0.2, 0.15, 0.1) * mix(0.85, 1.15, sh);
        rough = 0.35;
        lawn = 0.0;
        return;
    }
    // a shire road: pale buff crushed limestone, paler and dustier in the wheel tracks, loose
    // stone in the windrows between and at the edges
    if (code == 14u) {
        float y = dot(albedo, vec3(0.3, 0.5, 0.2));
        float wear = g_fbm(p.xz * vec2(0.4, 0.4) + 3.0, 3);
        albedo = mix(vec3(y) * vec3(1.2, 1.02, 0.8), vec3(0.50, 0.41, 0.29), 0.75) * mix(0.9, 1.12, wear);
        rough = 0.92;
    }
    // a creek's bed: grey sand, paler where it has dried
    if (code == 13u) {
        float y = dot(albedo, vec3(0.3, 0.5, 0.2));
        albedo = mix(vec3(y) * vec3(1.05, 1.0, 0.92), vec3(0.40, 0.37, 0.32) * mix(0.85, 1.1, g_fbm(p.xz * 1.3, 2)), 0.8);
    }
    // wet (g.weather.x): soil and gravel go dark and take a sheen; grass less so
    float wetG = g.weather.x;
    if (wetG > 0.0) {
        // (straw, stubble and dry grass soak it up and go dark too: wet straw is a dull brown,
        // not a pale gold)
        // (dry grass goes dark only while it is soaked by rain falling; as the ground dries after
        // it, the grass is straw again long before the soil is)
        float bare = (code == 3u || code == 4u || code == 5u || code == 8u || code == 1u) ? 1.0 : 0.45 + 0.35 * g.weather.y;
        albedo *= mix(1.0, 0.55, wetG * bare);
        rough = mix(rough, 0.35, wetG * bare * 0.8);
    }
}

#endif
