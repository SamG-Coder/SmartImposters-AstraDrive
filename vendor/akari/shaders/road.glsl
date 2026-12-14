// Asphalt roads (MAT_ROAD): the asphalt scan, with scanned Megascans decals (cracks, repair
// patches, potholes) scattered along it, plus the large-scale wear of a used country road:
// resurfaced stretches of different age, polished wheel paths, the occasional long utility-cut
// patch, bites out of the edge with dust and grit, manhole covers, worn paint, damp ruts.
//
// Mesh contract (crates/town): uv = (metres across from the centre line, left positive;
// metres along the road), colour stream = (half width, kind, seed). Kinds: 0 street / lane,
// 1 prefectural road (dashed centre line), 2 old road, 3 school road, 4 Australian rural highway
// (RealisticDrive: spray seal, white edge lines, a 3 m on / 9 m off broken centre line), 5 the same
// road damaged (RealisticDrive potholes.rs: a fine patch of mesh where the seal has failed).
// Kinds 4 and 5 carry dust in the seed's fraction: z = seed + 0.02 + 0.96 dust. Kind 5's stream is
// (cracking 0..1, 5.5 + 4 x removal (m), seed + dust), its half width 3.5 m: the removal is how much
// of the pavement is gone (below zero, a repair standing proud): chips (0-6 mm), the top coat, then
// the crushed-rock base. Layers are shaded by it, so a broken edge shows them in section.
// The material's textures are the asphalt scan (B, N, ORM consecutive from texBase); the decals
// follow from texEmissive, 3 textures each (colour + opacity, normal, AO / roughness / height),
// cracks first, then patches, then potholes. emissive = (cracks, patches, potholes) counts,
// baseColor.xyz = their sizes in metres (square).
#ifndef ROAD_GLSL
#define ROAD_GLSL

#include "ground.glsl"

float r_hash1(float x) { return fract(sin(x * 127.1 + 311.7) * 43758.5453); }
float r_hash2(vec2 p) { return g_hash(p); }
float r_noise1(float x) {
    float i = floor(x), f = fract(x);
    return mix(r_hash1(i), r_hash1(i + 1.0), f * f * (3.0 - 2.0 * f));
}

// Distance to the nearest cell edge of a jittered grid (Voronoi F2 - F1): crack networks.
float r_cellEdge(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    float d1 = 8.0, d2 = 8.0;
    vec2 m1 = vec2(0.0);
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            vec2 g = vec2(x, y);
            vec2 o = vec2(g_hash(i + g), g_hash(i + g + 17.3));
            vec2 r = g + o - f;
            float d = dot(r, r);
            if (d < d1) { d2 = d1; d1 = d; m1 = r; } else if (d < d2) d2 = d;
        }
    }
    return sqrt(d2) - sqrt(d1);
}

// A crack line of width w (m) at distance d: coverage, faded to its average where the pixel
// footprint is wider than the crack.
float r_crack(float d, float w, float footprint) {
    float sharp = 1.0 - smoothstep(w * 0.5, w * 0.5 + max(footprint * 0.5, 0.003), d);
    float avg = clamp(w / max(footprint, 1e-4), 0.0, 1.0) * step(d, footprint);
    return footprint > w * 2.0 ? avg * 0.6 : sharp;
}

// One decal (index k) centred at c in road coordinates, turned by ang, `size` metres square:
// blends its colour, normal, roughness and occlusion in by its opacity.
void r_decal(uint first, int k, vec2 rc, vec2 dDx, vec2 dDy, vec2 c, float ang, float size, float tint,
             inout vec3 alb, inout vec2 nOfs, inout float rough, inout float ao) {
    float cs = cos(ang), sn = sin(ang);
    mat2 R = mat2(cs, -sn, sn, cs); // road -> decal
    vec2 uv = R * (rc - c) / size + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return;
    uint ic = first + uint(k) * 3u;
    vec2 gx = R * dDx / size, gy = R * dDy / size;
    vec4 col = textureGrad(textures[nonuniformEXT(ic)], uv, gx, gy);
    float o = col.a;
    if (o < 0.004) return;
    vec2 nt = textureGrad(textures[nonuniformEXT(ic + 1u)], uv, gx, gy).rg * 2.0 - 1.0;
    vec3 d = textureGrad(textures[nonuniformEXT(ic + 2u)], uv, gx, gy).rgb;
    // the decal's normal is in its own frame: back into the road's (ground x / z) frame
    nt = transpose(R) * nt;
    vec3 dc = col.rgb;
    float dl = dot(dc, vec3(0.2126, 0.7152, 0.0722));
    dc = mix(vec3(dl), dc, 0.35) * tint; // keep its tones, lose the scan's colour cast
    alb = mix(alb, dc, o);
    nOfs = mix(nOfs, nt, o);
    rough = mix(rough, d.g, o);
    ao *= mix(1.0, d.r, o);
}

// The shoulder as the ground has it (ground.glsl code 3: packed red-brown laterite with crushed rock
// showing through), from the ground's scans (RealisticDrive: the road material's texOcclusion is
// the ground's first layer).
void r_shoulder(Material mat, vec2 xz, vec2 gMaj, vec2 gMin, out vec3 alb, out vec2 nxy, out float occ, out float rough) {
    uint gf = mat.texOcclusion;
    vec3 aA, aB;
    vec2 nA, nB;
    float oA, oB, rA, rB;
    g_proj(gf + 4u * 3u, 4, xz, gMaj, gMin, aA, nA, oA, rA);
    g_proj(gf + 3u * 3u, 3, xz, gMaj, gMin, aB, nB, oB, rB);
    float wb = smoothstep(0.25, 0.75, g_fbmw(xz * 0.35 + 5.3, 4) + (0.3 - 0.5));
    float hA = dot(aA, vec3(0.3, 0.5, 0.2)) * 3.0 + oA * 0.5;
    float hB = dot(aB, vec3(0.3, 0.5, 0.2)) * 3.0 + oB * 0.5;
    float kA = pow((1.0 - wb) * (hA + 0.4), 3.0), kB = pow(wb * (hB + 0.4), 3.0);
    float k = kB / max(kA + kB, 1e-9);
    alb = mix(aA, aB, k);
    nxy = mix(nA, nB, k);
    occ = mix(oA, oB, k);
    rough = mix(rA, rB, k);
}

// Crushed rock (the road's base, the shoulder's gravel), from the ground's gravel scan.
void r_rock(Material mat, vec2 xz, vec2 gMaj, vec2 gMin, out vec3 alb, out vec2 nxy, out float occ, out float rough) {
    g_proj(mat.texOcclusion + 3u * 3u, 3, xz, gMaj, gMin, alb, nxy, occ, rough);
}

void roadShade(Material mat, vec3 p, vec2 rc, vec2 dDx, vec2 dDy, vec3 info, inout vec3 n, float footprint, out vec3 alb, out float rough, out float ao, out float metal) {
    float a = rc.x;          // across (m), left positive
    float v = rc.y;          // along (m)
    float hw = info.x;
    int kind = info.y > 4.9 ? 5 : int(info.y + 0.5);
    float seed = info.z;
    float dustA = 0.0, rm = 0.0, crackA = 0.0;
    if (kind >= 4) {
        seed = floor(info.z + 0.005);
        dustA = clamp((info.z - seed - 0.02) / 0.96, 0.0, 1.0);
    }
    if (kind == 5) {
        hw = 3.5;
        rm = (info.y - 5.5) * 0.25;
        crackA = clamp(info.x, 0.0, 1.0);
    }
    bool sprayed = kind == 4 || kind == 5;
    // (a broken edge or a plate's side: the scan and noise are laid on its own plane, not
    // projected from above, where they would streak down it)
    vec2 pp = p.xz;
    bool wall = kind == 5 && abs(n.y) < 0.6;
    if (wall) {
        vec3 t1 = normalize(cross(n, vec3(0.0, 1.0, 0.0)));
        pp = vec2(dot(p, t1), p.y);
    }
    float aa = abs(a);
    float edge = hw - aa;    // distance in from the road edge

    // ---- the asphalt scan, hex-tiled in world space (no repeats along the road)
    vec3 D = gl_WorldRayDirectionEXT;
    float cosv = max(abs(dot(n, D)), 0.02);
    vec3 along = D - n * dot(D, n);
    along = dot(along, along) > 1e-8 ? normalize(along) : vec3(1.0, 0.0, 0.0);
    vec2 gMaj = (along * footprint / cosv).xz, gMin = (cross(n, along) * footprint).xz;
    vec2 nxy;
    float occ, rgh;
    if (wall) { gMaj = vec2(footprint, 0.0); gMin = vec2(0.0, footprint); }
    g_proj(mat.texBase, 5, pp, gMaj, gMin, alb, nxy, occ, rgh);
    rough = rgh;
    ao = occ;
    metal = 0.0;
    vec2 nOfs = nxy;

    // ---- age: stretches resurfaced at different times (darker, smoother when new; greyer and
    // more open-textured when old), with a long-wave tone change along each stretch
    float seg = floor((v + r_hash1(seed) * 60.0) / mix(35.0, 90.0, r_hash1(seed + 3.0)));
    float age = r_hash1(seg * 7.13 + seed * 3.1);                    // 0 new .. 1 old
    float lum = dot(alb, vec3(0.2126, 0.7152, 0.0722));
    alb = mix(vec3(lum), alb, 0.5);                                   // asphalt is nearly grey
    alb *= mix(0.72, 1.18, age) * mix(0.93, 1.07, g_fbm(pp * 0.02 + seed, 2));
    alb = mix(alb, alb * vec3(1.03, 1.0, 0.95), age * 0.6);         // old asphalt bleaches warm
    rough = mix(0.55, 0.92, age) * mix(0.9, 1.05, rgh);
    nOfs *= mix(0.7, 1.25, age);
    if (sprayed) {
        // spray seal (chip seal): stone chips rolled into bitumen, grey with a warm cast from
        // the local aggregate, lighter than town asphalt, open and rough; each reseal a shade
        // apart
        alb = mix(vec3(lum), alb, 0.35) * vec3(1.08, 1.03, 0.96) * mix(1.15, 1.45, age);
        float chip = g_hash(floor(pp * 55.0) + seed);
        alb *= mix(1.0, mix(0.8, 1.3, chip), smoothstep(0.02, 0.005, footprint));
        rough = mix(0.75, 0.95, age);
        nOfs *= 1.3;
    }

    // ---- wheel paths: two per lane, polished and darkened by tyres; oil drips between them
    bool twoLane = hw >= 2.6;
    float laneC = twoLane ? hw * 0.5 : 0.0;
    float la = twoLane ? aa - laneC : a;
    float track = exp(-pow((abs(la) - 0.85) / 0.33, 2.0));
    alb *= 1.0 - (sprayed ? 0.22 : 0.12) * track; // (spray seal: the bitumen flushes up in the wheel paths)
    rough -= 0.18 * track * (1.0 - age * 0.5);
    float drip = exp(-pow(la / 0.35, 2.0)) * smoothstep(0.55, 0.85, g_fbm(vec2(v * 0.7, a * 3.0) + seed, 3));
    alb *= 1.0 - 0.35 * drip;
    rough -= 0.2 * drip;

    // ---- scanned decals: cracks, repair patches and potholes, more of them on old stretches
    float crack = 0.0;
    if (mat.texEmissive != NO_TEX && kind != 5) {
        int nC = int(mat.emissive.x + 0.5), nP = int(mat.emissive.y + 0.5), nH = int(mat.emissive.z + 0.5);
        const float CELL = 2.5;
        float dc = floor(v / CELL);
        for (int k = -1; k <= 1; ++k) {
            float c = dc + float(k);
            float h = r_hash1(c * 1.37 + seed * 7.7);
            float cage = r_hash1(floor((c * CELL + r_hash1(seed) * 60.0) / mix(35.0, 90.0, r_hash1(seed + 3.0))) * 7.13 + seed * 3.1);
            float pc = 0.3 + 0.6 * cage, pp = 0.05 + 0.1 * cage, ph = 0.02 * cage;
            int idx;
            float size, ang;
            float r1 = r_hash1(c * 2.9 + seed), r2 = r_hash1(c * 4.3 + seed + 1.0), r3 = r_hash1(c * 6.1 + seed + 2.0);
            if (h < ph && nH > 0) {
                idx = nC + nP + int(r1 * float(nH)) % nH;
                size = mat.baseColor.z * mix(0.7, 1.1, r2);
                ang = r3 * 6.2832;
            } else if (h < ph + pp && nP > 0) {
                idx = nC + int(r1 * float(nP)) % nP;
                size = mat.baseColor.y * mix(0.6, 1.2, r2);
                ang = (r3 - 0.5) * 0.3 + (r1 > 0.5 ? 1.5708 : 0.0); // cut square to the road
            } else if (h < ph + pp + pc && nC > 0) {
                idx = int(r1 * float(nC)) % nC;
                size = mat.baseColor.x * mix(1.4, 3.0, r2);
                ang = r3 * 6.2832;
            } else {
                continue;
            }
            // across: anywhere on the road, cracks favour the wheel paths and the centre joint
            float ac = (r_hash1(c * 8.3 + seed + 3.0) - 0.5) * 2.0 * max(hw - size * 0.3, 0.0);
            vec2 cen = vec2(ac, c * CELL + r_hash1(c * 9.7 + seed + 4.0) * CELL);
            r_decal(mat.texEmissive, idx, rc, dDx, dDy, cen, ang, size, mix(0.85, 1.05, cage), alb, nOfs, rough, ao);
        }
    }

    // ---- the edge: crumbling, dusty, with grit and grass creeping in
    // broken bites out of the edge here and there (most of the edge is intact), chunks loosening
    // beside them, dust and grit along the edge
    // (not on a damaged patch: its edge breaks are real)
    float bite = kind == 5 ? 0.0 : pow(g_fbm(vec2(v * 0.35, seed), 3), 3.0) * 1.6 * smoothstep(0.35, 0.8, age + 0.2);
    float chunks = step(0.6, g_fbm(vec2(v * 2.5, a * 2.5) + seed, 3));
    float crumble = max(1.0 - smoothstep(bite * 0.5, bite + 1e-3, edge), chunks * (1.0 - smoothstep(bite, bite + 0.12, edge)) * step(0.05, bite));
    // (on spray seal the edge's own fraying is the ragged seal edge above: no dark band of grit
    // where the shoulder starts)
    if (sprayed) crumble *= smoothstep(0.0, 0.03, edge);
    vec3 grit = vec3(0.17, 0.155, 0.13) * mix(0.75, 1.25, g_fbm(p.xz * 9.0, 2));
    // the seal's real edge wanders in and out of the mesh's straight one (by up to 7 cm, over a
    // metre or two, ragged at a few cm), with bites where it has crumbled
    float sealEdge = 0.02 + (g_fbm(vec2(v * 0.6, seed + 2.0), 3) - 0.5) * 0.12 + (g_fbm(vec2(v * 9.0, seed + 5.0), 2) - 0.5) * 0.03 - bite * 0.35;
    if (sprayed && edge < sealEdge && rm < 0.004) {
        // beyond it, the shoulder: the ground's own laterite and crushed rock, so the lip the mesh
        // slopes down is the shoulder's start, not a kerb; loose chips spilled at the seal's edge
        vec3 ga;
        vec2 gn;
        float go, gr;
        r_shoulder(mat, p.xz, gMaj, gMin, ga, gn, go, gr);
        float t = smoothstep(sealEdge, sealEdge - 0.025, edge);
        float spill = (1.0 - smoothstep(0.0, 0.12, sealEdge - edge)) * smoothstep(0.45, 0.7, g_fbm(p.xz * 40.0 + seed, 2));
        ga = mix(ga, alb * 0.9, spill * 0.6);
        alb = mix(alb, ga, t);
        rough = mix(rough, gr, t);
        ao = mix(ao, go, t);
        nOfs = mix(nOfs, gn * 0.5, t);
        if (t > 0.99) {
            vec3 Tg0 = abs(n.x) > 0.9 ? normalize(vec3(0.0, 0.0, 1.0) - n * n.z) : normalize(vec3(1.0, 0.0, 0.0) - n * n.x);
            vec3 Bg0 = cross(Tg0, n);
            n = normalize(Tg0 * nOfs.x + Bg0 * nOfs.y + n * sqrt(max(1.0 - dot(nOfs, nOfs), 0.05)));
            rough = clamp(rough, 0.05, 1.0);
            return;
        }
    } else if (!sprayed && edge < 0.0 && rm < 0.004) {
        vec3 ga;
        vec2 gn;
        float go, gr;
        g_proj(mat.texBase, 3, p.xz, gMaj, gMin, ga, gn, go, gr);
        float t = smoothstep(0.0, 0.1, -edge + 0.05 * (g_fbm(p.xz * 3.0 + seed, 2) - 0.5));
        alb = mix(mix(alb * 0.85, grit, 0.5), ga * vec3(1.0, 0.93, 0.8), t);
        rough = mix(0.95, gr, t);
        ao = mix(ao, go, t);
        n = normalize(n + vec3(gn.x, 0.0, gn.y) * 0.5 * t);
        return;
    }
    float dust = (1.0 - smoothstep(0.0, 0.6, edge)) * mix(0.3, 1.0, g_fbm(p.xz * 1.5, 2));
    alb = mix(alb, alb * vec3(1.15, 1.1, 1.02), dust * 0.45);
    alb = mix(alb, grit, crumble * 0.85);
    rough = mix(rough, 1.0, max(crumble, dust * 0.4));

    // ---- grooves for the cracks in the normal
    nOfs *= 1.0 - crack * 0.5;

    // ---- manhole covers in the town's streets (every 30-50 m, in a lane)
    if (kind != 1 && !sprayed) {
        float mcell = floor(v / 40.0);
        if (r_hash1(mcell * 5.3 + seed) < 0.7) {
            float mv = mcell * 40.0 + 8.0 + r_hash1(mcell + seed + 1.0) * 24.0;
            float ma = (r_hash1(mcell + seed + 2.0) - 0.5) * hw * 0.8;
            float d = length(vec2(v - mv, a - ma));
            if (d < 0.34) {
                float ring = smoothstep(0.30, 0.31, d);
                float pattern = step(0.5, fract((v - mv) * 9.0 + (a - ma) * 9.0)) * step(0.5, fract((v - mv) * 9.0 - (a - ma) * 9.0));
                alb = mix(vec3(0.055, 0.05, 0.045) * mix(0.8, 1.3, pattern), vec3(0.09, 0.085, 0.08), ring);
                rough = mix(0.45, 0.7, pattern);
                metal = 0.65 * (1.0 - ring);
                nOfs = vec2(0.0);
                crack = 0.0;
            } else if (d < 0.37) {
                alb *= 0.6; // the tar ring round the frame
            }
        }
    }

    // ---- road paint, worn: edge lines on two-lane roads and the school road, a dashed centre
    // line on the prefectural road; tyres wear it where they cross it, and it flakes
    float paint = 0.0;
    if (kind == 1 || kind == 3 || (kind == 2 && hw >= 2.4)) {
        paint = max(paint, 1.0 - smoothstep(0.075, 0.075 + footprint * 0.5, abs(aa - (hw - 0.325))));
    }
    if (kind == 1) {
        float dash = step(fract(v / 10.0), 0.5);
        paint = max(paint, dash * (1.0 - smoothstep(0.075, 0.075 + footprint * 0.5, aa)));
    }
    if (sprayed) {
        // edge lines 0.1 m wide, 0.2 m in from the seal's edge; broken centre line 3 m / 9 m
        paint = 1.0 - smoothstep(0.05, 0.05 + footprint * 0.5, abs(aa - (hw - 0.25)));
        float dash = step(fract((v + seed * 3.0) / 12.0), 0.25);
        paint = max(paint, dash * (1.0 - smoothstep(0.05, 0.05 + footprint * 0.5, aa)));
    }
    // (paint is on the chips: gone where they are, and under a repair)
    if (kind == 5) paint *= (1.0 - smoothstep(0.0012, 0.003, rm)) * (1.0 - smoothstep(-0.0001, -0.0006, rm));
    if (paint > 0.0) {
        float flake = smoothstep(0.3, 0.55, g_fbm(p.xz * 6.0 + seed * 3.0, 3) + 0.25 * (1.0 - age));
        float worn = paint * flake * (1.0 - 0.6 * track) * (1.0 - crack);
        alb = mix(alb, vec3(0.78, 0.78, 0.74) * mix(0.85, 1.0, g_fbm(p.xz * 20.0, 2)), worn);
        rough = mix(rough, 0.5, worn);
        nOfs *= 1.0 - 0.8 * worn;
    }

    // ---- a damp patch here and there in the ruts (an April shower)
    float damp = sprayed ? 0.0 : track * smoothstep(0.78, 0.9, g_fbm(p.xz * 0.12 + seed + 40.0, 3)) * (1.0 - paint);
    alb *= 1.0 - 0.45 * damp;
    rough = mix(rough, 0.08, damp);
    nOfs *= 1.0 - damp;

    // ---- damage (kind 5): the layers by how much is gone, repairs, cracks; dust on both kinds
    if (kind == 5) {
        float fine = g_fbm(pp * 40.0 + seed, 2);
        if (rm < -0.0025) {
            // cold mix: dark, fine, domed; greyer as it ages, ravelling at the edge
            float aged = g_hash(floor(pp * 0.7) + seed + 9.0);
            alb = vec3(0.026, 0.026, 0.028) * mix(0.75, 1.35, fine) * mix(1.0, 2.0, aged);
            rough = mix(0.55, 0.85, aged);
            // (open-graded: 5-10 mm stones in it, standing in the normal)
            float agg = g_fbm(pp * 140.0 + seed + 4.0, 2);
            nOfs = vec2(g_fbm(pp * 140.0 + seed + 8.0, 2) - 0.5, agg - 0.5) * 0.9;
        } else if (rm < -0.0002) {
            // a newer spray-seal patch: the same chips, darker and fresher
            alb *= 0.74 * mix(0.9, 1.1, g_fbm(pp * 4.0 + seed + 2.0, 2));
            rough = 0.88;
        } else if (rm > 0.0) {
            vec3 alb0 = alb;
            // chips gone: bare bitumen, the odd chip left in it (where the scan has a bright one)
            float keep = smoothstep(0.55, 0.75, dot(alb0, vec3(0.2126, 0.7152, 0.0722)) / max(lum, 1e-3) * 0.5 + 0.2 * g_fbm(pp * 30.0 + seed, 2));
            float bare = smoothstep(0.0012, 0.0032, rm) * (1.0 - keep * 0.8);
            alb = mix(alb, vec3(0.028, 0.027, 0.026) * mix(0.8, 1.2, fine), bare);
            rough = mix(rough, 0.32, bare);
            nOfs *= 1.0 - 0.7 * bare;
            // the coat under it: older seal, paler, its chips worn smooth
            float older = smoothstep(0.0055, 0.0075, rm);
            // (its chips worn and dusty: the same scan, paler and browner, its texture kept)
            vec3 oldSeal = alb0 * vec3(1.22, 1.16, 1.05) * mix(0.85, 1.12, g_fbm(pp * 6.0 + seed + 5.0, 2));
            alb = mix(alb, oldSeal, older);
            rough = mix(rough, 0.9, older);
            // the base: crushed rock, buff to grey-brown, loose and dusty, darker in the hollows
            float baseT = smoothstep(0.016, 0.021, rm);
            if (baseT > 0.0) {
                vec3 ga;
                vec2 gn;
                float go, gr;
                r_rock(mat, pp, gMaj, gMin, ga, gn, go, gr);
                float gl = dot(ga, vec3(0.2126, 0.7152, 0.0722));
                // (the shoulder's gravel scan, greyer and browner: crushed rock with its fines)
                // grey-brown crushed rock, a fifth of it grey aggregate
                vec3 rock = mix(vec3(gl), ga, 0.4) / max(gl, 0.05) * mix(vec3(0.17, 0.13, 0.085), vec3(0.15), 0.2) * 1.1;
                rock *= mix(0.7, 1.15, g_fbm(pp * 3.0 + seed + 7.0, 2)) * mix(0.8, 1.15, g_fbm(pp * 38.0 + seed + 13.0, 2));
                // (at the edge the base is the shoulder's own gravel, browner, with its dirt)
                {
                    vec3 sa;
                    vec2 sn;
                    float so, sr;
                    r_shoulder(mat, pp, gMaj, gMin, sa, sn, so, sr);
                    rock = mix(rock, sa, smoothstep(hw - 0.4, hw + 0.05, aa));
                }
                rock = mix(rock, vec3(0.40, 0.355, 0.29), 0.12 * smoothstep(0.03, 0.08, rm)); // dried fines settled on the floor
                // (each hole its own: greyer or redder rock, drier or damper, from one to the next)
                float hv = g_fbm(p.xz * 0.6 + seed + 31.0, 2), hv2 = g_fbm(p.xz * 0.45 + seed + 57.0, 2);
                rock *= mix(0.7, 1.15, hv);
                rock = mix(rock, vec3(dot(rock, vec3(0.333))) * vec3(0.95, 0.95, 0.97), smoothstep(0.55, 0.75, hv2) * 0.6);
                rock = mix(rock, rock * vec3(1.15, 0.85, 0.7), smoothstep(0.45, 0.25, hv2) * 0.6);
                // (damp in the low part of the floor: the base holds the water longest)
                float damp5 = smoothstep(0.04, 0.08, rm) * smoothstep(0.3, 0.55, g_fbm(pp * 2.5 + seed + 17.0, 2)) * smoothstep(0.3, 0.6, g_fbm(p.xz * 0.5 + seed + 71.0, 2) + 0.15);
                rock *= mix(1.0, 0.55, damp5);
                // crumbs of broken seal lying along the inside of the lip
                float crumbs = (1.0 - smoothstep(0.022, 0.034, rm)) * smoothstep(0.45, 0.62, g_fbm(pp * 55.0 + seed + 23.0, 2));
                rock = mix(rock, vec3(0.04, 0.04, 0.045), crumbs * 0.85);
                alb = mix(alb, rock, baseT);
                rough = mix(rough, mix(0.85, 1.0, gr) - 0.35 * damp5, baseT);
                nOfs = mix(nOfs, gn * 1.8, baseT);
                ao = mix(ao, go, baseT);
            }
            // a broken edge in section: the bitumen line just under the chips
            if (wall) {
                float bitLine = smoothstep(0.003, 0.006, rm) * (1.0 - smoothstep(0.012, 0.016, rm));
                alb = mix(alb, vec3(0.03), bitLine * 0.45);
            }
        }
        // cracking round a failure: a crazed net of blocks 8-25 cm, the cracks dark, the pale
        // fines pumped up out of them staining the seal beside them
        if (crackA > 0.01 && rm < 0.004 && !wall) {
            float ce = r_cellEdge(pp * 6.5 + seed);
            float ce2 = r_cellEdge(pp * 13.0 + seed + 3.7);
            float line = max(r_crack(ce / 6.5, 0.004, footprint), 0.6 * r_crack(ce2 / 13.0, 0.0025, footprint)) * crackA;
            float halo = (1.0 - smoothstep(0.0, 0.05, ce / 6.5)) * crackA * smoothstep(0.35, 0.6, g_fbm(pp * 3.0 + seed + 11.0, 2));
            alb = mix(alb, vec3(0.58, 0.52, 0.43), halo * 0.45);
            alb = mix(alb, vec3(0.02), line * 0.85);
            rough = mix(rough, 1.0, halo * 0.5);
            nOfs *= 1.0 - line * 0.6;
        }
    }
    if (dustA > 0.0 && !wall) {
        // fines tracked out of a hole by tyres: pale, streaky, settling in the chips' gaps
        float streak = smoothstep(0.25, 0.65, g_fbm(vec2(a * 9.0, v * 0.7) + seed + 21.0, 3));
        float settle = mix(0.5, 1.0, g_fbm(pp * 30.0 + seed, 2));
        float amt = clamp(dustA * streak * settle * 0.9, 0.0, 0.6);
        alb = mix(alb, vec3(0.40, 0.36, 0.30) * mix(0.85, 1.1, settle), amt);
        rough = mix(rough, 1.0, amt);
        nOfs *= 1.0 - 0.4 * amt;
    }

    // ---- wet (g.weather.x): a wet seal is darker and glossy, its texture half drowned; water stands
    // in the wheel ruts and the dips, and fills the potholes' floors, still or ringed by rain
    float wet = g.weather.x;
    if (wet > 0.0 && sprayed) {
        float rainNow = g.weather.y;
        alb *= mix(1.0, 0.5, wet);
        rough = mix(rough, 0.16, wet * 0.85);
        nOfs *= 1.0 - 0.6 * wet;
        // standing water: in the ruts (where tyres have worn the seal down) and in patches along them
        float film = wet * clamp(track * 0.8 + smoothstep(0.55, 0.75, g_fbm(p.xz * 0.35 + seed + 61.0, 3)) * 0.7, 0.0, 1.0) * smoothstep(0.3, 0.7, g_fbm(p.xz * 1.3 + seed + 9.0, 2));
        float pool = 0.0;
        if (kind == 5 && rm > 0.0) {
            // a pothole's floor under water to a level of its own (the bottom 40-70 % of it)
            float level = mix(0.028, 0.06, g_fbm(p.xz * 0.5 + seed + 83.0, 2));
            pool = wet * smoothstep(level - 0.004, level + 0.004, rm);
        }
        float water = max(film, pool);
        if (water > 0.0) {
            // muddy where it fills a hole, clear where it films the seal
            alb = mix(alb, mix(alb * 0.55, vec3(0.045, 0.036, 0.025), pool), water);
            rough = mix(rough, 0.025, water);
            vec2 ripple = vec2(0.0);
            if (rainNow > 0.0) {
                // rain: rings spreading from where drops hit (a few a second in each 15 cm cell)
                vec2 cell = floor(p.xz / 0.15);
                for (int k = 0; k < 4; ++k) {
                    vec2 c = cell + vec2(float(k & 1), float(k >> 1)) - 0.5;
                    float h = g_hash(c * 1.7 + 3.0);
                    float tt = fract(g.camPos.w * (0.8 + 1.5 * rainNow) + h);
                    vec2 at = (c + vec2(g_hash(c + 5.0), g_hash(c + 9.0))) * 0.15;
                    vec2 d = p.xz - at;
                    float r = length(d);
                    float ring = sin((r - tt * 0.09) * 180.0) * exp(-pow((r - tt * 0.09) / 0.012, 2.0)) * (1.0 - tt);
                    ripple += d / max(r, 1e-3) * ring * 0.25;
                }
            }
            nOfs = mix(nOfs, ripple, water);
            // (a pool's surface is level, whatever the floor under it does)
            n = normalize(mix(n, vec3(0.0, 1.0, 0.0), pool));
            wall = false;
        }
    }

    rough = clamp(rough, 0.05, 1.0);
    // (a frame for the normal offsets: off the x axis, unless the surface faces along it)
    vec3 Tg = abs(n.x) > 0.9 ? normalize(vec3(0.0, 0.0, 1.0) - n * n.z) : normalize(vec3(1.0, 0.0, 0.0) - n * n.x);
    vec3 Bg = cross(Tg, n);
    float nz = sqrt(max(1.0 - dot(nOfs, nOfs), 0.05));
    n = normalize(Tg * nOfs.x + Bg * nOfs.y + n * nz);
}

#endif
