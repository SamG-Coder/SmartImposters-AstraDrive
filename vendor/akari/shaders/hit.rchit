#version 460
#extension GL_GOOGLE_include_directive : require
#include "rt.glsl"
#include "foil.glsl"
#include "ground.glsl"
#include "road.glsl"

// Closest hit for every triangle mesh: interpolate the vertex streams, sample the material's
// textures at a ray-cone LOD, apply the normal map, and hand the surface to the ray generation
// shader (which does all the lighting).

layout(location = 0) rayPayloadInEXT Hit pl;
hitAttributeEXT vec2 bary;

#include "imp.glsl"
#include "lawn.glsl"

// UV gradients of the ray footprint's two axes on the surface (anisotropic filtering); zero
// when the mesh has no UVs (then the cone LOD is used).
vec2 gDx = vec2(0.0), gDy = vec2(0.0);
bool gGrad = false;

vec4 tex(uint i, vec2 uv, float lod) {
    if (gGrad) return textureGrad(textures[nonuniformEXT(i)], uv, gDx, gDy);
    return textureLod(textures[nonuniformEXT(i)], uv, lod);
}

// Ground the tyres have pressed (RealisticDrive mud.rs): the patch's own shape is the rut; here
// what it looks like. Churned and worn ground shows the soil (a red-brown clay loam, greyer in
// drifts) in clods and smears, the grass's blades gone; a well-driven line is bare compacted dirt,
// paler and smoother. Wet soil darkens and takes a sheen, then a film; water stands in what is
// deeper than a brim that falls the wetter it is, brown with clay, smooth and level. The tread's
// print is a soft ridging across the rut's floor where it is crisp (the mesh's 4 cm can't hold a
// 1 cm lug).
void mudShade(vec3 p, inout vec3 n, vec3 ng, float footprint, float depth, float wet, float churn, float worn, float print,
              inout vec3 alb, inout float rough, inout float ao, inout float lawn) {
    // (soil heaped up or dug out shows as soil, whatever the grass there was: a berm is not
    // grass-skinned; depth is how far below its surroundings, so a berm's is negative)
    float moved = smoothstep(0.006, 0.03, abs(depth));
    float broken = clamp(max(max(churn, worn * 1.2), moved), 0.0, 1.0);
    // the soil: red-brown, greyer in drifts, lumpy in clods (finer where it has been driven flat)
    float drift = g_fbm(p.xz * 0.15 + 13.0, 3);
    // (dry: about sRGB 110,80,58, a red-brown clay loam; greyer in drifts)
    vec3 soil = mix(vec3(0.155, 0.082, 0.044), vec3(0.15, 0.11, 0.075), smoothstep(0.35, 0.7, drift));
    float clods = g_fbm(p.xz * 22.0 + 3.0, 3);
    float crumbs = g_hash(floor(p.xz * 60.0));
    // (wet churned clay is smeared smooth, not crumbly: the crumbs and clods' relief are a dry
    // soil's)
    float lumpy = (1.0 - worn * 0.7) * (1.0 - 0.65 * clamp(max(wet, g.weather.x), 0.0, 1.0));
    soil *= mix(0.78, 1.16, clods) * mix(1.0, mix(0.85, 1.12, crumbs), lumpy * smoothstep(0.02, 0.006, footprint));
    // a compacted track: paler, smoother, a little dusty
    vec3 track = vec3(0.20, 0.13, 0.08) * mix(0.9, 1.08, g_fbm(p.xz * 3.0 + 7.0, 2));
    soil = mix(soil, track, smoothstep(0.3, 0.9, worn) * (1.0 - churn * 0.6));
    // where it shows: through the grass, more of it the more it is broken (ragged at the edges);
    // lightly pressed grass only lies flat and darker, the soil showing once it is churned
    float rag = (g_fbm(p.xz * 6.0 + 21.0, 2) - 0.5) * 0.35 + (g_fbm(p.xz * 19.0 + 4.0, 2) - 0.5) * 0.25;
    float show = smoothstep(0.3, 0.75, broken + rag);
    // (past the edge: spatter and torn turf, specks of soil thrown onto the grass around it)
    // (irregular flecks, not a grid of cells: those read as a checkerboard)
    float speck = smoothstep(0.7, 0.78, g_fbm(p.xz * 30.0 + 9.0, 2)) * smoothstep(0.05, 0.3, broken) * (1.0 - show);
    show = max(show, speck * 0.9);
    // (soil has its own surface: the ground texture's relief (the stubble's rows) does not
    // carry onto it)
    n = normalize(mix(n, ng, show));
    float pressed = smoothstep(0.03, 0.25, broken + rag * 0.5) * (1.0 - show);
    alb *= 1.0 - 0.28 * pressed;
    // (round wet mud: a dark halo where muddy water and slop have soaked the grass flat)
    float halo = smoothstep(0.005, 0.2, broken + rag * 0.3) * (1.0 - show) * clamp(max(wet, g.weather.x), 0.0, 1.0);
    alb *= 1.0 - 0.3 * halo;
    alb = mix(alb, alb * vec3(1.0, 0.85, 0.7), halo * 0.5);
    rough = mix(rough, 0.8, pressed);
    alb = mix(alb, soil, show);
    rough = mix(rough, mix(0.95, 0.85, worn), show);
    // the grass's blades lie flat or are gone where it is broken
    lawn *= 1.0 - smoothstep(0.08, 0.4, broken);
    // clods' relief, and the print's ridges across the floor (crisp prints only)
    vec2 gr = vec2(g_fbm(p.xz * 22.0 + 3.1, 3) - g_fbm(p.xz * 22.0 + 2.9, 3), g_fbm(p.xz * 22.0 + 3.0 + vec2(0.0, 0.1), 3) - clods) * 4.0;
    vec3 nofs = vec3(gr.x, 0.0, gr.y) * lumpy * show * 0.3;
    nofs -= n * dot(nofs, n);
    n = normalize(n + nofs);
    // the cavity of a rut: less of the sky reaches its floor (even a shallow one: a lip of
    // shade along its wall)
    ao *= mix(1.0, 0.62, smoothstep(0.008, 0.12, depth));
    // wet: its own, and the rain's; churned soil soaks it up more than grass
    float wetNow = clamp(max(wet, g.weather.x * (0.5 + 0.5 * show)), 0.0, 1.0);
    // dry worked soil: pale, dusty, matte (the fine dust the tyres grind up sits on top)
    float dryDust = (1.0 - smoothstep(0.1, 0.4, wetNow)) * show;
    // (bulldust: bleached grey-tan, paler than the ground it was ground from, and fanned a
    // little past the track's edge as fine powder)
    vec3 dust = vec3(0.30, 0.25, 0.185) * mix(0.88, 1.1, g_fbm(p.xz * 4.0 + 17.0, 2));
    alb = mix(alb, dust, dryDust * 0.85);
    rough = mix(rough, 0.97, dryDust);
    // (wet clay: darker and redder, a chocolate brown; glossy where churned)
    // (wet clay: dark chocolate, about sRGB 70,48,34, glossy: its water film)
    // (wet churned clay loam: a dark grey-brown, its red dulled by the water and the grey of
    // the subsoil worked up into it)
    // (dark red-brown: the clay's own colour, darkened and a touch duller wet; not grey)
    vec3 wetSoil = alb * vec3(0.6, 0.62, 0.66) * 0.9 + vec3(0.004, 0.003, 0.002);
    alb = mix(alb, mix(alb * vec3(0.6, 0.55, 0.5), wetSoil, show), wetNow);
    // (a sheen where it is wet, a film only in its low pockets where the water gathers: the tops
    // of the heaps in the rain stay a duller, rougher brown)
    float low = smoothstep(0.0, 0.03, depth);
    // (a rut's walls: cut by the tyre, steep, darker and smeared shiny in the wet; they are what
    // shows a rut is deep)
    float wall = (1.0 - smoothstep(0.55, 0.9, ng.y)) * show;
    alb *= 1.0 - 0.35 * wall * (0.4 + 0.6 * wetNow);
    rough = mix(rough, 0.3, wall * wetNow);
    // (wet churned clay is smeared: a sheen all over it, glossier still in the low wet pockets)
    rough = mix(rough, mix(0.6, 0.62, show), wetNow * 0.85);
    rough = mix(rough, 0.14, smoothstep(0.55, 0.9, wetNow) * show * low);
    // standing water: deeper than the brim (22 cm dry .. 2.5 cm sodden, lower in rain)
    // standing water: in a pocket deeper than the ground round it (depth here: how far below
    // its surroundings), more readily the wetter; brown with clay, rain rings on it
    float brim = mix(0.06, 0.012, smoothstep(0.55, 1.0, wetNow)) - g.weather.y * 0.006;
    // (its edge follows the ground's contour, ragged with the mud's small lumps: the depth
    // across a triangle is only linear, a hard threshold on it cuts dead-straight edges)
    float lumps = (g_fbm(p.xz * 14.0 + 2.0, 3) - 0.5) * 0.016 + (g_fbm(p.xz * 40.0 + 8.0, 2) - 0.5) * 0.006;
    float pond = smoothstep(brim - 0.004, brim + 0.016, depth + lumps) * step(0.3, wetNow);
    if (pond > 0.0) {
        // murky: brown with suspended clay, a scum of bits and bubbles, the rain breaking it up
        float scum = smoothstep(0.62, 0.8, g_fbm(p.xz * 9.0 + 31.0, 3));
        vec3 water = vec3(0.075, 0.058, 0.040) * mix(0.8, 1.2, g_fbm(p.xz * 1.6, 2));
        water = mix(water, vec3(0.11, 0.095, 0.07), scum * 0.6);
        alb = mix(alb, water, pond);
        rough = mix(rough, mix(0.09, 0.3, scum), pond);
        vec3 wn = vec3(0.0, 1.0, 0.0);
        if (g.weather.y > 0.0) {
            // rings where drops land, a few a second in each 12 cm cell
            vec2 cell = floor(p.xz / 0.12);
            float hh = g_hash(cell * 1.7 + 3.0);
            float tt = fract(g.camPos.w * (0.8 + 1.5 * g.weather.y) + hh);
            vec2 at = (cell + vec2(g_hash(cell + 5.0), g_hash(cell + 9.0))) * 0.12;
            vec2 d = p.xz - at;
            float r = length(d);
            float ring = sin((r - tt * 0.07) * 200.0) * exp(-pow((r - tt * 0.07) / 0.01, 2.0)) * (1.0 - tt);
            wn = normalize(vec3(d.x / max(r, 1e-3) * ring * 0.25, 1.0, d.y / max(r, 1e-3) * ring * 0.25));
        }
        n = normalize(mix(n, wn, pond));
        lawn = 0.0;
    }
}

// Mud on the truck at `lp` (its own frame): the thickness the simulation left there (truckmud.rs
// grid in appRt from `tm`), blended over the surface cells round it only. 0..2.
float truckMudAt(vec3 lp, uint tm) {
    uvec3 gn = uvec3(appRt[tm + 1u], appRt[tm + 2u], appRt[tm + 3u]);
    vec3 go = vec3(uintBitsToFloat(appRt[tm + 4u]), uintBitsToFloat(appRt[tm + 5u]), uintBitsToFloat(appRt[tm + 6u]));
    float gc = uintBitsToFloat(appRt[tm + 7u]);
    vec3 gq = (lp - go) / gc - 0.5;
    ivec3 g0 = ivec3(floor(gq));
    vec3 fr = gq - vec3(g0);
    float sum = 0.0, wsum = 0.0;
    for (int c = 0; c < 8; c++) {
        ivec3 o = g0 + ivec3(c & 1, (c >> 1) & 1, (c >> 2) & 1);
        if (any(lessThan(o, ivec3(0))) || any(greaterThanEqual(uvec3(o), gn))) continue;
        uint idx = (uint(o.z) * gn.y + uint(o.y)) * gn.x + uint(o.x);
        uint v = (appRt[tm + 8u + (idx >> 2u)] >> ((idx & 3u) * 8u)) & 255u;
        if (v == 0u) continue;
        vec3 ww = mix(1.0 - fr, fr, vec3(c & 1, (c >> 1) & 1, (c >> 2) & 1));
        float wgt = ww.x * ww.y * ww.z;
        sum += wgt * float(v - 1u) / 127.0;
        wsum += wgt;
    }
    return wsum > 0.0 ? sum / wsum : 0.0;
}

void main() {
    MeshInfo m = meshes[gl_InstanceCustomIndexEXT];
    Material mat = materials[m.material];
    uvec3 tri = UVec3Ref(m.idx).v[gl_PrimitiveID];
    vec3 w = vec3(1.0 - bary.x - bary.y, bary.x, bary.y);

    Vec3Ref P = Vec3Ref(m.pos);
    vec3 p0 = P.v[tri.x], p1 = P.v[tri.y], p2 = P.v[tri.z];

    // Object motion: the same triangle and barycentrics on last frame's mesh and transform.
    if (gl_InstanceID < int(motionCount)) {
        InstMotion im = motion[gl_InstanceID];
        if (im.valid != 0u) {
            MeshInfo pm = meshes[im.prevMesh];
            uvec3 ptri = UVec3Ref(pm.idx).v[gl_PrimitiveID];
            Vec3Ref PP = Vec3Ref(pm.pos);
            vec4 op = vec4(PP.v[ptri.x] * w.x + PP.v[ptri.y] * w.y + PP.v[ptri.z] * w.z, 1.0);
            pl.prev = vec4(dot(im.r0, op), dot(im.r1, op), dot(im.r2, op), 1.0);
        }
    }
    // geometric normal in world space
    vec3 e1 = p1 - p0, e2 = p2 - p0;
    mat3 o2w = mat3(gl_ObjectToWorldEXT);
    mat3 nrmM = transpose(inverse(o2w));
    vec3 ngObj = cross(e1, e2);
    vec3 ng = normalize(nrmM * ngObj);

    vec3 n = ng;
    if (m.nrm != 0ul) {
        Vec3Ref N = Vec3Ref(m.nrm);
        n = normalize(nrmM * (N.v[tri.x] * w.x + N.v[tri.y] * w.y + N.v[tri.z] * w.z));
    }

    // Terrain with a land-use map: scanned ground layers (ground.glsl).
    if ((mat.flags & MAT_GROUND) != 0u) {
        if (dot(ng, gl_WorldRayDirectionEXT) > 0.0) { ng = -ng; n = -n; }
        vec3 wp = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT;
        vec3 alb;
        float rough, ao, lawnAmt;
        uint seed = hash2(uvec2(gl_LaunchIDEXT.x + gl_LaunchIDEXT.y * 8192u, g.frame.x * 2654435761u + uint(gl_HitTEXT * 997.0)));
        // (the mesh's own smooth normal, before the ground's texture tilts it: mud uses this)
        vec3 nMesh = n;
        groundShade(mat, wp, n, pl.cone.y + pl.cone.x * gl_HitTEXT, seed, alb, rough, ao, lawnAmt);
        // ground pressed into ruts (RealisticDrive mud.rs): its data per vertex
        if ((mat.flags & MAT_MUD) != 0u && m.col != 0ul) {
            Vec3Ref Cm = Vec3Ref(m.col);
            vec3 c0 = Cm.v[tri.x], c1 = Cm.v[tri.y], c2 = Cm.v[tri.z];
            float depth = c0.x * w.x + c1.x * w.y + c2.x * w.z;
            // (each vertex's packed values unpacked, then blended: taking the nearest vertex's
            // left 4 cm stair-steps along every edge)
            vec3 un = vec3(0.0), uz = vec3(0.0);
            for (int k = 0; k < 3; k++) {
                vec3 c = k == 0 ? c0 : (k == 1 ? c1 : c2);
                float wk = w[k];
                un += vec3(floor(c.y * 0.5) / 63.0, c.y - 2.0 * floor(c.y * 0.5), 0.0) * wk;
                uz += vec3(floor(c.z * 0.5) / 63.0, c.z - 2.0 * floor(c.z * 0.5), 0.0) * wk;
            }
            float churn = un.x, wet = un.y, print = uz.x, worn = uz.y;
            mudShade(wp, n, nMesh, pl.cone.y + pl.cone.x * gl_HitTEXT, depth, wet, churn, worn, print, alb, rough, ao, lawnAmt);
        }
        // the lawn (lawn.glsl): on the gardens' lawns, its blades 4 cm high, in the colour of the
        // ground's grass there
        float tHit = gl_HitTEXT;
        uint lawnSlot = uint(g.fog.y + 0.5);
        // the paddies' rice (lawn.glsl, its own baked tile): standing at the stage's height, in
        // its colour (young green, deep green, ripe gold, the stubble's straw)
        uint riceSlot = uint(g.fog.w + 0.5) % 4096u, seedSlot = uint(g.fog.w + 0.5) / 4096u;
        float stR = clamp(mat.metallic, 0.0, 5.0);
        // (until mid-June the young plants: their own tile, a few upright leaves a hill)
        bool young = stR < 1.55 && seedSlot > 0u;
        if (young) riceSlot = seedSlot;
        if (riceSlot > 0u && lawnAmt < 0.0 && g.opts.z == 0u) {
            float st = stR;
            float sunVis;
            bool blade;
            vec3 up = ng.y < 0.0 ? -ng : ng;
            // height, of the baked 0.9 m: seedlings 0.2 m in May, 0.9 m by late July; cut to
            // 0.13 m stubble at the harvest
            float tall = mix(0.42, 1.0, smoothstep(1.55, 2.1, st));
            tall = mix(tall, 0.15, smoothstep(3.3, 3.6, st));
            // the seedlings' tile (0.22 m baked): as planted in May, half as tall again by June
            if (young) tall = mix(0.95, 1.7, smoothstep(1.0, 1.55, st));
            vec3 colour = mix(vec3(0.060, 0.092, 0.024), vec3(0.042, 0.078, 0.018), smoothstep(1.0, 2.0, st));
            colour = mix(colour, vec3(0.16, 0.12, 0.035), smoothstep(2.45, 3.0, st));
            colour = mix(colour, vec3(0.13, 0.105, 0.06), smoothstep(3.3, 3.6, st));
            if (lawnShade(riceSlot - 1u, wp, up, -lawnAmt, tall, colour, 0.75, tHit, alb, n, ng, ao, rough, sunVis, blade)) {
                pl.sunVis = sunVis;
                if (blade) {
                    pl.t = tHit;
                    // (soaked straw and grass: darker, duller, a wet film)
                    alb *= mix(1.0, 0.6, g.weather.x * g.weather.y);
                    rough = mix(rough, 0.45, g.weather.x * g.weather.y * 0.7);
                    pl.albedo = alb;
                    pl.n = n;
                    pl.ng = ng;
                    pl.roughness = rough;
                    pl.metallic = 0.0;
                    pl.emission = vec3(0.0);
                    pl.ao = ao;
                    pl.flags = MAT_FOLIAGE;
                    pl.transmission = 0.3;
                    return;
                }
            }
        }
        if (lawnSlot > 0u && lawnAmt > 0.0 && g.opts.z == 0u) {
            float sunVis;
            bool blade;
            vec3 up = ng.y < 0.0 ? -ng : ng;
            vec3 colour = clamp(alb, vec3(0.02), vec3(0.4));
            // (ground.glsl g_lawnOf: floor(height x 10) + amount)
            float lAmt = lawnAmt >= 1.0 ? fract(lawnAmt) / 0.999 : lawnAmt;
            float lTall = lawnAmt >= 1.0 ? floor(lawnAmt) / 10.0 : 1.15;
            if (lawnShade(lawnSlot - 1u, wp, up, lAmt, lTall, colour, 0.0, tHit, alb, n, ng, ao, rough, sunVis, blade)) {
                pl.sunVis = sunVis;
                if (blade) {
                    pl.t = tHit;
                    // (soaked straw and grass: darker, duller, a wet film)
                    alb *= mix(1.0, 0.6, g.weather.x * g.weather.y);
                    rough = mix(rough, 0.45, g.weather.x * g.weather.y * 0.7);
                    pl.albedo = alb;
                    pl.n = n;
                    pl.ng = ng;
                    pl.roughness = rough;
                    pl.metallic = 0.0;
                    pl.emission = vec3(0.0);
                    pl.ao = ao;
                    pl.flags = MAT_FOLIAGE;
                    pl.transmission = 0.25;
                    return;
                }
            }
        }
        pl.t = tHit;
        pl.albedo = alb;
        pl.n = n;
        pl.ng = ng;
        // (ground is never glossier than 0.3, but a flooded paddy's still water (rough < 0.05,
        // ground.glsl) is a mirror: the sky and the hills in it)
        pl.roughness = rough < 0.05 ? 0.035 : clamp(rough, 0.3, 1.0);
        pl.metallic = 0.0;
        pl.emission = vec3(0.0);
        pl.ao = ao;
        pl.flags = mat.flags;
        pl.transmission = 0.0;
        return;
    }

    vec2 uv = vec2(0.0);
    float lod = 0.0;
    if (m.uv != 0ul) {
        Vec2Ref U = Vec2Ref(m.uv);
        vec2 u0 = U.v[tri.x], u1 = U.v[tri.y], u2 = U.v[tri.z];
        uv = u0 * w.x + u1 * w.y + u2 * w.z;
        // Ray cones (Akenine-Moller et al., RT Gems ch. 20): texel footprint from the cone width at
        // the hit, the triangle's UV / world area ratio and the view angle. +0.5 log2 of a 2K
        // texture's texel count is folded in per texture below.
        float worldArea = length(cross(o2w * e1, o2w * e2));
        float uvArea = abs((u1.x - u0.x) * (u2.y - u0.y) - (u2.x - u0.x) * (u1.y - u0.y));
        float width = pl.cone.y + pl.cone.x * gl_HitTEXT;
        float cosV = max(abs(dot(gl_WorldRayDirectionEXT, ng)), 0.05);
        lod = 0.5 * log2(max(uvArea, 1e-12) / max(worldArea, 1e-12)) + log2(max(width, 1e-6) / cosV);
        // The footprint is an ellipse on the surface: `width` across the ray, width / cos(view)
        // along it. Map both axes to UV through the triangle (world -> uv Jacobian).
        vec3 w1 = o2w * e1, w2 = o2w * e2;
        vec3 nn = cross(w1, w2);
        float nn2 = max(dot(nn, nn), 1e-20);
        vec3 D = gl_WorldRayDirectionEXT;
        vec3 nu = nn * inversesqrt(nn2);
        vec3 major = D - nu * dot(D, nu);
        major = dot(major, major) > 1e-10 ? normalize(major) : normalize(w1);
        vec3 minor = cross(nu, major);
        major *= width / cosV;
        minor *= width;
        vec2 du1 = u1 - u0, du2 = u2 - u0;
        float a = dot(cross(major, w2), nn) / nn2, b = dot(cross(w1, major), nn) / nn2;
        gDx = a * du1 + b * du2;
        a = dot(cross(minor, w2), nn) / nn2; b = dot(cross(w1, minor), nn) / nn2;
        gDy = a * du1 + b * du2;
        gGrad = true;
    }
    // Asphalt roads: wear, cracks, patches, paint (road.glsl).
    if ((mat.flags & MAT_ROAD) != 0u && m.uv != 0ul && m.col != 0ul) {
        if (dot(ng, gl_WorldRayDirectionEXT) > 0.0) { ng = -ng; n = -n; }
        vec3 wp = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT;
        Vec2Ref U = Vec2Ref(m.uv);
        vec2 rc = U.v[tri.x] * w.x + U.v[tri.y] * w.y + U.v[tri.z] * w.z;
        // (interpolated: a damaged-road patch, kind 5, carries its masks per vertex)
        Vec3Ref RI = Vec3Ref(m.col);
        vec3 info = RI.v[tri.x] * w.x + RI.v[tri.y] * w.y + RI.v[tri.z] * w.z;
        vec3 alb;
        float rough, ao, metal;
        roadShade(mat, wp, rc, gDx, gDy, info, n, pl.cone.y + pl.cone.x * gl_HitTEXT, alb, rough, ao, metal);
        pl.t = gl_HitTEXT;
        pl.albedo = alb;
        pl.n = n;
        pl.ng = ng;
        pl.roughness = rough;
        pl.metallic = metal;
        pl.emission = vec3(0.0);
        pl.ao = ao;
        pl.flags = mat.flags;
        pl.transmission = 0.0;
        return;
    }

    // Per texture: + log2(texture size).
    #define TEX_LOD(i) (lod + log2(float(textureSize(textures[nonuniformEXT(i)], 0).x)))

    // Stochastic tiling for outdoor materials. Use the same frame, offset and
    // footprint for colour and relief, including the inverse rotation of slopes.
    const uint CITY_PAVING = 1u<<24, CITY_GRIT = 1u<<25;
    bool stochastic = (mat.flags & (MAT_LAWN|CITY_PAVING|CITY_GRIT)) != 0u && mat.texNormal != NO_TEX;
    vec2 slopes=vec2(0);
    vec4 base = mat.baseColor;
    if ((mat.flags & MAT_BODY_PAINT) != 0u && appRt[0] == 0x43495459u && gl_InstanceID+1 < appRt.length()) {
        uint rgb = appRt[gl_InstanceID+1] & 32767u;
        if (rgb != 0u) base.rgb = vehiclePaint(rgb);
    }
    if (mat.texBase != NO_TEX) {
        vec4 t;
        if (stochastic) {
            // Warp only the blend lattice. Keep each tile's blade shapes undistorted.
            vec2 warp=vec2(g_vnoise(uv*.79+9.3),g_vnoise(uv*.79+35.1))-.5;
            GHex h=g_hexTile(uv+warp*.53);
            vec3 weights=h.w*h.w;
            weights/=max(dot(weights,vec3(1)),1e-7);
            t=vec4(0);
            for(int i=0;i<3;i++){
                mat2 R=transpose(h.rot[i]);
                vec2 st=h.uv[i]-R*(warp*.53);
                vec2 dx=R*gDx,dy=R*gDy;
                t+=weights[i]*textureGrad(textures[nonuniformEXT(mat.texBase)],st,dx,dy);
                vec2 xy=textureGrad(textures[nonuniformEXT(mat.texNormal)],st,dx,dy).rg*2.-1.;
                slopes+=weights[i]*(h.rot[i]*xy);
            }
        } else {
            t=tex(mat.texBase,uv,TEX_LOD(mat.texBase));
        }
        if ((mat.flags & MAT_LAWN) != 0u) {
            // Moisture, straw and bare soil vary independently of the individual blades.
            vec3 p = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT;
            vec2 q = p.xz;
            float hummock = g_fbmw(q*.080, 4);
            float tuft = g_fbm(q*.94,3);
            float mottling = g_fbm(q*6.1,2);
            float dry = smoothstep(.34,.71,.60*hummock+.26*tuft+.14*mottling);
            float bare = smoothstep(.64,.76,.32*hummock+.46*tuft+.22*mottling);
            vec3 blades=t.rgb;
            slopes*=mix(1.,.18,bare);
            blades *= mix(vec3(.50,.70,.48),vec3(1.6,1.10,.82),dry);
            // Thin patches reveal sunlit soil. Slope exposure is stored in the Blender tint.
            t.rgb=mix(blades,vec3(.28,.17,.092)*(.58+.79*mottling),bare);
        }
        if ((mat.flags & CITY_PAVING) != 0u) {
            vec2 p = (gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT*gl_HitTEXT).xz;
            float age = g_fbmw(p*.13,4);
            float grit = g_fbm(p*1.61,3);
            t.rgb *= mix(vec3(.96,1.01,1.09),vec3(2.42,2.16,1.95),smoothstep(.23,.71,.73*age+.27*grit));
        }
        if ((mat.flags & MAT_RECOLOR) != 0u) t.rgb = vec3(dot(t.rgb, vec3(0.2126, 0.7152, 0.0722)) * 4.0);
        base *= t;
    }
    if (m.col != 0ul) {
        Vec3Ref C = Vec3Ref(m.col);
        base.rgb *= C.v[tri.x] * w.x + C.v[tri.y] * w.y + C.v[tri.z] * w.z;
    }
    float rough = mat.roughness, metal = mat.metallic;
    if (mat.texMr != NO_TEX) {
        vec4 mr = tex(mat.texMr, uv, TEX_LOD(mat.texMr));
        rough *= mr.g;
        metal *= mr.b;
    }
    float ao = 1.0;
    if (mat.texOcclusion != NO_TEX) {
        ao = mix(1.0, tex(mat.texOcclusion, uv, TEX_LOD(mat.texOcclusion)).r, mat.occlusion);
    }
    vec3 emission = mat.emissive;
    bool vertexFinish = (mat.flags & MAT_VERTEX_FINISH) != 0u;
    if (vertexFinish && m.tan != 0ul) {
        Vec4Ref P = Vec4Ref(m.tan);
        vec4 surface = P.v[tri.x]*w.x + P.v[tri.y]*w.y + P.v[tri.z]*w.z;
        emission *= surface.x * base.rgb;
        metal = surface.y;
        rough = surface.z;
        if ((mat.flags & MAT_CONTACT) != 0u) emission = vec3(base.a);
        if ((mat.flags & MAT_GLASS) != 0u)
            base.rgb = mix(vec3(1.0), base.rgb, surface.w);
    }
    // Local hit position picks the actual left/right emitter on this vehicle.
    // The centre stop lamp and instruments never join the flasher circuit.
    const uint REAR=65536u, INDICATOR=131072u, COMBINED=262144u;
    if ((mat.flags & (REAR|INDICATOR))!=0u && appRt[0]==0x43495459u && gl_InstanceID+1<appRt.length()) {
        uint state=appRt[gl_InstanceID+1];
        vec3 localPt=p0*w.x+p1*w.y+p2*w.z;
        bool brake=(state & 32768u)!=0u;
        bool side=abs(localPt.x)>0.42 && (state & (localPt.x<0.0 ? 65536u : 131072u))!=0u;
        bool pulse=side && (state & 262144u)!=0u;
        if ((mat.flags & INDICATOR)!=0u) {
            emission=pulse ? vec3(1.1,0.16,0.001) : vec3(0.0);
        } else if(localPt.z>0.8) {
            bool combined=(mat.flags & COMBINED)!=0u && side;
            float level=(combined ? pulse : brake) ? 0.95 : 0.026;
            emission=vec3(level,0.0015*level,0.0008*level);
        }
    }
    bool cardFoil = (mat.flags & MAT_CARD_FOIL) != 0u; // emissive slot holds the foil mask
    if (mat.texEmissive != NO_TEX && !cardFoil) emission *= tex(mat.texEmissive, uv, TEX_LOD(mat.texEmissive)).rgb;

    // Face the ray: both normals on the side the ray came from.
    bool back = dot(ng, gl_WorldRayDirectionEXT) > 0.0;
    if (back) ng = -ng;
    if (dot(n, ng) < 0.0) n = -n;

    if (mat.texNormal != NO_TEX && m.tan != 0ul && m.uv != 0ul) {
        Vec4Ref T = Vec4Ref(m.tan);
        vec4 t4 = T.v[tri.x] * w.x + T.v[tri.y] * w.y + T.v[tri.z] * w.z;
        // The imported stream holds finish values. Recover its tangent frame
        // from the same positions and UVs used for the normal map.
        float hand = T.v[tri.x].w;
        if (vertexFinish) {
            Vec2Ref U = Vec2Ref(m.uv);
            vec2 a = U.v[tri.y]-U.v[tri.x], d = U.v[tri.z]-U.v[tri.x];
            float det = a.x*d.y-a.y*d.x;
            hand = det < 0.0 ? -1.0 : 1.0;
            t4.xyz = (e1*d.y-e2*a.y)*hand;
            if (dot(t4.xyz,t4.xyz)<1e-15) t4.xyz = e1;
        }
        vec3 t = o2w * t4.xyz;
        t = normalize(t - n * dot(n, t));
        // (a mirrored instance flips the tangent frame's handedness)
        float sgn = (hand < 0.0 ? -1.0 : 1.0) * (back ? -1.0 : 1.0) * (determinant(o2w) < 0.0 ? -1.0 : 1.0);
        vec3 b = cross(n, t) * sgn;
        vec2 xy = stochastic ? slopes : tex(mat.texNormal, uv, TEX_LOD(mat.texNormal)).rg * 2.0 - 1.0;
        xy *= mat.normalScale;
        vec3 tn = vec3(xy, sqrt(max(1.0 - dot(xy, xy), 0.0)));
        vec3 nn = normalize(t * tn.x + b * tn.y + n * tn.z);
        // keep the mapped normal on the visible side (grazing views)
        float nv = dot(nn, -gl_WorldRayDirectionEXT);
        if (nv < 0.02) nn = normalize(nn + gl_WorldRayDirectionEXT * (nv - 0.02));
        n = nn;
    }

    // Trading-card foil (foil.glsl): view-dependent holographic colour, glitter facets.
    if (cardFoil && mat.texEmissive != NO_TEX && m.tan != 0ul && m.uv != 0ul) {
        vec4 f = tex(mat.texEmissive, uv, TEX_LOD(mat.texEmissive));
        Vec4Ref FT = Vec4Ref(m.tan);
        vec4 ft4 = FT.v[tri.x] * w.x + FT.v[tri.y] * w.y + FT.v[tri.z] * w.z;
        vec3 ft = o2w * ft4.xyz;
        ft = normalize(ft - n * dot(n, ft));
        float fsg = (FT.v[tri.x].w < 0.0 ? -1.0 : 1.0) * (back ? -1.0 : 1.0);
        vec3 fb = cross(n, ft) * fsg;
        vec3 rgb = base.rgb;
        applyCardFoil(f, ft, fb, n, -gl_WorldRayDirectionEXT, rgb, metal, rough);
        base.rgb = rgb;
    }

    // leaves: colour by stand and by tree (not cherry blossom)
    if ((mat.flags & MAT_FOLIAGE) != 0u && (mat.flags & MAT_RECOLOR) == 0u)
        base.rgb *= leafVariation(gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT);

    // a lawn surface (MAT_LAWN: an artificial turf): the lawn's blades stand on it in its base
    // colour, an even 2.5 cm (lawn.glsl); between them, its backing, darker
    if ((mat.flags & MAT_LAWN) != 0u && g.opts.z == 0u) {
        uint lawnSlot = uint(g.fog.y + 0.5);
        float tHit = gl_HitTEXT, sunVis;
        bool blade;
        vec3 wp = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT;
        vec3 colour = base.rgb;
        vec3 alb = base.rgb * 0.55;
        if (lawnSlot > 0u && lawnShade(lawnSlot - 1u, wp, ng, 1.0, 0.75, colour, 1.0, tHit, alb, n, ng, ao, rough, sunVis, blade)) {
            pl.sunVis = sunVis;
            pl.t = tHit;
            pl.albedo = alb;
            pl.n = n;
            pl.ng = ng;
            pl.roughness = blade ? rough : 0.9;
            pl.metallic = 0.0;
            pl.emission = vec3(0.0);
            pl.ao = ao;
            pl.flags = blade ? MAT_FOLIAGE : 0u;
            pl.transmission = blade ? 0.2 : 0.0;
            return;
        }
    }

    // Mud on the player's truck: where the simulation flung it (RealisticDrive truckmud.rs: a grid
    // of 3 cm cells over its body in its own frame, in appRt from word 1<<20: 0 no surface, 1 +
    // mud 0..254). Wet, the paddock's red-brown with a sheen; dried (veh[4].w), a pale crust. The
    // tyres (they spin: not in the grid) take a packed coat from veh[2].w. Not on clear glass.
    float mudCover = 0.0;
    const uint TM = 1u << 20u;
    if (g.veh[3].w > 0.0 && (mat.flags & (MAT_GLASS | MAT_FOLIAGE)) == 0u && appRt.length() > TM + 8u && appRt[TM] == 0x544D5544u) {
        vec3 wp = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT;
        vec3 d = wp - g.veh[3].xyz;
        vec3 lp = vec3(dot(d, g.veh[0].xyz), dot(d, g.veh[1].xyz), dot(d, g.veh[2].xyz));
        float amount = truckMudAt(lp, TM);
        // the tyres: packed with what they roll through (the tread, not the rim's face)
        float coat = g.veh[2].w;
        float dF = length(vec2(lp.z - g.veh[9].z, lp.y - 0.44)), dR = length(vec2(lp.z - g.veh[9].w, lp.y - 0.44));
        float dW = min(dF, dR);
        float tyre = smoothstep(0.3, 0.36, dW) * (1.0 - smoothstep(0.5, 0.56, dW)) * step(0.55, abs(lp.x)) * (1.0 - step(1.2, abs(lp.x)));
        amount = max(amount, tyre * coat * (0.5 + 1.2 * g_fbm(vec2(atan(lp.y - 0.44, lp.z) * 3.0, lp.x * 9.0), 3)));
        if (amount > 0.004) {
            float dried = g.veh[4].w;
            // its thickness, broken up finer than the grid: lumps and pits in it
            float lumps = g_fbm(lp.zy * 38.0 + lp.xz * 17.0, 3) - 0.5;
            float th = amount * (1.0 + 0.9 * lumps);
            // three layers, as mud on paint is:
            //  a thin film the paint shows through (a tint, darkening it towards brown),
            float film = smoothstep(0.01, 0.18, th);
            //  specks: irregular flecks, denser the more there is, out past the film's edge,
            float fine = g_fbm(lp.zy * 95.0 + lp.xy * 61.0, 2);
            float speck = step(1.0 - clamp(amount * 3.0, 0.0, 0.7), fine) * smoothstep(0.003, 0.05, amount);
            //  and caked clumps, opaque, standing proud of the paint
            float cake = smoothstep(0.3, 0.6, th + (fine - 0.5) * 0.2);
            float wetness = 1.0 - dried;
            // (as the ruts' mud looks: a dull brown with a little red, not orange)
            // (wet: dark, the ruts' red-brown; a darker wet core where thick)
            vec3 wetMud = mix(vec3(0.115, 0.062, 0.038), vec3(0.06, 0.031, 0.019), smoothstep(0.5, 1.4, th));
            vec3 dryMud = mix(vec3(0.33, 0.26, 0.19), vec3(0.28, 0.21, 0.15), smoothstep(0.5, 1.4, th));
            vec3 mudCol = mix(wetMud, dryMud, dried);
            // (the film: the paint seen through wet silt: darker, browner)
            vec3 tinted = mix(base.rgb, mudCol, mix(0.6, 0.45, dried)) * mix(0.85, 1.0, dried);
            base.rgb = mix(base.rgb, tinted, film * 0.9);
            float solid = max(cake, speck * 0.85);
            base.rgb = mix(base.rgb, mudCol, solid);
            // wet: the film a sheen, the clumps glossy; dried: dusty matte
            rough = mix(rough, mix(0.22, 0.85, dried), film);
            rough = mix(rough, mix(0.05 + 0.08 * (lumps + 0.5), 0.95, dried), solid);
            metal = mix(metal, 0.0, max(film * 0.8, solid));
            emission *= 1.0 - max(film * 0.6, solid);
            mudCover = max(film * 0.5, solid);
            // relief from the mud's own thickness: its rims and lumps catch the light
            vec3 ln = vec3(dot(n, g.veh[0].xyz), dot(n, g.veh[1].xyz), dot(n, g.veh[2].xyz));
            vec3 t1 = normalize(abs(ln.y) < 0.9 ? cross(ln, vec3(0.0, 1.0, 0.0)) : cross(ln, vec3(1.0, 0.0, 0.0)));
            vec3 t2 = cross(ln, t1);
            const float D = 0.012;
            float h0 = th;
            float h1 = truckMudAt(lp + t1 * D, TM) * (1.0 + 0.9 * (g_fbm((lp + t1 * D).zy * 38.0 + (lp + t1 * D).xz * 17.0, 3) - 0.5));
            float h2 = truckMudAt(lp + t2 * D, TM) * (1.0 + 0.9 * (g_fbm((lp + t2 * D).zy * 38.0 + (lp + t2 * D).xz * 17.0, 3) - 0.5));
            // (a coat ~3 mm thick at 1.0)
            vec3 gradL = (t1 * (h1 - h0) + t2 * (h2 - h0)) * (0.003 / D);
            vec3 gradW = gradL.x * g.veh[0].xyz + gradL.y * g.veh[1].xyz + gradL.z * g.veh[2].xyz;
            n = normalize(n - gradW * 3.0 * max(film, solid));
        }
        // wet from the water it waded and the spray it threw (veh[5].w: how high it is wet,
        // ragged, more of it low down): darker, glossy, beaded
        float wetH = g.veh[5].w;
        if (wetH > 0.01) {
            float edge = wetH + (g_fbm(lp.xz * vec2(4.0, 1.5) + lp.y * 3.0, 3) - 0.5) * 0.35;
            float wet = (1.0 - smoothstep(edge - 0.25, edge + 0.05, lp.y)) * (1.0 - 0.35 * smoothstep(0.0, 1.0, lp.y));
            if (wet > 0.0) {
                base.rgb *= mix(1.0, mix(0.82, 0.62, 1.0 - metal), wet);
                rough = mix(rough, rough * 0.25, wet);
                // (beads and runs on it: a fine bumpiness in the film)
                vec3 bead = vec3(g_fbm(lp.zy * 90.0, 2), 0.0, g_fbm(lp.xy * 90.0 + 5.0, 2)) - 0.5;
                bead -= n * dot(bead, n);
                n = normalize(n + bead * 0.04 * wet);
            }
        }
    }

    pl.t = gl_HitTEXT;
    pl.albedo = base.rgb;
    pl.n = n;
    pl.ng = ng;
    pl.roughness = clamp(rough, 0.02, 1.0);
    pl.metallic = clamp(metal, 0.0, 1.0);
    pl.emission = emission;
    pl.ao = ao;
    pl.flags = mat.flags;
    pl.transmission = mat.transmission * (1.0 - mudCover);
}
