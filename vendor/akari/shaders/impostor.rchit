#version 460
#extension GL_GOOGLE_include_directive : require
#include "rt.glsl"
#include "imp.glsl"

// Closest hit for an impostor: the baked view's albedo and normal, as a surface for the path
// tracer (leaves: two-sided, translucent foliage).

layout(location = 0) rayPayloadInEXT Hit pl;
hitAttributeEXT ImpHit hit;

void main() {
    PlantRec pr = plants[gl_InstanceCustomIndexEXT + gl_PrimitiveID];
    ImpInfo info = imps[plantVariant(pr)];
    vec4 a = unpackUnorm4x8(hit.albedo);
    vec3 alb = a.rgb * a.rgb; // the atlas stores sqrt(albedo)
    float leafy = info.frame.z > 0.0 ? a.a : 0.0;
    uint paint = pr.data >> 16u;
    if (info.frame.z == 0.0 && paint != 0u) alb=mix(alb,vehiclePaint(paint),a.a);
    vec3 n = normalize(mat3(gl_ObjectToWorldEXT) * (transpose(inverse(plantMatrix(pr))) * octDecode(unpackSnorm2x16(hit.normal))));
    if (dot(n, gl_WorldRayDirectionEXT) > 0.0) n = -n;
    // leaf colour by stand and by tree, as the meshes (rt.glsl leafVariation)
    // (grass: its colour is the recoloured material's, as the meshes: no per-stand leaf tint)
    bool grass = info.bmin.w > 0.5;
    if (!grass) alb *= mix(vec3(1.0), leafVariation(gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT), leafy);
    // (SmartImposter's impostor lighting) the texel stands for many leaves facing every way: its
    // normal is shortened to their spread, so Lambert gives the leaves' mean diffuse, not that of
    // one surface facing the sun; ambient light from the baked sky visibility and occlusion
    vec4 v = unpackUnorm4x8(hit.vis);
    float spread = clamp(v.y, 0.2, 1.0);
    pl.t = gl_HitTEXT;
    // (measured against the meshes of the same tree, backlit and front-lit: the baked
    // leaf colour comes out cooler than the leaves seen up close)
    pl.albedo = grass ? alb : alb * mix(vec3(1.0), vec3(1.09, 1.0, 0.86), leafy);
    pl.n = info.bmin.w > 0.5 ? n : n * mix(1.0, spread, leafy);
    pl.ng = n;
    pl.roughness = mix(0.65, 0.32, a.a);
    pl.metallic = 0.0;
    pl.emission = vec3(0.0);
    pl.ao = v.z * mix(0.7, 1.0, v.x); // (SmartImposter: baked AO x sky visibility)
    if (grass) {
        // (grass: measured against the real patches at the same place; the bake's occlusion
        // and spread under-light it)
        pl.sunVis = 1.0;
        pl.ao = mix(1.0, v.z, 0.4);
    }
    pl.flags = MAT_IMPOSTOR | (leafy > 0.5 ? (MAT_FOLIAGE | MAT_DOUBLE_SIDED) : 0u);
    pl.transmission = leafy * info.frame.z;
}
