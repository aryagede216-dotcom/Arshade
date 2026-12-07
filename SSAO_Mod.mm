#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <os/lock.h>
#include <dlfcn.h>
#include <stdio.h>

static bool  g_shaderEnabled    = false;
static float g_aoIntensity      = 1.35f;
static float g_aoRadius         = 1.15f;
static float g_colorMod         = 0.65f;
static float g_saturation       = 1.10f;
static float g_vignette         = 0.14f;
static float g_sharpness        = 0.32f;
static float g_tonemap          = 0.30f;

static bool  g_depthCapture = false;
static bool  g_depthFlipY   = true;
static float g_depthNear    = 0.4f;
static float g_depthFar     = 800.0f;
static float g_tanHalfFov   = 0.70f;

static bool  g_ovActive = false;
static float g_ovX = 0.0f, g_ovY = 0.0f, g_ovW = 0.0f, g_ovH = 0.0f;

static volatile int g_drawnFrames = 0;
static int  g_lastW = 0;
static int  g_lastH = 0;
static char g_statusStr[64]    = "Siap";
static char g_debugBuffer[384] = "";
static char g_errStr[256]      = "";
static char g_depthInfo[128]   = "3D: mati";

struct ShaderUniforms {
    float aoIntensity;
    float aoRadius;
    float colorMod;
    float resX;
    float resY;
    float saturation;
    float vignette;
    float sharpness;
    float tonemap;
    float ovActive;
    float ovX;
    float ovY;
    float ovW;
    float ovH;
    float depthNear;
    float depthFar;
    float tanHalfFov;
    float depthReversed;
    float depthFlipY;
    float _pad0;
};

static id<MTLDevice>              g_mtlDevice    = nil;
static id<MTLRenderPipelineState> g_aoPipeline   = nil;
static id<MTLRenderPipelineState> g_compPipeline = nil;
static id<MTLRenderPipelineState> g_aoPipeline3D = nil;
static bool                       g_pipe3DFailed = false;
static MTLPixelFormat             g_mtlFormat    = MTLPixelFormatInvalid;
static id<MTLTexture>             g_mtlCopyTex   = nil;
static id<MTLTexture>             g_mtlAOTex     = nil;
static id<MTLTexture>             g_depthCopyTex = nil;
static NSUInteger                 g_mtlW         = 0;
static NSUInteger                 g_mtlH         = 0;

static os_unfair_lock g_depthLock          = OS_UNFAIR_LOCK_INIT;
static CFTypeRef      g_pendDepthRef       = NULL;
static NSUInteger     g_pendArea           = 0;
static float          g_pendDepthReversed  = 0.0f;
static const char*    g_depthIssue         = NULL;
static Class          g_cbCls              = nil;
static IMP            orig_renderEncDesc   = NULL;
static bool           g_depthHookInstalled = false;

static const char kShaderCommon[] = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float aoIntensity;
    float aoRadius;
    float colorMod;
    float resX;
    float resY;
    float saturation;
    float vignette;
    float sharpness;
    float tonemap;
    float ovActive;
    float ovX;
    float ovY;
    float ovW;
    float ovH;
    float depthNear;
    float depthFar;
    float tanHalfFov;
    float depthReversed;
    float depthFlipY;
    float _pad0;
};

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex VertexOut vs_main(uint vid [[vertex_id]]) {
    constexpr float2 pos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    constexpr float2 uv[3]  = { float2(0.0, 1.0),  float2(2.0, 1.0),  float2(0.0, -1.0) };
    VertexOut out;
    out.position = float4(pos[vid], 0.0, 1.0);
    out.uv = uv[vid];
    return out;
}

inline half getLuma(half3 c) {
    return dot(c, half3(0.299h, 0.587h, 0.114h));
}

inline float ignNoise(float2 pos) {
    return fract(52.9829189 * fract(dot(pos, float2(0.06711056, 0.00583715))));
}

inline half3 acesFilm(half3 x) {
    return saturate((x * (2.51h * x + 0.03h)) / (x * (2.43h * x + 0.59h) + 0.14h));
}

inline bool isInImGuiRect(float2 uv, constant Uniforms& u) {
    if (u.ovActive < 0.5f || u.ovW <= 0.01f || u.ovH <= 0.01f) return false;
    return (uv.x >= u.ovX && uv.x <= (u.ovX + u.ovW) &&
            uv.y >= u.ovY && uv.y <= (u.ovY + u.ovH));
}

inline bool isThinHUDStroke(texture2d<half> tex, sampler s, float2 uv, float2 texel, half cLuma) {
    half nL = getLuma(tex.sample(s, uv + float2(-texel.x, 0.0)).rgb);
    half nR = getLuma(tex.sample(s, uv + float2( texel.x, 0.0)).rgb);
    half nD = getLuma(tex.sample(s, uv + float2(0.0, -texel.y)).rgb);
    half nU = getLuma(tex.sample(s, uv + float2(0.0,  texel.y)).rgb);
    bool horz = (abs(nL - cLuma) > 0.60h && abs(nR - cLuma) > 0.60h);
    bool vert = (abs(nD - cLuma) > 0.60h && abs(nU - cLuma) > 0.60h);
    return (horz || vert);
}
)METAL";

static const char kShader2D[] = R"METAL(
constant float2 kSpiralDirs[10] = {
    float2( 1.0000,  0.0000), float2(-0.7374,  0.6755), float2( 0.0875, -0.9962),
    float2( 0.6083,  0.7937), float2(-0.9847, -0.1743), float2( 0.8434, -0.5373),
    float2(-0.2588,  0.9659), float2(-0.4617, -0.8870), float2( 0.9397,  0.3420),
    float2(-0.9239,  0.3827)
};

fragment half4 fs_ao_pass(VertexOut in [[stage_in]],
                          texture2d<half> colorTex [[texture(0)]],
                          constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    half centerLuma = getLuma(colorTex.sample(s, uv).rgb);
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    if (isInImGuiRect(uv, u)) return half4(0.0h, centerLuma, 1.0h, 1.0h);
    half isHUD = isThinHUDStroke(colorTex, s, uv, texel, centerLuma) ? 1.0h : 0.0h;
    if (isHUD > 0.5h || u.aoIntensity <= 0.01) return half4(0.0h, centerLuma, isHUD, 1.0h);
    if (uv.y < 0.50 && centerLuma > 0.86h) return half4(0.0h, centerLuma, 0.0h, 1.0h);

    float scale = max(u.resY, 1.0) / 1080.0;
    float radFactor = max(0.40, u.aoRadius);
    float rMicro   = max(2.5, radFactor * 6.0 * scale);
    float rAmbient = max(12.0, radFactor * 26.0 * scale);
    half relNorm = 1.0h / (centerLuma + 0.22h);

    float jitter = ignNoise(in.position.xy);
    float cs = cos(jitter * 6.2831853);
    float sn = sin(jitter * 6.2831853);
    float2x2 rot = float2x2(float2(cs, sn), float2(-sn, cs));

    half nearAO = 0.0h;
    half farAO  = 0.0h;
    for (int i = 0; i < 10; i++) {
        float2 dir = rot * kSpiralDirs[i];
        bool isNear = (i < 5);
        float t = isNear ? ((float(i) + 0.5) / 5.0) : ((float(i - 5) + 0.5) / 5.0);
        float rad = isNear ? (rMicro * (0.35 + 0.65 * t)) : mix(rMicro * 1.4, rAmbient, t);
        float2 sUV = clamp(uv + dir * texel * rad, float2(0.002), float2(0.998));
        if (isInImGuiRect(sUV, u)) continue;

        half sLuma = getLuma(colorTex.sample(s, sUV).rgb);
        half skyLike = (sUV.y < 0.50) ? smoothstep(0.84h, 0.93h, sLuma) : 0.0h;
        half diff = (sLuma - centerLuma) * relNorm;
        if (diff > 0.06h) {
            half w = smoothstep(0.06h, 0.45h, diff) * (1.0h - skyLike);
            if (isNear) nearAO += w; else farAO += w;
        }
    }

    half raw = (nearAO + farAO * 0.8h) / 5.0h;
    half shaped = saturate(raw * 0.8h) * half(u.aoIntensity);
    half topFade = smoothstep(0.015h, 0.07h, half(uv.y));
    return half4(clamp(shaped * topFade, 0.0h, 0.85h), centerLuma, 0.0h, 1.0h);
}

fragment half4 fs_composite_pass(VertexOut in [[stage_in]],
                                 texture2d<half> colorTex [[texture(0)]],
                                 texture2d<half> aoTex [[texture(1)]],
                                 constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    half4 base = colorTex.sample(s, uv);
    if (isInImGuiRect(uv, u)) return base;

    half baseLuma = getLuma(base.rgb);
    bool useAO = (u.aoIntensity > 0.01);

    half4 aoC = half4(0.0h);
    bool centerIsHUD = false;
    if (useAO) {
        aoC = aoTex.sample(s, uv);
        centerIsHUD = (aoC.b > 0.35h);
    } else {
        centerIsHUD = isThinHUDStroke(colorTex, s, uv, texel, baseLuma);
    }
    if (centerIsHUD) return base;

    half3 col = base.rgb;
    float noise = ignNoise(in.position.xy);

    if (useAO) {
        float2 aoTexel = float2(1.0 / max(float(aoTex.get_width()), 1.0),
                                1.0 / max(float(aoTex.get_height()), 1.0));
        constexpr float2 oAO[8] = {
            float2( 1.0,  0.0), float2(-1.0,  0.0), float2(0.0,  1.0), float2(0.0, -1.0),
            float2( 0.8,  0.8), float2(-0.8,  0.8), float2(0.8, -0.8), float2(-0.8, -0.8)
        };
        half aoCenter = isfinite(aoC.r) ? aoC.r : 0.0h;
        half guideCenter = isfinite(aoC.g) ? aoC.g : baseLuma;
        half ao = aoCenter * 3.0h;
        half wsum = 3.0h;
        for (int i = 0; i < 8; i++) {
            half4 a = aoTex.sample(s, clamp(uv + oAO[i] * aoTexel, float2(0.002), float2(0.998)));
            if (!isfinite(a.r) || !isfinite(a.g)) continue;
            half guideDiff = max(0.0h, abs(a.g - guideCenter) - 0.01h);
            half w = (a.b > 0.35h) ? 0.0h : (1.0h / (1.0h + guideDiff * 60.0h));
            ao += a.r * w;
            wsum += w;
        }
        half aoAmt = saturate(ao / max(wsum, 0.001h));
        col *= (1.0h - aoAmt * 0.68h);
        col *= mix(half3(1.0h), half3(0.90h, 0.95h, 1.00h), aoAmt);
    }

    if (u.sharpness > 0.01) {
        half3 nL = colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb;
        half3 nR = colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb;
        half3 nD = colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb;
        half3 nU = colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb;
        half3 avgCross = 0.25h * (nL + nR + nD + nU);
        half localEdge = abs(baseLuma - getLuma(avgCross));
        half edgeGuard = 1.0h - smoothstep(0.16h, 0.48h, localEdge);
        half3 detail = clamp(base.rgb - avgCross, -0.15h, 0.15h);
        col += detail * half(u.sharpness * 1.30) * edgeGuard;
    }

    if (u.colorMod > 0.01) {
        constexpr float2 envUVs[6] = {
            float2(0.35, 0.22), float2(0.65, 0.22), float2(0.45, 0.34),
            float2(0.55, 0.34), float2(0.32, 0.42), float2(0.68, 0.42)
        };
        half3 envAccum = half3(0.0h);
        half envW = 0.0h;
        for (int i = 0; i < 6; i++) {
            half3 sc = colorTex.sample(s, envUVs[i]).rgb;
            half w = 1.0h - smoothstep(0.90h, 0.98h, getLuma(sc));
            envAccum += sc * w;
            envW += w;
        }
        half3 avgEnv = envAccum / max(envW, 0.001h);
        half envLuma = max(getLuma(avgEnv), 0.08h);
        half3 rawTint = clamp(avgEnv / envLuma, half3(0.70h), half3(1.35h));
        half3 timecycTint = rawTint / max(getLuma(rawTint), 0.25h);

        half k = half(u.colorMod);
        half l1 = getLuma(col);
        half pivot = mix(0.34h, 0.48h, smoothstep(0.14h, 0.65h, envLuma));
        half3 linContrast = (col - pivot) * (1.0h + 0.32h * k) + pivot;
        half3 sCurve = col * col * (3.0h - 2.0h * col);
        half3 contrasted = mix(col, mix(linContrast, sCurve, 0.42h), saturate(0.70h * k));
        half atmMask = smoothstep(0.10h, 0.78h, l1);
        contrasted = saturate(contrasted) * mix(half3(1.0h), timecycTint, saturate(0.48h * k * atmMask));
        col = saturate(contrasted / (1.0h + max(half3(0.0h), contrasted - 0.90h) * 0.42h));
    }

    if (u.tonemap > 0.01) {
        col = mix(col, acesFilm(col * 1.06h), half(saturate(u.tonemap)));
    }

    col = mix(half3(getLuma(col)), col, half(u.saturation));

    if (u.vignette > 0.01) {
        half d = half(length((uv - 0.5) * 1.4142));
        half v = smoothstep(0.40h, 1.0h, d);
        col *= 1.0h - half(u.vignette) * v * v * 0.58h;
    }

    col += half((noise - 0.5) / 255.0);
    if (any(!isfinite(col))) col = base.rgb;

    return half4(saturate(col), base.a);
}
)METAL";

static const char kShader3D[] = R"METAL(
constant float2 kDirs3D[12] = {
    float2( 1.0000,  0.0000), float2(-0.7374,  0.6755), float2( 0.0875, -0.9962),
    float2( 0.6083,  0.7937), float2(-0.9847, -0.1743), float2( 0.8434, -0.5373),
    float2(-0.2588,  0.9659), float2(-0.4617, -0.8870), float2( 0.9397,  0.3420),
    float2(-0.9239,  0.3827), float2( 0.3420, -0.9397), float2(-0.3827, -0.9239)
};

inline float2 mapDepthUV(float2 uv, float flipY) {
    return float2(uv.x, (flipY > 0.5) ? (1.0 - uv.y) : uv.y);
}

inline float rawToNormDepth(float d, float reversed) {
    return (reversed > 0.5) ? (1.0 - d) : d;
}

inline float linZ(float rawD, float nearZ, float farZ, float reversed) {
    float d = clamp(rawToNormDepth(rawD, reversed), 0.0, 0.99998);
    return (nearZ * farZ) / max(farZ - d * (farZ - nearZ), 1e-4);
}

inline float3 viewPosAt(float2 uv, float z, float aspect, float tanHalf) {
    float2 ndc = uv * 2.0 - 1.0;
    return float3(ndc.x * aspect * tanHalf * z, ndc.y * tanHalf * z, z);
}

inline float3 normalFromDepth(depth2d<float> dt, sampler sd, float2 uv, float z0,
                              float aspect, float nearZ, float farZ, float th, float rev, float flipY) {
    float2 dtx = float2(1.0 / max(float(dt.get_width()), 1.0),
                        1.0 / max(float(dt.get_height()), 1.0));
    float2 uL = clamp(uv + float2(-dtx.x, 0.0), float2(0.001), float2(0.999));
    float2 uR = clamp(uv + float2( dtx.x, 0.0), float2(0.001), float2(0.999));
    float2 uU = clamp(uv + float2(0.0, -dtx.y), float2(0.001), float2(0.999));
    float2 uD = clamp(uv + float2(0.0,  dtx.y), float2(0.001), float2(0.999));

    float zL = linZ(dt.sample(sd, mapDepthUV(uL, flipY)), nearZ, farZ, rev);
    float zR = linZ(dt.sample(sd, mapDepthUV(uR, flipY)), nearZ, farZ, rev);
    float zU = linZ(dt.sample(sd, mapDepthUV(uU, flipY)), nearZ, farZ, rev);
    float zD = linZ(dt.sample(sd, mapDepthUV(uD, flipY)), nearZ, farZ, rev);

    float3 P  = viewPosAt(uv, z0, aspect, th);
    float3 Pl = viewPosAt(uL, zL, aspect, th);
    float3 Pr = viewPosAt(uR, zR, aspect, th);
    float3 Pu = viewPosAt(uU, zU, aspect, th);
    float3 Pd = viewPosAt(uD, zD, aspect, th);

    float3 dx = (abs(zR - z0) < abs(z0 - zL)) ? (Pr - P) : (P - Pl);
    float3 dy = (abs(zD - z0) < abs(z0 - zU)) ? (Pd - P) : (P - Pu);

    float3 N = cross(dx, dy);
    float nl = length(N);
    N = (nl > 1e-6) ? (N / nl) : float3(0.0, 0.0, -1.0);
    if (dot(N, P) > 0.0) N = -N;
    return N;
}

fragment half4 fs_ao_pass3d(VertexOut in [[stage_in]],
                            texture2d<half> colorTex [[texture(0)]],
                            depth2d<float> depthTex [[texture(1)]],
                            constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    constexpr sampler sd(mag_filter::nearest, min_filter::nearest, address::clamp_to_edge);

    float2 uv = in.uv;
    half centerLuma = getLuma(colorTex.sample(s, uv).rgb);
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    if (isInImGuiRect(uv, u)) return half4(0.0h, 0.0h, 1.0h, 1.0h);
    half isHUD = isThinHUDStroke(colorTex, s, uv, texel, centerLuma) ? 1.0h : 0.0h;
    if (isHUD > 0.5h || u.aoIntensity <= 0.01) return half4(0.0h, 0.0h, isHUD, 1.0h);

    float rawD0 = depthTex.sample(sd, mapDepthUV(uv, u.depthFlipY));
    if (!isfinite(rawD0)) return half4(0.0h, 1.0h, 0.0h, 1.0h);

    float normD0 = rawToNormDepth(rawD0, u.depthReversed);
    // Abaikan piksel langit / background terjauh secara ketat agar tidak ada bayangan melayang
    if (normD0 >= 0.9985 || normD0 <= 0.00001) return half4(0.0h, 1.0h, 0.0h, 1.0h);

    float nearZ   = max(u.depthNear, 0.05);
    float farZ    = max(u.depthFar, nearZ + 1.0);
    float tanHalf = clamp(u.tanHalfFov, 0.10, 2.5);
    float aspect  = max(u.resX / max(u.resY, 1.0), 0.1);

    float z0 = linZ(rawD0, nearZ, farZ, u.depthReversed);
    half depthGuide = half(saturate(log2(max(z0, nearZ) / nearZ) / log2(farZ / nearZ)));

    if (z0 > 120.0) return half4(0.0h, depthGuide, 0.0h, 1.0h);

    float3 P = viewPosAt(uv, z0, aspect, tanHalf);
    float3 N = normalFromDepth(depthTex, sd, uv, z0, aspect, nearZ, farZ, tanHalf, u.depthReversed, u.depthFlipY);

    float scale = max(u.resY, 1.0) / 1080.0;
    float worldRadius = clamp(u.aoRadius * 0.55, 0.06, 1.8);
    float projPx = (worldRadius / max(z0 * tanHalf, 0.25)) * (u.resY * 0.5);
    float maxScreenPx = clamp(projPx, 3.0 * scale, 28.0 * scale * max(0.5, u.aoRadius));

    float jitter = ignNoise(in.position.xy) * 6.2831853;
    float cs = cos(jitter);
    float sn = sin(jitter);
    float2x2 rot = float2x2(float2(cs, sn), float2(-sn, cs));

    float bias = 0.012 + 0.001 * z0;
    float occ = 0.0;

    for (int i = 0; i < 12; i++) {
        float t = (float(i) + 0.5) / 12.0;
        float2 dir2 = rot * kDirs3D[i];
        float pxRad = mix(1.5 * scale, maxScreenPx, t);
        float2 suv = uv + dir2 * texel * pxRad;
        if (suv.x <= 0.002 || suv.x >= 0.998 || suv.y <= 0.002 || suv.y >= 0.998) continue;
        if (isInImGuiRect(suv, u)) continue;

        float rawDs = depthTex.sample(sd, mapDepthUV(suv, u.depthFlipY));
        if (!isfinite(rawDs)) continue;

        float normDs = rawToNormDepth(rawDs, u.depthReversed);
        if (normDs >= 0.9985 || normDs <= 0.00001) continue;

        float zs = linZ(rawDs, nearZ, farZ, u.depthReversed);
        float3 Ps = viewPosAt(suv, zs, aspect, tanHalf);
        float3 V = Ps - P;
        float dist3D = length(V);

        if (dist3D > bias && dist3D < worldRadius) {
            float ndotv = dot(N, V / dist3D);
            if (ndotv > 0.06) {
                float falloff = 1.0 - smoothstep(worldRadius * 0.20, worldRadius, dist3D);
                occ += saturate(ndotv) * falloff;
            }
        }
    }

    float ao3 = saturate((occ / 12.0) * u.aoIntensity * 2.4);
    ao3 *= 1.0 - smoothstep(70.0, 120.0, z0);
    if (!isfinite(ao3)) ao3 = 0.0;
    return half4(half(min(ao3, 0.85)), depthGuide, 0.0h, 1.0h);
}
)METAL";

static void StoreShaderError(NSError *err, const char *tag) {
    const char *msg = err ? [[err localizedDescription] UTF8String] : "tidak diketahui";
    snprintf(g_errStr, sizeof(g_errStr), "%s: %.180s", tag, msg ? msg : "?");
    for (char *p = g_errStr; *p; ++p) { if (*p == '\n' || *p == '\r') *p = ' '; }
    if (err) NSLog(@"[ARshade] %s error: %@", tag, err);
}

static bool BuildAOPipeline3D(id<MTLDevice> device) {
    NSError *err = nil;
    NSString *src = [NSString stringWithFormat:@"%s\n%s", kShaderCommon, kShader3D];
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    if (!lib) { StoreShaderError(err, "AO 3D"); return false; }
    id<MTLFunction> vs = [lib newFunctionWithName:@"vs_main"];
    id<MTLFunction> fs = [lib newFunctionWithName:@"fs_ao_pass3d"];
    if (!vs || !fs) return false;

    Class descCls = objc_getClass("MTLRenderPipelineDescriptor");
    if (!descCls) return false;
    MTLRenderPipelineDescriptor *d = [[descCls alloc] init];
    d.vertexFunction = vs;
    d.fragmentFunction = fs;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    g_aoPipeline3D = [device newRenderPipelineStateWithDescriptor:d error:&err];
    return (g_aoPipeline3D != nil);
}

static bool SetupMetalPipelines(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    if (!device || format == MTLPixelFormatInvalid || w < 4 || h < 4) return false;

    if (!g_aoPipeline || !g_compPipeline || g_mtlFormat != format) {
        NSError *err = nil;
        NSString *src = [NSString stringWithFormat:@"%s\n%s", kShaderCommon, kShader2D];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) return false;
        id<MTLFunction> vs     = [lib newFunctionWithName:@"vs_main"];
        id<MTLFunction> fsAO   = [lib newFunctionWithName:@"fs_ao_pass"];
        id<MTLFunction> fsComp = [lib newFunctionWithName:@"fs_composite_pass"];
        if (!vs || !fsAO || !fsComp) return false;

        Class descCls = objc_getClass("MTLRenderPipelineDescriptor");
        MTLRenderPipelineDescriptor *aoDesc = [[descCls alloc] init];
        aoDesc.vertexFunction = vs;
        aoDesc.fragmentFunction = fsAO;
        aoDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        g_aoPipeline = [device newRenderPipelineStateWithDescriptor:aoDesc error:&err];

        MTLRenderPipelineDescriptor *compDesc = [[descCls alloc] init];
        compDesc.vertexFunction = vs;
        compDesc.fragmentFunction = fsComp;
        compDesc.colorAttachments[0].pixelFormat = format;
        g_compPipeline = [device newRenderPipelineStateWithDescriptor:compDesc error:&err];

        g_mtlFormat = format;
    }

    if (!g_mtlCopyTex || !g_mtlAOTex || g_mtlW != w || g_mtlH != h) {
        Class tdCls = objc_getClass("MTLTextureDescriptor");
        MTLTextureDescriptor *td = [tdCls texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        g_mtlCopyTex = [device newTextureWithDescriptor:td];

        NSUInteger aoW = (w / 2 > 4) ? (w / 2) : 4;
        NSUInteger aoH = (h / 2 > 4) ? (h / 2) : 4;
        MTLTextureDescriptor *aoTd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:aoW height:aoH mipmapped:NO];
        aoTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        aoTd.storageMode = MTLStorageModePrivate;
        g_mtlAOTex = [device newTextureWithDescriptor:aoTd];

        g_mtlW = w;
        g_mtlH = h;
    }
    return true;
}

static bool IsSupportedDepthFormat(MTLPixelFormat f) {
    NSUInteger v = (NSUInteger)f;
    return (v == 250 || v == 252 || v == 255 || v == 260);
}

static void ProcessMetalDrawable(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawable) {
    bool  ovAct = g_ovActive;
    float ovX = g_ovX, ovY = g_ovY, ovW = g_ovW, ovH = g_ovH;
    g_ovActive = false;
    g_ovX = 0.0f; g_ovY = 0.0f; g_ovW = 0.0f; g_ovH = 0.0f;

    os_unfair_lock_lock(&g_depthLock);
    CFTypeRef   localDepthRef = g_pendDepthRef;
    float       depthRev      = g_pendDepthReversed;
    const char* issue         = g_depthIssue;
    g_pendDepthRef = NULL;
    g_pendArea     = 0;
    g_depthIssue   = NULL;
    os_unfair_lock_unlock(&g_depthLock);

    id<MTLTexture> pendDepth = (__bridge id<MTLTexture>)localDepthRef;
    if (!g_shaderEnabled || !cmdBuf || !drawable || ![(id)drawable respondsToSelector:@selector(texture)]) {
        if (localDepthRef) CFRelease(localDepthRef);
        return;
    }

    @autoreleasepool {
        id<MTLTexture> targetTex = [(id<CAMetalDrawable>)drawable texture];
        if (!targetTex) {
            if (localDepthRef) CFRelease(localDepthRef);
            return;
        }

        NSUInteger w = targetTex.width;
        NSUInteger h = targetTex.height;
        g_lastW = (int)w;
        g_lastH = (int)h;

        if (!SetupMetalPipelines(cmdBuf.device, targetTex.pixelFormat, w, h)) {
            if (localDepthRef) CFRelease(localDepthRef);
            return;
        }

        Class rpdCls = objc_getClass("MTLRenderPassDescriptor");
        bool runAOPass = (g_aoIntensity > 0.01f);
        id<MTLTexture> srcDepth = nil;

        if (g_depthCapture && runAOPass && pendDepth && pendDepth.device == cmdBuf.device && IsSupportedDepthFormat(pendDepth.pixelFormat)) {
            srcDepth = pendDepth;
        }

        if (srcDepth) {
            Class tdCls = objc_getClass("MTLTextureDescriptor");
            if (tdCls && (!g_depthCopyTex || g_depthCopyTex.width != srcDepth.width || g_depthCopyTex.height != srcDepth.height)) {
                MTLTextureDescriptor *dtd = [tdCls texture2DDescriptorWithPixelFormat:srcDepth.pixelFormat width:srcDepth.width height:srcDepth.height mipmapped:NO];
                dtd.usage = MTLTextureUsageShaderRead;
                dtd.storageMode = MTLStorageModePrivate;
                g_depthCopyTex = [cmdBuf.device newTextureWithDescriptor:dtd];
            }
            if (!g_aoPipeline3D && !g_pipe3DFailed) {
                if (!BuildAOPipeline3D(cmdBuf.device)) g_pipe3DFailed = true;
            }
        }

        bool use3D = (g_depthCapture && srcDepth != nil && g_depthCopyTex != nil && g_aoPipeline3D != nil);

        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        if (!blit) {
            if (localDepthRef) CFRelease(localDepthRef);
            return;
        }
        [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(w,h,1) toTexture:g_mtlCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
        if (use3D) {
            [blit copyFromTexture:srcDepth sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(srcDepth.width, srcDepth.height, 1) toTexture:g_depthCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
        }
        [blit endEncoding];

        if (localDepthRef) { CFRelease(localDepthRef); localDepthRef = NULL; }

        ShaderUniforms u = {};
        u.aoIntensity   = g_aoIntensity;
        u.aoRadius      = g_aoRadius;
        u.colorMod      = g_colorMod;
        u.resX          = (float)w;
        u.resY          = (float)h;
        u.saturation    = g_saturation;
        u.vignette      = g_vignette;
        u.sharpness     = g_sharpness;
        u.tonemap       = g_tonemap;
        u.ovActive      = ovAct ? 1.0f : 0.0f;
        u.ovX           = ovX; u.ovY = ovY; u.ovW = ovW; u.ovH = ovH;
        u.depthNear     = g_depthNear;
        u.depthFar      = g_depthFar;
        u.tanHalfFov    = g_tanHalfFov;
        u.depthReversed = depthRev;
        u.depthFlipY    = g_depthFlipY ? 1.0f : 0.0f;

        if (runAOPass) {
            MTLRenderPassDescriptor *aoRPD = [rpdCls renderPassDescriptor];
            aoRPD.colorAttachments[0].texture = g_mtlAOTex;
            aoRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            aoRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> aoEnc = [cmdBuf renderCommandEncoderWithDescriptor:aoRPD];
            [aoEnc setRenderPipelineState:(use3D ? g_aoPipeline3D : g_aoPipeline)];
            [aoEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
            if (use3D) [aoEnc setFragmentTexture:g_depthCopyTex atIndex:1];
            [aoEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
            [aoEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [aoEnc endEncoding];
        }

        MTLRenderPassDescriptor *compRPD = [rpdCls renderPassDescriptor];
        compRPD.colorAttachments[0].texture = targetTex;
        compRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        compRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> compEnc = [cmdBuf renderCommandEncoderWithDescriptor:compRPD];
        [compEnc setRenderPipelineState:g_compPipeline];
        [compEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
        [compEnc setFragmentTexture:g_mtlAOTex atIndex:1];
        [compEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [compEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [compEnc endEncoding];

        g_drawnFrames++;
        snprintf(g_statusStr, sizeof(g_statusStr), "%s %s", use3D ? "AO 3D" : "AO 2D", runAOPass ? "(2-Pass)" : "(1-Pass)");
    }
}

static id hooked_renderEncDesc(id self, SEL _cmd, MTLRenderPassDescriptor *desc) {
    if (__builtin_expect(g_depthCapture && g_shaderEnabled && desc != nil && g_lastW > 0, 0)) {
        id<MTLTexture> dt = desc.depthAttachment.texture;
        id<MTLTexture> ct = desc.colorAttachments[0].texture;
        if (dt && ct && dt.textureType == MTLTextureType2D && dt.width >= 64 && dt.height >= 64 && dt.sampleCount == 1) {
            NSUInteger area = (NSUInteger)ct.width * (NSUInteger)ct.height;
            os_unfair_lock_lock(&g_depthLock);
            id<MTLTexture> curPend = (__bridge id<MTLTexture>)g_pendDepthRef;
            if (area > g_pendArea || (area == g_pendArea && dt == curPend)) {
                if (desc.depthAttachment.storeAction == MTLStoreActionDontCare) desc.depthAttachment.storeAction = MTLStoreActionStore;
                if (desc.depthAttachment.loadAction == MTLLoadActionClear) g_pendDepthReversed = (desc.depthAttachment.clearDepth < 0.5) ? 1.0f : 0.0f;
                if (dt != curPend) {
                    if (g_pendDepthRef) CFRelease(g_pendDepthRef);
                    g_pendDepthRef = CFRetain((__bridge CFTypeRef)dt);
                }
                g_pendArea = area;
            }
            os_unfair_lock_unlock(&g_depthLock);
        }
    }
    return ((id (*)(id, SEL, MTLRenderPassDescriptor *))orig_renderEncDesc)(self, _cmd, desc);
}

static void InstallDepthHook() {
    if (g_depthHookInstalled || !g_cbCls) return;
    Method m = class_getInstanceMethod(g_cbCls, @selector(renderCommandEncoderWithDescriptor:));
    if (m) {
        orig_renderEncDesc = method_getImplementation(m);
        method_setImplementation(m, (IMP)hooked_renderEncDesc);
        g_depthHookInstalled = true;
    }
}

extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled)    { g_shaderEnabled = enabled; }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float val)     { g_aoIntensity = val; }
    __attribute__((visibility("default"))) void SetSSAORadius(float val)        { g_aoRadius = val; }
    __attribute__((visibility("default"))) void SetColorMod(float val)          { g_colorMod = val; }
    __attribute__((visibility("default"))) void SetSaturation(float val)        { g_saturation = val; }
    __attribute__((visibility("default"))) void SetVignette(float val)          { g_vignette = val; }
    __attribute__((visibility("default"))) void SetSharpness(float val)         { g_sharpness = val; }
    __attribute__((visibility("default"))) void SetTonemap(float val)           { g_tonemap = val; }
    __attribute__((visibility("default"))) void SetDepthFlipY(bool flip)        { g_depthFlipY = flip; }

    __attribute__((visibility("default"))) void SetOverlayRect(bool active, float x, float y, float w, float h) {
        g_ovActive = active; g_ovX = x; g_ovY = y; g_ovW = w; g_ovH = h;
    }

    __attribute__((visibility("default"))) void SetDepthCapture(bool on) {
        g_depthCapture = on;
        if (!on) {
            os_unfair_lock_lock(&g_depthLock);
            if (g_pendDepthRef) { CFRelease(g_pendDepthRef); g_pendDepthRef = NULL; }
            g_pendArea = 0;
            os_unfair_lock_unlock(&g_depthLock);
        }
    }
    __attribute__((visibility("default"))) void SetDepthParams(float nearZ, float farZ, float tanHalfFov) {
        g_depthNear  = nearZ; g_depthFar = farZ; g_tanHalfFov = tanHalfFov;
    }

    __attribute__((visibility("default"))) const char* GetSSAODebugInfo() {
        snprintf(g_debugBuffer, sizeof(g_debugBuffer), "Draw:%d | %dx%d | %s", g_drawnFrames, g_lastW, g_lastH, g_statusStr);
        return g_debugBuffer;
    }
    __attribute__((visibility("default"))) const char* GetDepthInfo() { return g_depthInfo; }
}

static IMP orig_presentDrawable = NULL;
static void hooked_presentDrawable(id self, SEL _cmd, id<MTLDrawable> drawable) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawable) ((void (*)(id, SEL, id<MTLDrawable>))orig_presentDrawable)(self, _cmd, drawable);
}

__attribute__((constructor))
static void InitGraphicsHooks() {
    @autoreleasepool {
        dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_NOW);
        dlopen("/System/Library/Frameworks/QuartzCore.framework/QuartzCore", RTLD_NOW);
        typedef id<MTLDevice> (*PFN_MTLCreateSystemDefaultDevice)(void);
        PFN_MTLCreateSystemDefaultDevice fnDev = (PFN_MTLCreateSystemDefaultDevice)dlsym(RTLD_DEFAULT, "MTLCreateSystemDefaultDevice");
        if (fnDev) {
            g_mtlDevice = fnDev();
            if (g_mtlDevice) {
                id<MTLCommandQueue> q = [g_mtlDevice newCommandQueue];
                id<MTLCommandBuffer> cb = [q commandBuffer];
                Class cbCls = [cb class];
                g_cbCls = cbCls;
                if (cbCls) {
                    InstallDepthHook();
                    Method m1 = class_getInstanceMethod(cbCls, @selector(presentDrawable:));
                    if (m1) { orig_presentDrawable = method_getImplementation(m1); method_setImplementation(m1, (IMP)hooked_presentDrawable); }
                }
            }
        }
    }
}
