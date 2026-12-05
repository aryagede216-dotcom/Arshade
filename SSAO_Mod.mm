#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>

// ============================================================================
// State & Uniforms
// ============================================================================
static bool  g_shaderEnabled      = false;
static float g_aoIntensity        = 1.15f;
static float g_aoRadius           = 0.85f;
static float g_bloomIntensity     = 0.35f;
static float g_gradingIntensity   = 0.65f;
static float g_saturation         = 1.08f;
static float g_vignette           = 0.22f;
static float g_sharpness          = 0.25f;
static float g_tonemap            = 0.30f;
static float g_motionBlur         = 0.40f;
static float g_velX               = 0.0f;
static float g_velY               = 0.0f;
static float g_speedFactor        = 0.0f;
static float g_fxaaStrength       = 0.75f;
static float g_colormodIntensity  = 0.65f;
static float g_colormodVibrance   = 0.35f;
static float g_colormodTemp       = 0.10f;
static float g_dofIntensity       = 0.00f;
static float g_dofFocus           = 0.08f;
static float g_fogIntensity       = 0.00f;
static float g_fogDensity         = 0.25f;
static bool  g_depthDebug         = false;
static bool  g_depthFlipY         = true; // Default true untuk MetalANGLE iOS

static volatile int g_metalFrames = 0;
static volatile int g_drawnFrames = 0;
static int  g_lastW = 0;
static int  g_lastH = 0;
static bool g_depthActive = false;
static char g_statusStr[64]    = "Siap";
static char g_debugBuffer[512] = "";

// 28 float = 112 byte (16-byte aligned untuk Metal constant buffer)
struct ShaderUniforms {
    float aoIntensity;
    float aoRadius;
    float bloomIntensity;
    float gradingIntensity;
    float resX;
    float resY;
    float saturation;
    float vignette;
    float sharpness;
    float tonemap;
    float motionBlur;
    float velX;
    float velY;
    float speedFactor;
    float fxaaStrength;
    float colormodIntensity;
    float colormodVibrance;
    float colormodTemp;
    float dofIntensity;
    float dofFocus;
    float fogIntensity;
    float fogDensity;
    float hasDepth;
    float depthDebug;
    float depthFlipY;
    float _pad1;
    float _pad2;
    float _pad3;
};

static id<MTLDevice>              g_mtlDevice       = nil;
static id<MTLRenderPipelineState> g_aoPipeline      = nil;
static id<MTLRenderPipelineState> g_compPipeline    = nil;
static MTLPixelFormat             g_mtlFormat       = MTLPixelFormatInvalid;
static MTLPixelFormat             g_mtlDepthFormat  = MTLPixelFormatInvalid;
static id<MTLTexture>             g_mtlCopyTex      = nil;
static id<MTLTexture>             g_mtlPrevTex      = nil;
static id<MTLTexture>             g_mtlAOTex        = nil;
static id<MTLTexture>             g_mtlDepthCopyTex = nil;
static id<MTLTexture>             g_mtlDummyDepth   = nil;
static NSUInteger                 g_mtlW            = 0;
static NSUInteger                 g_mtlH            = 0;
static NSUInteger                 g_depthW          = 0;
static NSUInteger                 g_depthH          = 0;
static bool                       g_hasPrevFrame    = false;

static id<MTLTexture>             g_frameDepthTex     = nil;
static NSUInteger                 g_frameMaxDepthArea = 0;

static inline bool IsDepthPixelFormat(MTLPixelFormat fmt) {
    switch ((NSUInteger)fmt) {
        case 250: // MTLPixelFormatDepth16Unorm
        case MTLPixelFormatDepth32Float:
        case MTLPixelFormatDepth32Float_Stencil8:
            return true;
        default:
            return false;
    }
}

// ============================================================================
// Metal Shader (True 3D SSAO, 3D DoF, 3D Fog, FXAA, ColorMod, Motion Blur)
// ============================================================================
static const char kMetalShaderCStr[] = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float aoIntensity;
    float aoRadius;
    float bloomIntensity;
    float gradingIntensity;
    float resX;
    float resY;
    float saturation;
    float vignette;
    float sharpness;
    float tonemap;
    float motionBlur;
    float velX;
    float velY;
    float speedFactor;
    float fxaaStrength;
    float colormodIntensity;
    float colormodVibrance;
    float colormodTemp;
    float dofIntensity;
    float dofFocus;
    float fogIntensity;
    float fogDensity;
    float hasDepth;
    float depthDebug;
    float depthFlipY;
    float _pad1;
    float _pad2;
    float _pad3;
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

inline float2 getDepthUV(float2 uv, float flipY) {
    return (flipY > 0.5) ? float2(uv.x, 1.0 - uv.y) : uv;
}

// Konversi Z-buffer GTA SA (Near ~0.9m, Far ~1000m) ke jarak linear [0..1]
inline float linearizeDepth(float d) {
    const float zNear = 0.90;
    const float zFar  = 1000.0;
    float zEye = (zNear * zFar) / max(zFar - d * (zFar - zNear), 0.001);
    return saturate((zEye - zNear) / (zFar - zNear));
}

// Rekonstruksi posisi 3D view-space (meter)
inline float3 getViewPos(float2 uv, float zLin) {
    float2 ndc = uv * 2.0 - 1.0;
    float zMeters = zLin * 1000.0 + 0.90;
    return float3(ndc.x * zMeters * 0.85, ndc.y * zMeters * 0.52, zMeters);
}

inline half3 applyFXAA(texture2d<half> tex, sampler s, float2 uv, float2 texel, half3 centerCol, float strength) {
    half lumaM  = getLuma(centerCol);
    half lumaNW = getLuma(tex.sample(s, uv + float2(-texel.x, -texel.y)).rgb);
    half lumaNE = getLuma(tex.sample(s, uv + float2( texel.x, -texel.y)).rgb);
    half lumaSW = getLuma(tex.sample(s, uv + float2(-texel.x,  texel.y)).rgb);
    half lumaSE = getLuma(tex.sample(s, uv + float2( texel.x,  texel.y)).rgb);

    half lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
    half lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
    half lumaRange = lumaMax - lumaMin;

    if (lumaRange < max(0.0312h, lumaMax * 0.125h)) {
        return centerCol;
    }

    float2 dir;
    dir.x = -float((lumaNW + lumaNE) - (lumaSW + lumaSE));
    dir.y =  float((lumaNW + lumaSW) - (lumaNE + lumaSE));

    float dirReduce = max(float(lumaNW + lumaNE + lumaSW + lumaSE) * 0.03125, 0.0078125);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, float2(-8.0), float2(8.0)) * texel;

    half3 rgbA = 0.5h * (
        tex.sample(s, clamp(uv + dir * (1.0 / 3.0 - 0.5), float2(0.001), float2(0.999))).rgb +
        tex.sample(s, clamp(uv + dir * (2.0 / 3.0 - 0.5), float2(0.001), float2(0.999))).rgb
    );

    half3 rgbB = rgbA * 0.5h + 0.25h * (
        tex.sample(s, clamp(uv + dir * -0.5, float2(0.001), float2(0.999))).rgb +
        tex.sample(s, clamp(uv + dir *  0.5, float2(0.001), float2(0.999))).rgb
    );

    half lumaB = getLuma(rgbB);
    half3 aaCol = (lumaB < lumaMin || lumaB > lumaMax) ? rgbA : rgbB;
    return mix(centerCol, aaCol, half(saturate(strength)));
}

inline half3 applyColorMod(half3 col, float intensity, float vibrance, float temp) {
    half3 res = col;

    if (abs(vibrance) > 0.005) {
        half luma = getLuma(res);
        half maxC = max(res.r, max(res.g, res.b));
        half minC = min(res.r, min(res.g, res.b));
        half sat  = maxC - minC;
        res = mix(half3(luma), res, 1.0h + half(vibrance) * (1.0h - sat));
    }

    if (abs(temp) > 0.005) {
        half t = half(clamp(temp, -1.0, 1.0));
        half3 warmCool = half3(1.0h + 0.14h * t, 1.0h + 0.02h * t, 1.0h - 0.15h * t);
        half lumaBefore = getLuma(res);
        res *= warmCool;
        half lumaAfter = max(getLuma(res), 0.001h);
        res *= (lumaBefore / lumaAfter);
    }

    if (intensity > 0.005) {
        half k = half(saturate(intensity));
        half3 gammaCol = pow(max(res, half3(0.0001h)), half3(1.0h + 0.14h * k));
        half3 sCurve = gammaCol * gammaCol * (3.0h - 2.0h * gammaCol);
        half3 modCol = mix(gammaCol, sCurve, 0.38h * k);

        half l = getLuma(modCol);
        half3 splitTint = mix(half3(0.95h, 0.99h, 1.05h), half3(1.05h, 1.01h, 0.94h), smoothstep(0.2h, 0.8h, l));
        modCol *= mix(half3(1.0h), splitTint, 0.45h * k);
        res = mix(res, saturate(modCol), k);
    }

    return saturate(res);
}

// PASS 1: True 3D SSAO (Normal menghadap kamera + Depth Discontinuity Guard)
// Output: R = Occlusion, G = LinearDepth01, B = Unused
fragment half4 fs_ao_pass(VertexOut in [[stage_in]],
                          texture2d<half> colorTex [[texture(0)]],
                          depth2d<float> depthTex [[texture(1)]],
                          constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    constexpr sampler ds(mag_filter::nearest, min_filter::nearest, address::clamp_to_edge);

    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    if (u.hasDepth > 0.5) {
        float2 dUV = getDepthUV(uv, u.depthFlipY);
        float rawD = depthTex.sample(ds, dUV);
        float centerZ = linearizeDepth(rawD);

        if (rawD >= 0.9990 || u.aoIntensity <= 0.01) {
            return half4(0.0h, half(centerZ), 0.0h, 1.0h);
        }

        float zL = linearizeDepth(depthTex.sample(ds, getDepthUV(uv + float2(-texel.x, 0.0), u.depthFlipY)));
        float zR = linearizeDepth(depthTex.sample(ds, getDepthUV(uv + float2( texel.x, 0.0), u.depthFlipY)));
        float zU = linearizeDepth(depthTex.sample(ds, getDepthUV(uv + float2(0.0, -texel.y), u.depthFlipY)));
        float zD = linearizeDepth(depthTex.sample(ds, getDepthUV(uv + float2(0.0,  texel.y), u.depthFlipY)));

        float3 pC = getViewPos(uv, centerZ);
        float3 pL = getViewPos(uv + float2(-texel.x, 0.0), zL);
        float3 pR = getViewPos(uv + float2( texel.x, 0.0), zR);
        float3 pU = getViewPos(uv + float2(0.0, -texel.y), zU);
        float3 pD = getViewPos(uv + float2(0.0,  texel.y), zD);

        float3 dPdx = (abs(zR - centerZ) < abs(centerZ - zL)) ? (pR - pC) : (pC - pL);
        float3 dPdy = (abs(zD - centerZ) < abs(centerZ - zU)) ? (pD - pC) : (pC - pU);
        // Normal menghadap kamera (-Z)
        float3 normal = normalize(cross(dPdy, dPdx));

        float scale = max(u.resY, 1.0) / 1080.0;
        float radiusPx = clamp((u.aoRadius * 36.0 * scale) / max(pC.z * 0.16, 0.65), 4.0, 38.0);
        float worldRadius = clamp(u.aoRadius * 1.10, 0.25, 2.5);
        float angle0 = ignNoise(in.position.xy) * 6.2831853;

        float totalAO = 0.0;
        for (int i = 0; i < 12; i++) {
            float fi = float(i);
            float r = sqrt((fi + 0.5) / 12.0);
            float th = fi * 2.3999632 + angle0;
            float2 offs = float2(cos(th), sin(th)) * r;
            float2 sUV = clamp(uv + offs * texel * radiusPx, float2(0.002), float2(0.998));

            float sRaw = depthTex.sample(ds, getDepthUV(sUV, u.depthFlipY));
            if (sRaw >= 0.9990) continue;

            float sZ = linearizeDepth(sRaw);
            float3 sPos = getViewPos(sUV, sZ);
            float3 v = sPos - pC;
            float dist = length(v);
            float zJump = abs(sPos.z - pC.z);

            // Guard ketat mencegah halo hitam di sekeliling karakter/objek
            if (dist > 0.02 && dist < worldRadius && zJump < worldRadius * 0.60) {
                float nDotV = dot(normal, v / dist);
                float occ = max(0.0, nDotV - 0.18);
                float rangeFalloff = 1.0 - smoothstep(worldRadius * 0.30, worldRadius, dist);
                totalAO += occ * rangeFalloff;
            }
        }

        float distFade = 1.0 - smoothstep(0.18, 0.55, centerZ);
        float occlusion = clamp((totalAO / 12.0) * u.aoIntensity * 2.2 * distFade, 0.0, 0.72);
        return half4(half(occlusion), half(centerZ), 0.0h, 1.0h);
    }

    // Fallback 2D Luminance AO
    half centerLuma = getLuma(colorTex.sample(s, uv).rgb);
    if (u.aoIntensity <= 0.01) {
        return half4(0.0h, centerLuma, 0.0h, 1.0h);
    }

    float scale = max(u.resY, 1.0) / 1080.0;
    float baseRadius = max(4.0, u.aoRadius * 20.0 * scale);
    half normFactor = 1.0h / max(centerLuma + 0.15h, 0.22h);
    float angle0 = ignNoise(in.position.xy) * 6.2831853;

    half totalAO = 0.0h;
    for (int i = 0; i < 12; i++) {
        float fi = float(i);
        float r = sqrt((fi + 0.5) / 12.0);
        float th = fi * 2.3999632 + angle0;
        float2 offs = float2(cos(th), sin(th)) * r;
        float2 sUV = clamp(uv + offs * texel * baseRadius, float2(0.002), float2(0.998));
        half sLuma = getLuma(colorTex.sample(s, sUV).rgb);
        half diff = (sLuma - centerLuma) * normFactor;
        if (diff > 0.02h) {
            half w = smoothstep(0.02h, 0.50h, diff) * (1.0h - smoothstep(0.60h, 1.30h, diff));
            totalAO += w * half(1.0 - 0.5 * r);
        }
    }

    totalAO = (totalAO / 12.0h) * half(u.aoIntensity * 1.25);
    half horizonFade = half(smoothstep(0.12, 0.48, uv.y));
    half occlusion = clamp(totalAO * horizonFade, 0.0h, 0.65h);
    return half4(occlusion, centerLuma, 0.0h, 1.0h);
}

// PASS 2: Komposit Akhir
fragment half4 fs_composite_pass(VertexOut in [[stage_in]],
                                 texture2d<half> colorTex [[texture(0)]],
                                 texture2d<half> aoTex [[texture(1)]],
                                 texture2d<half> prevTex [[texture(2)]],
                                 depth2d<float> depthTex [[texture(3)]],
                                 constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    constexpr sampler ds(mag_filter::nearest, min_filter::nearest, address::clamp_to_edge);

    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
    float scale = max(u.resY, 1.0) / 1080.0;

    half4 base = colorTex.sample(s, uv);
    half4 aoC  = aoTex.sample(s, uv);

    float rawD = (u.hasDepth > 0.5) ? depthTex.sample(ds, getDepthUV(uv, u.depthFlipY)) : 1.0;
    float zLin = (u.hasDepth > 0.5) ? linearizeDepth(rawD) : float(aoC.g);

    // Mode Debug Z-Buffer
    if (u.depthDebug > 0.5) {
        if (u.hasDepth < 0.5) {
            return half4(0.85h, 0.15h, 0.25h, 1.0h);
        }
        half visD = half(pow(saturate(zLin), 0.42));
        return half4(visD, visD, visD, 1.0h);
    }

    // 1. FXAA Anti-Aliasing
    half3 src = (u.fxaaStrength > 0.01)
              ? applyFXAA(colorTex, s, uv, texel, base.rgb, u.fxaaStrength)
              : base.rgb;
    half3 col = src;
    float noise = ignNoise(in.position.xy);

    // 2. True 3D Depth of Field (Bokeh DoF berbasis Z-Buffer)
    if (u.hasDepth > 0.5 && u.dofIntensity > 0.01 && rawD < 0.9990) {
        float coc = smoothstep(u.dofFocus, min(u.dofFocus + 0.40, 0.95), zLin);
        if (coc > 0.02) {
            constexpr float2 bokDirs[8] = {
                float2( 1.0,  0.0), float2(-1.0,  0.0), float2( 0.0,  1.0), float2( 0.0, -1.0),
                float2( 0.7071,  0.7071), float2(-0.7071,  0.7071),
                float2( 0.7071, -0.7071), float2(-0.7071, -0.7071)
            };
            float blurRad = coc * u.dofIntensity * 12.0 * scale;
            float rot = noise * 6.2831853;
            float cs = cos(rot), sn = sin(rot);
            float2x2 rotMat = float2x2(cs, -sn, sn, cs);

            half3 dofAcc = col;
            half dofW = 1.0h;
            for (int i = 0; i < 8; i++) {
                float2 offs = (rotMat * bokDirs[i]) * texel * blurRad;
                float2 sUV = clamp(uv + offs, float2(0.002), float2(0.998));
                float sZ = linearizeDepth(depthTex.sample(ds, getDepthUV(sUV, u.depthFlipY)));
                if (sZ >= zLin - 0.015) {
                    dofAcc += colorTex.sample(s, sUV).rgb;
                    dofW += 1.0h;
                }
            }
            col = dofAcc / dofW;
        }
    }

    // 3. Smooth Camera Motion Blur (Tanpa ghosting saat kamera diam)
    if (u.motionBlur > 0.01) {
        float2 centerDir = uv - 0.5;
        float dist = length(centerDir);
        float radialMask = smoothstep(0.18, 0.88, dist);
        radialMask *= radialMask;

        float2 rawVec = float2(u.velX, u.velY) * 0.038
                      + centerDir * (u.speedFactor * 0.048 * radialMask);
        rawVec *= u.motionBlur;

        float rawLen = length(rawVec);
        float maxLen = 0.068;
        float compLen = (rawLen > 1e-5) ? (rawLen / (1.0 + rawLen / maxLen)) : 0.0;
        float2 blurVec = (rawLen > 1e-5) ? (rawVec * (compLen / rawLen)) : float2(0.0);

        if (compLen > 0.0012) {
            half3 mbAccum = col;
            half mbWeight = 1.0h;
            float jitter = noise - 0.5;

            for (int i = 1; i <= 8; i++) {
                float t = (float(i) + jitter * 0.75) / 8.5;
                float2 sUV = clamp(uv - blurVec * t, float2(0.002), float2(0.998));
                half w = half(0.5 + 0.5 * cos(t * 3.14159265));
                mbAccum += colorTex.sample(s, sUV).rgb * w;
                mbWeight += w;
            }
            col = mbAccum / mbWeight;

            float2 prevUV = clamp(uv - blurVec * 0.40, float2(0.002), float2(0.998));
            half3 prevCol = prevTex.sample(s, prevUV).rgb;
            half motionMask = saturate(half(compLen * 24.0));
            half temporalWeight = saturate(half(u.motionBlur * 0.25) * motionMask);
            col = mix(col, prevCol, temporalWeight);
        }
    }

    // 4. Geometry-Aware Bilateral AO Blur
    if (u.aoIntensity > 0.01) {
        constexpr float2 o4[4] = { float2(2.5, 0.0), float2(-2.5, 0.0), float2(0.0, 2.5), float2(0.0, -2.5) };
        half ao = aoC.r;
        half wsum = 1.0h;
        half edgeSharpness = (u.hasDepth > 0.5) ? 65.0h : 14.0h;
        for (int i = 0; i < 4; i++) {
            half4 a = aoTex.sample(s, uv + o4[i] * texel);
            half w = exp(-abs(a.g - aoC.g) * edgeSharpness);
            ao += a.r * w;
            wsum += w;
        }
        col *= (1.0h - ao / wsum);
    }

    // 5. Subtle 3D Atmospheric Distance Fog (Hanya jarak jauh)
    if (u.hasDepth > 0.5 && u.fogIntensity > 0.01 && rawD < 0.9990) {
        float fogStart = 0.14;
        float fogFactor = 1.0 - exp(-max(0.0, zLin - fogStart) * (u.fogDensity * 5.0));
        fogFactor = saturate(fogFactor * u.fogIntensity * 0.75);
        half3 fogCol = half3(0.66h, 0.74h, 0.84h);
        col = mix(col, fogCol, half(fogFactor));
    }

    // 6. Adaptive Sharpen
    if (u.sharpness > 0.01) {
        half3 blur = 0.25h * (colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb +
                              colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb +
                              colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb +
                              colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb);
        half3 detail = clamp(src - blur, -0.14h, 0.14h);
        col += detail * half(u.sharpness * 0.85);
    }

    // 7. Highlight-Only 8-Tap Bloom (Tidak membuat jalanan memutih)
    if (u.bloomIntensity > 0.01) {
        constexpr float2 dirsInner[4] = {
            float2(1.0, 0.0), float2(-1.0, 0.0), float2(0.0, 1.0), float2(0.0, -1.0)
        };
        constexpr float2 dirsOuter[4] = {
            float2(0.7071, 0.7071), float2(-0.7071, 0.7071),
            float2(0.7071, -0.7071), float2(-0.7071, -0.7071)
        };
        float r1 = 5.0 * scale;
        float r2 = 13.0 * scale;
        half3 acc = half3(0.0h);
        for (int i = 0; i < 4; i++) {
            half3 c1 = colorTex.sample(s, clamp(uv + dirsInner[i] * r1 * texel, float2(0.002), float2(0.998))).rgb;
            half3 c2 = colorTex.sample(s, clamp(uv + dirsOuter[i] * r2 * texel, float2(0.002), float2(0.998))).rgb;
            acc += c1 * smoothstep(0.76h, 1.00h, getLuma(c1));
            acc += c2 * smoothstep(0.76h, 1.00h, getLuma(c2)) * 0.85h;
        }
        col += (acc / 7.4h) * half(u.bloomIntensity * 0.85);
    }

    // 8. Filmic Tonemap
    if (u.tonemap > 0.01) {
        col = mix(col, acesFilm(col * 1.05h), half(saturate(u.tonemap)));
    }

    // 9. ColorMod GTA SA
    if (u.colormodIntensity > 0.005 || abs(u.colormodVibrance) > 0.005 || abs(u.colormodTemp) > 0.005) {
        col = applyColorMod(col, u.colormodIntensity, u.colormodVibrance, u.colormodTemp);
    }

    // 10. Color Grading
    if (u.gradingIntensity > 0.01) {
        half g = half(u.gradingIntensity);
        half3 graded = (col - 0.5h) * (1.0h + 0.18h * g) + 0.5h;
        half l = getLuma(col);
        half3 tint = mix(half3(0.96h, 1.0h, 1.05h), half3(1.04h, 1.0h, 0.95h), smoothstep(0.25h, 0.75h, l));
        graded *= mix(half3(1.0h), tint, saturate(0.5h * g));
        col = mix(col, saturate(graded), saturate(g * 0.8h));
    }

    // 11. Saturation & Vignette
    col = mix(half3(getLuma(col)), col, half(u.saturation));

    if (u.vignette > 0.01) {
        half d = half(length((uv - 0.5) * 1.4142));
        half v = smoothstep(0.35h, 1.0h, d);
        col *= 1.0h - half(u.vignette) * v * v * 0.7h;
    }

    // 12. Dither Anti-Banding
    col += half((noise - 0.5) / 255.0);

    return half4(saturate(col), base.a);
}
)METAL";

// ============================================================================
// Pipeline & Resource Setup
// ============================================================================
static bool SetupMetalPipelines(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h, id<MTLTexture> capturedDepth) {
    if (!device || format == MTLPixelFormatInvalid || w < 4 || h < 4) return false;

    if (!g_aoPipeline || !g_compPipeline || g_mtlFormat != format) {
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:kMetalShaderCStr];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            snprintf(g_statusStr, sizeof(g_statusStr), "Shader gagal compile");
            if (err) NSLog(@"[ARshade] Shader error: %@", err);
            return false;
        }
        id<MTLFunction> vs     = [lib newFunctionWithName:@"vs_main"];
        id<MTLFunction> fsAO   = [lib newFunctionWithName:@"fs_ao_pass"];
        id<MTLFunction> fsComp = [lib newFunctionWithName:@"fs_composite_pass"];
        if (!vs || !fsAO || !fsComp) return false;

        Class descCls = objc_getClass("MTLRenderPipelineDescriptor");
        if (!descCls) return false;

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

        if (!g_aoPipeline || !g_compPipeline) return false;
        g_mtlFormat = format;
    }

    Class tdCls = objc_getClass("MTLTextureDescriptor");
    if (!tdCls) return false;

    if (!g_mtlCopyTex || !g_mtlPrevTex || !g_mtlAOTex || g_mtlW != w || g_mtlH != h || g_mtlCopyTex.pixelFormat != format) {
        MTLTextureDescriptor *td = [tdCls texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        g_mtlCopyTex = [device newTextureWithDescriptor:td];
        g_mtlPrevTex = [device newTextureWithDescriptor:td];
        g_hasPrevFrame = false;

        MTLTextureDescriptor *aoTd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w/2 height:h/2 mipmapped:NO];
        aoTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        aoTd.storageMode = MTLStorageModePrivate;
        g_mtlAOTex = [device newTextureWithDescriptor:aoTd];

        g_mtlW = w;
        g_mtlH = h;
    }

    if (!g_mtlDummyDepth) {
        MTLTextureDescriptor *dtd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:4 height:4 mipmapped:NO];
        dtd.usage = MTLTextureUsageShaderRead;
        dtd.storageMode = MTLStorageModePrivate;
        g_mtlDummyDepth = [device newTextureWithDescriptor:dtd];
    }

    if (capturedDepth) {
        NSUInteger dw = capturedDepth.width;
        NSUInteger dh = capturedDepth.height;
        MTLPixelFormat dfmt = capturedDepth.pixelFormat;
        if (!g_mtlDepthCopyTex || g_depthW != dw || g_depthH != dh || g_mtlDepthFormat != dfmt) {
            MTLTextureDescriptor *ztd = [tdCls texture2DDescriptorWithPixelFormat:dfmt width:dw height:dh mipmapped:NO];
            ztd.usage = MTLTextureUsageShaderRead;
            ztd.storageMode = MTLStorageModePrivate;
            g_mtlDepthCopyTex = [device newTextureWithDescriptor:ztd];
            g_depthW = dw;
            g_depthH = dh;
            g_mtlDepthFormat = dfmt;
        }
    }

    return (g_aoPipeline && g_compPipeline && g_mtlCopyTex && g_mtlPrevTex && g_mtlAOTex && g_mtlDummyDepth);
}

static void ProcessMetalDrawable(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawable) {
    g_metalFrames++;

    id<MTLTexture> capturedDepth = g_frameDepthTex;
    g_frameDepthTex = nil;
    g_frameMaxDepthArea = 0;

    if (!g_shaderEnabled || !cmdBuf || !drawable) return;
    if (![(id)drawable respondsToSelector:@selector(texture)]) return;

    id<MTLTexture> targetTex = [(id<CAMetalDrawable>)drawable texture];
    if (!targetTex) return;

    NSUInteger w = targetTex.width;
    NSUInteger h = targetTex.height;
    g_lastW = (int)w;
    g_lastH = (int)h;

    if (!SetupMetalPipelines(cmdBuf.device, targetTex.pixelFormat, w, h, capturedDepth)) return;

    Class rpdCls = objc_getClass("MTLRenderPassDescriptor");
    if (!rpdCls) return;

    bool hasValidDepth = (capturedDepth != nil && g_mtlDepthCopyTex != nil);
    g_depthActive = hasValidDepth;

    id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
    if (!blit) return;
    [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(w, h, 1) toTexture:g_mtlCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    if (!g_hasPrevFrame) {
        [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(w, h, 1) toTexture:g_mtlPrevTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        g_hasPrevFrame = true;
    }
    if (hasValidDepth) {
        [blit copyFromTexture:capturedDepth sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(g_depthW, g_depthH, 1) toTexture:g_mtlDepthCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    }
    [blit endEncoding];

    id<MTLTexture> depthBinding = hasValidDepth ? g_mtlDepthCopyTex : g_mtlDummyDepth;

    ShaderUniforms u = {
        g_aoIntensity, g_aoRadius, g_bloomIntensity, g_gradingIntensity,
        (float)w, (float)h, g_saturation, g_vignette,
        g_sharpness, g_tonemap, g_motionBlur, g_velX,
        g_velY, g_speedFactor, g_fxaaStrength, g_colormodIntensity,
        g_colormodVibrance, g_colormodTemp, g_dofIntensity, g_dofFocus,
        g_fogIntensity, g_fogDensity, hasValidDepth ? 1.0f : 0.0f, g_depthDebug ? 1.0f : 0.0f,
        g_depthFlipY ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f
    };

    MTLRenderPassDescriptor *aoRPD = [rpdCls renderPassDescriptor];
    aoRPD.colorAttachments[0].texture = g_mtlAOTex;
    aoRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    aoRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> aoEnc = [cmdBuf renderCommandEncoderWithDescriptor:aoRPD];
    if (!aoEnc) return;
    [aoEnc setRenderPipelineState:g_aoPipeline];
    [aoEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
    [aoEnc setFragmentTexture:depthBinding atIndex:1];
    [aoEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [aoEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [aoEnc endEncoding];

    MTLRenderPassDescriptor *compRPD = [rpdCls renderPassDescriptor];
    compRPD.colorAttachments[0].texture = targetTex;
    compRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    compRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> compEnc = [cmdBuf renderCommandEncoderWithDescriptor:compRPD];
    if (!compEnc) return;
    [compEnc setRenderPipelineState:g_compPipeline];
    [compEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
    [compEnc setFragmentTexture:g_mtlAOTex atIndex:1];
    [compEnc setFragmentTexture:g_mtlPrevTex atIndex:2];
    [compEnc setFragmentTexture:depthBinding atIndex:3];
    [compEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [compEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [compEnc endEncoding];

    id<MTLTexture> tmp = g_mtlPrevTex;
    g_mtlPrevTex = g_mtlCopyTex;
    g_mtlCopyTex = tmp;

    g_drawnFrames++;
    snprintf(g_statusStr, sizeof(g_statusStr), hasValidDepth ? "3D Depth OK" : "2D Fallback");
}

// ============================================================================
// C Exports & Metal Hooks
// ============================================================================
extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled) {
        g_shaderEnabled = enabled;
        if (!enabled) {
            g_hasPrevFrame = false;
            g_depthActive = false;
        }
    }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float val)      { g_aoIntensity = val; }
    __attribute__((visibility("default"))) void SetSSAORadius(float val)         { g_aoRadius = val; }
    __attribute__((visibility("default"))) void SetBloomIntensity(float val)     { g_bloomIntensity = val; }
    __attribute__((visibility("default"))) void SetGradingIntensity(float val)   { g_gradingIntensity = val; }
    __attribute__((visibility("default"))) void SetSaturation(float val)         { g_saturation = val; }
    __attribute__((visibility("default"))) void SetVignette(float val)           { g_vignette = val; }
    __attribute__((visibility("default"))) void SetSharpness(float val)          { g_sharpness = val; }
    __attribute__((visibility("default"))) void SetTonemap(float val)            { g_tonemap = val; }
    __attribute__((visibility("default"))) void SetMotionBlur(float val)         { g_motionBlur = val; }
    __attribute__((visibility("default"))) void SetFXAAStrength(float val)       { g_fxaaStrength = val; }
    __attribute__((visibility("default"))) void SetColorModIntensity(float val)  { g_colormodIntensity = val; }
    __attribute__((visibility("default"))) void SetColorModVibrance(float val)   { g_colormodVibrance = val; }
    __attribute__((visibility("default"))) void SetColorModTemp(float val)       { g_colormodTemp = val; }
    __attribute__((visibility("default"))) void SetDoFIntensity(float val)       { g_dofIntensity = val; }
    __attribute__((visibility("default"))) void SetDoFFocus(float val)           { g_dofFocus = val; }
    __attribute__((visibility("default"))) void SetFogIntensity(float val)       { g_fogIntensity = val; }
    __attribute__((visibility("default"))) void SetFogDensity(float val)         { g_fogDensity = val; }
    __attribute__((visibility("default"))) void SetDepthDebug(bool enabled)      { g_depthDebug = enabled; }
    __attribute__((visibility("default"))) void SetDepthFlipY(bool enabled)      { g_depthFlipY = enabled; }
    __attribute__((visibility("default"))) void SetMotionVelocity(float vx, float vy, float speed) {
        g_velX = vx;
        g_velY = vy;
        g_speedFactor = speed;
    }
    __attribute__((visibility("default"))) const char* GetSSAODebugInfo() {
        snprintf(g_debugBuffer, sizeof(g_debugBuffer), "Draw:%d | %dx%d | Z:%dx%d (%s)",
                 g_drawnFrames, g_lastW, g_lastH, (int)g_depthW, (int)g_depthH, g_statusStr);
        return g_debugBuffer;
    }
}

static IMP orig_newTextureWithDescriptor = NULL;
static IMP orig_renderCommandEncoder = NULL;
static IMP orig_presentDrawable = NULL;
static IMP orig_presentDrawableAtTime = NULL;
static IMP orig_presentDrawableAfterMin = NULL;

static id<MTLTexture> hooked_newTextureWithDescriptor(id self, SEL _cmd, MTLTextureDescriptor *desc) {
    if (desc && IsDepthPixelFormat(desc.pixelFormat)) {
        desc.usage |= MTLTextureUsageShaderRead;
        if (desc.storageMode == MTLStorageModeMemoryless) {
            desc.storageMode = MTLStorageModePrivate;
        }
    }
    if (orig_newTextureWithDescriptor) {
        return ((id<MTLTexture> (*)(id, SEL, MTLTextureDescriptor *))orig_newTextureWithDescriptor)(self, _cmd, desc);
    }
    return nil;
}

static id<MTLRenderCommandEncoder> hooked_renderCommandEncoder(id self, SEL _cmd, MTLRenderPassDescriptor *desc) {
    if (desc && desc.depthAttachment && desc.depthAttachment.texture) {
        id<MTLTexture> dTex = desc.depthAttachment.texture;
        NSUInteger dw = dTex.width;
        NSUInteger dh = dTex.height;

        if (dw >= 480 && dh >= 320 && IsDepthPixelFormat(dTex.pixelFormat)) {
            if (dTex.storageMode != MTLStorageModeMemoryless) {
                if (desc.depthAttachment.storeAction == MTLStoreActionDontCare) {
                    desc.depthAttachment.storeAction = MTLStoreActionStore;
                } else if (desc.depthAttachment.storeAction == MTLStoreActionMultisampleResolve) {
                    desc.depthAttachment.storeAction = MTLStoreActionStoreAndMultisampleResolve;
                }

                NSUInteger area = dw * dh;
                if (area >= g_frameMaxDepthArea) {
                    g_frameDepthTex = dTex;
                    g_frameMaxDepthArea = area;
                }
            }
        }
    }
    if (orig_renderCommandEncoder) {
        return ((id<MTLRenderCommandEncoder> (*)(id, SEL, MTLRenderPassDescriptor *))orig_renderCommandEncoder)(self, _cmd, desc);
    }
    return nil;
}

static void hooked_presentDrawable(id self, SEL _cmd, id<MTLDrawable> drawable) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawable) ((void (*)(id, SEL, id<MTLDrawable>))orig_presentDrawable)(self, _cmd, drawable);
}
static void hooked_presentDrawableAtTime(id self, SEL _cmd, id<MTLDrawable> drawable, CFTimeInterval time) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawableAtTime) ((void (*)(id, SEL, id<MTLDrawable>, CFTimeInterval))orig_presentDrawableAtTime)(self, _cmd, drawable, time);
}
static void hooked_presentDrawableAfterMin(id self, SEL _cmd, id<MTLDrawable> drawable, CFTimeInterval dur) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawableAfterMin) ((void (*)(id, SEL, id<MTLDrawable>, CFTimeInterval))orig_presentDrawableAfterMin)(self, _cmd, drawable, dur);
}

__attribute__((constructor))
static void InitGraphicsHooks() {
    dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_NOW);
    dlopen("/System/Library/Frameworks/QuartzCore.framework/QuartzCore", RTLD_NOW);
    typedef id<MTLDevice> (*PFN_MTLCreateSystemDefaultDevice)(void);
    PFN_MTLCreateSystemDefaultDevice fnDev = (PFN_MTLCreateSystemDefaultDevice)dlsym(RTLD_DEFAULT, "MTLCreateSystemDefaultDevice");
    if (fnDev) {
        g_mtlDevice = fnDev();
        if (g_mtlDevice) {
            Class devCls = [g_mtlDevice class];
            if (devCls) {
                Method md = class_getInstanceMethod(devCls, @selector(newTextureWithDescriptor:));
                if (md) {
                    orig_newTextureWithDescriptor = method_getImplementation(md);
                    method_setImplementation(md, (IMP)hooked_newTextureWithDescriptor);
                }
            }

            id<MTLCommandQueue> q = [g_mtlDevice newCommandQueue];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            Class cbCls = [cb class];
            if (cbCls) {
                Method m0 = class_getInstanceMethod(cbCls, @selector(renderCommandEncoderWithDescriptor:));
                if (m0) { orig_renderCommandEncoder = method_getImplementation(m0); method_setImplementation(m0, (IMP)hooked_renderCommandEncoder); }
                Method m1 = class_getInstanceMethod(cbCls, @selector(presentDrawable:));
                if (m1) { orig_presentDrawable = method_getImplementation(m1); method_setImplementation(m1, (IMP)hooked_presentDrawable); }
                Method m2 = class_getInstanceMethod(cbCls, @selector(presentDrawable:atTime:));
                if (m2) { orig_presentDrawableAtTime = method_getImplementation(m2); method_setImplementation(m2, (IMP)hooked_presentDrawableAtTime); }
                Method m3 = class_getInstanceMethod(cbCls, @selector(presentDrawable:afterMinimumDuration:));
                if (m3) { orig_presentDrawableAfterMin = method_getImplementation(m3); method_setImplementation(m3, (IMP)hooked_presentDrawableAfterMin); }
            }
        }
    }
}
