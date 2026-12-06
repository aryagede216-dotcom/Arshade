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
static bool  g_shaderEnabled    = false;
static float g_aoIntensity      = 1.15f;
static float g_aoRadius         = 1.00f;
static float g_dofIntensity     = 1.00f;
static float g_dofFocus         = 0.75f;
static float g_dofFar           = 1.00f;
static float g_dofNear          = 0.65f;
static float g_colorMod1        = 0.70f;
static float g_colorMod2        = 0.60f;
static float g_gradingIntensity = 0.45f;
static float g_saturation       = 1.05f;
static float g_vignette         = 0.20f;
static float g_sharpness        = 0.25f;
static float g_tonemap          = 0.28f;

static bool  g_overlayActive    = false;
static float g_overlayX         = 0.0f;
static float g_overlayY         = 0.0f;
static float g_overlayW         = 0.0f;
static float g_overlayH         = 0.0f;

static volatile int g_drawnFrames = 0;
static int  g_lastW = 0;
static int  g_lastH = 0;
static char g_statusStr[64]    = "Ready";
static char g_debugBuffer[256] = "";

// 20 float = 80 byte (16-byte aligned untuk Metal constant buffer)
struct ShaderUniforms {
    float aoIntensity;
    float aoRadius;
    float colorMod1;
    float colorMod2;
    float gradingIntensity;
    float resX;
    float resY;
    float saturation;
    float vignette;
    float sharpness;
    float tonemap;
    float dofIntensity;
    float dofFocus;
    float dofFar;
    float dofNear;
    float overlayActive;
    float overlayX;
    float overlayY;
    float overlayW;
    float overlayH;
};

static id<MTLDevice>              g_mtlDevice    = nil;
static id<MTLRenderPipelineState> g_aoPipeline   = nil;
static id<MTLRenderPipelineState> g_compPipeline = nil;
static MTLPixelFormat             g_mtlFormat    = MTLPixelFormatInvalid;
static id<MTLTexture>             g_mtlCopyTex   = nil;
static id<MTLTexture>             g_mtlAOTex     = nil;
static NSUInteger                 g_mtlW         = 0;
static NSUInteger                 g_mtlH         = 0;

// ============================================================================
// Metal Shader (MXAO + Anti-Ghosting World CinematicDOF + Timecyc ColorMod)
// ============================================================================
static const char kMetalShaderCStr[] = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float aoIntensity;
    float aoRadius;
    float colorMod1;
    float colorMod2;
    float gradingIntensity;
    float resX;
    float resY;
    float saturation;
    float vignette;
    float sharpness;
    float tonemap;
    float dofIntensity;
    float dofFocus;
    float dofFar;
    float dofNear;
    float overlayActive;
    float overlayX;
    float overlayY;
    float overlayW;
    float overlayH;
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

// Cek apakah piksel berada di dalam jendela ImGui ReShade
inline bool isInsideImGui(float2 uv, constant Uniforms& u) {
    if (u.overlayActive < 0.5) return false;
    float pad = 0.003;
    return (uv.x >= (u.overlayX - pad) && uv.x <= (u.overlayX + u.overlayW + pad) &&
            uv.y >= (u.overlayY - pad) && uv.y <= (u.overlayY + u.overlayH + pad));
}

// Area zona HUD layar SAMP (chat, tombol, ikon mata, uang/fist/playerlist, radar, teks versi)
inline bool isInHUDRegion(float2 uv) {
    bool topLeftHUD    = (uv.x < 0.36 && uv.y < 0.46);
    bool topCenterEye  = (uv.x > 0.63 && uv.x < 0.71 && uv.y < 0.11);
    bool topRightHUD   = (uv.x > 0.73 && uv.y < 0.44);
    bool bottomLeftRad = (uv.x < 0.25 && uv.y > 0.62);
    bool bottomVerBar  = (uv.x > 0.32 && uv.x < 0.68 && uv.y > 0.90);
    return (topLeftHUD || topCenterEye || topRightHUD || bottomLeftRad || bottomVerBar);
}

// Deteksi garis tipis 1-piksel khusus di zona HUD agar ranting/daun pohon tidak ikut tertahan tajam
inline bool isThinHUDStroke(texture2d<half> tex, sampler s, float2 uv, float2 texel, half cLuma) {
    if (!isInHUDRegion(uv)) return false;
    half nL = getLuma(tex.sample(s, uv + float2(-texel.x, 0.0)).rgb);
    half nR = getLuma(tex.sample(s, uv + float2( texel.x, 0.0)).rgb);
    half nD = getLuma(tex.sample(s, uv + float2(0.0, -texel.y)).rgb);
    half nU = getLuma(tex.sample(s, uv + float2(0.0,  texel.y)).rgb);
    bool horzLine = (abs(nL - cLuma) > 0.52h && abs(nR - cLuma) > 0.52h);
    bool vertLine = (abs(nD - cLuma) > 0.52h && abs(nU - cLuma) > 0.52h);
    half maxJump = max(max(abs(nL - cLuma), abs(nR - cLuma)), max(abs(nD - cLuma), abs(nU - cLuma)));
    return (horzLine || vertLine || maxJump > 0.72h);
}

// Masker bebas blur untuk Karakter & Kendaraan di tengah layar (0.0 = tajam, 1.0 = dunia luar)
inline half computeSubjectClearMask(float2 uv, float dofFocus) {
    float fScale = clamp(dofFocus, 0.2, 1.5);
    float focusNorm = saturate((fScale - 0.2) / 1.3);

    // Superellipse mencakup karakter berdiri maupun bodi kendaraan (mobil/truk/motor)
    float rx = mix(0.105, 0.220, focusNorm);
    float ry = mix(0.155, 0.260, focusNorm);
    float dx = abs(uv.x - 0.50) / rx;
    float dy = abs(uv.y - 0.66) / ry;
    float superDist = pow(dx * dx * dx + dy * dy * dy, 1.0 / 3.0);

    return half(smoothstep(0.76, 1.15, superDist));
}

// Hitung Circle of Confusion (CoC) merata khusus tampilan dunia GTA SAMP
inline half computeWorldCoC(float2 uv, float aspect, constant Uniforms& u) {
    if (isInsideImGui(uv, u)) return 0.0h;

    // Lindungi lingkaran minimap/radar di pojok kiri bawah
    float2 radarDelta = float2((uv.x - 0.115) * aspect, uv.y - 0.805);
    if (length(radarDelta) < 0.145) return 0.0h;

    // Kunci ketajaman penuh pada karakter & kendaraan
    half subjectClear = computeSubjectClearMask(uv, u.dofFocus);
    if (subjectClear <= 0.005h) return 0.0h;

    // Perspektif kedalaman merata: sisi kiri/kanan (bukit & pohon samping) menyatu mulus ke area blur
    float sideFactor = smoothstep(0.16, 0.44, abs(uv.x - 0.50));
    float farYEnd    = mix(0.74, 0.83, sideFactor);
    float farWorld   = 1.0 - smoothstep(0.34, farYEnd, uv.y);
    float nearWorld  = smoothstep(0.83, 0.96, uv.y);

    float worldDepth = max(farWorld * clamp(u.dofFar, 0.0, 1.5),
                           nearWorld * clamp(u.dofNear, 0.0, 1.5));

    return saturate(half(worldDepth) * subjectClear);
}

// PASS 1: ReShade-Style MXAO (3-Ring Micro-Crevice, Contact & Ambient Occlusion)
fragment half4 fs_ao_pass(VertexOut in [[stage_in]],
                          texture2d<half> colorTex [[texture(0)]],
                          constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    float2 uv = in.uv;
    half centerLuma = getLuma(colorTex.sample(s, uv).rgb);
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    half isHUD = (isThinHUDStroke(colorTex, s, uv, texel, centerLuma) || isInsideImGui(uv, u)) ? 1.0h : 0.0h;
    if (isHUD > 0.5h || u.aoIntensity <= 0.01) {
        return half4(0.0h, centerLuma, isHUD, 1.0h);
    }

    bool inUpperHalf = (uv.y < 0.52);
    if (inUpperHalf && centerLuma > 0.78h) {
        return half4(0.0h, centerLuma, isHUD, 1.0h);
    }

    float scale = max(u.resY, 1.0) / 1080.0;
    float rMicro   = max(2.2, u.aoRadius * 5.0 * scale);
    float rContact = max(6.5, u.aoRadius * 15.5 * scale);
    float rAmbient = max(14.0, u.aoRadius * 30.0 * scale);

    half normFactor = 1.0h / max(centerLuma + 0.14h, 0.20h);
    float angle0 = ignNoise(in.position.xy) * 6.2831853;

    half microAO   = 0.0h;
    half contactAO = 0.0h;
    half ambientAO = 0.0h;
    half skySamples = 0.0h;

    for (int i = 0; i < 24; i++) {
        float fi = float(i);
        float th = fi * 2.3999632 + angle0;
        float2 dir = float2(cos(th), sin(th));

        float rad = 0.0;
        float ringNorm = 0.0;
        if (i < 8) {
            ringNorm = (fi + 0.5) / 8.0;
            rad = rMicro * sqrt(ringNorm);
        } else if (i < 18) {
            ringNorm = (fi - 8.0 + 0.5) / 10.0;
            rad = mix(rMicro, rContact, sqrt(ringNorm));
        } else {
            ringNorm = (fi - 18.0 + 0.5) / 6.0;
            rad = mix(rContact, rAmbient, sqrt(ringNorm));
        }

        float2 sUV = clamp(uv + dir * texel * rad, float2(0.002), float2(0.998));
        half sLuma = getLuma(colorTex.sample(s, sUV).rgb);

        half isSkyNeighbor = (sUV.y < 0.52) ? smoothstep(0.72h, 0.86h, sLuma) : smoothstep(0.86h, 0.96h, sLuma);
        skySamples += isSkyNeighbor;

        half diff = (sLuma - centerLuma) * normFactor;
        if (diff > 0.018h && isSkyNeighbor < 0.85h) {
            half validW = 1.0h - isSkyNeighbor;
            if (i < 8) {
                half w = smoothstep(0.018h, 0.34h, diff) * validW;
                microAO += w * half(1.0 - 0.25 * ringNorm);
            } else if (i < 18) {
                half w = smoothstep(0.022h, 0.42h, diff) * validW;
                contactAO += w * half(1.0 - 0.35 * ringNorm);
            } else {
                half w = smoothstep(0.030h, 0.50h, diff) * validW;
                ambientAO += w * half(1.0 - 0.50 * ringNorm);
            }
        }
    }

    microAO   /= 8.0h;
    contactAO /= 10.0h;
    ambientAO /= 6.0h;

    half rawAO = microAO * 0.58h + contactAO * 0.62h + ambientAO * 0.38h;
    half shapedAO = pow(saturate(rawAO), 0.80h) * half(u.aoIntensity * 1.48);

    half skyRatio = skySamples / 24.0h;
    half skyGuard = 1.0h - smoothstep(0.32h, 0.62h, skyRatio);
    half topEdgeFade = smoothstep(0.015h, 0.07h, half(uv.y));

    half occlusion = clamp(shapedAO * skyGuard * topEdgeFade, 0.0h, 0.78h);
    return half4(occlusion, centerLuma, isHUD, 1.0h);
}

// PASS 2: Komposit Utama (Anti-Ghosting World CinematicDOF + MXAO + Timecyc ColorMod)
fragment half4 fs_composite_pass(VertexOut in [[stage_in]],
                                 texture2d<half> colorTex [[texture(0)]],
                                 texture2d<half> aoTex [[texture(1)]],
                                 constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
    float scale = max(u.resY, 1.0) / 1080.0;
    float aspect = max(u.resX, 1.0) / max(u.resY, 1.0);

    half4 base = colorTex.sample(s, uv);
    if (isInsideImGui(uv, u)) return base;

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

    // 1. Uniform World CinematicDOF (40-Tap Gaussian Bokeh Disk Tanpa Ghosting Batang Pohon)
    half centerCoC = 0.0h;
    if (u.dofIntensity > 0.01) {
        centerCoC = computeWorldCoC(uv, aspect, u);
        if (centerCoC > 0.01h) {
            float maxBlurPx = u.dofIntensity * 13.5 * scale * float(centerCoC);
            float angle0 = noise * 6.2831853;

            // Kecilkan bobot piksel tengah asli saat CoC meningkat agar tidak muncul bayangan ganda
            half centerW = mix(1.0h, 0.08h, smoothstep(0.05h, 0.45h, centerCoC));
            half3 bokehAccum = col * centerW;
            half bokehWeight = centerW;

            for (int i = 0; i < 40; i++) {
                float fi = float(i);
                float r = sqrt((fi + 0.5) / 40.0);
                float th = fi * 2.3999632 + angle0;
                float2 offset = float2(cos(th), sin(th)) * texel * (maxBlurPx * r);
                float2 sUV = clamp(uv + offset, float2(0.002), float2(0.998));

                if (!isInsideImGui(sUV, u)) {
                    half3 sCol = colorTex.sample(s, sUV).rgb;
                    half sLuma = getLuma(sCol);
                    if (!isThinHUDStroke(colorTex, s, sUV, texel, sLuma)) {
                        half tapSubjectClear = computeSubjectClearMask(sUV, u.dofFocus);
                        half gaussW = half(exp(-r * r * 1.25));
                        half w = smoothstep(0.25h, 0.75h, tapSubjectClear) * gaussW;
                        if (w > 0.005h) {
                            bokehAccum += sCol * w;
                            bokehWeight += w;
                        }
                    }
                }
            }
            col = bokehAccum / bokehWeight;
        }
    }

    // 2. MXAO (3-Ring Contact & Crevice Occlusion)
    if (useAO) {
        constexpr float2 o8[8] = {
            float2( 1.8,  0.0), float2(-1.8,  0.0), float2( 0.0,  1.8), float2( 0.0, -1.8),
            float2( 1.4,  1.4), float2(-1.4,  1.4), float2( 1.4, -1.4), float2(-1.4, -1.4)
        };
        half ao = aoC.r * 1.6h;
        half wsum = 1.6h;
        for (int i = 0; i < 8; i++) {
            half4 a = aoTex.sample(s, clamp(uv + o8[i] * texel, float2(0.002), float2(0.998)));
            half spatialW = (i < 4) ? 1.0h : 0.75h;
            half lumaDiff = max(0.0h, abs(a.g - baseLuma) - 0.025h);
            half w = (a.b > 0.35h) ? 0.0h : (exp(-lumaDiff * 22.0h) * spatialW);
            ao += a.r * w;
            wsum += w;
        }
        half finalAO = saturate(ao / wsum);
        half aoDarken = pow(max(1.0h - finalAO, 0.12h), 1.18h);
        half3 shadowRich = pow(max(col, half3(0.0001h)), half3(1.0h + finalAO * 0.28h));
        col = mix(col, shadowRich, saturate(finalAO * 1.05h)) * aoDarken;
    }

    // 3. LumaSharpen (hanya pada karakter, kendaraan, dan area fokus)
    if (u.sharpness > 0.01 && centerCoC < 0.18h) {
        half3 nL = colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb;
        half3 nR = colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb;
        half3 nD = colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb;
        half3 nU = colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb;
        half3 avgCross = 0.25h * (nL + nR + nD + nU);
        half localEdge = abs(baseLuma - getLuma(avgCross));
        half edgeGuard = (1.0h - smoothstep(0.20h, 0.55h, localEdge)) * (1.0h - centerCoC * 5.5h);
        half3 detail = clamp(base.rgb - avgCross, -0.14h, 0.14h);
        col += detail * half(u.sharpness * 1.20) * edgeGuard;
    }

    // Ekstraksi warna atmosfer timecyc aktif
    half3 timecycTint = half3(1.0h);
    half envLuma = 0.5h;
    if (u.colorMod1 > 0.01 || u.colorMod2 > 0.01) {
        constexpr float2 envUVs[6] = {
            float2(0.20, 0.16), float2(0.50, 0.14), float2(0.80, 0.16),
            float2(0.25, 0.36), float2(0.75, 0.36), float2(0.50, 0.68)
        };
        half3 envAccum = half3(0.0h);
        half envLumaSum = 0.0h;
        for (int i = 0; i < 6; i++) {
            half3 sc = colorTex.sample(s, envUVs[i]).rgb;
            half sl = getLuma(sc);
            half w = (i < 3) ? 1.35h : 0.75h;
            envAccum += sc * w;
            envLumaSum += sl * w;
        }
        half totalW = 6.30h;
        half3 avgEnv = envAccum / totalW;
        envLuma = max(envLumaSum / totalW, 0.08h);

        half3 rawTint = clamp(avgEnv / envLuma, half3(0.66h), half3(1.40h));
        timecycTint = rawTint / max(getLuma(rawTint), 0.25h);
    }

    // 4. ColorMod (Dynamic Timecyc Contrast & Atmosphere Reinforcement)
    if (u.colorMod1 > 0.01) {
        half k1 = half(u.colorMod1);
        half l1 = getLuma(col);

        half pivot = mix(0.32h, 0.50h, smoothstep(0.14h, 0.65h, envLuma));
        half contrastGain = 1.0h + 0.34h * k1;

        half3 linContrast = (col - pivot) * contrastGain + pivot;
        half3 sCurve = col * col * (3.0h - 2.0h * col);
        half3 contrasted = mix(col, mix(linContrast, sCurve, 0.42h), saturate(0.72h * k1));

        half atmMask = smoothstep(0.08h, 0.78h, l1);
        half3 timecycBoost = mix(half3(1.0h), timecycTint, saturate(0.52h * k1 * atmMask));
        contrasted = saturate(contrasted) * timecycBoost;

        col = contrasted / (1.0h + max(half3(0.0h), contrasted - 0.92h) * 0.45h);
        col = saturate(col);
    }

    // 5. Vibrance (Chromatic Density & Smart Vibrance)
    if (u.colorMod2 > 0.01) {
        half k2 = half(u.colorMod2);
        half l2 = getLuma(col);

        half3 denseCol = pow(max(col, half3(0.0001h)), half3(1.0h + 0.16h * k2)) * (1.0h + 0.08h * k2);
        col = mix(col, saturate(denseCol), saturate(0.75h * k2));

        l2 = getLuma(col);
        half maxC = max(col.r, max(col.g, col.b));
        half minC = min(col.r, min(col.g, col.b));
        half chroma = maxC - minC;
        half vibStrength = (1.0h - smoothstep(0.15h, 0.85h, chroma)) * (0.68h * k2);
        col = mix(half3(l2), col, 1.0h + vibStrength);

        half highMask = smoothstep(0.45h, 0.92h, l2);
        col *= mix(half3(1.0h), timecycTint, saturate(0.32h * k2 * highMask));
        col = saturate(col);
    }

    // 6. ACES Filmic Tonemap
    if (u.tonemap > 0.01) {
        col = mix(col, acesFilm(col * 1.04h), half(saturate(u.tonemap)));
    }

    // 7. FilmicPass Color Grading
    if (u.gradingIntensity > 0.01) {
        half g = half(u.gradingIntensity);
        half3 graded = (col - 0.5h) * (1.0h + 0.16h * g) + 0.5h;
        half l = getLuma(col);
        half3 tint = mix(half3(0.96h, 1.0h, 1.04h), half3(1.04h, 1.0h, 0.95h), smoothstep(0.25h, 0.75h, l));
        graded *= mix(half3(1.0h), tint, saturate(0.45h * g));
        col = mix(col, saturate(graded), saturate(g * 0.75h));
    }

    // 8. Colourfulness & Vignette
    col = mix(half3(getLuma(col)), col, half(u.saturation));

    if (u.vignette > 0.01) {
        half d = half(length((uv - 0.5) * 1.4142));
        half v = smoothstep(0.38h, 1.0h, d);
        col *= 1.0h - half(u.vignette) * v * v * 0.65h;
    }

    col += half((noise - 0.5) / 255.0);

    return half4(saturate(col), base.a);
}
)METAL";

// ============================================================================
// Pipeline & Resource Setup
// ============================================================================
static bool SetupMetalPipelines(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    if (!device || format == MTLPixelFormatInvalid || w < 4 || h < 4) return false;

    if (!g_aoPipeline || !g_compPipeline || g_mtlFormat != format) {
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:kMetalShaderCStr];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            snprintf(g_statusStr, sizeof(g_statusStr), "Shader Compile Error");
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

    if (!g_mtlCopyTex || !g_mtlAOTex || g_mtlW != w || g_mtlH != h || g_mtlCopyTex.pixelFormat != format) {
        Class tdCls = objc_getClass("MTLTextureDescriptor");
        if (!tdCls) return false;

        MTLTextureDescriptor *td = [tdCls texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        g_mtlCopyTex = [device newTextureWithDescriptor:td];

        MTLTextureDescriptor *aoTd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w/2 height:h/2 mipmapped:NO];
        aoTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        aoTd.storageMode = MTLStorageModePrivate;
        g_mtlAOTex = [device newTextureWithDescriptor:aoTd];

        g_mtlW = w;
        g_mtlH = h;
    }

    return (g_aoPipeline != nil && g_compPipeline != nil && g_mtlCopyTex != nil && g_mtlAOTex != nil);
}

static void ProcessMetalDrawable(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawable) {
    if (!g_shaderEnabled || !cmdBuf || !drawable) return;
    if (![(id)drawable respondsToSelector:@selector(texture)]) return;

    @autoreleasepool {
        id<MTLTexture> targetTex = [(id<CAMetalDrawable>)drawable texture];
        if (!targetTex) return;

        NSUInteger w = targetTex.width;
        NSUInteger h = targetTex.height;
        g_lastW = (int)w;
        g_lastH = (int)h;

        if (!SetupMetalPipelines(cmdBuf.device, targetTex.pixelFormat, w, h)) return;

        Class rpdCls = objc_getClass("MTLRenderPassDescriptor");
        if (!rpdCls) return;

        bool runAOPass = (g_aoIntensity > 0.01f);
        bool runDOF    = (g_dofIntensity > 0.01f);

        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        if (!blit) return;
        [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(w, h, 1) toTexture:g_mtlCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];

        ShaderUniforms u = {
            g_aoIntensity, g_aoRadius, g_colorMod1, g_colorMod2,
            g_gradingIntensity, (float)w, (float)h, g_saturation,
            g_vignette, g_sharpness, g_tonemap, g_dofIntensity,
            g_dofFocus, g_dofFar, g_dofNear,
            g_overlayActive ? 1.0f : 0.0f,
            g_overlayX, g_overlayY, g_overlayW, g_overlayH
        };

        if (runAOPass) {
            MTLRenderPassDescriptor *aoRPD = [rpdCls renderPassDescriptor];
            aoRPD.colorAttachments[0].texture = g_mtlAOTex;
            aoRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            aoRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> aoEnc = [cmdBuf renderCommandEncoderWithDescriptor:aoRPD];
            if (!aoEnc) return;
            [aoEnc setRenderPipelineState:g_aoPipeline];
            [aoEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
            [aoEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
            [aoEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [aoEnc endEncoding];
        }

        MTLRenderPassDescriptor *compRPD = [rpdCls renderPassDescriptor];
        compRPD.colorAttachments[0].texture = targetTex;
        compRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        compRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> compEnc = [cmdBuf renderCommandEncoderWithDescriptor:compRPD];
        if (!compEnc) return;
        [compEnc setRenderPipelineState:g_compPipeline];
        [compEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
        [compEnc setFragmentTexture:g_mtlAOTex atIndex:1];
        [compEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [compEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [compEnc endEncoding];

        g_drawnFrames++;
        if (runAOPass && runDOF) {
            snprintf(g_statusStr, sizeof(g_statusStr), "MXAO + CinematicDOF + ColorMod");
        } else if (runAOPass) {
            snprintf(g_statusStr, sizeof(g_statusStr), "MXAO + ColorMod");
        } else if (runDOF) {
            snprintf(g_statusStr, sizeof(g_statusStr), "CinematicDOF + ColorMod");
        } else {
            snprintf(g_statusStr, sizeof(g_statusStr), "ColorMod Active");
        }
    }
}

// ============================================================================
// C Exports & Present Drawable Hooks (Aman untuk AppleMetalGLRenderer)
// ============================================================================
extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled)    { g_shaderEnabled = enabled; }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float val)     { g_aoIntensity = val; }
    __attribute__((visibility("default"))) void SetSSAORadius(float val)        { g_aoRadius = val; }
    __attribute__((visibility("default"))) void SetDOFIntensity(float val)      { g_dofIntensity = val; }
    __attribute__((visibility("default"))) void SetDOFFocus(float val)          { g_dofFocus = val; }
    __attribute__((visibility("default"))) void SetDOFFar(float val)            { g_dofFar = val; }
    __attribute__((visibility("default"))) void SetDOFNear(float val)           { g_dofNear = val; }
    __attribute__((visibility("default"))) void SetColorMod1(float val)         { g_colorMod1 = val; }
    __attribute__((visibility("default"))) void SetColorMod2(float val)         { g_colorMod2 = val; }
    __attribute__((visibility("default"))) void SetGradingIntensity(float val)  { g_gradingIntensity = val; }
    __attribute__((visibility("default"))) void SetSaturation(float val)        { g_saturation = val; }
    __attribute__((visibility("default"))) void SetVignette(float val)          { g_vignette = val; }
    __attribute__((visibility("default"))) void SetSharpness(float val)         { g_sharpness = val; }
    __attribute__((visibility("default"))) void SetTonemap(float val)           { g_tonemap = val; }
    __attribute__((visibility("default"))) void SetOverlayRect(bool active, float x, float y, float w, float h) {
        g_overlayActive = active;
        g_overlayX = x;
        g_overlayY = y;
        g_overlayW = w;
        g_overlayH = h;
    }
    __attribute__((visibility("default"))) const char* GetSSAODebugInfo() {
        snprintf(g_debugBuffer, sizeof(g_debugBuffer), "Draw:%d | %dx%d | %s",
                 g_drawnFrames, g_lastW, g_lastH, g_statusStr);
        return g_debugBuffer;
    }
}

static IMP orig_presentDrawable = NULL;
static IMP orig_presentDrawableAtTime = NULL;
static IMP orig_presentDrawableAfterMin = NULL;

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
                if (cbCls) {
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
}
