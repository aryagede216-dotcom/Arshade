#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>

// ============================================================================
// State & Uniforms (Default OFF saat awal game)
// ============================================================================
static bool  g_shaderEnabled    = false;
static float g_aoIntensity      = 1.25f;
static float g_aoRadius         = 1.10f;
static float g_colorMod1        = 0.45f;
static float g_colorMod2        = 0.45f;
static float g_gradingIntensity = 0.30f;
static float g_saturation       = 1.04f;
static float g_vignette         = 0.12f;
static float g_sharpness        = 0.20f;
static float g_tonemap          = 0.20f;
static float g_lightGlow        = 0.85f;
static float g_roadLight        = 0.75f;

// Auto-reset setiap frame agar tidak pernah meninggalkan kotak bekas jendela ImGui
static bool  g_ovActive         = false;
static float g_ovX              = 0.0f;
static float g_ovY              = 0.0f;
static float g_ovW              = 0.0f;
static float g_ovH              = 0.0f;

static volatile int g_drawnFrames = 0;
static int  g_lastW = 0;
static int  g_lastH = 0;
static char g_statusStr[64]    = "Ready";
static char g_debugBuffer[256] = "";

// 20 float = 80 byte (16-byte aligned)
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
    float lightGlow;
    float roadLight;
    float ovActive;
    float ovX;
    float ovY;
    float ovW;
    float ovH;
    float _pad0;
    float _pad1;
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
// Metal Shader (Seamless Fullscreen — Tanpa Batas Kotak HUD/Langit)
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
    float lightGlow;
    float roadLight;
    float ovActive;
    float ovX;
    float ovY;
    float ovW;
    float ovH;
    float _pad0;
    float _pad1;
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

// Mengecek jendela ImGui HANYA saat menu /ssao sedang terbuka aktif di frame ini
inline bool isInImGuiRect(float2 uv, constant Uniforms& u) {
    if (u.ovActive < 0.5) return false;
    return (uv.x >= u.ovX && uv.x <= (u.ovX + u.ovW) &&
            uv.y >= u.ovY && uv.y <= (u.ovY + u.ovH));
}

// Deteksi lokal stroke teks/ikon HUD tanpa memotong kotak layar
inline bool isThinHUDStroke(texture2d<half> tex, sampler s, float2 uv, float2 texel, half cLuma) {
    half nL = getLuma(tex.sample(s, uv + float2(-texel.x, 0.0)).rgb);
    half nR = getLuma(tex.sample(s, uv + float2( texel.x, 0.0)).rgb);
    half nD = getLuma(tex.sample(s, uv + float2(0.0, -texel.y)).rgb);
    half nU = getLuma(tex.sample(s, uv + float2(0.0,  texel.y)).rgb);
    bool horzStroke = (abs(nL - cLuma) > 0.55h && abs(nR - cLuma) > 0.55h);
    bool vertStroke = (abs(nD - cLuma) > 0.55h && abs(nU - cLuma) > 0.55h);
    return (horzStroke || vertStroke);
}

constant float2 kSpiralDirs[12] = {
    float2( 1.0000,  0.0000), float2(-0.7374,  0.6755), float2( 0.0875, -0.9962),
    float2( 0.6083,  0.7937), float2(-0.9847, -0.1743), float2( 0.8434, -0.5373),
    float2(-0.2588,  0.9659), float2(-0.4617, -0.8870), float2( 0.9397,  0.3420),
    float2(-0.9239,  0.3827), float2( 0.4226, -0.9063), float2( 0.3007,  0.9537)
};

// PASS 1: Deep Contact & Ambient Occlusion (MXAO)
fragment half4 fs_ao_pass(VertexOut in [[stage_in]],
                          texture2d<half> colorTex [[texture(0)]],
                          constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    float2 uv = in.uv;
    half centerLuma = getLuma(colorTex.sample(s, uv).rgb);
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    half isHUD = (isInImGuiRect(uv, u) || isThinHUDStroke(colorTex, s, uv, texel, centerLuma)) ? 1.0h : 0.0h;
    if (isHUD > 0.5h || u.aoIntensity <= 0.01) {
        return half4(0.0h, centerLuma, isHUD, 1.0h);
    }

    // Lewati langit terang di bagian atas
    if (uv.y < 0.45 && centerLuma > 0.78h) {
        return half4(0.0h, centerLuma, isHUD, 1.0h);
    }

    float scale = max(u.resY, 1.0) / 1080.0;
    float radFactor = max(0.35, u.aoRadius);
    float rMicro   = max(3.5, radFactor * 7.5 * scale);
    float rAmbient = max(14.0, radFactor * 32.0 * scale);

    half normFactor = 1.0h / max(centerLuma + 0.16h, 0.22h);
    float jitter = ignNoise(in.position.xy);
    float cs = cos(jitter * 6.2831853);
    float sn = sin(jitter * 6.2831853);
    float2x2 rot = float2x2(float2(cs, sn), float2(-sn, cs));

    half nearAO = 0.0h;
    half farAO  = 0.0h;
    half skySamples = 0.0h;

    for (int i = 0; i < 12; i++) {
        float2 dir = rot * kSpiralDirs[i];
        bool isNear = (i < 6);
        float t = isNear ? ((float(i) + 0.5) / 6.0) : ((float(i - 6) + 0.5) / 6.0);
        float rad = isNear ? (rMicro * sqrt(t)) : mix(rMicro, rAmbient, sqrt(t));

        float2 sUV = clamp(uv + dir * texel * rad, float2(0.002), float2(0.998));
        half sLuma = getLuma(colorTex.sample(s, sUV).rgb);

        half isSky = (sUV.y < 0.48) ? smoothstep(0.74h, 0.88h, sLuma) : smoothstep(0.88h, 0.97h, sLuma);
        skySamples += isSky;

        half diff = (sLuma - centerLuma) * normFactor;
        if (diff > 0.016h && isSky < 0.85h) {
            half validW = 1.0h - isSky;
            if (isNear) {
                nearAO += smoothstep(0.016h, 0.32h, diff) * validW;
            } else {
                farAO  += smoothstep(0.022h, 0.42h, diff) * validW;
            }
        }
    }

    half rawAO = (nearAO * 0.62h + farAO * 0.52h) / 6.0h;
    half shapedAO = pow(saturate(rawAO), 0.78h) * half(u.aoIntensity * 1.15);
    half skyGuard = 1.0h - smoothstep(0.32h, 0.62h, skySamples / 12.0h);
    half topEdgeFade = smoothstep(0.015h, 0.06h, half(uv.y));

    return half4(clamp(shapedAO * skyGuard * topEdgeFade, 0.0h, 0.78h), centerLuma, isHUD, 1.0h);
}

// PASS 2: Komposit Utama
fragment half4 fs_composite_pass(VertexOut in [[stage_in]],
                                 texture2d<half> colorTex [[texture(0)]],
                                 texture2d<half> aoTex [[texture(1)]],
                                 constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
    float scale = max(u.resY, 1.0) / 1080.0;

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

    // 1. Deep Contact & Ambient Occlusion (MXAO)
    if (useAO) {
        constexpr float2 o4[4] = {
            float2(1.8, 0.0), float2(-1.8, 0.0), float2(0.0, 1.8), float2(0.0, -1.8)
        };
        half ao = aoC.r * 1.6h;
        half wsum = 1.6h;
        for (int i = 0; i < 4; i++) {
            half4 a = aoTex.sample(s, clamp(uv + o4[i] * texel, float2(0.002), float2(0.998)));
            half lumaDiff = max(0.0h, abs(a.g - baseLuma) - 0.025h);
            half w = (a.b > 0.35h) ? 0.0h : (1.0h / (1.0h + lumaDiff * 20.0h));
            ao += a.r * w;
            wsum += w;
        }
        half finalAO = saturate(ao / wsum);
        half aoDarken = pow(max(1.0h - finalAO, 0.16h), 1.18h);
        half3 shadowRich = pow(max(col, half3(0.0001h)), half3(1.0h + finalAO * 0.32h));
        col = mix(col, shadowRich, saturate(finalAO)) * aoDarken;
    }

    // 2. LumaSharpen
    if (u.sharpness > 0.01) {
        half3 nL = colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb;
        half3 nR = colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb;
        half3 nD = colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb;
        half3 nU = colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb;
        half3 avgCross = 0.25h * (nL + nR + nD + nU);
        half localEdge = abs(baseLuma - getLuma(avgCross));
        half edgeGuard = 1.0h - smoothstep(0.20h, 0.55h, localEdge);
        half3 detail = clamp(base.rgb - avgCross, -0.14h, 0.14h);
        col += detail * half(u.sharpness * 1.15) * edgeGuard;
    }

    // 3. Vehicle, Street & Building Lights (Point-Light Contrast — Langit Rata Tidak Akan Menyala)
    if (u.lightGlow > 0.01 || u.roadLight > 0.01) {
        constexpr float2 bDirs[8] = {
            float2( 1.0,  0.0), float2(-1.0,  0.0), float2(0.0,  1.0), float2(0.0, -1.0),
            float2( 0.71, 0.71), float2(-0.71, 0.71), float2(0.71, -0.71), float2(-0.71, -0.71)
        };

        // 3A. Emissive Bloom khusus titik lampu (lampu mobil, lampu jalan, jendela menyala)
        if (u.lightGlow > 0.01) {
            half3 bloomAccum = half3(0.0h);
            float rNear = 3.5 * scale;
            float rFar  = 9.0 * scale;

            for (int i = 0; i < 8; i++) {
                float rad = (i < 4) ? rNear : rFar;
                float2 sUV = clamp(uv + bDirs[i] * texel * rad, float2(0.002), float2(0.998));
                if (isInImGuiRect(sUV, u)) continue;

                half3 sc = colorTex.sample(s, sUV).rgb;
                half sl = getLuma(sc);

                // Ukur kecerahan lingkungan sekitar pada radius 24px:
                // Pada langit cerah (siang), outerL ikut tinggi sehingga localSpot ~ 0 (tidak bocor ke langit!)
                // Pada lampu mobil/lampu jalan/jendela, sumber cahaya jauh lebih terang dari sekitarnya.
                float2 outerUV = clamp(sUV + bDirs[i] * texel * (24.0 * scale), float2(0.002), float2(0.998));
                half outerL = getLuma(colorTex.sample(s, outerUV).rgb);
                half localSpot = max(0.0h, sl - outerL);

                // 1) Lampu rem/belakang mobil merah/oranye (butuh R jauh di atas G & B + kontras lokal)
                half redTailLight = smoothstep(0.50h, 0.85h, sc.r) *
                                    smoothstep(0.24h, 0.48h, sc.r - max(sc.g, sc.b)) *
                                    smoothstep(0.06h, 0.22h, sc.r - outerL);

                // 2) Lampu jalan & jendela bangunan kuning hangat
                half warmLamp = smoothstep(0.58h, 0.88h, sc.r) *
                                smoothstep(0.36h, 0.72h, sc.g) *
                                smoothstep(0.20h, 0.42h, sc.r - sc.b) *
                                smoothstep(0.10h, 0.28h, localSpot);

                // 3) Lampu depan mobil (headlight) & bohlam putih (wajib jauh lebih terang dari area 24px di sekitarnya)
                half headLight = smoothstep(0.76h, 0.96h, sl) *
                                 smoothstep(0.24h, 0.46h, localSpot);

                half hudGuard = isThinHUDStroke(colorTex, s, sUV, texel, sl) ? 0.0h : 1.0h;
                half lightWeight = max(headLight, max(redTailLight * 1.25h, warmLamp)) * hudGuard;

                bloomAccum += sc * (lightWeight * ((i < 4) ? 1.20h : 0.80h));
            }
            col += (bloomAccum / 8.0h) * half(u.lightGlow * 0.95);
        }

        // 3B. Pantulan cahaya lampu di aspal jalanan & kilau bodi kendaraan
        if (u.roadLight > 0.01 && uv.y > 0.38) {
            half rk = half(u.roadLight);
            half roadMask = smoothstep(0.38h, 0.56h, half(uv.y)) *
                            smoothstep(0.03h, 0.16h, baseLuma) *
                            (1.0h - smoothstep(0.45h, 0.72h, baseLuma));

            half3 poolLight = half3(0.0h);
            for (int k = 0; k < 4; k++) {
                float dy = (4.0 + float(k) * 4.5) * scale;
                float dx = ((k == 1) ? -3.0 : ((k == 2) ? 3.0 : 0.0)) * scale;
                float2 lUV = clamp(uv + float2(dx, -dy) * texel, float2(0.002), float2(0.998));
                if (isInImGuiRect(lUV, u)) continue;

                half3 lc = colorTex.sample(s, lUV).rgb;
                half ll = getLuma(lc);

                float2 upUV = clamp(lUV + float2(0.0, -24.0 * scale) * texel, float2(0.002), float2(0.998));
                half upL = getLuma(colorTex.sample(s, upUV).rgb);
                half localSpot = max(0.0h, ll - upL);

                half redLamp   = smoothstep(0.48h, 0.82h, lc.r) * smoothstep(0.22h, 0.46h, lc.r - max(lc.g, lc.b));
                half warmLamp  = smoothstep(0.56h, 0.86h, lc.r) * smoothstep(0.34h, 0.70h, lc.g) * smoothstep(0.18h, 0.40h, lc.r - lc.b) * smoothstep(0.08h, 0.25h, localSpot);
                half whiteLamp = smoothstep(0.74h, 0.95h, ll) * smoothstep(0.22h, 0.44h, localSpot);

                half hudGuard = isThinHUDStroke(colorTex, s, lUV, texel, ll) ? 0.0h : 1.0h;
                half emitterMask = max(whiteLamp, max(redLamp * 1.2h, warmLamp)) * hudGuard;
                poolLight += lc * emitterMask;
            }
            col += (poolLight * 0.25h) * (rk * 0.75h * roadMask);

            // Kilau refleksi metalik pada bodi kendaraan
            half vehHighlight = smoothstep(0.62h, 0.92h, baseLuma) * smoothstep(0.32h, 0.54h, half(uv.y));
            col += col * (vehHighlight * rk * 0.20h);
        }
    }

    // Ekstraksi warna atmosfer timecyc aktif
    half3 timecycTint = half3(1.0h);
    half envLuma = 0.5h;
    if (u.colorMod1 > 0.01 || u.colorMod2 > 0.01) {
        constexpr float2 envUVs[4] = {
            float2(0.22, 0.16), float2(0.78, 0.16),
            float2(0.25, 0.36), float2(0.75, 0.36)
        };
        half3 envAccum = half3(0.0h);
        half envLumaSum = 0.0h;
        for (int i = 0; i < 4; i++) {
            half3 sc = colorTex.sample(s, envUVs[i]).rgb;
            envAccum += sc;
            envLumaSum += getLuma(sc);
        }
        half3 avgEnv = envAccum * 0.25h;
        envLuma = max(envLumaSum * 0.25h, 0.08h);
        half3 rawTint = clamp(avgEnv / envLuma, half3(0.72h), half3(1.32h));
        timecycTint = rawTint / max(getLuma(rawTint), 0.25h);
    }

    // 4. ColorMod
    if (u.colorMod1 > 0.01) {
        half k1 = half(u.colorMod1);
        half l1 = getLuma(col);
        half pivot = mix(0.36h, 0.48h, smoothstep(0.14h, 0.65h, envLuma));
        half3 linContrast = (col - pivot) * (1.0h + 0.26h * k1) + pivot;
        half3 sCurve = col * col * (3.0h - 2.0h * col);
        half3 contrasted = mix(col, mix(linContrast, sCurve, 0.35h), saturate(0.65h * k1));
        half atmMask = smoothstep(0.10h, 0.78h, l1);
        contrasted = saturate(contrasted) * mix(half3(1.0h), timecycTint, saturate(0.42h * k1 * atmMask));
        col = saturate(contrasted / (1.0h + max(half3(0.0h), contrasted - 0.92h) * 0.40h));
    }

    // 5. Vibrance
    if (u.colorMod2 > 0.01) {
        half k2 = half(u.colorMod2);
        half3 denseCol = pow(max(col, half3(0.0001h)), half3(1.0h + 0.10h * k2)) * (1.0h + 0.06h * k2);
        col = mix(col, saturate(denseCol), saturate(0.68h * k2));
        half l2 = getLuma(col);
        half chroma = max(col.r, max(col.g, col.b)) - min(col.r, min(col.g, col.b));
        half vibStrength = (1.0h - smoothstep(0.15h, 0.85h, chroma)) * (0.64h * k2);
        col = mix(half3(l2), col, 1.0h + vibStrength);
        col = saturate(col);
    }

    // 6. ACES Filmic Tonemap
    if (u.tonemap > 0.01) {
        col = mix(col, acesFilm(col * 1.04h), half(saturate(u.tonemap)));
    }

    // 7. FilmicPass Color Grading
    if (u.gradingIntensity > 0.01) {
        half g = half(u.gradingIntensity);
        half3 graded = (col - 0.5h) * (1.0h + 0.14h * g) + 0.5h;
        half l = getLuma(col);
        half3 tint = mix(half3(0.95h, 0.99h, 1.05h), half3(1.05h, 1.00h, 0.94h), smoothstep(0.25h, 0.75h, l));
        graded *= mix(half3(1.0h), tint, saturate(0.48h * g));
        col = mix(col, saturate(graded), saturate(g * 0.75h));
    }

    // 8. Colourfulness & Vignette
    col = mix(half3(getLuma(col)), col, half(u.saturation));

    if (u.vignette > 0.01) {
        half d = half(length((uv - 0.5) * 1.4142));
        half v = smoothstep(0.42h, 1.0h, d);
        col *= 1.0h - half(u.vignette) * v * v * 0.58h;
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

        NSUInteger div = (w > 1600) ? 4 : 3;
        NSUInteger aoW = (w / div > 4) ? (w / div) : 4;
        NSUInteger aoH = (h / div > 4) ? (h / div) : 4;

        MTLTextureDescriptor *aoTd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:aoW height:aoH mipmapped:NO];
        aoTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        aoTd.storageMode = MTLStorageModePrivate;
        g_mtlAOTex = [device newTextureWithDescriptor:aoTd];

        g_mtlW = w;
        g_mtlH = h;
    }

    return (g_aoPipeline != nil && g_compPipeline != nil && g_mtlCopyTex != nil && g_mtlAOTex != nil);
}

static void ProcessMetalDrawable(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawable) {
    // Ambil status overlay untuk frame ini lalu segera reset agar tidak pernah tertinggal saat menu ditutup
    bool  ovAct = g_ovActive;
    float ovX   = g_ovX;
    float ovY   = g_ovY;
    float ovW   = g_ovW;
    float ovH   = g_ovH;
    g_ovActive  = false;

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

        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        if (!blit) return;
        [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(w, h, 1) toTexture:g_mtlCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];

        ShaderUniforms u = {
            g_aoIntensity, g_aoRadius, g_colorMod1, g_colorMod2,
            g_gradingIntensity, (float)w, (float)h, g_saturation,
            g_vignette, g_sharpness, g_tonemap, g_lightGlow,
            g_roadLight, ovAct ? 1.0f : 0.0f, ovX, ovY,
            ovW, ovH, 0.0f, 0.0f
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
        snprintf(g_statusStr, sizeof(g_statusStr), runAOPass ? "MXAO + StreetLights" : "StreetLights Active");
    }
}

// ============================================================================
// C Exports & Present Drawable Hooks
// ============================================================================
extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled)    { g_shaderEnabled = enabled; }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float val)     { g_aoIntensity = val; }
    __attribute__((visibility("default"))) void SetSSAORadius(float val)        { g_aoRadius = val; }
    __attribute__((visibility("default"))) void SetColorMod1(float val)         { g_colorMod1 = val; }
    __attribute__((visibility("default"))) void SetColorMod2(float val)         { g_colorMod2 = val; }
    __attribute__((visibility("default"))) void SetGradingIntensity(float val)  { g_gradingIntensity = val; }
    __attribute__((visibility("default"))) void SetSaturation(float val)        { g_saturation = val; }
    __attribute__((visibility("default"))) void SetVignette(float val)          { g_vignette = val; }
    __attribute__((visibility("default"))) void SetSharpness(float val)         { g_sharpness = val; }
    __attribute__((visibility("default"))) void SetTonemap(float val)           { g_tonemap = val; }
    __attribute__((visibility("default"))) void SetLightGlow(float val)         { g_lightGlow = val; }
    __attribute__((visibility("default"))) void SetRoadLight(float val)         { g_roadLight = val; }

    __attribute__((visibility("default"))) void SetOverlayRect(bool active, float x, float y, float w, float h) {
        g_ovActive = active;
        g_ovX = x;
        g_ovY = y;
        g_ovW = w;
        g_ovH = h;
    }

    __attribute__((visibility("default"))) void SetDOFIntensity(float val)      { (void)val; }
    __attribute__((visibility("default"))) void SetDOFFocus(float val)          { (void)val; }
    __attribute__((visibility("default"))) void SetDOFFar(float val)            { (void)val; }
    __attribute__((visibility("default"))) void SetDOFNear(float val)           { (void)val; }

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
