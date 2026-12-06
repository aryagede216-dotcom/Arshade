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
static float g_aoIntensity      = 1.40f;
static float g_aoRadius         = 1.20f;
static float g_colorMod1        = 0.65f;
static float g_colorMod2        = 0.65f;
static float g_gradingIntensity = 0.45f;
static float g_saturation       = 1.10f;
static float g_vignette         = 0.14f;
static float g_sharpness        = 0.32f;
static float g_tonemap          = 0.30f;
static float g_lightGlow        = 1.05f;
static float g_roadLight        = 0.90f;

// Pencahayaan Matahari & Bulan (posisi dihitung Lua dari jam game dan arah kamera)
static float g_skyLight    = 0.90f;
static float g_lightShafts = 0.00f;
static float g_celX = 0.5f, g_celY = 0.2f, g_celVis = 0.0f, g_celMoon = 0.0f, g_celWarm = 0.0f;

// Mode 3D (eksperimental): MXAO memakai depth buffer game bila berhasil ditangkap
static bool  g_depthCapture = false;
static float g_depthNear    = 0.9f;
static float g_depthFar     = 300.0f;
static float g_tanHalfFov   = 0.62f;

// Area menu ImGui yang tidak boleh diproses (dikirim Lua tiap frame)
static bool  g_ovActive = false;
static float g_ovX = 0.0f, g_ovY = 0.0f, g_ovW = 0.0f, g_ovH = 0.0f;

static volatile int g_drawnFrames = 0;
static int  g_lastW = 0;
static int  g_lastH = 0;
static char g_statusStr[64]    = "Siap";
static char g_debugBuffer[384] = "";
static char g_errStr[256]      = "";
static char g_depthInfo[128]   = "3D: mati";

// 28 float = 112 byte (kelipatan 16 untuk Metal constant buffer)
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
    float skyLight;
    float lightShafts;
    float celX;
    float celY;
    float celVis;
    float celMoon;
    float celWarm;
    float depthNear;
    float depthFar;
    float tanHalfFov;
};

static id<MTLDevice>              g_mtlDevice    = nil;
static id<MTLRenderPipelineState> g_aoPipeline   = nil;   // MXAO 2D (luminance)
static id<MTLRenderPipelineState> g_compPipeline = nil;
static id<MTLRenderPipelineState> g_aoPipeline3D = nil;   // MXAO 3D (depth), library terpisah agar aman
static bool                       g_pipe3DFailed = false;
static MTLPixelFormat             g_mtlFormat    = MTLPixelFormatInvalid;
static id<MTLTexture>             g_mtlCopyTex   = nil;
static id<MTLTexture>             g_mtlAOTex     = nil;
static id<MTLTexture>             g_depthCopyTex = nil;
static NSUInteger                 g_mtlW         = 0;
static NSUInteger                 g_mtlH         = 0;

// Kandidat depth pada frame berjalan. __unsafe_unretained: command buffer memegang resource selama frame yang sama,
// dan kode ini tidak bergantung pada mode ARC/MRC.
static __unsafe_unretained id<MTLTexture> g_pendDepth = nil;
static __unsafe_unretained id             g_pendCB    = nil;
static NSUInteger                         g_pendArea  = 0;
static const char*                        g_depthIssue = NULL;
static Class                              g_cbCls = nil;
static IMP                                orig_renderEncDesc = NULL;
static bool                               g_depthHookInstalled = false;

// ============================================================================
// Metal Shader. Dibagi tiga: Common + 2D (selalu dipakai) + 3D (hanya dikompilasi saat Mode 3D aktif).
// Kegagalan compile shader 3D tidak pernah mempengaruhi shader 2D.
// ============================================================================
static const char kShaderCommon[] = R"METAL(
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
    float skyLight;
    float lightShafts;
    float celX;
    float celY;
    float celVis;
    float celMoon;
    float celWarm;
    float depthNear;
    float depthFar;
    float tanHalfFov;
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

// Goresan tipis HUD (teks/ikon) agar HUD tidak ikut diproses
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

// PASS 1: MXAO 2D. Mendeteksi celah/lipatan dari kecerahan layar pada dua skala (mikro dan ambient).
// Catatan: tanpa depth buffer ini hanya perkiraan; untuk MXAO setingkat ENB/ReShade gunakan Mode 3D.
fragment half4 fs_ao_pass(VertexOut in [[stage_in]],
                          texture2d<half> colorTex [[texture(0)]],
                          constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    float2 uv = in.uv;
    half centerLuma = getLuma(colorTex.sample(s, uv).rgb);
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    if (isInImGuiRect(uv, u)) {
        return half4(0.0h, centerLuma, 1.0h, 1.0h);
    }

    half isHUD = isThinHUDStroke(colorTex, s, uv, texel, centerLuma) ? 1.0h : 0.0h;
    if (isHUD > 0.5h || u.aoIntensity <= 0.01) {
        return half4(0.0h, centerLuma, isHUD, 1.0h);
    }

    // Langit/kabut yang sangat terang di separuh atas layar: tanpa AO
    if (uv.y < 0.50 && centerLuma > 0.86h) {
        return half4(0.0h, centerLuma, 0.0h, 1.0h);
    }

    float scale = max(u.resY, 1.0) / 1080.0;
    float radFactor = max(0.40, u.aoRadius);
    float rMicro   = max(3.0, radFactor * 7.0 * scale);
    float rAmbient = max(14.0, radFactor * 34.0 * scale);

    // Normalisasi relatif terhadap kecerahan lokal supaya celah di area gelap tetap terdeteksi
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
        float rad = isNear ? (rMicro * (0.35 + 0.65 * t)) : mix(rMicro * 1.5, rAmbient, t);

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

// PASS 2: Komposit
fragment half4 fs_composite_pass(VertexOut in [[stage_in]],
                                 texture2d<half> colorTex [[texture(0)]],
                                 texture2d<half> aoTex [[texture(1)]],
                                 constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
    float aspect = u.resX / max(u.resY, 1.0);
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

    // 1. MXAO: blur bilateral dalam satuan texel AO (AO setengah resolusi), lalu gelapkan
    if (useAO) {
        float2 aoTexel = float2(1.0 / float(aoTex.get_width()), 1.0 / float(aoTex.get_height()));
        constexpr float2 oAO[8] = {
            float2( 1.5,  0.0), float2(-1.5,  0.0), float2(0.0,  1.5), float2(0.0, -1.5),
            float2( 1.2,  1.2), float2(-1.2,  1.2), float2(1.2, -1.2), float2(-1.2, -1.2)
        };
        half ao = aoC.r * 2.0h;
        half wsum = 2.0h;
        for (int i = 0; i < 8; i++) {
            half4 a = aoTex.sample(s, clamp(uv + oAO[i] * aoTexel, float2(0.002), float2(0.998)));
            half lumaDiff = max(0.0h, abs(a.g - baseLuma) - 0.03h);
            half w = (a.b > 0.35h) ? 0.0h : (1.0h / (1.0h + lumaDiff * 14.0h));
            ao += a.r * w;
            wsum += w;
        }
        half aoAmt = saturate(ao / wsum);
        col *= (1.0h - aoAmt * 0.65h);
        col *= mix(half3(1.0h), half3(0.90h, 0.95h, 1.00h), aoAmt);   // bayangan ambient sedikit kebiruan
    }

    // 2. Sharpen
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

    // 3. Light Glow: pendar lampu kendaraan/jalan. 16 tap (radius 16 dan 46 px), tanpa tap tambahan per sampel.
    //    "Titik terang" ditentukan terhadap piksel pusat, jadi langit/dinding terang yang luas tidak ikut menyala.
    if (u.lightGlow > 0.01) {
        constexpr float2 bDirs[8] = {
            float2( 1.0,  0.0), float2(-1.0,  0.0), float2(0.0,  1.0), float2(0.0, -1.0),
            float2( 0.71, 0.71), float2(-0.71, 0.71), float2(0.71, -0.71), float2(-0.71, -0.71)
        };
        half3 acc = half3(0.0h);
        for (int ring = 0; ring < 2; ring++) {
            float rad = ((ring == 0) ? 16.0 : 46.0) * scale;
            half ringGain = (ring == 0) ? 1.0h : 0.75h;
            for (int i = 0; i < 8; i++) {
                float2 sUV = clamp(uv + bDirs[i] * texel * rad, float2(0.002), float2(0.998));
                if (isInImGuiRect(sUV, u)) continue;

                half3 sc = colorTex.sample(s, sUV).rgb;
                half sl = getLuma(sc);
                half spot = max(0.0h, sl - baseLuma);

                half redTail = smoothstep(0.46h, 0.80h, sc.r) *
                               smoothstep(0.20h, 0.44h, sc.r - max(sc.g, sc.b)) *
                               smoothstep(0.08h, 0.28h, spot);
                half warmLamp = smoothstep(0.52h, 0.82h, sc.r) *
                                smoothstep(0.32h, 0.65h, sc.g) *
                                smoothstep(0.16h, 0.38h, sc.r - sc.b) *
                                smoothstep(0.08h, 0.26h, spot);
                half headLight = smoothstep(0.72h, 0.94h, sl) * smoothstep(0.15h, 0.40h, spot);
                half lw = max(headLight, max(redTail * 1.30h, warmLamp));

                if (lw > 0.02h) {
                    if (useAO && aoTex.sample(s, sUV).b > 0.35h) continue;   // jangan memendarkan HUD
                    acc += sc * (lw * ringGain);
                }
            }
        }
        col += (acc / 16.0h) * half(u.lightGlow * 2.4);
    }

    // 4. Road Light: lampu di atas jalan memantul sebagai pendar vertikal di aspal.
    //    Mask kini mencakup seluruh bagian bawah layar (sebelumnya hanya pita sempit di sekitar y=0.5).
    if (u.roadLight > 0.01 && uv.y > 0.42) {
        half roadMask = smoothstep(0.42h, 0.56h, half(uv.y)) *
                        smoothstep(0.03h, 0.16h, baseLuma) *
                        (1.0h - smoothstep(0.62h, 0.85h, baseLuma));
        if (roadMask > 0.01h) {
            half3 pool = half3(0.0h);
            for (int k = 0; k < 6; k++) {
                float dy = 12.0 * pow(1.5, float(k)) * scale;
                float dx = ((k % 2 == 0) ? 1.0 : -1.0) * float(k) * 1.5 * scale;
                float2 lUV = clamp(uv + float2(dx, -dy) * texel, float2(0.002), float2(0.998));
                if (isInImGuiRect(lUV, u)) continue;

                half3 lc = colorTex.sample(s, lUV).rgb;
                half ll = getLuma(lc);
                half spot = max(0.0h, ll - baseLuma);

                half redLamp   = smoothstep(0.44h, 0.78h, lc.r) * smoothstep(0.18h, 0.42h, lc.r - max(lc.g, lc.b)) * smoothstep(0.06h, 0.24h, spot);
                half warmLamp  = smoothstep(0.52h, 0.82h, lc.r) * smoothstep(0.30h, 0.65h, lc.g) * smoothstep(0.14h, 0.36h, lc.r - lc.b) * smoothstep(0.06h, 0.24h, spot);
                half whiteLamp = smoothstep(0.70h, 0.92h, ll) * smoothstep(0.18h, 0.40h, spot);
                half em = max(whiteLamp, max(redLamp * 1.3h, warmLamp));

                if (em > 0.02h) {
                    if (useAO && aoTex.sample(s, lUV).b > 0.35h) continue;
                    pool += lc * (em * half(1.0 - float(k) * 0.12));
                }
            }
            col += (pool / 4.0h) * half(u.roadLight * 1.3) * roadMask;
        }
    }

    // 5. Pencahayaan Matahari & Bulan: kabut cahaya, halo piringan, dan sinar (god rays)
    if ((u.skyLight > 0.01 || u.lightShafts > 0.01) && u.celVis > 0.01) {
        float2 cpos = float2(u.celX, u.celY);
        float cdist = length((uv - cpos) * float2(aspect, 1.0));
        float moon = saturate(u.celMoon);
        half3 sunTint = mix(half3(1.00h, 0.93h, 0.80h), half3(1.00h, 0.62h, 0.34h), half(saturate(u.celWarm)));
        half3 tint = mix(sunTint, half3(0.72h, 0.84h, 1.00h), half(moon));
        float strength = u.celVis * mix(1.0, 0.55, moon);

        if (u.skyLight > 0.01) {
            // (a) Kabut cahaya hangat/dingin yang melebar dari arah sumber cahaya
            float veil = exp(-cdist * cdist * 2.4) * 0.24 * u.skyLight * strength;
            col += tint * half(veil) * (1.0h - col * 0.55h);

            // (b) Halo: hanya dari piksel yang SANGAT terang (piringan matahari/bulan) di sekitar posisi perkiraan
            if (cdist < 0.60 && uv.y < 0.65) {
                float thr = mix(0.93, 0.80, moon);
                constexpr float2 hDirs[6] = {
                    float2( 1.0,  0.0), float2( 0.5,  0.866), float2(-0.5,  0.866),
                    float2(-1.0,  0.0), float2(-0.5, -0.866), float2( 0.5, -0.866)
                };
                half halo = 0.0h;
                for (int ring = 0; ring < 3; ring++) {
                    float rad = ((ring == 0) ? 22.0 : ((ring == 1) ? 62.0 : 140.0)) * scale;
                    half rg = (ring == 0) ? 1.0h : ((ring == 1) ? 0.7h : 0.45h);
                    for (int i = 0; i < 6; i++) {
                        float2 sUV = clamp(uv + hDirs[i] * texel * rad, float2(0.002), float2(0.998));
                        half sl = getLuma(colorTex.sample(s, sUV).rgb);
                        halo += smoothstep(half(thr), half(thr + 0.06), sl) * rg;
                    }
                }
                half haloAmt = halo / 12.9h;
                col += tint * haloAmt * half(u.skyLight * strength * 1.6) * (1.0h - baseLuma * 0.5h);
            }
        }

        // (c) Sinar cahaya: radial blur ke arah sumber, hanya mengumpulkan langit terang
        if (u.lightShafts > 0.01 && cdist < 1.0) {
            float skyLimit = clamp(u.celY + 0.25, 0.40, 0.80);
            float2 stepUV = (cpos - uv) * (0.65 / 12.0);
            float2 cur = uv;
            float decay = 1.0;
            float thr2 = mix(0.72, 0.62, moon);
            half3 rayAcc = half3(0.0h);
            for (int i = 0; i < 12; i++) {
                cur += stepUV * (0.80 + 0.40 * noise);
                float2 sUV = clamp(cur, float2(0.002), float2(0.998));
                float skyW = 1.0 - smoothstep(skyLimit - 0.12, skyLimit, sUV.y);
                if (skyW > 0.01) {
                    half3 sc = colorTex.sample(s, sUV).rgb;
                    half sb = smoothstep(half(thr2), half(thr2 + 0.22), getLuma(sc));
                    rayAcc += sc * sb * half(skyW * decay);
                }
                decay *= 0.92;
            }
            float fade = 1.0 - smoothstep(0.25, 1.0, cdist);
            col += (rayAcc / 7.0h) * tint * half(u.lightShafts * strength * fade * 1.4);
        }
    }

    // 6. ColorMod: tint lingkungan dari 6 titik di area tengah layar (jauh dari chat dan HUD)
    half3 timecycTint = half3(1.0h);
    half envLuma = 0.5h;
    if (u.colorMod1 > 0.01 || u.colorMod2 > 0.01) {
        constexpr float2 envUVs[6] = {
            float2(0.35, 0.22), float2(0.65, 0.22), float2(0.45, 0.34),
            float2(0.55, 0.34), float2(0.32, 0.42), float2(0.68, 0.42)
        };
        half3 envAccum = half3(0.0h);
        half envW = 0.0h;
        for (int i = 0; i < 6; i++) {
            half3 sc = colorTex.sample(s, envUVs[i]).rgb;
            half w = 1.0h - smoothstep(0.90h, 0.98h, getLuma(sc));   // abaikan piringan matahari/bulan yang terbakar
            envAccum += sc * w;
            envW += w;
        }
        half3 avgEnv = envAccum / max(envW, 0.001h);
        envLuma = max(getLuma(avgEnv), 0.08h);
        half3 rawTint = clamp(avgEnv / envLuma, half3(0.70h), half3(1.35h));
        timecycTint = rawTint / max(getLuma(rawTint), 0.25h);
    }

    if (u.colorMod1 > 0.01) {
        half k1 = half(u.colorMod1);
        half l1 = getLuma(col);
        half pivot = mix(0.34h, 0.48h, smoothstep(0.14h, 0.65h, envLuma));
        half3 linContrast = (col - pivot) * (1.0h + 0.30h * k1) + pivot;
        half3 sCurve = col * col * (3.0h - 2.0h * col);
        half3 contrasted = mix(col, mix(linContrast, sCurve, 0.40h), saturate(0.68h * k1));
        half atmMask = smoothstep(0.10h, 0.78h, l1);
        contrasted = saturate(contrasted) * mix(half3(1.0h), timecycTint, saturate(0.48h * k1 * atmMask));
        col = saturate(contrasted / (1.0h + max(half3(0.0h), contrasted - 0.90h) * 0.42h));
    }

    if (u.colorMod2 > 0.01) {
        half k2 = half(u.colorMod2);
        half3 denseCol = pow(max(col, half3(0.0001h)), half3(1.0h + 0.14h * k2)) * (1.0h + 0.07h * k2);
        col = mix(col, saturate(denseCol), saturate(0.72h * k2));
        half l2 = getLuma(col);
        half chroma = max(col.r, max(col.g, col.b)) - min(col.r, min(col.g, col.b));
        half vibStrength = (1.0h - smoothstep(0.12h, 0.82h, chroma)) * (0.72h * k2);
        col = mix(half3(l2), col, 1.0h + vibStrength);
        col = saturate(col);
    }

    // 7. Tonemap, Grading, Saturasi, Vignette
    if (u.tonemap > 0.01) {
        col = mix(col, acesFilm(col * 1.06h), half(saturate(u.tonemap)));
    }

    if (u.gradingIntensity > 0.01) {
        half g = half(u.gradingIntensity);
        half3 graded = (col - 0.5h) * (1.0h + 0.16h * g) + 0.5h;
        half l = getLuma(col);
        half3 tint = mix(half3(0.94h, 0.98h, 1.06h), half3(1.06h, 1.00h, 0.93h), smoothstep(0.25h, 0.75h, l));
        graded *= mix(half3(1.0h), tint, saturate(0.52h * g));
        col = mix(col, saturate(graded), saturate(g * 0.82h));
    }

    col = mix(half3(getLuma(col)), col, half(u.saturation));

    if (u.vignette > 0.01) {
        half d = half(length((uv - 0.5) * 1.4142));
        half v = smoothstep(0.40h, 1.0h, d);
        col *= 1.0h - half(u.vignette) * v * v * 0.58h;
    }

    col += half((noise - 0.5) / 255.0);

    return half4(saturate(col), base.a);
}
)METAL";

// MXAO 3D: SSAO sungguhan berorientasi normal memakai depth buffer. Dikompilasi terpisah, hanya saat Mode 3D aktif.
static const char kShader3D[] = R"METAL(
// Ruang pandang: x kanan, y atas, z maju. Depth Metal [0,1], proyeksi perspektif standar.
inline float linZ(float d, constant Uniforms& u) {
    float n = u.depthNear;
    float f = u.depthFar;
    return (n * f) / max(f - d * (f - n), 1e-4);
}

inline float3 viewPosAt(float2 uv, float z, float aspect, float tanHalf) {
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return float3(ndc.x * aspect * tanHalf * z, ndc.y * tanHalf * z, z);
}

inline float2 projectView(float3 p, float aspect, float tanHalf) {
    float2 ndc = float2(p.x / (p.z * aspect * tanHalf), p.y / (p.z * tanHalf));
    return float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
}

// Normal dari depth (beda hingga; pilih sisi dengan selisih terkecil agar tepi objek tidak rusak)
inline float3 normalFromDepth(depth2d<float> dt, sampler sd, float2 uv, float z0, float aspect, constant Uniforms& u) {
    float2 dtx = float2(1.0 / float(dt.get_width()), 1.0 / float(dt.get_height()));
    float th = u.tanHalfFov;
    float2 uL = uv + float2(-dtx.x, 0.0);
    float2 uR = uv + float2( dtx.x, 0.0);
    float2 uU = uv + float2(0.0, -dtx.y);
    float2 uD = uv + float2(0.0,  dtx.y);
    float zL = linZ(dt.sample(sd, uL), u);
    float zR = linZ(dt.sample(sd, uR), u);
    float zU = linZ(dt.sample(sd, uU), u);
    float zD = linZ(dt.sample(sd, uD), u);
    float3 P  = viewPosAt(uv, z0, aspect, th);
    float3 Pl = viewPosAt(uL, zL, aspect, th);
    float3 Pr = viewPosAt(uR, zR, aspect, th);
    float3 Pu = viewPosAt(uU, zU, aspect, th);
    float3 Pd = viewPosAt(uD, zD, aspect, th);
    float3 dx = (abs(zR - z0) < abs(z0 - zL)) ? (Pr - P) : (P - Pl);
    float3 dy = (abs(zD - z0) < abs(z0 - zU)) ? (Pd - P) : (P - Pu);
    float3 N = cross(dy, dx);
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

    if (isInImGuiRect(uv, u)) {
        return half4(0.0h, centerLuma, 1.0h, 1.0h);
    }
    half isHUD = isThinHUDStroke(colorTex, s, uv, texel, centerLuma) ? 1.0h : 0.0h;
    if (isHUD > 0.5h || u.aoIntensity <= 0.01) {
        return half4(0.0h, centerLuma, isHUD, 1.0h);
    }

    float aspect = u.resX / max(u.resY, 1.0);
    float d0 = depthTex.sample(sd, uv);
    if (d0 >= 0.99995) {
        return half4(0.0h, centerLuma, 0.0h, 1.0h);            // langit: tanpa AO
    }
    float z0 = linZ(d0, u);
    float3 P = viewPosAt(uv, z0, aspect, u.tanHalfFov);
    float3 N = normalFromDepth(depthTex, sd, uv, z0, aspect, u);

    float3 refv = (abs(N.y) < 0.95) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 T = normalize(cross(refv, N));
    float3 B = cross(N, T);

    float angle0 = ignNoise(in.position.xy) * 6.2831853;
    float radius = max(u.aoRadius * 0.9, 0.05);                // meter dunia
    float bias = 0.03 + 0.002 * z0;
    float occ = 0.0;
    for (int i = 0; i < 14; i++) {
        float fi = float(i);
        float t = (fi + 0.5) / 14.0;
        float h = mix(0.12, 0.95, t);                          // ketinggian di atas bidang permukaan
        float rr = sqrt(max(1.0 - h * h, 0.0));
        float a = fi * 2.3999632 + angle0;
        float3 dir = T * (cos(a) * rr) + B * (sin(a) * rr) + N * h;
        float3 S = P + dir * (radius * mix(0.25, 1.0, t * t));
        if (S.z < 0.1) continue;
        float2 suv = projectView(S, aspect, u.tanHalfFov);
        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) continue;
        if (isInImGuiRect(suv, u)) continue;
        float zs = linZ(depthTex.sample(sd, suv), u);
        float diff = S.z - zs;                                 // > 0: ada permukaan di depan titik sampel
        if (diff > bias) {
            occ += smoothstep(0.0, 1.0, radius / max(abs(P.z - zs), 1e-3));
        }
    }
    float ao3 = saturate((occ / 14.0) * u.aoIntensity * 1.3);
    ao3 *= 1.0 - smoothstep(0.35 * u.depthFar, 0.80 * u.depthFar, z0);   // jauh: redam agar tidak berpasir
    return half4(half(min(ao3, 0.85)), centerLuma, 0.0h, 1.0h);
}
)METAL";

// ============================================================================
// Utilitas error shader (dibaca Lua lewat GetSSAODebugInfo agar kegagalan compile terlihat di game)
// ============================================================================
static void StoreShaderError(NSError *err, const char *tag) {
    const char *msg = err ? [[err localizedDescription] UTF8String] : "tidak diketahui";
    snprintf(g_errStr, sizeof(g_errStr), "%s: %.180s", tag, msg ? msg : "?");
    for (char *p = g_errStr; *p; ++p) { if (*p == '\n' || *p == '\r') *p = ' '; }
    if (err) NSLog(@"[ARshade] %s error: %@", tag, err);
}

// ============================================================================
// Pipeline & Resource Setup
// ============================================================================
static bool BuildAOPipeline3D(id<MTLDevice> device) {
    NSError *err = nil;
    NSString *src = [NSString stringWithFormat:@"%s\n%s", kShaderCommon, kShader3D];
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    if (!lib) { StoreShaderError(err, "AO 3D"); return false; }
    id<MTLFunction> vs = [lib newFunctionWithName:@"vs_main"];
    id<MTLFunction> fs = [lib newFunctionWithName:@"fs_ao_pass3d"];
    if (!vs || !fs) { snprintf(g_errStr, sizeof(g_errStr), "AO 3D: fungsi tidak ditemukan"); return false; }

    Class descCls = objc_getClass("MTLRenderPipelineDescriptor");
    if (!descCls) return false;
    MTLRenderPipelineDescriptor *d = [[descCls alloc] init];
    d.vertexFunction = vs;
    d.fragmentFunction = fs;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    g_aoPipeline3D = [device newRenderPipelineStateWithDescriptor:d error:&err];
    if (!g_aoPipeline3D) { StoreShaderError(err, "AO 3D pipeline"); return false; }
    return true;
}

static bool SetupMetalPipelines(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    if (!device || format == MTLPixelFormatInvalid || w < 4 || h < 4) return false;

    if (!g_aoPipeline || !g_compPipeline || g_mtlFormat != format) {
        NSError *err = nil;
        NSString *src = [NSString stringWithFormat:@"%s\n%s", kShaderCommon, kShader2D];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            snprintf(g_statusStr, sizeof(g_statusStr), "Shader gagal compile");
            StoreShaderError(err, "Shader 2D");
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

        if (!g_aoPipeline || !g_compPipeline) {
            snprintf(g_statusStr, sizeof(g_statusStr), "Pipeline gagal");
            StoreShaderError(err, "Pipeline 2D");
            return false;
        }
        g_errStr[0] = 0;
        g_mtlFormat = format;
    }

    if (!g_mtlCopyTex || !g_mtlAOTex || g_mtlW != w || g_mtlH != h || g_mtlCopyTex.pixelFormat != format) {
        Class tdCls = objc_getClass("MTLTextureDescriptor");
        if (!tdCls) return false;

        MTLTextureDescriptor *td = [tdCls texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        g_mtlCopyTex = [device newTextureWithDescriptor:td];

        // AO setengah resolusi: kualitas jauh lebih baik daripada seperempat (yang menimbulkan blok 4x4 piksel)
        NSUInteger aoW = (w / 2 > 4) ? (w / 2) : 4;
        NSUInteger aoH = (h / 2 > 4) ? (h / 2) : 4;
        MTLTextureDescriptor *aoTd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:aoW height:aoH mipmapped:NO];
        aoTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        aoTd.storageMode = MTLStorageModePrivate;
        g_mtlAOTex = [device newTextureWithDescriptor:aoTd];

        g_mtlW = w;
        g_mtlH = h;
    }

    return (g_aoPipeline != nil && g_compPipeline != nil && g_mtlCopyTex != nil && g_mtlAOTex != nil);
}

// Format depth yang bisa disalin dan disampel: Depth16Unorm(250), Depth32Float(252), Depth32Float_Stencil8(260)
static bool IsSupportedDepthFormat(MTLPixelFormat f) {
    NSUInteger v = (NSUInteger)f;
    return (v == 250 || v == 252 || v == 260);
}

static void ProcessMetalDrawable(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawable) {
    bool  ovAct = g_ovActive;
    float ovX = g_ovX, ovY = g_ovY, ovW = g_ovW, ovH = g_ovH;
    g_ovActive = false;
    g_ovX = 0.0f; g_ovY = 0.0f; g_ovW = 0.0f; g_ovH = 0.0f;

    // Ambil kandidat depth frame ini lalu langsung kosongkan (state tidak boleh bocor ke frame berikutnya)
    id<MTLTexture> pendDepth = g_pendDepth;
    id pendCB = g_pendCB;
    g_pendDepth = nil;
    g_pendCB = nil;
    g_pendArea = 0;
    const char *issue = g_depthIssue;
    g_depthIssue = NULL;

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

        // ---- Mode 3D: tentukan apakah depth frame ini bisa dipakai ----
        id<MTLTexture> srcDepth = nil;
        if (g_depthCapture && runAOPass) {
            if (g_pipe3DFailed) {
                snprintf(g_depthInfo, sizeof(g_depthInfo), "3D: shader depth gagal compile (AO 2D)");
            } else if (!pendDepth) {
                snprintf(g_depthInfo, sizeof(g_depthInfo), "%s", issue ? issue : "3D: pass scene berdepth belum terdeteksi (AO 2D)");
            } else if (pendCB != (id)cmdBuf) {
                snprintf(g_depthInfo, sizeof(g_depthInfo), "3D: depth ada di command buffer lain (AO 2D)");
            } else if (!IsSupportedDepthFormat(pendDepth.pixelFormat)) {
                snprintf(g_depthInfo, sizeof(g_depthInfo), "3D: format depth %lu tidak didukung (AO 2D)", (unsigned long)pendDepth.pixelFormat);
            } else {
                srcDepth = pendDepth;
            }
        } else if (!g_depthCapture) {
            snprintf(g_depthInfo, sizeof(g_depthInfo), "3D: mati");
        }

        if (srcDepth) {
            Class tdCls = objc_getClass("MTLTextureDescriptor");
            if (tdCls && (!g_depthCopyTex || g_depthCopyTex.width != srcDepth.width ||
                          g_depthCopyTex.height != srcDepth.height || g_depthCopyTex.pixelFormat != srcDepth.pixelFormat)) {
                MTLTextureDescriptor *dtd = [tdCls texture2DDescriptorWithPixelFormat:srcDepth.pixelFormat
                                                                                width:srcDepth.width
                                                                               height:srcDepth.height
                                                                            mipmapped:NO];
                dtd.usage = MTLTextureUsageShaderRead;
                dtd.storageMode = MTLStorageModePrivate;
                g_depthCopyTex = [cmdBuf.device newTextureWithDescriptor:dtd];
            }
            if (!g_aoPipeline3D) {
                if (!BuildAOPipeline3D(cmdBuf.device)) g_pipe3DFailed = true;
            }
        }
        bool use3D = (srcDepth && g_depthCopyTex && g_aoPipeline3D);
        if (use3D) {
            snprintf(g_depthInfo, sizeof(g_depthInfo), "3D AKTIF: depth fmt %lu, %lux%lu",
                     (unsigned long)srcDepth.pixelFormat, (unsigned long)srcDepth.width, (unsigned long)srcDepth.height);
        }

        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        if (!blit) return;
        [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(w, h, 1) toTexture:g_mtlCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        if (use3D) {
            [blit copyFromTexture:srcDepth sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(srcDepth.width, srcDepth.height, 1) toTexture:g_depthCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
        [blit endEncoding];

        ShaderUniforms u = {};
        u.aoIntensity      = g_aoIntensity;
        u.aoRadius         = g_aoRadius;
        u.colorMod1        = g_colorMod1;
        u.colorMod2        = g_colorMod2;
        u.gradingIntensity = g_gradingIntensity;
        u.resX             = (float)w;
        u.resY             = (float)h;
        u.saturation       = g_saturation;
        u.vignette         = g_vignette;
        u.sharpness        = g_sharpness;
        u.tonemap          = g_tonemap;
        u.lightGlow        = g_lightGlow;
        u.roadLight        = g_roadLight;
        u.ovActive         = ovAct ? 1.0f : 0.0f;
        u.ovX              = ovX;
        u.ovY              = ovY;
        u.ovW              = ovW;
        u.ovH              = ovH;
        u.skyLight         = g_skyLight;
        u.lightShafts      = g_lightShafts;
        u.celX             = g_celX;
        u.celY             = g_celY;
        u.celVis           = g_celVis;
        u.celMoon          = g_celMoon;
        u.celWarm          = g_celWarm;
        u.depthNear        = g_depthNear;
        u.depthFar         = g_depthFar;
        u.tanHalfFov       = g_tanHalfFov;

        if (runAOPass) {
            MTLRenderPassDescriptor *aoRPD = [rpdCls renderPassDescriptor];
            aoRPD.colorAttachments[0].texture = g_mtlAOTex;
            aoRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            aoRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> aoEnc = [cmdBuf renderCommandEncoderWithDescriptor:aoRPD];
            if (!aoEnc) return;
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
        if (!compEnc) return;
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

// ============================================================================
// Hook render pass: menangkap depth buffer pass scene. Hanya DIPASANG saat Mode 3D pertama kali dinyalakan.
// ============================================================================
static id hooked_renderEncDesc(id self, SEL _cmd, MTLRenderPassDescriptor *desc) {
    if (g_depthCapture && g_shaderEnabled && desc && g_lastW > 0) {
        id<MTLTexture> dt = desc.depthAttachment.texture;
        id<MTLTexture> ct = desc.colorAttachments[0].texture;
        if (dt && ct && ((NSUInteger)ct.width * 2 >= (NSUInteger)g_lastW)) {
            if (dt.sampleCount != 1) {
                g_depthIssue = "3D: depth MSAA tidak didukung (AO 2D)";
            } else if (dt.storageMode == MTLStorageModeMemoryless) {
                g_depthIssue = "3D: depth memoryless, tidak tersimpan di memori (AO 2D)";
            } else {
                NSUInteger area = (NSUInteger)ct.width * (NSUInteger)ct.height;
                if (area >= g_pendArea) {
                    // Depth sering dibuang (DontCare) setelah pass; paksa disimpan agar bisa disalin
                    if (desc.depthAttachment.storeAction == MTLStoreActionDontCare) {
                        desc.depthAttachment.storeAction = MTLStoreActionStore;
                    }
                    g_pendDepth = dt;
                    g_pendCB = self;
                    g_pendArea = area;
                }
            }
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
    } else {
        snprintf(g_depthInfo, sizeof(g_depthInfo), "3D: hook render pass tidak tersedia (AO 2D)");
    }
}

// ============================================================================
// C Exports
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
    __attribute__((visibility("default"))) void SetSkyLight(float val)          { g_skyLight = val; }
    __attribute__((visibility("default"))) void SetLightShafts(float val)       { g_lightShafts = val; }

    // x,y = posisi layar (0..1) matahari/bulan; vis = keterlihatan 0..1; isMoon 0/1; warmth 0..1 (matahari rendah = jingga)
    __attribute__((visibility("default"))) void SetCelestial(float x, float y, float vis, float isMoon, float warmth) {
        g_celX = x; g_celY = y; g_celVis = vis; g_celMoon = isMoon; g_celWarm = warmth;
    }

    __attribute__((visibility("default"))) void SetOverlayRect(bool active, float x, float y, float w, float h) {
        g_ovActive = active;
        g_ovX = x;
        g_ovY = y;
        g_ovW = w;
        g_ovH = h;
    }

    // ---- Mode 3D ----
    __attribute__((visibility("default"))) void SetDepthCapture(bool on) {
        g_depthCapture = on;
        if (on) {
            InstallDepthHook();
            snprintf(g_depthInfo, sizeof(g_depthInfo), "3D: menunggu frame berikutnya...");
        } else {
            g_pendDepth = nil;
            g_pendCB = nil;
            g_pendArea = 0;
            snprintf(g_depthInfo, sizeof(g_depthInfo), "3D: mati");
        }
    }
    __attribute__((visibility("default"))) void SetDepthParams(float nearZ, float farZ, float tanHalfFov) {
        g_depthNear = nearZ;
        g_depthFar = farZ;
        g_tanHalfFov = tanHalfFov;
    }

    __attribute__((visibility("default"))) const char* GetSSAODebugInfo() {
        snprintf(g_debugBuffer, sizeof(g_debugBuffer), "Draw:%d | %dx%d | %s%s%s",
                 g_drawnFrames, g_lastW, g_lastH, g_statusStr, g_errStr[0] ? " | " : "", g_errStr);
        return g_debugBuffer;
    }
    __attribute__((visibility("default"))) const char* GetDepthInfo() {
        return g_depthInfo;
    }
}

// ============================================================================
// Hook presentDrawable
// ============================================================================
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
                g_cbCls = cbCls;
                if (cbCls) {
                    Method m1 = class_getInstanceMethod(cbCls, @selector(presentDrawable:));
                    if (m1) { orig_presentDrawable = method_getImplementation(m1); method_setImplementation(m1, (IMP)hooked_presentDrawable); }
                    Method m2 = class_getInstanceMethod(cbCls, @selector(presentDrawable:atTime:));
                    if (m2) { orig_presentDrawableAtTime = method_getImplementation(m2); method_setImplementation(m2, (IMP)hooked_presentDrawableAtTime); }
                    // PERBAIKAN: sebelumnya salah ketik "presentDivider:" sehingga hook ini tidak pernah terpasang
                    Method m3 = class_getInstanceMethod(cbCls, @selector(presentDrawable:afterMinimumDuration:));
                    if (m3) { orig_presentDrawableAfterMin = method_getImplementation(m3); method_setImplementation(m3, (IMP)hooked_presentDrawableAfterMin); }
                }
            }
        }
    }
}
