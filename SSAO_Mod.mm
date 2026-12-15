// ============================================================================
// SkyGfxMetal.mm v3.0  -  Tweak grafis iOS standalone untuk ReSA Multiplayer
//
// Satu pass post-process Metal tepat sebelum presentDrawable (di atas post-FX bawaan ReSA).
//
// Baru di v3 - tampilan bergaya trailer GTA 6:
//  - Filter "GTA 6": bayangan teal / highlight hangat, matte lift, kurva S lembut,
//    vibrance, highlight rolloff, dan mengikuti jam game (siang cerah, golden hour, malam neon)
//  - Haze lembap di sekitar cakrawala, langit bergradasi (biru dalam -> jingga/pink saat senja)
//  - Film grain, aberasi lensa halus, bloom hangat
//  - 3 preset baru: GTA 6, GTA 6 Sunset, GTA 6 Neon
//
// Tetap ada dari v2: awan HD, 13 filter lain, FXAA, sharpen, clarity, bloom, sun glare,
// kualitas bertingkat, hook anti-dobel.
//
// Catatan: efek ini murni pengolahan gambar akhir (tanpa depth buffer). Haze dan langit
// diperkirakan dari posisi layar dan kecerahan, jadi kekuatannya perlu disetel sesuai selera.
//
// Semua export berawalan SG_. JANGAN pasang bersamaan dengan dylib shader lama.
// ============================================================================
#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>
#include <math.h>

// ---------------------------------------------------------------------------
// Parameter
// ---------------------------------------------------------------------------
static bool  g_enabled      = true;
static float g_filterMode   = 14.0f;  // 0 mati, 1..16 (lihat sgFilter di shader)
static float g_filterInt    = 0.80f;
static float g_fxaa         = 0.85f;
static float g_sharpness    = 0.50f;
static float g_clarity      = 0.40f;
static float g_bloom        = 0.75f;
static float g_bloomThresh  = 0.68f;
static float g_saturation   = 1.14f;
static float g_contrast     = 1.06f;
static float g_vignette     = 0.18f;
static float g_tonemap      = 0.45f;
static float g_sunGlare     = 1.00f;
static float g_cloudHD      = 0.85f;
static float g_haze         = 0.45f;  // kabut lembap 0..1
static float g_grain        = 0.30f;  // film grain 0..1
static float g_aberration   = 0.35f;  // aberasi lensa 0..1
static float g_hour         = 12.0f;  // jam game 0..24
static float g_quality      = 1.0f;   // 0 Rendah, 1 Normal, 2 Tinggi
static float g_frameCtr     = 0.0f;

static float g_sunX = 0.5f, g_sunY = 0.2f, g_sunVis = 0.0f, g_sunWarm = 0.0f;

static bool  g_ovActive = false;
static float g_ovX = 0, g_ovY = 0, g_ovW = 0, g_ovH = 0;

static volatile int g_frames = 0;
static int  g_lastW = 0, g_lastH = 0;
static char g_status[96]  = "SG: siap";
static char g_errStr[256] = "";
static char g_info[400]   = "";

// 32 float = 128 byte (kelipatan 16). Urutan HARUS sama dengan struct Uniforms di shader.
struct SGUniforms {
    float resX, resY;
    float filterMode, filterInt;
    float fxaa, sharpness, clarity, bloom;
    float bloomThresh, saturation, contrast, vignette;
    float tonemap, sunX, sunY, sunVis;
    float sunWarm, sunGlare, ovActive, ovX;
    float ovY, ovW, ovH, cloudHD;
    float hour, quality, grain, haze;
    float aberration, frame, pad3, pad4;
};

static id<MTLRenderPipelineState> g_pipe    = nil;
static MTLPixelFormat             g_fmt     = MTLPixelFormatInvalid;
static id<MTLTexture>             g_copyTex = nil;
static NSUInteger                 g_texW = 0, g_texH = 0;
static char                       g_doneKey;   // penanda command buffer sudah diproses

// ---------------------------------------------------------------------------
// Preset (urutan sama dengan PRESETS di SkyGfxMenu.lua)
// ---------------------------------------------------------------------------
struct SGPreset {
    float mode, filterInt, fxaa, sharp, clarity, bloom, thresh, sat, contrast, vig, tone, glare, cloud, haze, grain, aber;
};
static const SGPreset kPresets[9] = {
    // mode  int    fxaa   sharp  clar   bloom  thr    sat    cont   vig    tone   glare  cloud  haze   grain  aber
    { 14, 0.80f, 0.85f, 0.50f, 0.40f, 0.75f, 0.68f, 1.14f, 1.06f, 0.18f, 0.45f, 1.00f, 0.85f, 0.45f, 0.30f, 0.35f }, // GTA 6
    { 15, 0.85f, 0.85f, 0.48f, 0.38f, 0.90f, 0.64f, 1.18f, 1.06f, 0.20f, 0.45f, 1.10f, 0.90f, 0.55f, 0.30f, 0.35f }, // GTA 6 Sunset
    { 16, 0.85f, 0.85f, 0.45f, 0.35f, 1.10f, 0.60f, 1.20f, 1.08f, 0.22f, 0.40f, 0.80f, 0.60f, 0.40f, 0.35f, 0.45f }, // GTA 6 Neon
    {  1, 0.60f, 0.80f, 0.45f, 0.35f, 0.60f, 0.72f, 1.10f, 1.05f, 0.14f, 0.25f, 0.80f, 0.60f, 0.00f, 0.00f, 0.00f }, // PS2 HD
    {  2, 0.70f, 0.80f, 0.50f, 0.30f, 0.30f, 0.78f, 1.08f, 1.04f, 0.08f, 0.20f, 0.60f, 0.50f, 0.00f, 0.00f, 0.00f }, // Mobile Fix
    {  3, 0.65f, 0.80f, 0.40f, 0.30f, 0.55f, 0.74f, 1.05f, 1.08f, 0.20f, 0.35f, 0.90f, 0.70f, 0.00f, 0.00f, 0.00f }, // Cinematic
    {  4, 0.60f, 0.80f, 0.38f, 0.25f, 0.85f, 0.66f, 1.12f, 1.04f, 0.16f, 0.25f, 1.00f, 0.40f, 0.00f, 0.00f, 0.00f }, // Neon
    {  5, 0.50f, 0.70f, 0.40f, 0.20f, 0.20f, 0.80f, 1.04f, 1.02f, 0.05f, 0.12f, 0.50f, 0.50f, 0.00f, 0.00f, 0.00f }, // Natural
    { 13, 0.70f, 0.80f, 0.42f, 0.30f, 0.50f, 0.74f, 1.06f, 1.04f, 0.14f, 0.25f, 0.85f, 0.65f, 0.00f, 0.00f, 0.00f }, // Auto Jam
};

static void ApplyPreset(int p) {
    if (p < 0 || p > 8) p = 0;
    const SGPreset &s = kPresets[p];
    g_filterMode = s.mode;    g_filterInt = s.filterInt; g_fxaa = s.fxaa;
    g_sharpness = s.sharp;    g_clarity = s.clarity;     g_bloom = s.bloom;
    g_bloomThresh = s.thresh; g_saturation = s.sat;      g_contrast = s.contrast;
    g_vignette = s.vig;       g_tonemap = s.tone;        g_sunGlare = s.glare;
    g_cloudHD = s.cloud;      g_haze = s.haze;           g_grain = s.grain;
    g_aberration = s.aber;
}

// ---------------------------------------------------------------------------
// Metal shader
// ---------------------------------------------------------------------------
static const char kShaderSrc[] = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float resX, resY;
    float filterMode, filterInt;
    float fxaa, sharpness, clarity, bloom;
    float bloomThresh, saturation, contrast, vignette;
    float tonemap, sunX, sunY, sunVis;
    float sunWarm, sunGlare, ovActive, ovX;
    float ovY, ovW, ovH, cloudHD;
    float hour, quality, grain, haze;
    float aberration, frame, pad3, pad4;
};

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex VertexOut sg_vs(uint vid [[vertex_id]]) {
    constexpr float2 pos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    constexpr float2 uv[3]  = { float2(0.0, 1.0),  float2(2.0, 1.0),  float2(0.0, -1.0) };
    VertexOut o;
    o.position = float4(pos[vid], 0.0, 1.0);
    o.uv = uv[vid];
    return o;
}

inline half getLuma(half3 c) { return dot(c, half3(0.299h, 0.587h, 0.114h)); }

inline float ignNoise(float2 p) {
    return fract(52.9829189 * fract(dot(p, float2(0.06711056, 0.00583715))));
}

inline half3 acesFilm(half3 x) {
    return saturate((x * (2.51h * x + 0.03h)) / (x * (2.43h * x + 0.59h) + 0.14h));
}

inline half3 sgSat(half3 c, half s)      { return mix(half3(getLuma(c)), c, s); }
inline half3 sgContrast(half3 c, half k) { return (c - 0.5h) * k + 0.5h; }

// lonceng halus untuk fase hari (fajar/senja)
inline float bell(float h, float c, float w) { float x = (h - c) / w; return exp(-x * x); }

inline bool inOverlay(float2 uv, constant Uniforms& u) {
    if (u.ovActive < 0.5 || u.ovW <= 0.01 || u.ovH <= 0.01) return false;
    return (uv.x >= u.ovX && uv.x <= u.ovX + u.ovW && uv.y >= u.ovY && uv.y <= u.ovY + u.ovH);
}

// Goresan tipis (teks/ikon HUD) dilewati agar tidak kabur/menyala
inline bool isThinHUD(texture2d<half> tex, sampler s, float2 uv, float2 texel, half cL) {
    half nL = getLuma(tex.sample(s, uv + float2(-texel.x, 0.0)).rgb);
    half nR = getLuma(tex.sample(s, uv + float2( texel.x, 0.0)).rgb);
    half nD = getLuma(tex.sample(s, uv + float2(0.0, -texel.y)).rgb);
    half nU = getLuma(tex.sample(s, uv + float2(0.0,  texel.y)).rgb);
    bool h = (abs(nL - cL) > 0.60h && abs(nR - cL) > 0.60h);
    bool v = (abs(nD - cL) > 0.60h && abs(nU - cL) > 0.60h);
    return (h || v);
}

// FXAA ringan (varian FXAA 3.11 console)
inline half3 fxaaLite(texture2d<half> tex, sampler s, float2 uv, float2 texel, half strength) {
    half3 cM = tex.sample(s, uv).rgb;
    half lNW = getLuma(tex.sample(s, uv + float2(-texel.x, -texel.y)).rgb);
    half lNE = getLuma(tex.sample(s, uv + float2( texel.x, -texel.y)).rgb);
    half lSW = getLuma(tex.sample(s, uv + float2(-texel.x,  texel.y)).rgb);
    half lSE = getLuma(tex.sample(s, uv + float2( texel.x,  texel.y)).rgb);
    half lM  = getLuma(cM);
    half lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
    half lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
    half range = lMax - lMin;
    if (range < max(0.0625h, lMax * 0.166h) || range > 0.85h) return cM;

    float2 dir;
    dir.x = -float((lNW + lNE) - (lSW + lSE));
    dir.y =  float((lNW + lSW) - (lNE + lSE));
    float dirReduce = max(float(lNW + lNE + lSW + lSE) * 0.03125, 0.0078125);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, float2(-6.0), float2(6.0)) * texel;

    half3 rgbA = 0.5h * (tex.sample(s, uv + dir * (1.0 / 3.0 - 0.5)).rgb +
                         tex.sample(s, uv + dir * (2.0 / 3.0 - 0.5)).rgb);
    half3 rgbB = rgbA * 0.5h + 0.25h * (tex.sample(s, uv + dir * -0.5).rgb +
                                        tex.sample(s, uv + dir *  0.5).rgb);
    half lB = getLuma(rgbB);
    half3 res = (lB < lMin || lB > lMax) ? rgbA : rgbB;
    return mix(cM, res, strength);
}

// Grading bergaya GTA 6: matte lift + kurva S, bayangan teal, highlight hangat (jingga saat senja,
// magenta neon saat malam), vibrance, dan highlight rolloff. `hour` menentukan suasana.
inline half3 sgGta6(half3 col, float hour) {
    float dayF  = smoothstep(5.0, 7.5, hour) * (1.0 - smoothstep(18.0, 20.5, hour));
    half  gold  = half(saturate(max(bell(hour, 6.4, 1.5), bell(hour, 18.6, 1.6))));
    half  night = half(1.0 - dayF);
    half  l = getLuma(col);

    half3 f = saturate(col * 0.97h + 0.012h);
    f = mix(f, f * f * (3.0h - 2.0h * f), 0.35h);

    half3 shadowTint = mix(half3(0.88h, 1.00h, 1.04h), half3(0.80h, 0.88h, 1.12h), night);
    half3 highTint   = mix(half3(1.10h, 1.02h, 0.88h), half3(1.20h, 0.92h, 0.72h), gold);
    highTint = mix(highTint, half3(1.18h, 0.80h, 1.10h), night * 0.8h);
    half hi = smoothstep(0.18h, 0.78h, l);
    f *= mix(shadowTint, highTint, hi);

    half chroma = max(f.r, max(f.g, f.b)) - min(f.r, min(f.g, f.b));
    half vib = 1.0h + (1.0h - smoothstep(0.10h, 0.65h, chroma)) * 0.35h + gold * 0.10h;
    f = sgSat(f, vib * 1.10h);

    f = f / (1.0h + max(f - 0.82h, 0.0h) * 0.55h);
    return f;
}

// Filter warna. 14..16 = gaya GTA 6 (15 = Sunset paksa, 16 = Neon malam paksa; jamnya dioverride dari luar)
inline half3 sgFilter(int mode, half3 col, float hour) {
    half lf = getLuma(col);
    half hi = smoothstep(0.20h, 0.75h, lf);
    half3 f = col;
    if (mode == 1) {                       // PS2
        f = sgContrast(col, 1.10h);
        f *= mix(half3(0.93h, 0.99h, 1.08h), half3(1.10h, 1.03h, 0.90h), smoothstep(0.15h, 0.80h, lf));
        f = sgSat(f, 1.18h);
    } else if (mode == 2) {                // Mobile Fix
        f = sgSat((col - 0.03h) * 1.06h, 1.12h);
    } else if (mode == 3) {                // Cinematic (teal-orange)
        f = sgContrast(col, 1.08h);
        f *= mix(half3(0.88h, 1.00h, 1.06h), half3(1.10h, 1.00h, 0.88h), hi);
    } else if (mode == 4) {                // Neon (Vice)
        f *= mix(half3(0.85h, 0.98h, 1.12h), half3(1.12h, 0.95h, 1.05h), hi);
        f = sgSat(f, 1.25h);
    } else if (mode == 5) {                // Natural
        f = sgSat(col, 1.08h);
    } else if (mode == 6) {                // Vivid
        f = sgSat(sgContrast(col, 1.06h), 1.30h);
    } else if (mode == 7) {                // Golden Hour
        f = sgContrast(col, 1.05h) * mix(half3(1.04h, 0.98h, 0.88h), half3(1.14h, 1.01h, 0.80h), hi);
        f = sgSat(f, 1.10h);
    } else if (mode == 8) {                // Arctic
        f = col * mix(half3(0.90h, 0.98h, 1.10h), half3(0.94h, 1.00h, 1.12h), hi);
        f = sgSat(f, 0.92h);
    } else if (mode == 9) {                // Sunny
        f = sgContrast(col * 1.06h + 0.01h, 1.03h) * half3(1.05h, 1.02h, 0.94h);
        f = sgSat(f, 1.12h);
    } else if (mode == 10) {               // Blockbuster
        f = sgContrast(col, 1.14h);
        f *= mix(half3(0.80h, 0.98h, 1.10h), half3(1.16h, 1.00h, 0.82h), hi);
        f = sgSat(f, 0.96h);
    } else if (mode == 11) {               // Vintage
        half3 b = col * 0.88h + 0.07h;
        half3 sepia = half3(dot(b, half3(0.393h, 0.769h, 0.189h)),
                            dot(b, half3(0.349h, 0.686h, 0.168h)),
                            dot(b, half3(0.272h, 0.534h, 0.131h)));
        f = mix(b, sepia, 0.45h);
    } else if (mode == 12) {               // Dream
        f = col * half3(1.05h, 0.97h, 1.09h) + 0.03h;
        f = sgSat(f, 1.10h);
    } else if (mode == 13) {               // Auto: mengikuti jam game
        float day  = smoothstep(5.0, 7.5, hour) * (1.0 - smoothstep(18.0, 20.5, hour));
        half gold  = half(saturate(max(bell(hour, 6.5, 1.4), bell(hour, 18.8, 1.4))));
        half night = half(1.0 - day);
        f = sgContrast(col, 1.08h);
        half3 tint = mix(half3(1.0h), half3(1.12h, 1.0h, 0.84h), gold);
        tint = mix(tint, half3(0.84h, 0.94h, 1.12h), night * 0.9h);
        f = sgSat(f * tint, 1.12h);
    } else if (mode >= 14) {               // GTA 6 / Sunset / Neon
        f = sgGta6(col, hour);
    }
    return f;
}

fragment half4 sg_fs(VertexOut in [[stage_in]],
                     texture2d<half> tex [[texture(0)]],
                     constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
    float aspect = u.resX / max(u.resY, 1.0);
    float scale = max(u.resY, 1.0) / 1080.0;

    half4 base = tex.sample(s, uv);
    if (inOverlay(uv, u)) return base;
    half baseLuma = getLuma(base.rgb);
    if (isThinHUD(tex, s, uv, texel, baseLuma)) return base;

    // Jam efektif: GTA 6 Sunset = senja tetap, GTA 6 Neon = malam tetap, lainnya = jam game
    int   fmode = int(u.filterMode + 0.5);
    float eh    = (fmode == 15) ? 18.4 : ((fmode == 16) ? 22.0 : u.hour);
    float dayF  = smoothstep(5.0, 7.5, eh) * (1.0 - smoothstep(18.0, 20.5, eh));
    float goldF = saturate(max(bell(eh, 6.4, 1.5), bell(eh, 18.6, 1.6)));

    half3 col = base.rgb;
    float noise = ignNoise(in.position.xy);

    // 1. FXAA
    if (u.fxaa > 0.01) col = fxaaLite(tex, s, uv, texel, half(saturate(u.fxaa)));

    // 1b. Aberasi lensa halus (merah dan biru bergeser ke arah tepi layar)
    if (u.aberration > 0.01) {
        float2 pc = (uv - 0.5) * float2(aspect, 1.0);
        float ew = smoothstep(0.25, 1.0, length(pc) * 1.2);
        float2 off = (uv - 0.5) * 2.0 * texel * (2.0 * u.aberration * ew * scale);
        col.r = tex.sample(s, clamp(uv + off, float2(0.002), float2(0.998))).r;
        col.b = tex.sample(s, clamp(uv - off, float2(0.002), float2(0.998))).b;
    }

    // 2. Adaptive sharpen
    if (u.sharpness > 0.01) {
        half3 nL = tex.sample(s, uv + float2(-texel.x, 0.0)).rgb;
        half3 nR = tex.sample(s, uv + float2( texel.x, 0.0)).rgb;
        half3 nD = tex.sample(s, uv + float2(0.0, -texel.y)).rgb;
        half3 nU = tex.sample(s, uv + float2(0.0,  texel.y)).rgb;
        half3 avg = 0.25h * (nL + nR + nD + nU);
        half edge = abs(baseLuma - getLuma(avg));
        half guard = 1.0h - smoothstep(0.16h, 0.48h, edge);
        half3 detail = clamp(base.rgb - avg, -0.15h, 0.15h);
        col += detail * half(u.sharpness * 1.30) * guard;
    }

    // 3. Clarity (kontras lokal)
    if (u.clarity > 0.01) {
        constexpr float2 d8[8] = {
            float2( 1.0,  0.0), float2(-1.0,  0.0), float2(0.0,  1.0), float2(0.0, -1.0),
            float2( 0.71, 0.71), float2(-0.71, 0.71), float2(0.71, -0.71), float2(-0.71, -0.71)
        };
        int nC = (u.quality < 0.5) ? 4 : 8;
        half bl = 0.0h;
        for (int i = 0; i < nC; i++) {
            float2 c = clamp(uv + d8[i] * texel * (7.0 * scale), float2(0.002), float2(0.998));
            bl += getLuma(tex.sample(s, c).rgb);
        }
        bl /= half(nC);
        half dl = baseLuma - bl;
        half g = 1.0h - smoothstep(0.18h, 0.45h, abs(dl));
        col *= max(1.0h + dl * half(saturate(u.clarity)) * 1.4h * g, 0.5h);
    }

    // 3b. Awan HD
    if (u.cloudHD > 0.01 && uv.y < 0.74) {
        half skyFade = half(1.0 - smoothstep(0.48, 0.74, uv.y));
        half mask = skyFade * smoothstep(0.30h, 0.50h, baseLuma);
        if (mask > 0.02h) {
            constexpr float2 cd[8] = {
                float2( 1.0,  0.0), float2(-1.0,  0.0), float2(0.0,  1.0), float2(0.0, -1.0),
                float2( 0.71, 0.71), float2(-0.71, 0.71), float2(0.71, -0.71), float2(-0.71, -0.71)
            };
            int nT = (u.quality < 0.5) ? 4 : 8;
            half b1 = 0.0h;
            half b2 = 0.0h;
            for (int i = 0; i < nT; i++) {
                float2 c1 = clamp(uv + cd[i] * texel * (9.0 * scale),  float2(0.002), float2(0.998));
                float2 c2 = clamp(uv + cd[i] * texel * (30.0 * scale), float2(0.002), float2(0.998));
                b1 += getLuma(tex.sample(s, c1).rgb);
                b2 += getLuma(tex.sample(s, c2).rgb);
            }
            half inv = 1.0h / half(nT);
            half fine   = clamp(baseLuma - b1 * inv, -0.12h, 0.12h);
            half coarse = clamp(baseLuma - b2 * inv, -0.18h, 0.18h);
            half k = half(saturate(u.cloudHD)) * mask;

            col *= max(1.0h + (fine * 2.2h + coarse * 1.6h) * k, 0.5h);

            half shade = saturate(-coarse * 4.0h);
            half lit   = saturate(coarse * 4.0h);
            col = mix(col, col * half3(0.92h, 0.96h, 1.04h), shade * k);

            half3 warmC = mix(half3(1.00h, 0.95h, 0.85h), half3(1.00h, 0.70h, 0.45h), half(saturate(u.sunWarm)));
            col += warmC * lit * k * 0.06h;

            if (u.sunVis > 0.01) {
                float2 dsun = (uv - float2(u.sunX, u.sunY)) * float2(aspect, 1.0);
                half rim = half(exp(-dot(dsun, dsun) * 6.0) * u.sunVis);
                col += warmC * lit * rim * k * 0.30h;
            }
        }
    }

    // 3c. Haze lembap: kabut berwarna (biru-abu siang, jingga senja, ungu malam), terkuat di sekitar cakrawala.
    //     Tanpa depth buffer, kekuatannya mengikuti posisi vertikal di layar.
    if (u.haze > 0.01) {
        float band = bell(uv.y, 0.52, 0.24);
        half3 hazeDay = mix(half3(0.70h, 0.80h, 0.92h), half3(1.00h, 0.74h, 0.52h), half(goldF));
        half3 hazeCol = mix(half3(0.22h, 0.20h, 0.40h), hazeDay, half(dayF));
        half lumaNow = getLuma(col);
        half amt = half(band * saturate(u.haze)) * 0.40h * (1.0h - smoothstep(0.80h, 1.0h, lumaNow));
        col = mix(col, hazeCol * (0.55h + lumaNow * 0.55h), amt);
    }

    // 3d. Gradasi langit ala GTA 6 (hanya filter 14..16): biru dalam di atas, jingga/pink dekat cakrawala saat senja
    if (fmode >= 14 && uv.y < 0.56) {
        half skyM = half(1.0 - smoothstep(0.30, 0.56, uv.y)) * smoothstep(0.28h, 0.50h, baseLuma);
        if (skyM > 0.02h) {
            half vh = half(smoothstep(0.0, 0.5, uv.y));
            half3 topT = mix(half3(0.80h, 0.86h, 1.10h), half3(0.90h, 0.97h, 1.08h), half(dayF));
            half3 horT = mix(half3(1.04h, 1.00h, 0.94h), half3(1.20h, 0.86h, 0.76h), half(goldF));
            half3 skyT = mix(topT, horT, vh);
            col = mix(col, col * skyT, skyM * 0.85h);
        }
    }

    // 4. Bloom ala PS2: hanya titik yang lebih terang dari sekitarnya (tinted hangat untuk gaya GTA 6)
    if (u.bloom > 0.01) {
        constexpr float2 d8[8] = {
            float2( 1.0,  0.0), float2(-1.0,  0.0), float2(0.0,  1.0), float2(0.0, -1.0),
            float2( 0.71, 0.71), float2(-0.71, 0.71), float2(0.71, -0.71), float2(-0.71, -0.71)
        };
        int rings = (u.quality < 0.5) ? 1 : ((u.quality < 1.5) ? 2 : 3);
        half3 acc = half3(0.0h);
        half thr = half(u.bloomThresh);
        for (int ring = 0; ring < rings; ring++) {
            float rad = ((ring == 0) ? 12.0 : ((ring == 1) ? 34.0 : 80.0)) * scale;
            half gain = (ring == 0) ? 1.0h : ((ring == 1) ? 0.75h : 0.5h);
            for (int i = 0; i < 8; i++) {
                float2 c = clamp(uv + d8[i] * texel * rad, float2(0.002), float2(0.998));
                if (inOverlay(c, u)) continue;
                half3 sc = tex.sample(s, c).rgb;
                half sl = getLuma(sc);
                half w = smoothstep(thr, thr + 0.20h, sl) * smoothstep(0.05h, 0.30h, sl - baseLuma);
                acc += sc * (w * gain);
            }
        }
        if (fmode >= 14) acc *= mix(half3(1.04h, 0.98h, 0.90h), half3(1.12h, 0.90h, 0.72h), half(goldF));
        float norm = (rings == 1) ? 8.0 : ((rings == 2) ? 16.0 : 20.0);
        col += (acc / half(norm)) * half(u.bloom * 2.0);
    }

    // 5. Sun glare (posisi dikirim dari Lua via SG_SetSun; tanpa itu otomatis nonaktif)
    if (u.sunGlare > 0.01 && u.sunVis > 0.01) {
        float2 sp = float2(u.sunX, u.sunY);
        float d = length((uv - sp) * float2(aspect, 1.0));
        half3 warm = mix(half3(1.00h, 0.93h, 0.80h), half3(1.00h, 0.62h, 0.34h), half(saturate(u.sunWarm)));
        float veil = exp(-d * d * 2.4) * 0.22 * u.sunGlare * u.sunVis;
        col += warm * half(veil) * (1.0h - col * 0.55h);
    }

    // 6. Filter warna
    if (fmode > 0 && u.filterInt > 0.01) {
        half fi = half(saturate(u.filterInt));
        half3 f = sgFilter(fmode, col, eh);
        col = mix(col, saturate(f), fi);
    }

    // 7. Kontras, tonemap, saturasi, vignette
    col = (col - 0.5h) * half(u.contrast) + 0.5h;
    if (u.tonemap > 0.01) col = mix(saturate(col), acesFilm(saturate(col) * 1.06h), half(saturate(u.tonemap)));
    col = mix(half3(getLuma(col)), col, half(u.saturation));
    if (u.vignette > 0.01) {
        half dv = half(length((uv - 0.5) * 1.4142));
        half v = smoothstep(0.40h, 1.0h, dv);
        col *= 1.0h - half(u.vignette) * v * v * 0.58h;
    }

    // 8. Film grain (bergerak tiap frame, lebih terlihat di area gelap) + dither
    if (u.grain > 0.01) {
        float gn = ignNoise(in.position.xy + float2(u.frame * 5.588238, u.frame * 3.141593));
        col += half(gn - 0.5) * half(u.grain * 0.07) * (1.15h - getLuma(col));
    }
    col += half((noise - 0.5) / 255.0);

    return half4(saturate(col), base.a);
}
)METAL";

// ---------------------------------------------------------------------------
// Setup pipeline & tekstur
// ---------------------------------------------------------------------------
static void StoreError(NSError *err, const char *tag) {
    const char *msg = err ? [[err localizedDescription] UTF8String] : "tidak diketahui";
    snprintf(g_errStr, sizeof(g_errStr), "%s: %.180s", tag, msg ? msg : "?");
    for (char *p = g_errStr; *p; ++p) { if (*p == '\n' || *p == '\r') *p = ' '; }
    if (err) NSLog(@"[SkyGfxMetal] %s: %@", tag, err);
}

static bool SetupResources(id<MTLDevice> device, MTLPixelFormat fmt, NSUInteger w, NSUInteger h) {
    if (!device || fmt == MTLPixelFormatInvalid || w < 4 || h < 4) return false;

    if (!g_pipe || g_fmt != fmt) {
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:kShaderSrc];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            snprintf(g_status, sizeof(g_status), "SG: shader gagal compile");
            StoreError(err, "Shader");
            return false;
        }
        id<MTLFunction> vs = [lib newFunctionWithName:@"sg_vs"];
        id<MTLFunction> fs = [lib newFunctionWithName:@"sg_fs"];
        Class descCls = objc_getClass("MTLRenderPipelineDescriptor");
        if (!vs || !fs || !descCls) return false;

        MTLRenderPipelineDescriptor *d = [[descCls alloc] init];
        d.vertexFunction = vs;
        d.fragmentFunction = fs;
        d.colorAttachments[0].pixelFormat = fmt;
        g_pipe = [device newRenderPipelineStateWithDescriptor:d error:&err];
        if (!g_pipe) {
            snprintf(g_status, sizeof(g_status), "SG: pipeline gagal");
            StoreError(err, "Pipeline");
            return false;
        }
        g_errStr[0] = 0;
        g_fmt = fmt;
        g_copyTex = nil;
    }

    if (!g_copyTex || g_texW != w || g_texH != h) {
        Class tdCls = objc_getClass("MTLTextureDescriptor");
        if (!tdCls) return false;
        MTLTextureDescriptor *td = [tdCls texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        g_copyTex = [device newTextureWithDescriptor:td];
        g_texW = w;
        g_texH = h;
    }
    return (g_pipe != nil && g_copyTex != nil);
}

// ---------------------------------------------------------------------------
// Proses satu frame (dipanggil sebelum presentDrawable)
// ---------------------------------------------------------------------------
static void ProcessDrawable(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawable) {
    bool  ovAct = g_ovActive;
    float ovX = g_ovX, ovY = g_ovY, ovW = g_ovW, ovH = g_ovH;
    g_ovActive = false;   // Lua mengirim ulang tiap frame

    if (!g_enabled || !cmdBuf || !drawable) return;
    if (![(id)drawable respondsToSelector:@selector(texture)]) return;

    // Anti-dobel: bila varian presentDrawable saling memanggil, command buffer yang sama hanya diproses sekali.
    if (objc_getAssociatedObject(cmdBuf, &g_doneKey)) return;
    objc_setAssociatedObject(cmdBuf, &g_doneKey, @YES, OBJC_ASSOCIATION_RETAIN_NONATOMIC);

    @autoreleasepool {
        id<MTLTexture> target = [(id<CAMetalDrawable>)drawable texture];
        if (!target) return;

        if (target.framebufferOnly) {
            snprintf(g_status, sizeof(g_status), "SG: layer framebufferOnly, dilewati");
            return;
        }
        if (target.sampleCount != 1) return;

        NSUInteger w = target.width, h = target.height;
        g_lastW = (int)w; g_lastH = (int)h;
        if (!SetupResources(cmdBuf.device, target.pixelFormat, w, h)) return;

        Class rpdCls = objc_getClass("MTLRenderPassDescriptor");
        if (!rpdCls) return;

        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        if (!blit) return;
        [blit copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(w, h, 1) toTexture:g_copyTex destinationSlice:0 destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];

        g_frameCtr = fmodf(g_frameCtr + 1.0f, 1000.0f);

        SGUniforms u = {};
        u.resX = (float)w;             u.resY = (float)h;
        u.filterMode = g_filterMode;   u.filterInt = g_filterInt;
        u.fxaa = g_fxaa;               u.sharpness = g_sharpness;
        u.clarity = g_clarity;         u.bloom = g_bloom;
        u.bloomThresh = g_bloomThresh; u.saturation = g_saturation;
        u.contrast = g_contrast;       u.vignette = g_vignette;
        u.tonemap = g_tonemap;         u.sunX = g_sunX;
        u.sunY = g_sunY;               u.sunVis = g_sunVis;
        u.sunWarm = g_sunWarm;         u.sunGlare = g_sunGlare;
        u.ovActive = ovAct ? 1.0f : 0.0f;
        u.ovX = ovX; u.ovY = ovY; u.ovW = ovW; u.ovH = ovH;
        u.cloudHD = g_cloudHD;         u.hour = g_hour;
        u.quality = g_quality;         u.grain = g_grain;
        u.haze = g_haze;               u.aberration = g_aberration;
        u.frame = g_frameCtr;

        MTLRenderPassDescriptor *rpd = [rpdCls renderPassDescriptor];
        rpd.colorAttachments[0].texture = target;
        rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:rpd];
        if (!enc) return;
        [enc setRenderPipelineState:g_pipe];
        [enc setFragmentTexture:g_copyTex atIndex:0];
        [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];

        g_frames++;
        snprintf(g_status, sizeof(g_status), "SG: aktif (Q%d)", (int)(g_quality + 0.5f));
    }
}

// ---------------------------------------------------------------------------
// Export C (dipanggil dari Lua/FFI)
// ---------------------------------------------------------------------------
extern "C" {
    #define SG_EXPORT __attribute__((visibility("default")))

    SG_EXPORT void SG_SetEnabled(bool on)          { g_enabled = on; }
    SG_EXPORT void SG_SetPreset(int p)             { ApplyPreset(p); }   // 0 GTA 6, 1 GTA 6 Sunset, 2 GTA 6 Neon, 3 PS2 HD, 4 Mobile Fix, 5 Cinematic, 6 Neon, 7 Natural, 8 Auto Jam
    SG_EXPORT void SG_SetColorFilter(int mode)     { g_filterMode = (float)mode; }   // 0 mati, 1..16
    SG_EXPORT void SG_SetFilterIntensity(float v)  { g_filterInt = v; }
    SG_EXPORT void SG_SetFXAA(float v)             { g_fxaa = v; }
    SG_EXPORT void SG_SetSharpness(float v)        { g_sharpness = v; }
    SG_EXPORT void SG_SetClarity(float v)          { g_clarity = v; }
    SG_EXPORT void SG_SetBloom(float v)            { g_bloom = v; }
    SG_EXPORT void SG_SetBloomThreshold(float v)   { g_bloomThresh = v; }
    SG_EXPORT void SG_SetSaturation(float v)       { g_saturation = v; }
    SG_EXPORT void SG_SetContrast(float v)         { g_contrast = v; }
    SG_EXPORT void SG_SetVignette(float v)         { g_vignette = v; }
    SG_EXPORT void SG_SetTonemap(float v)          { g_tonemap = v; }
    SG_EXPORT void SG_SetSunGlare(float v)         { g_sunGlare = v; }
    SG_EXPORT void SG_SetCloudHD(float v)          { g_cloudHD = v; }          // 0..1
    SG_EXPORT void SG_SetHaze(float v)             { g_haze = v; }             // 0..1
    SG_EXPORT void SG_SetGrain(float v)            { g_grain = v; }            // 0..1
    SG_EXPORT void SG_SetAberration(float v)       { g_aberration = v; }       // 0..1
    SG_EXPORT void SG_SetTime(float hour)          { g_hour = hour; }          // jam game 0..24
    SG_EXPORT void SG_SetQuality(int q)            { g_quality = (float)(q < 0 ? 0 : (q > 2 ? 2 : q)); }   // 0 Rendah, 1 Normal, 2 Tinggi

    // x,y = posisi layar 0..1; vis 0..1; warmth 0..1 (matahari rendah = jingga)
    SG_EXPORT void SG_SetSun(float x, float y, float vis, float warmth) {
        g_sunX = x; g_sunY = y; g_sunVis = vis; g_sunWarm = warmth;
    }
    SG_EXPORT void SG_SetOverlayRect(bool active, float x, float y, float w, float h) {
        g_ovActive = active; g_ovX = x; g_ovY = y; g_ovW = w; g_ovH = h;
    }
    SG_EXPORT const char* SG_GetInfo() {
        snprintf(g_info, sizeof(g_info), "Frames:%d | %dx%d | %s%s%s",
                 g_frames, g_lastW, g_lastH, g_status, g_errStr[0] ? " | " : "", g_errStr);
        return g_info;
    }
}

// ---------------------------------------------------------------------------
// Hook presentDrawable
// ---------------------------------------------------------------------------
static IMP orig_present = NULL, orig_presentAtTime = NULL, orig_presentAfterMin = NULL;

static void hook_present(id self, SEL _cmd, id<MTLDrawable> d) {
    ProcessDrawable((id<MTLCommandBuffer>)self, d);
    if (orig_present) ((void (*)(id, SEL, id<MTLDrawable>))orig_present)(self, _cmd, d);
}
static void hook_presentAtTime(id self, SEL _cmd, id<MTLDrawable> d, CFTimeInterval t) {
    ProcessDrawable((id<MTLCommandBuffer>)self, d);
    if (orig_presentAtTime) ((void (*)(id, SEL, id<MTLDrawable>, CFTimeInterval))orig_presentAtTime)(self, _cmd, d, t);
}
static void hook_presentAfterMin(id self, SEL _cmd, id<MTLDrawable> d, CFTimeInterval dur) {
    ProcessDrawable((id<MTLCommandBuffer>)self, d);
    if (orig_presentAfterMin) ((void (*)(id, SEL, id<MTLDrawable>, CFTimeInterval))orig_presentAfterMin)(self, _cmd, d, dur);
}

__attribute__((constructor))
static void SGInit() {
    @autoreleasepool {
        ApplyPreset(0);
        dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_NOW);
        dlopen("/System/Library/Frameworks/QuartzCore.framework/QuartzCore", RTLD_NOW);

        typedef id<MTLDevice> (*PFN_Dev)(void);
        PFN_Dev fnDev = (PFN_Dev)dlsym(RTLD_DEFAULT, "MTLCreateSystemDefaultDevice");
        if (!fnDev) return;
        id<MTLDevice> dev = fnDev();
        if (!dev) return;

        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        Class cls = [cb class];
        if (!cls) return;

        Method m1 = class_getInstanceMethod(cls, @selector(presentDrawable:));
        if (m1) { orig_present = method_getImplementation(m1); method_setImplementation(m1, (IMP)hook_present); }
        Method m2 = class_getInstanceMethod(cls, @selector(presentDrawable:atTime:));
        if (m2) { orig_presentAtTime = method_getImplementation(m2); method_setImplementation(m2, (IMP)hook_presentAtTime); }
        Method m3 = class_getInstanceMethod(cls, @selector(presentDrawable:afterMinimumDuration:));
        if (m3) { orig_presentAfterMin = method_getImplementation(m3); method_setImplementation(m3, (IMP)hook_presentAfterMin); }
    }
}
