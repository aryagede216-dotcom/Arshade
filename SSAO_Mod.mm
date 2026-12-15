// ============================================================================
// SkyGfxMetal.mm v4.1 (Atmospheric Realism) - Tweak grafis iOS untuk ReSA Multiplayer
//
// Disesuaikan dengan tampilan referensi:
//   - Tonemap matte-filmic lembut (shadow lifted, highlight roll-off halus)
//   - Warna siang natural & jernih, pagi/senja keemasan, malam warm amber-bronze
//   - Kabut atmosferik (haze) bertingkat dari cakrawala ke langit
//   - Soft light diffusion (pendaran cahaya halus di lampu jalan & celah pohon)
//   - Proteksi HUD (teks chat, radar, dan bar status tetap tajam)
//
// Semua export berawalan SG_. Kompatibel penuh dengan SkyGfxMenu.lua.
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
static bool  g_enabled    = true;
static float g_filterMode = 2.0f;   // 0 mati, 1 PS2, 2 GTA 6 (Dinamis), 3 Golden Dawn/Sunset, 4 Warm Night
static float g_filterInt  = 0.88f;
static float g_fxaa       = 0.85f;
static float g_sharpness  = 0.45f;
static float g_cloudHD    = 0.78f;
static float g_haze       = 0.68f;
static float g_grain      = 0.22f;
static float g_hour       = 12.0f;  // jam game 0..24
static float g_frameCtr   = 0.0f;

static bool  g_ovActive = false;
static float g_ovX = 0, g_ovY = 0, g_ovW = 0, g_ovH = 0;

static volatile int g_frames = 0;
static int  g_lastW = 0, g_lastH = 0;
static char g_status[96]  = "SG: siap";
static char g_errStr[256] = "";
static char g_info[400]   = "";

// 20 float = 80 byte (kelipatan 16). Urutan HARUS sama dengan struct Uniforms di shader.
struct SGUniforms {
    float resX, resY, filterMode, filterInt;
    float fxaa, sharpness, cloudHD, haze;
    float grain, hour, frame, ovActive;
    float ovX, ovY, ovW, ovH;
    float pad0, pad1, pad2, pad3;
};

static id<MTLRenderPipelineState> g_pipe    = nil;
static MTLPixelFormat             g_fmt     = MTLPixelFormatInvalid;
static id<MTLTexture>             g_copyTex = nil;
static NSUInteger                 g_texW = 0, g_texH = 0;
static char                       g_doneKey;

// ---------------------------------------------------------------------------
// Preset (urutan sama dengan PRESETS di SkyGfxMenu.lua)
// ---------------------------------------------------------------------------
struct SGPreset { float mode, filterInt, fxaa, sharp, cloud, haze, grain; };
static const SGPreset kPresets[5] = {
    // mode  int    fxaa   sharp  cloud  haze   grain
    {  2, 0.88f, 0.85f, 0.45f, 0.78f, 0.68f, 0.22f }, // GTA 6 (Dinamis ikut jam - sesuai foto)
    {  3, 0.92f, 0.85f, 0.42f, 0.82f, 0.78f, 0.22f }, // Golden Dawn / Sunset (Foto 1 & 4)
    {  4, 0.90f, 0.85f, 0.42f, 0.55f, 0.62f, 0.24f }, // Warm Amber Night (Foto 2)
    {  1, 0.65f, 0.80f, 0.45f, 0.65f, 0.35f, 0.15f }, // PS2 HD
    {  0, 0.00f, 0.85f, 0.50f, 0.50f, 0.00f, 0.00f }, // HD Saja (tanpa warna)
};

static void ApplyPreset(int p) {
    if (p < 0 || p > 4) p = 0;
    const SGPreset &s = kPresets[p];
    g_filterMode = s.mode; g_filterInt = s.filterInt; g_fxaa = s.fxaa;
    g_sharpness = s.sharp; g_cloudHD = s.cloud; g_haze = s.haze; g_grain = s.grain;
}

// ---------------------------------------------------------------------------
// Metal shader
// ---------------------------------------------------------------------------
static const char kShaderSrc[] = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float resX, resY, filterMode, filterInt;
    float fxaa, sharpness, cloudHD, haze;
    float grain, hour, frame, ovActive;
    float ovX, ovY, ovW, ovH;
    float pad0, pad1, pad2, pad3;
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

inline half3 sgSat(half3 c, half s)      { return mix(half3(getLuma(c)), c, s); }
inline half3 sgContrast(half3 c, half k) { return (c - 0.5h) * k + 0.5h; }
inline float bell(float h, float c, float w) { float x = (h - c) / w; return exp(-x * x); }

inline bool inOverlay(float2 uv, constant Uniforms& u) {
    if (u.ovActive < 0.5 || u.ovW <= 0.01 || u.ovH <= 0.01) return false;
    return (uv.x >= u.ovX && uv.x <= u.ovX + u.ovW && uv.y >= u.ovY && uv.y <= u.ovY + u.ovH);
}

// Goresan tipis (teks chat/uang/ikon HUD) dilewati agar tetap tajam & tidak tertutup kabut
inline bool isThinHUD(texture2d<half> tex, sampler s, float2 uv, float2 texel, half cL) {
    half nL = getLuma(tex.sample(s, uv + float2(-texel.x, 0.0)).rgb);
    half nR = getLuma(tex.sample(s, uv + float2( texel.x, 0.0)).rgb);
    half nD = getLuma(tex.sample(s, uv + float2(0.0, -texel.y)).rgb);
    half nU = getLuma(tex.sample(s, uv + float2(0.0,  texel.y)).rgb);
    bool h = (abs(nL - cL) > 0.52h && abs(nR - cL) > 0.52h);
    bool v = (abs(nD - cL) > 0.52h && abs(nU - cL) > 0.52h);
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

// Grading Atmospheric Realism (sesuai 4 foto referensi):
// - Siang (Foto 3): natural earthy, kontras seimbang, langit biru pucat bersih
// - Pagi/Senja (Foto 1 & 4): warm golden-amber / honey haze & shadow earthy
// - Malam (Foto 2): warm amber-bronze dengan cahaya lampu jalan oranye hangat
inline half3 sgAtmosphericGrade(half3 col, float hour) {
    float dayF  = smoothstep(5.0, 8.0, hour) * (1.0 - smoothstep(17.5, 20.0, hour));
    half  gold  = half(saturate(max(bell(hour, 6.2, 2.0), bell(hour, 18.2, 2.0))));
    half  night = half(1.0 - dayF);
    half  l     = getLuma(col);

    // 1. Matte filmic curve: angkat shadow sedikit (soft black) + kurva S halus
    half3 f = saturate(col * 0.94h + 0.020h);
    f = mix(f, f * f * (3.0h - 2.0h * f), 0.36h);

    // 2. Shadow & Highlight tint mengikuti jam
    // Siang: shadow cool-slate halus, highlight netral jernih
    half3 dayShadow = half3(0.94h, 0.98h, 1.02h);
    half3 dayHigh   = half3(1.01h, 1.00h, 0.98h);

    // Malam (Foto 2): shadow warm-bronze gelap, highlight oranye-amber lampu jalan
    half3 nightShadow = half3(0.96h, 0.87h, 0.78h);
    half3 nightHigh   = half3(1.24h, 0.92h, 0.66h);

    half3 shadowTint = mix(nightShadow, dayShadow, half(dayF));
    half3 highTint   = mix(nightHigh,   dayHigh,   half(dayF));

    // Pagi / Senja (Foto 1 & 4): nuansa golden-amber / earthy honey
    shadowTint = mix(shadowTint, half3(1.02h, 0.96h, 0.86h), gold * 0.85h);
    highTint   = mix(highTint,   half3(1.18h, 0.98h, 0.76h), gold * 0.90h);

    half hi = smoothstep(0.15h, 0.78h, l);
    f *= mix(shadowTint, highTint, hi);

    // 3. Saturasi natural (tidak berlebihan seperti kartun, menjaga detail aspal & pepohonan)
    half chroma = max(f.r, max(f.g, f.b)) - min(f.r, min(f.g, f.b));
    half vib = 0.96h + (1.0h - smoothstep(0.12h, 0.60h, chroma)) * 0.14h + gold * 0.06h;
    f = sgSat(f, vib);

    // 4. Creamy highlight roll-off agar langit & lampu tidak pecah
    f = f / (1.0h + max(f - 0.74h, 0.0h) * 0.62h);
    return f;
}

inline half3 sgFilter(int mode, half3 col, float hour) {
    half lf = getLuma(col);
    half3 f = col;
    if (mode == 1) {
        f = sgContrast(col, 1.08h);
        f *= mix(half3(0.94h, 0.98h, 1.05h), half3(1.08h, 1.01h, 0.90h), smoothstep(0.15h, 0.80h, lf));
        f = sgSat(f, 1.08h);
    } else if (mode >= 2) {
        f = sgAtmosphericGrade(col, hour);
    }
    return f;
}

fragment half4 sg_fs(VertexOut in [[stage_in]],
                     texture2d<half> tex [[texture(0)]],
                     constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
    float scale = max(u.resY, 1.0) / 1080.0;

    half4 base = tex.sample(s, uv);
    if (inOverlay(uv, u)) return base;
    half baseLuma = getLuma(base.rgb);
    if (isThinHUD(tex, s, uv, texel, baseLuma)) return base;

    // Jam efektif: mode 3 = Golden Dawn/Sunset (06:15), mode 4 = Warm Night (01:00), mode 2 = jam game
    int   fmode = int(u.filterMode + 0.5);
    float eh    = (fmode == 3) ? 6.25 : ((fmode == 4) ? 1.0 : u.hour);
    float dayF  = smoothstep(5.0, 8.0, eh) * (1.0 - smoothstep(17.5, 20.0, eh));
    float goldF = saturate(max(bell(eh, 6.2, 2.0), bell(eh, 18.2, 2.0)));

    half3 col = base.rgb;
    float noise = ignNoise(in.position.xy);

    // 1. FXAA
    if (u.fxaa > 0.01) col = fxaaLite(tex, s, uv, texel, half(saturate(u.fxaa)));

    // 2. Adaptive sharpen (menjaga tekstur jalan, papan nama toko, & karakter tetap tajam)
    if (u.sharpness > 0.01) {
        half3 nL = tex.sample(s, uv + float2(-texel.x, 0.0)).rgb;
        half3 nR = tex.sample(s, uv + float2( texel.x, 0.0)).rgb;
        half3 nD = tex.sample(s, uv + float2(0.0, -texel.y)).rgb;
        half3 nU = tex.sample(s, uv + float2(0.0,  texel.y)).rgb;
        half3 avg = 0.25h * (nL + nR + nD + nU);
        half edge = abs(baseLuma - getLuma(avg));
        half guard = 1.0h - smoothstep(0.15h, 0.45h, edge);
        half3 detail = clamp(base.rgb - avg, -0.14h, 0.14h);
        col += detail * half(u.sharpness * 1.25) * guard;
    }

    // 3. Soft Light Diffusion / Bloom-lite (pendaran cahaya lembut pada lampu jalan & celah pohon)
    if (u.haze > 0.05) {
        constexpr float2 bd[8] = {
            float2( 1.0,  0.0), float2(-1.0,  0.0), float2(0.0,  1.0), float2(0.0, -1.0),
            float2( 0.71, 0.71), float2(-0.71, 0.71), float2(0.71, -0.71), float2(-0.71, -0.71)
        };
        half3 glowAcc = half3(0.0h);
        for (int i = 0; i < 8; i++) {
            float2 suv = clamp(uv + bd[i] * texel * (14.0 * scale), float2(0.002), float2(0.998));
            half3 sc = tex.sample(s, suv).rgb;
            half sl = getLuma(sc);
            half w = smoothstep(0.58h, 0.95h, sl);
            glowAcc += sc * w;
        }
        glowAcc *= 0.125h;
        half3 glowTint = mix(half3(1.15h, 0.85h, 0.58h), half3(0.98h, 1.00h, 1.02h), half(dayF));
        glowTint = mix(glowTint, half3(1.16h, 0.94h, 0.70h), half(goldF));
        half glowAmt = half(saturate(u.haze)) * (0.14h + half(goldF) * 0.08h + half(1.0 - dayF) * 0.06h);
        col += glowAcc * glowTint * glowAmt;
    }

    // 4. Awan HD: mempertegas volume awan secara lembut tanpa membuat tepi kasar (sesuai Foto 3)
    if (u.cloudHD > 0.01 && uv.y < 0.72) {
        half skyFade = half(1.0 - smoothstep(0.45, 0.72, uv.y));
        half mask = skyFade * smoothstep(0.32h, 0.52h, baseLuma);
        if (mask > 0.02h) {
            constexpr float2 cd[8] = {
                float2( 1.0,  0.0), float2(-1.0,  0.0), float2(0.0,  1.0), float2(0.0, -1.0),
                float2( 0.71, 0.71), float2(-0.71, 0.71), float2(0.71, -0.71), float2(-0.71, -0.71)
            };
            half b1 = 0.0h;
            half b2 = 0.0h;
            for (int i = 0; i < 8; i++) {
                float2 c1 = clamp(uv + cd[i] * texel * (10.0 * scale), float2(0.002), float2(0.998));
                float2 c2 = clamp(uv + cd[i] * texel * (32.0 * scale), float2(0.002), float2(0.998));
                b1 += getLuma(tex.sample(s, c1).rgb);
                b2 += getLuma(tex.sample(s, c2).rgb);
            }
            half fine   = clamp(baseLuma - b1 * 0.125h, -0.10h, 0.10h);
            half coarse = clamp(baseLuma - b2 * 0.125h, -0.16h, 0.16h);
            half k = half(saturate(u.cloudHD)) * mask;

            col *= max(1.0h + (fine * 1.6h + coarse * 1.4h) * k, 0.55h);

            half shade = saturate(-coarse * 3.5h);
            half lit   = saturate(coarse * 3.5h);
            col = mix(col, col * half3(0.93h, 0.96h, 1.02h), shade * k);

            half3 warmC = mix(half3(1.00h, 0.98h, 0.94h), half3(1.05h, 0.82h, 0.58h), half(goldF));
            col += warmC * lit * k * 0.06h;
        }
    }

    // 5. Kabut Atmosferik (Volumetric-style Haze):
    //    Menyelimuti cakrawala, bukit, dan pohon jauh (sangat terasa di Foto 1, 2, & 4)
    if (u.haze > 0.01) {
        float horizonBand = bell(uv.y, 0.44, 0.28);
        float upperLift   = (1.0 - smoothstep(0.10, 0.68, uv.y)) * 0.55;
        float depthMask   = saturate(horizonBand + upperLift);

        // Warna kabut: siang (abu-biru lembut), pagi/senja (keemasan/honey), malam (cokelat-amber hangat)
        half3 hazeDay   = half3(0.76h, 0.81h, 0.86h);
        half3 hazeGold  = half3(0.94h, 0.73h, 0.50h);
        half3 hazeNight = half3(0.34h, 0.22h, 0.13h);

        half3 hazeCol = mix(hazeNight, hazeDay, half(dayF));
        hazeCol = mix(hazeCol, hazeGold, half(goldF));

        half lumaNow = getLuma(col);
        half hazeStrength = half(depthMask * saturate(u.haze)) * (0.42h + half(goldF) * 0.14h);
        col = mix(col, hazeCol * (0.52h + lumaNow * 0.58h), hazeStrength);
    }

    // 6. Gradasi langit natural (biru pucat lembut saat siang seperti Foto 3, hangat saat pagi/senja)
    if (fmode >= 2 && uv.y < 0.58) {
        half skyM = half(1.0 - smoothstep(0.28, 0.58, uv.y)) * smoothstep(0.28h, 0.50h, baseLuma);
        if (skyM > 0.02h) {
            half vh = half(smoothstep(0.0, 0.55, uv.y));
            half3 topT = mix(half3(0.86h, 0.84h, 0.82h), half3(0.92h, 0.96h, 1.03h), half(dayF));
            half3 horT = mix(half3(1.02h, 0.99h, 0.95h), half3(1.14h, 0.92h, 0.74h), half(goldF));
            half3 skyT = mix(topT, horT, vh);
            col = mix(col, col * skyT, skyM * 0.78h);
        }
    }

    // 7. Filter warna utama
    if (fmode > 0 && u.filterInt > 0.01) {
        half fi = half(saturate(u.filterInt));
        half3 f = sgFilter(fmode, col, eh);
        col = mix(col, saturate(f), fi);
    }

    // 8. Film grain halus + dither anti-banding
    if (u.grain > 0.01) {
        float gn = ignNoise(in.position.xy + float2(u.frame * 5.588238, u.frame * 3.141593));
        col += half(gn - 0.5) * half(u.grain * 0.055) * (1.12h - getLuma(col));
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
    g_ovActive = false;

    if (!g_enabled || !cmdBuf || !drawable) return;
    if (![(id)drawable respondsToSelector:@selector(texture)]) return;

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
        u.resX = (float)w;           u.resY = (float)h;
        u.filterMode = g_filterMode; u.filterInt = g_filterInt;
        u.fxaa = g_fxaa;             u.sharpness = g_sharpness;
        u.cloudHD = g_cloudHD;       u.haze = g_haze;
        u.grain = g_grain;           u.hour = g_hour;
        u.frame = g_frameCtr;
        u.ovActive = ovAct ? 1.0f : 0.0f;
        u.ovX = ovX; u.ovY = ovY; u.ovW = ovW; u.ovH = ovH;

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
        snprintf(g_status, sizeof(g_status), "SG: aktif");
    }
}

// ---------------------------------------------------------------------------
// Export C (dipanggil dari Lua/FFI)
// ---------------------------------------------------------------------------
extern "C" {
    #define SG_EXPORT __attribute__((visibility("default")))

    SG_EXPORT void SG_SetEnabled(bool on)          { g_enabled = on; }
    SG_EXPORT void SG_SetPreset(int p)             { ApplyPreset(p); }
    SG_EXPORT void SG_SetColorFilter(int mode)     { g_filterMode = (float)mode; }
    SG_EXPORT void SG_SetFilterIntensity(float v)  { g_filterInt = v; }
    SG_EXPORT void SG_SetFXAA(float v)             { g_fxaa = v; }
    SG_EXPORT void SG_SetSharpness(float v)        { g_sharpness = v; }
    SG_EXPORT void SG_SetCloudHD(float v)          { g_cloudHD = v; }
    SG_EXPORT void SG_SetHaze(float v)             { g_haze = v; }
    SG_EXPORT void SG_SetGrain(float v)            { g_grain = v; }
    SG_EXPORT void SG_SetTime(float hour)          { g_hour = hour; }
    SG_EXPORT void SG_SetOverlayRect(bool active, float x, float y, float w, float h) {
        g_ovActive = active; g_ovX = x; g_ovY = y; g_ovW = w; g_ovH = h;
    }
    SG_EXPORT const char* SG_GetVersion() { return "4.1"; }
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
