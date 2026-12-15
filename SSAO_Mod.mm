// ============================================================================
// SkyGfxMetal.mm v4.0 (ramping)  -  Tweak grafis iOS untuk ReSA Multiplayer
//
// Satu pass post-process Metal tepat sebelum presentDrawable (di atas post-FX bawaan ReSA).
//
// Yang DIPERTAHANKAN (berpengaruh langsung ke tampilan):
//   - Filter warna: PS2, GTA 6 (ikut jam game), GTA 6 Sunset, GTA 6 Neon
//   - Haze lembap + gradasi langit (bagian dari gaya GTA 6)
//   - Awan HD
//   - Film grain
//   - FXAA + Sharpen
//
// Yang DIHAPUS karena tumpang tindih atau sudah ada di engine ReSA:
//   - Bloom, sun glare (+ penghitungan posisi matahari), clarity, aberasi lensa
//   - Slider kontras / tonemap / saturasi / vignette terpisah (sudah menyatu di filter)
//   - 11 filter yang menduplikasi filter bawaan ReSA (Cinematic, Vivid, Golden Hour, dst.)
//   - Kualitas bertingkat (efek yang tersisa sudah ringan)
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
static bool  g_enabled    = true;
static float g_filterMode = 2.0f;   // 0 mati, 1 PS2, 2 GTA 6, 3 GTA 6 Sunset, 4 GTA 6 Neon
static float g_filterInt  = 0.85f;
static float g_fxaa       = 0.85f;
static float g_sharpness  = 0.50f;
static float g_cloudHD    = 0.85f;
static float g_haze       = 0.45f;
static float g_grain      = 0.30f;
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
static char                       g_doneKey;   // penanda command buffer sudah diproses

// ---------------------------------------------------------------------------
// Preset (urutan sama dengan PRESETS di SkyGfxMenu.lua)
// ---------------------------------------------------------------------------
struct SGPreset { float mode, filterInt, fxaa, sharp, cloud, haze, grain; };
static const SGPreset kPresets[5] = {
    // mode  int    fxaa   sharp  cloud  haze   grain
    {  2, 0.85f, 0.85f, 0.50f, 0.85f, 0.45f, 0.30f }, // GTA 6
    {  3, 0.90f, 0.85f, 0.48f, 0.90f, 0.55f, 0.30f }, // GTA 6 Sunset
    {  4, 0.90f, 0.85f, 0.45f, 0.60f, 0.40f, 0.35f }, // GTA 6 Neon
    {  1, 0.60f, 0.80f, 0.45f, 0.60f, 0.00f, 0.00f }, // PS2 HD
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

// Goresan tipis (teks/ikon HUD) dilewati agar tidak kabur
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
// Kontras, saturasi, dan rolloff sudah menyatu di sini sehingga tidak perlu slider terpisah.
inline half3 sgGta6(half3 col, float hour) {
    float dayF  = smoothstep(5.0, 7.5, hour) * (1.0 - smoothstep(18.0, 20.5, hour));
    half  gold  = half(saturate(max(bell(hour, 6.4, 1.5), bell(hour, 18.6, 1.6))));
    half  night = half(1.0 - dayF);
    half  l = getLuma(col);

    half3 f = saturate(col * 0.97h + 0.012h);
    f = mix(f, f * f * (3.0h - 2.0h * f), 0.45h);

    half3 shadowTint = mix(half3(0.88h, 1.00h, 1.04h), half3(0.80h, 0.88h, 1.12h), night);
    half3 highTint   = mix(half3(1.10h, 1.02h, 0.88h), half3(1.20h, 0.92h, 0.72h), gold);
    highTint = mix(highTint, half3(1.18h, 0.80h, 1.10h), night * 0.8h);
    half hi = smoothstep(0.18h, 0.78h, l);
    f *= mix(shadowTint, highTint, hi);

    half chroma = max(f.r, max(f.g, f.b)) - min(f.r, min(f.g, f.b));
    half vib = 1.0h + (1.0h - smoothstep(0.10h, 0.65h, chroma)) * 0.35h + gold * 0.10h;
    f = sgSat(f, vib * 1.16h);

    f = f / (1.0h + max(f - 0.82h, 0.0h) * 0.55h);
    return f;
}

// 1 = PS2, 2..4 = GTA 6 / Sunset / Neon (jam untuk 3 dan 4 sudah dioverride dari luar)
inline half3 sgFilter(int mode, half3 col, float hour) {
    half lf = getLuma(col);
    half3 f = col;
    if (mode == 1) {                       // PS2: kontras naik, bayangan kebiruan, highlight hangat
        f = sgContrast(col, 1.10h);
        f *= mix(half3(0.93h, 0.99h, 1.08h), half3(1.10h, 1.03h, 0.90h), smoothstep(0.15h, 0.80h, lf));
        f = sgSat(f, 1.18h);
    } else if (mode >= 2) {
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
    float scale = max(u.resY, 1.0) / 1080.0;

    half4 base = tex.sample(s, uv);
    if (inOverlay(uv, u)) return base;
    half baseLuma = getLuma(base.rgb);
    if (isThinHUD(tex, s, uv, texel, baseLuma)) return base;

    // Jam efektif: Sunset = senja tetap, Neon = malam tetap, lainnya = jam game
    int   fmode = int(u.filterMode + 0.5);
    float eh    = (fmode == 3) ? 18.4 : ((fmode == 4) ? 22.0 : u.hour);
    float dayF  = smoothstep(5.0, 7.5, eh) * (1.0 - smoothstep(18.0, 20.5, eh));
    float goldF = saturate(max(bell(eh, 6.4, 1.5), bell(eh, 18.6, 1.6)));

    half3 col = base.rgb;
    float noise = ignNoise(in.position.xy);

    // 1. FXAA
    if (u.fxaa > 0.01) col = fxaaLite(tex, s, uv, texel, half(saturate(u.fxaa)));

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

    // 3. Awan HD: kontras dua skala di area langit, bayangan perut awan, puncak hangat.
    //    Tanpa depth buffer, area langit diperkirakan dari posisi layar dan kecerahan.
    if (u.cloudHD > 0.01 && uv.y < 0.74) {
        half skyFade = half(1.0 - smoothstep(0.48, 0.74, uv.y));
        half mask = skyFade * smoothstep(0.30h, 0.50h, baseLuma);
        if (mask > 0.02h) {
            constexpr float2 cd[8] = {
                float2( 1.0,  0.0), float2(-1.0,  0.0), float2(0.0,  1.0), float2(0.0, -1.0),
                float2( 0.71, 0.71), float2(-0.71, 0.71), float2(0.71, -0.71), float2(-0.71, -0.71)
            };
            half b1 = 0.0h;
            half b2 = 0.0h;
            for (int i = 0; i < 8; i++) {
                float2 c1 = clamp(uv + cd[i] * texel * (9.0 * scale),  float2(0.002), float2(0.998));
                float2 c2 = clamp(uv + cd[i] * texel * (30.0 * scale), float2(0.002), float2(0.998));
                b1 += getLuma(tex.sample(s, c1).rgb);
                b2 += getLuma(tex.sample(s, c2).rgb);
            }
            half fine   = clamp(baseLuma - b1 * 0.125h, -0.12h, 0.12h);
            half coarse = clamp(baseLuma - b2 * 0.125h, -0.18h, 0.18h);
            half k = half(saturate(u.cloudHD)) * mask;

            col *= max(1.0h + (fine * 2.2h + coarse * 1.6h) * k, 0.5h);

            half shade = saturate(-coarse * 4.0h);
            half lit   = saturate(coarse * 4.0h);
            col = mix(col, col * half3(0.92h, 0.96h, 1.04h), shade * k);

            half3 warmC = mix(half3(1.00h, 0.95h, 0.85h), half3(1.00h, 0.70h, 0.45h), half(goldF));
            col += warmC * lit * k * 0.08h;
        }
    }

    // 4. Haze lembap: kabut berwarna (biru-abu siang, jingga senja, ungu malam), terkuat di sekitar cakrawala.
    //    Tanpa depth buffer, kekuatannya mengikuti posisi vertikal di layar.
    if (u.haze > 0.01) {
        float band = bell(uv.y, 0.52, 0.24);
        half3 hazeDay = mix(half3(0.70h, 0.80h, 0.92h), half3(1.00h, 0.74h, 0.52h), half(goldF));
        half3 hazeCol = mix(half3(0.22h, 0.20h, 0.40h), hazeDay, half(dayF));
        half lumaNow = getLuma(col);
        half amt = half(band * saturate(u.haze)) * 0.40h * (1.0h - smoothstep(0.80h, 1.0h, lumaNow));
        col = mix(col, hazeCol * (0.55h + lumaNow * 0.55h), amt);
    }

    // 5. Gradasi langit (hanya gaya GTA 6): biru dalam di atas, jingga/pink dekat cakrawala saat senja
    if (fmode >= 2 && uv.y < 0.56) {
        half skyM = half(1.0 - smoothstep(0.30, 0.56, uv.y)) * smoothstep(0.28h, 0.50h, baseLuma);
        if (skyM > 0.02h) {
            half vh = half(smoothstep(0.0, 0.5, uv.y));
            half3 topT = mix(half3(0.80h, 0.86h, 1.10h), half3(0.90h, 0.97h, 1.08h), half(dayF));
            half3 horT = mix(half3(1.04h, 1.00h, 0.94h), half3(1.20h, 0.86h, 0.76h), half(goldF));
            half3 skyT = mix(topT, horT, vh);
            col = mix(col, col * skyT, skyM * 0.85h);
        }
    }

    // 6. Filter warna (satu-satunya grading; kontras/saturasi/rolloff sudah ada di dalamnya)
    if (fmode > 0 && u.filterInt > 0.01) {
        half fi = half(saturate(u.filterInt));
        half3 f = sgFilter(fmode, col, eh);
        col = mix(col, saturate(f), fi);
    }

    // 7. Film grain (bergerak tiap frame, lebih terlihat di area gelap) + dither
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
    SG_EXPORT void SG_SetPreset(int p)             { ApplyPreset(p); }   // 0 GTA 6, 1 Sunset, 2 Neon, 3 PS2 HD, 4 HD Saja
    SG_EXPORT void SG_SetColorFilter(int mode)     { g_filterMode = (float)mode; }   // 0 mati, 1 PS2, 2 GTA 6, 3 Sunset, 4 Neon
    SG_EXPORT void SG_SetFilterIntensity(float v)  { g_filterInt = v; }
    SG_EXPORT void SG_SetFXAA(float v)             { g_fxaa = v; }
    SG_EXPORT void SG_SetSharpness(float v)        { g_sharpness = v; }
    SG_EXPORT void SG_SetCloudHD(float v)          { g_cloudHD = v; }
    SG_EXPORT void SG_SetHaze(float v)             { g_haze = v; }
    SG_EXPORT void SG_SetGrain(float v)            { g_grain = v; }
    SG_EXPORT void SG_SetTime(float hour)          { g_hour = hour; }   // jam game 0..24
    SG_EXPORT void SG_SetOverlayRect(bool active, float x, float y, float w, float h) {
        g_ovActive = active; g_ovX = x; g_ovY = y; g_ovW = w; g_ovH = h;
    }
    SG_EXPORT const char* SG_GetVersion() { return "4.0"; }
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
