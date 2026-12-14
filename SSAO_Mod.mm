// ============================================================================
// SkyGfxMetal.mm  -  Tweak grafis iOS standalone (gaya SkyGfx) untuk GTA SA / SA-MP
//
// - Satu pass Metal (copy frame -> composite), ringan dan tanpa Lua.
// - Aktif otomatis dengan preset "PS2 HD". Semua pengaturan opsional lewat export SG_*.
// - Nama fungsi berawalan SG_ sehingga tidak bentrok dengan dylib ARshade lama.
//   JANGAN pasang bersamaan dengan dylib shader lama (sama-sama hook presentDrawable).
//
// Fitur: FXAA, Adaptive Sharpen, Clarity, Bloom ala PS2, Color Filter
//        (PS2 / Mobile Fix / Cinematic / Neon / Natural), Sun Glare, Tonemap, Vignette.
//
// Build: clang++ -arch arm64 -fobjc-arc -framework Foundation -framework UIKit
//        -framework Metal -framework QuartzCore -dynamiclib SkyGfxMetal.mm -o SkyGfxMetal.dylib
// ============================================================================
#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>

// ---------------------------------------------------------------------------
// Parameter (diisi preset saat start)
// ---------------------------------------------------------------------------
static bool  g_enabled      = true;
static float g_filterMode   = 1.0f;   // 0 mati, 1 PS2, 2 Mobile Fix, 3 Cinematic, 4 Neon, 5 Natural
static float g_filterInt    = 0.60f;
static float g_fxaa         = 0.80f;
static float g_sharpness    = 0.45f;
static float g_clarity      = 0.35f;
static float g_bloom        = 0.60f;
static float g_bloomThresh  = 0.72f;
static float g_saturation   = 1.10f;
static float g_contrast     = 1.05f;
static float g_vignette     = 0.14f;
static float g_tonemap      = 0.25f;
static float g_sunGlare     = 0.80f;

// Posisi matahari/bulan (opsional, diisi dari Lua jika ada). vis = 0 -> glare mati.
static float g_sunX = 0.5f, g_sunY = 0.2f, g_sunVis = 0.0f, g_sunWarm = 0.0f;

// Area menu ImGui yang tidak diproses (opsional, dikirim tiap frame)
static bool  g_ovActive = false;
static float g_ovX = 0, g_ovY = 0, g_ovW = 0, g_ovH = 0;

static volatile int g_frames = 0;
static int  g_lastW = 0, g_lastH = 0;
static char g_status[96]  = "SG: siap";
static char g_errStr[256] = "";
static char g_info[400]   = "";

// 24 float = 96 byte (kelipatan 16)
struct SGUniforms {
    float resX, resY;
    float filterMode, filterInt;
    float fxaa, sharpness, clarity, bloom;
    float bloomThresh, saturation, contrast, vignette;
    float tonemap, sunX, sunY, sunVis;
    float sunWarm, sunGlare, ovActive, ovX;
    float ovY, ovW, ovH, pad0;
};

static id<MTLRenderPipelineState> g_pipe    = nil;
static MTLPixelFormat             g_fmt     = MTLPixelFormatInvalid;
static id<MTLTexture>             g_copyTex = nil;
static NSUInteger                 g_texW = 0, g_texH = 0;

// ---------------------------------------------------------------------------
// Preset
// ---------------------------------------------------------------------------
static void ApplyPreset(int p) {
    switch (p) {
        case 1:  // Mobile Fix: bersih, tajam, tanpa warna ekstrem
            g_filterMode = 2; g_filterInt = 0.70f; g_fxaa = 0.80f; g_sharpness = 0.50f; g_clarity = 0.30f;
            g_bloom = 0.30f; g_bloomThresh = 0.78f; g_saturation = 1.08f; g_contrast = 1.04f;
            g_vignette = 0.08f; g_tonemap = 0.20f; g_sunGlare = 0.60f; break;
        case 2:  // Cinematic teal-orange
            g_filterMode = 3; g_filterInt = 0.65f; g_fxaa = 0.80f; g_sharpness = 0.40f; g_clarity = 0.30f;
            g_bloom = 0.55f; g_bloomThresh = 0.74f; g_saturation = 1.05f; g_contrast = 1.08f;
            g_vignette = 0.20f; g_tonemap = 0.35f; g_sunGlare = 0.90f; break;
        case 3:  // Vice Neon
            g_filterMode = 4; g_filterInt = 0.60f; g_fxaa = 0.80f; g_sharpness = 0.38f; g_clarity = 0.25f;
            g_bloom = 0.85f; g_bloomThresh = 0.66f; g_saturation = 1.12f; g_contrast = 1.04f;
            g_vignette = 0.16f; g_tonemap = 0.25f; g_sunGlare = 1.00f; break;
        case 4:  // Natural: tajam saja
            g_filterMode = 5; g_filterInt = 0.50f; g_fxaa = 0.70f; g_sharpness = 0.40f; g_clarity = 0.20f;
            g_bloom = 0.20f; g_bloomThresh = 0.80f; g_saturation = 1.04f; g_contrast = 1.02f;
            g_vignette = 0.05f; g_tonemap = 0.12f; g_sunGlare = 0.50f; break;
        default: // 0 = PS2 HD
            g_filterMode = 1; g_filterInt = 0.60f; g_fxaa = 0.80f; g_sharpness = 0.45f; g_clarity = 0.35f;
            g_bloom = 0.60f; g_bloomThresh = 0.72f; g_saturation = 1.10f; g_contrast = 1.05f;
            g_vignette = 0.14f; g_tonemap = 0.25f; g_sunGlare = 0.80f; break;
    }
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
    float ovY, ovW, ovH, pad0;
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

    // 3. Clarity (kontras lokal)
    if (u.clarity > 0.01) {
        constexpr float2 d8[8] = {
            float2( 1.0,  0.0), float2(-1.0,  0.0), float2(0.0,  1.0), float2(0.0, -1.0),
            float2( 0.71, 0.71), float2(-0.71, 0.71), float2(0.71, -0.71), float2(-0.71, -0.71)
        };
        half bl = 0.0h;
        for (int i = 0; i < 8; i++) {
            float2 c = clamp(uv + d8[i] * texel * (7.0 * scale), float2(0.002), float2(0.998));
            bl += getLuma(tex.sample(s, c).rgb);
        }
        bl /= 8.0h;
        half dl = baseLuma - bl;
        half g = 1.0h - smoothstep(0.18h, 0.45h, abs(dl));
        col *= max(1.0h + dl * half(saturate(u.clarity)) * 1.4h * g, 0.5h);
    }

    // 4. Bloom ala PS2: hanya titik yang lebih terang dari sekitarnya (langit/dinding luas tidak ikut menyala)
    if (u.bloom > 0.01) {
        constexpr float2 d8[8] = {
            float2( 1.0,  0.0), float2(-1.0,  0.0), float2(0.0,  1.0), float2(0.0, -1.0),
            float2( 0.71, 0.71), float2(-0.71, 0.71), float2(0.71, -0.71), float2(-0.71, -0.71)
        };
        half3 acc = half3(0.0h);
        half thr = half(u.bloomThresh);
        for (int ring = 0; ring < 2; ring++) {
            float rad = ((ring == 0) ? 12.0 : 34.0) * scale;
            half gain = (ring == 0) ? 1.0h : 0.75h;
            for (int i = 0; i < 8; i++) {
                float2 c = clamp(uv + d8[i] * texel * rad, float2(0.002), float2(0.998));
                if (inOverlay(c, u)) continue;
                half3 sc = tex.sample(s, c).rgb;
                half sl = getLuma(sc);
                half w = smoothstep(thr, thr + 0.20h, sl) * smoothstep(0.05h, 0.30h, sl - baseLuma);
                acc += sc * (w * gain);
            }
        }
        col += (acc / 16.0h) * half(u.bloom * 2.0);
    }

    // 5. Sun glare (butuh posisi dari Lua via SG_SetSun; tanpa itu otomatis nonaktif)
    if (u.sunGlare > 0.01 && u.sunVis > 0.01) {
        float2 sp = float2(u.sunX, u.sunY);
        float d = length((uv - sp) * float2(aspect, 1.0));
        half3 warm = mix(half3(1.00h, 0.93h, 0.80h), half3(1.00h, 0.62h, 0.34h), half(saturate(u.sunWarm)));
        float veil = exp(-d * d * 2.4) * 0.22 * u.sunGlare * u.sunVis;
        col += warm * half(veil) * (1.0h - col * 0.55h);
    }

    // 6. Color filter ala SkyGfx
    if (u.filterMode > 0.5 && u.filterInt > 0.01) {
        half fi = half(saturate(u.filterInt));
        half lf = getLuma(col);
        half3 f = col;
        int mode = int(u.filterMode + 0.5);
        if (mode == 1) {            // PS2
            f = (col - 0.5h) * 1.10h + 0.5h;
            f *= mix(half3(0.93h, 0.99h, 1.08h), half3(1.10h, 1.03h, 0.90h), smoothstep(0.15h, 0.80h, lf));
            f = mix(half3(getLuma(f)), f, 1.18h);
        } else if (mode == 2) {     // Mobile Fix
            f = (col - 0.03h) * 1.06h;
            f = mix(half3(getLuma(f)), f, 1.12h);
        } else if (mode == 3) {     // Cinematic teal-orange
            f = (col - 0.5h) * 1.08h + 0.5h;
            f *= mix(half3(0.88h, 1.00h, 1.06h), half3(1.10h, 1.00h, 0.88h), smoothstep(0.20h, 0.75h, lf));
        } else if (mode == 4) {     // Vice Neon
            f *= mix(half3(0.85h, 0.98h, 1.12h), half3(1.12h, 0.95h, 1.05h), smoothstep(0.20h, 0.70h, lf));
            f = mix(half3(getLuma(f)), f, 1.25h);
        } else if (mode == 5) {     // Natural: hanya sedikit vibrance
            f = mix(half3(getLuma(col)), col, 1.08h);
        }
        col = mix(col, saturate(f), fi);
    }

    // 7. Kontras, tonemap, saturasi, vignette, dither
    col = (col - 0.5h) * half(u.contrast) + 0.5h;
    if (u.tonemap > 0.01) col = mix(saturate(col), acesFilm(saturate(col) * 1.06h), half(saturate(u.tonemap)));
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
    g_ovActive = false;   // Lua harus mengirim ulang tiap frame

    if (!g_enabled || !cmdBuf || !drawable) return;
    if (![(id)drawable respondsToSelector:@selector(texture)]) return;

    @autoreleasepool {
        id<MTLTexture> target = [(id<CAMetalDrawable>)drawable texture];
        if (!target) return;

        // Frame yang tidak bisa disalin akan membuat Metal validation crash, jadi dilewati.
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
// Export C (opsional, dipanggil dari Lua/FFI)
// ---------------------------------------------------------------------------
extern "C" {
    #define SG_EXPORT __attribute__((visibility("default")))

    SG_EXPORT void SG_SetEnabled(bool on)          { g_enabled = on; }
    SG_EXPORT void SG_SetPreset(int p)             { ApplyPreset(p); }   // 0 PS2 HD, 1 Mobile Fix, 2 Cinematic, 3 Neon, 4 Natural
    SG_EXPORT void SG_SetColorFilter(int mode)     { g_filterMode = (float)mode; }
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
