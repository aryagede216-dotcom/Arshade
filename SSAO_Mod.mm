#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <OpenGLES/EAGL.h>
#import <OpenGLES/ES3/gl.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>

static bool g_shaderEnabled = false;
static float g_aoIntensity = 1.35f;
static float g_aoRadius = 1.05f;
static float g_bloomIntensity = 0.45f;
static float g_gradingIntensity = 0.80f;
static float g_saturation = 1.10f;
static float g_vignette = 0.25f;
static float g_sharpness = 0.30f;
static float g_tonemap = 0.35f;

static volatile int g_metalFrames = 0;
static volatile int g_drawnFrames = 0;
static int g_lastW = 0;
static int g_lastH = 0;
static char g_statusStr[64] = "Siap";
static char g_debugBuffer[512] = "";

// HARUS sama persis dengan struct Uniforms di shader (12 float = 48 byte)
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
    float pad0;
    float pad1;
};

static id<MTLDevice> g_mtlDevice = nil;
static id<MTLRenderPipelineState> g_aoPipeline = nil;
static id<MTLRenderPipelineState> g_compPipeline = nil;
static MTLPixelFormat g_mtlFormat = MTLPixelFormatInvalid;
static id<MTLTexture> g_mtlCopyTex = nil;
static id<MTLTexture> g_mtlAOTex = nil;
static NSUInteger g_mtlW = 0;
static NSUInteger g_mtlH = 0;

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
    float pad0;
    float pad1;
};

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex VertexOut vs_main(uint vid [[vertex_id]]) {
    float2 pos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    float2 uv[3]  = { float2(0.0, 1.0),  float2(2.0, 1.0),  float2(0.0, -1.0) };
    VertexOut out;
    out.position = float4(pos[vid], 0.0, 1.0);
    out.uv = uv[vid];
    return out;
}

inline float getLuma(float3 c) { return dot(c, float3(0.299, 0.587, 0.114)); }

inline float ignNoise(float2 pos) {
    return fract(52.9829189 * fract(dot(pos, float2(0.06711056, 0.00583715))));
}

inline float3 acesFilm(float3 x) {
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

// Hanya mendeteksi garis tipis 1-piksel (teks chat, ikon radar, angka uang)
// agar bayangan kontak di bawah ban mobil & sepatu karakter tidak ikut terhapus.
inline bool isThinHUDStroke(texture2d<float> tex, sampler s, float2 uv, float2 texel, float cLuma) {
    float nL = getLuma(tex.sample(s, uv + float2(-texel.x, 0.0)).rgb);
    float nR = getLuma(tex.sample(s, uv + float2( texel.x, 0.0)).rgb);
    float nD = getLuma(tex.sample(s, uv + float2(0.0, -texel.y)).rgb);
    float nU = getLuma(tex.sample(s, uv + float2(0.0,  texel.y)).rgb);
    bool horzLine = (abs(nL - cLuma) > 0.55 && abs(nR - cLuma) > 0.55);
    bool vertLine = (abs(nD - cLuma) > 0.55 && abs(nU - cLuma) > 0.55);
    float maxJump = max(max(abs(nL - cLuma), abs(nR - cLuma)), max(abs(nD - cLuma), abs(nU - cLuma)));
    return (horzLine || vertLine || maxJump > 0.74);
}

// PASS 1: ENB-Style Dual-Scale Ambient Occlusion (24 sample: Contact Shadow + Broad Cavity)
fragment float4 fs_ao_pass(VertexOut in [[stage_in]],
                           texture2d<float> colorTex [[texture(0)]],
                           constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    float3 col = colorTex.sample(s, uv).rgb;
    float centerLuma = getLuma(col);
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    float isHUD = isThinHUDStroke(colorTex, s, uv, texel, centerLuma) ? 1.0 : 0.0;
    if (isHUD > 0.5 || u.aoIntensity <= 0.01) {
        return float4(0.0, centerLuma, isHUD, 1.0);
    }

    float scale = max(u.resY, 1.0) / 1080.0;
    float tightRadius = max(3.5, u.aoRadius * 8.5 * scale);   // Bayangan kontak rapat (ban, kaki, sudut)
    float wideRadius  = max(12.0, u.aoRadius * 34.0 * scale); // Bayangan ambient lebar (kolong mobil, dinding)

    // Normalisasi adaptif: area gelap seperti kolong kendaraan tetap mendapat kontras AO kuat
    float normFactor = 1.0 / max(centerLuma + 0.11, 0.16);
    float angle0 = ignNoise(in.position.xy) * 6.2831853;

    float contactAO = 0.0;
    float broadAO   = 0.0;
    float brightNeighbors = 0.0;

    for (int i = 0; i < 24; i++) {
        float fi = float(i);
        float t = (fi + 0.5) / 24.0;
        float r = sqrt(t);
        float th = fi * 2.3999632 + angle0;
        float2 dir = float2(cos(th), sin(th));

        // 12 sampel dalam untuk contact shadow tajam, 12 sampel luar untuk ambient lingkungan
        float rad = (i < 12) ? (tightRadius * (r * 1.414)) : (wideRadius * r);
        float2 sUV = clamp(uv + dir * texel * rad, float2(0.002), float2(0.998));
        float sLuma = getLuma(colorTex.sample(s, sUV).rgb);

        float diff = (sLuma - centerLuma) * normFactor;
        if (diff > 0.015) {
            if (i < 12) {
                // Contact shadow: sangat responsif pada celah sempit & kolong gelap
                float w = smoothstep(0.015, 0.42, diff);
                contactAO += w * (1.0 - 0.35 * r);
            } else {
                // Broad ambient: mempertahankan oklusi meski sebelahnya aspal/tembok terang
                float w = smoothstep(0.020, 0.55, diff) * (1.0 - smoothstep(0.85, 1.65, diff));
                broadAO += w * (1.0 - 0.45 * r);
            }
        }
        brightNeighbors += smoothstep(0.58, 0.85, sLuma);
    }

    contactAO /= 12.0;
    broadAO   /= 12.0;

    // Gabungan ENB: bayangan kontak pekat + ambient lebar
    float rawAO = contactAO * 0.72 + broadAO * 0.68;

    // Kurva non-linear agar bayangan terasa berat & padat seperti ENB Series
    float shapedAO = pow(saturate(rawAO), 0.86) * u.aoIntensity * 1.55;

    // Lindungi area langit murni di bagian atas layar tanpa memotong bangunan/mobil
    float avgBright = brightNeighbors / 24.0;
    float skySuppress = 1.0 - (smoothstep(0.55, 0.85, avgBright) * (1.0 - smoothstep(0.08, 0.42, uv.y)));
    float topEdgeFade = smoothstep(0.015, 0.08, uv.y);

    float occlusion = clamp(shapedAO * skySuppress * topEdgeFade, 0.0, 0.84);
    return float4(occlusion, centerLuma, isHUD, 1.0);
}

// PASS 2: Komposit Utama (9-Tap Bilateral AO, ENB Shadow Richness, Sharpen, Bloom, Tonemap, Grading)
fragment float4 fs_composite_pass(VertexOut in [[stage_in]],
                                  texture2d<float> colorTex [[texture(0)]],
                                  texture2d<float> aoTex [[texture(1)]],
                                  constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
    float scale = max(u.resY, 1.0) / 1080.0;

    float4 base = colorTex.sample(s, uv);
    float baseLuma = getLuma(base.rgb);
    float4 aoC = aoTex.sample(s, uv);
    if (aoC.b > 0.35 || isThinHUDStroke(colorTex, s, uv, texel, baseLuma)) return base;

    float3 src = base.rgb;
    float3 col = src;

    // 1. ENB-Style Ambient Occlusion dengan 9-Tap Bilateral Filter
    if (u.aoIntensity > 0.01) {
        float2 o8[8] = {
            float2( 2.5,  0.0), float2(-2.5,  0.0), float2( 0.0,  2.5), float2( 0.0, -2.5),
            float2( 2.0,  2.0), float2(-2.0,  2.0), float2( 2.0, -2.0), float2(-2.0, -2.0)
        };
        float ao = aoC.r * 1.5;
        float wsum = 1.5;
        for (int i = 0; i < 8; i++) {
            float4 a = aoTex.sample(s, clamp(uv + o8[i] * texel, float2(0.002), float2(0.998)));
            float spatialW = (i < 4) ? 1.0 : 0.75;
            float w = (a.b > 0.35) ? 0.0 : (exp(-abs(a.g - aoC.g) * 16.0) * spatialW);
            ao += a.r * w;
            wsum += w;
        }
        float finalAO = saturate(ao / wsum);

        // Penggelapan eksponensial + pengayaan densitas warna bayangan khas ENB Series
        float aoDarken = pow(max(1.0 - finalAO, 0.08), 1.28);
        float3 shadowRich = pow(max(col, float3(0.0001)), float3(1.0 + finalAO * 0.36));
        col = mix(col, shadowRich, saturate(finalAO * 1.15)) * aoDarken;
    }

    // 2. Sharpen adaptif
    if (u.sharpness > 0.01) {
        float3 blur = 0.25 * (colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb +
                              colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb +
                              colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb +
                              colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb);
        float3 detail = clamp(src - blur, -0.15, 0.15);
        col += detail * u.sharpness * 0.9;
    }

    // 3. Bloom 16 tap dengan peredam langit terang merata
    if (u.bloomIntensity > 0.01) {
        float2 dirs[8] = {
            float2( 1.0,  0.0), float2(-1.0,  0.0), float2( 0.0,  1.0), float2( 0.0, -1.0),
            float2( 0.7071,  0.7071), float2(-0.7071,  0.7071),
            float2( 0.7071, -0.7071), float2(-0.7071, -0.7071)
        };
        float r1 = 6.0 * scale;
        float r2 = 16.0 * scale;
        float3 acc = float3(0.0);
        float lumaSum = 0.0;
        for (int i = 0; i < 8; i++) {
            float3 c1 = colorTex.sample(s, clamp(uv + dirs[i] * r1 * texel, float2(0.002), float2(0.998))).rgb;
            float3 c2 = colorTex.sample(s, clamp(uv + dirs[i] * r2 * texel, float2(0.002), float2(0.998))).rgb;
            float l1 = getLuma(c1);
            float l2 = getLuma(c2);
            acc += c1 * smoothstep(0.72, 0.97, l1);
            acc += c2 * smoothstep(0.72, 0.97, l2) * 0.8;
            lumaSum += (l1 + l2) * 0.5;
        }
        float skySuppress = 1.0 - smoothstep(0.45, 0.70, lumaSum / 8.0);
        float3 bloom = (acc / 16.0) * u.bloomIntensity * 1.35 * skySuppress;
        col += bloom * (1.0 - col);
    }

    // 4. Tonemap filmic
    if (u.tonemap > 0.01) {
        col = mix(col, acesFilm(col * 1.08), saturate(u.tonemap));
    }

    // 5. Color grading
    if (u.gradingIntensity > 0.01) {
        float g = u.gradingIntensity;
        float3 graded = (col - 0.5) * (1.0 + 0.18 * g) + 0.5;
        float l = getLuma(col);
        float3 tint = mix(float3(0.96, 1.0, 1.05), float3(1.04, 1.0, 0.95), smoothstep(0.25, 0.75, l));
        graded *= mix(float3(1.0), tint, saturate(0.5 * g));
        col = mix(col, saturate(graded), saturate(g * 0.8));
    }

    // 6. Saturasi
    float lumaNow = getLuma(col);
    col = mix(float3(lumaNow), col, u.saturation);

    // 7. Vignette
    if (u.vignette > 0.01) {
        float d = length((uv - 0.5) * 1.4142);
        float v = smoothstep(0.35, 1.0, d);
        col *= 1.0 - u.vignette * v * v * 0.7;
    }

    // Dither anti banding
    col += (ignNoise(in.position.xy + 17.0) - 0.5) / 255.0;

    return float4(saturate(col), base.a);
}
)METAL";

static bool SetupMetalPipelines(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    if (!device || format == MTLPixelFormatInvalid || w < 4 || h < 4) return false;

    if (!g_aoPipeline || !g_compPipeline || g_mtlFormat != format) {
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:kMetalShaderCStr];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            snprintf(g_statusStr, sizeof(g_statusStr), "Shader gagal compile");
            if (err) NSLog(@"[SSAO_Mod] Shader error: %@", err);
            return false;
        }
        id<MTLFunction> vs = [lib newFunctionWithName:@"vs_main"];
        id<MTLFunction> fsAO = [lib newFunctionWithName:@"fs_ao_pass"];
        id<MTLFunction> fsComp = [lib newFunctionWithName:@"fs_composite_pass"];
        if (!vs || !fsAO || !fsComp) return false;

        Class descCls = objc_getClass("MTLRenderPipelineDescriptor");
        if (!descCls) return false;

        MTLRenderPipelineDescriptor *aoDesc = (MTLRenderPipelineDescriptor *)[[descCls alloc] init];
        aoDesc.vertexFunction = vs;
        aoDesc.fragmentFunction = fsAO;
        aoDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        g_aoPipeline = [device newRenderPipelineStateWithDescriptor:aoDesc error:&err];

        MTLRenderPipelineDescriptor *compDesc = (MTLRenderPipelineDescriptor *)[[descCls alloc] init];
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
    g_metalFrames++;
    if (!g_shaderEnabled || !cmdBuf || !drawable) return;
    if (![(id)drawable respondsToSelector:@selector(texture)]) return;

    id<MTLTexture> targetTex = [(id<CAMetalDrawable>)drawable texture];
    if (!targetTex) return;

    NSUInteger w = targetTex.width;
    NSUInteger h = targetTex.height;
    g_lastW = (int)w;
    g_lastH = (int)h;

    if (!SetupMetalPipelines(cmdBuf.device, targetTex.pixelFormat, w, h)) return;

    Class rpdCls = objc_getClass("MTLRenderPassDescriptor");
    if (!rpdCls) return;

    id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
    if (!blit) return;
    [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
               sourceSize:MTLSizeMake(w,h,1) toTexture:g_mtlCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
    [blit endEncoding];

    ShaderUniforms u;
    u.aoIntensity = g_aoIntensity;
    u.aoRadius = g_aoRadius;
    u.bloomIntensity = g_bloomIntensity;
    u.gradingIntensity = g_gradingIntensity;
    u.resX = (float)w;
    u.resY = (float)h;
    u.saturation = g_saturation;
    u.vignette = g_vignette;
    u.sharpness = g_sharpness;
    u.tonemap = g_tonemap;
    u.pad0 = 0.0f;
    u.pad1 = 0.0f;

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
    if (g_drawnFrames == 1) snprintf(g_statusStr, sizeof(g_statusStr), "Metal ENB-AO");
}

extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled) { g_shaderEnabled = enabled; }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float val) { g_aoIntensity = val; }
    __attribute__((visibility("default"))) void SetSSAORadius(float val) { g_aoRadius = val; }
    __attribute__((visibility("default"))) void SetBloomIntensity(float val) { g_bloomIntensity = val; }
    __attribute__((visibility("default"))) void SetGradingIntensity(float val) { g_gradingIntensity = val; }
    __attribute__((visibility("default"))) void SetSaturation(float val) { g_saturation = val; }
    __attribute__((visibility("default"))) void SetVignette(float val) { g_vignette = val; }
    __attribute__((visibility("default"))) void SetSharpness(float val) { g_sharpness = val; }
    __attribute__((visibility("default"))) void SetTonemap(float val) { g_tonemap = val; }
    __attribute__((visibility("default"))) const char* GetSSAODebugInfo() {
        snprintf(g_debugBuffer, sizeof(g_debugBuffer), "Metal:%d | Draw:%d | %dx%d | %s", g_metalFrames, g_drawnFrames, g_lastW, g_lastH, g_statusStr);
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
