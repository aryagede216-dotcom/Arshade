#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <OpenGLES/EAGL.h>
#import <OpenGLES/ES3/gl.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>
#include <math.h>
#include <time.h>

static bool g_shaderEnabled = false;
static float g_aoIntensity = 1.20f;
static float g_aoRadius = 0.95f;
static float g_bloomIntensity = 0.45f;
static float g_gradingIntensity = 0.80f;
static float g_saturation = 1.10f;
static float g_vignette = 0.25f;
static float g_sharpness = 0.30f;
static float g_tonemap = 0.35f;
// Parameter baru (v10)
static float g_reflection = 0.35f;
static float g_horizon = 0.38f;
static float g_gloss = 0.35f;
static float g_haze = 0.20f;
static float g_clarity = 0.25f;
static float g_skyBoost = 0.25f;

static volatile int g_metalFrames = 0;
static volatile int g_drawnFrames = 0;
static int g_lastW = 0;
static int g_lastH = 0;
static char g_statusStr[64] = "Siap";
static char g_debugBuffer[512] = "";

// HARUS sama persis dengan struct Uniforms di shader (20 float = 80 byte)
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
    float timeSec;
    float horizon;
    float reflection;
    float gloss;
    float haze;
    float clarity;
    float skyBoost;
    float pad0;
    float pad1;
    float pad2;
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
    float timeSec;
    float horizon;
    float reflection;
    float gloss;
    float haze;
    float clarity;
    float skyBoost;
    float pad0;
    float pad1;
    float pad2;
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

// PASS 1: AO berbasis luminance (16 sample spiral)
fragment float4 fs_ao_pass(VertexOut in [[stage_in]],
                           texture2d<float> colorTex [[texture(0)]],
                           constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    float3 col = colorTex.sample(s, uv).rgb;
    float centerLuma = getLuma(col);
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    float nL = getLuma(colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb);
    float nR = getLuma(colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb);
    float nD = getLuma(colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb);
    float nU = getLuma(colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb);
    float sharpEdge = max(max(abs(nL - centerLuma), abs(nR - centerLuma)),
                          max(abs(nD - centerLuma), abs(nU - centerLuma)));
    float isHUD = (sharpEdge > 0.50) ? 1.0 : 0.0;

    if (isHUD > 0.5 || u.aoIntensity <= 0.01) {
        return float4(0.0, centerLuma, isHUD, 1.0);
    }

    float scale = max(u.resY, 1.0) / 1080.0;
    float baseRadius = max(4.0, u.aoRadius * 22.0 * scale);
    float normFactor = 1.0 / max(centerLuma + 0.15, 0.22);
    float angle0 = ignNoise(in.position.xy) * 6.2831853;

    float totalAO = 0.0;
    for (int i = 0; i < 16; i++) {
        float r = sqrt((float(i) + 0.5) / 16.0);
        float th = float(i) * 2.3999632 + angle0;
        float2 offs = float2(cos(th), sin(th)) * r;
        float2 sUV = clamp(uv + offs * texel * baseRadius, float2(0.002), float2(0.998));
        float sLuma = getLuma(colorTex.sample(s, sUV).rgb);
        float diff = (sLuma - centerLuma) * normFactor;
        if (diff > 0.02) {
            float w = smoothstep(0.02, 0.5, diff) * (1.0 - smoothstep(0.6, 1.3, diff));
            totalAO += w * (1.0 - 0.5 * r);
        }
    }
    totalAO = (totalAO / 16.0) * u.aoIntensity * 1.3;
    float horizonFade = smoothstep(0.12, 0.48, uv.y);
    float occlusion = clamp(totalAO * horizonFade, 0.0, 0.75);
    return float4(occlusion, centerLuma, isHUD, 1.0);
}

// PASS 2: komposit
fragment float4 fs_composite_pass(VertexOut in [[stage_in]],
                                  texture2d<float> colorTex [[texture(0)]],
                                  texture2d<float> aoTex [[texture(1)]],
                                  constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
    float scale = max(u.resY, 1.0) / 1080.0;

    float4 base = colorTex.sample(s, uv);
    float4 aoC = aoTex.sample(s, uv);
    if (aoC.b > 0.35) return base;

    float3 src = base.rgb;
    float3 col = src;
    float srcLuma = getLuma(src);
    float hy = clamp(u.horizon, 0.05, 0.90);

    // AO + blur bilateral kecil (AO texture setengah resolusi)
    if (u.aoIntensity > 0.01) {
        float2 o4[4] = { float2(3.0, 0.0), float2(-3.0, 0.0), float2(0.0, 3.0), float2(0.0, -3.0) };
        float ao = aoC.r;
        float wsum = 1.0;
        for (int i = 0; i < 4; i++) {
            float4 a = aoTex.sample(s, uv + o4[i] * texel);
            float w = (a.b > 0.35) ? 0.0 : exp(-abs(a.g - aoC.g) * 12.0);
            ao += a.r * w;
            wsum += w;
        }
        col *= (1.0 - ao / wsum);
    }

    // Sharpen adaptif
    if (u.sharpness > 0.01) {
        float3 blur = 0.25 * (colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb +
                              colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb +
                              colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb +
                              colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb);
        float3 detail = clamp(src - blur, -0.15, 0.15);
        col += detail * u.sharpness * 0.9;
    }

    // Cincin sampel bersama: dipakai Bloom, Clarity, Kilau, dan Haze (16 tap, tanpa tap tambahan)
    float3 bloomAcc = float3(0.0);
    float3 avgNear = src;
    float3 avgWide = src;
    bool needRing = (u.bloomIntensity > 0.01) || (u.clarity > 0.01) || (u.gloss > 0.01) || (u.haze > 0.01);
    if (needRing) {
        float2 dirs[8] = {
            float2( 1.0,  0.0), float2(-1.0,  0.0), float2( 0.0,  1.0), float2( 0.0, -1.0),
            float2( 0.7071,  0.7071), float2(-0.7071,  0.7071),
            float2( 0.7071, -0.7071), float2(-0.7071, -0.7071)
        };
        float r1 = 5.0 * scale;
        float r2 = 13.0 * scale;
        float3 sumNear = float3(0.0);
        float3 sumWide = float3(0.0);
        for (int i = 0; i < 8; i++) {
            float3 c1 = colorTex.sample(s, clamp(uv + dirs[i] * r1 * texel, float2(0.002), float2(0.998))).rgb;
            float3 c2 = colorTex.sample(s, clamp(uv + dirs[i] * r2 * texel, float2(0.002), float2(0.998))).rgb;
            sumNear += c1;
            sumWide += c2;
            bloomAcc += c1 * smoothstep(0.55, 0.95, getLuma(c1));
            bloomAcc += c2 * smoothstep(0.55, 0.95, getLuma(c2)) * 0.8;
        }
        avgNear = sumNear / 8.0;
        avgWide = sumWide / 8.0;
    }

    // Bloom
    if (u.bloomIntensity > 0.01) {
        col += (bloomAcc / 16.0) * u.bloomIntensity * 0.9;
    }

    // Clarity (kesan HDR): kontras lokal radius besar, lebih kuat di midtone
    if (u.clarity > 0.01) {
        float3 detail = clamp(src - avgWide, -0.25, 0.25);
        float mid = 1.0 - abs(srcLuma * 2.0 - 1.0);
        col += detail * u.clarity * (0.5 + 0.5 * mid) * 1.2;
    }

    // Kilau mengkilap: titik yang lebih terang dari sekitarnya jadi glint, plus highlight dinaikkan
    if (u.gloss > 0.01) {
        float lumaNear = getLuma(avgNear);
        float spike = max(srcLuma - lumaNear, 0.0);
        float hi = smoothstep(0.55, 0.95, srcLuma);
        float glint = smoothstep(0.02, 0.18, spike) * hi;
        float tw = 0.75 + 0.25 * sin(u.timeSec * 3.0 + ignNoise(floor(in.position.xy / (3.0 * scale))) * 6.2831853);
        col += float3(1.0, 0.98, 0.94) * glint * u.gloss * 0.9 * tw;
        col += src * hi * u.gloss * 0.12;
    }

    // Reflection air: cermin vertikal terhadap garis horizon, hanya pada piksel berwarna biru/cyan
    if (u.reflection > 0.01 && uv.y > hy + 0.01) {
        float wb = saturate((src.b + 0.5 * src.g - 1.5 * src.r) * 2.5);
        wb *= smoothstep(0.12, 0.30, srcLuma) * (1.0 - smoothstep(0.80, 0.97, srcLuma));
        float below = smoothstep(hy + 0.01, hy + 0.07, uv.y);
        float dist = saturate((uv.y - hy) / max(1.0 - hy, 0.1));
        float fres = pow(1.0 - dist, 3.0);
        float ripple = (sin(uv.y * 220.0 + u.timeSec * 1.6) + sin(uv.x * 90.0 - u.timeSec * 1.1)) * 0.0025 * (0.3 + dist);
        float2 ruv = float2(uv.x + ripple, 2.0 * hy - uv.y);
        float valid = smoothstep(0.25, 0.33, ruv.y);
        ruv = clamp(ruv, float2(0.002), float2(0.998));
        float k = u.reflection * wb * below * valid * (0.20 + 0.80 * fres);
        if (k > 0.002) {
            float hudAt = aoTex.sample(s, ruv).b;
            k *= 1.0 - smoothstep(0.05, 0.35, hudAt);
            float3 rc = colorTex.sample(s, ruv).rgb;
            col = mix(col, rc, saturate(k * 0.85));
        }
    }

    // Haze atmosfer: pita kabut di sekitar garis horizon, dikurangi di area detail tajam
    if (u.haze > 0.01) {
        float t = (uv.y - hy) / 0.18;
        float band = exp(-t * t);
        float flatness = 1.0 - smoothstep(0.03, 0.14, abs(srcLuma - getLuma(avgNear)));
        float3 hazeCol = float3(0.80, 0.91, 0.98);
        col = mix(col, mix(col, hazeCol, 0.65), saturate(u.haze * band * (0.5 + 0.5 * flatness)));
    }

    // Sky boost: warna dan kontras langit/awan di atas garis horizon
    if (u.skyBoost > 0.01) {
        float aboveH = 1.0 - smoothstep(hy - 0.02, hy + 0.04, uv.y);
        float skyMask = aboveH * smoothstep(0.35, 0.55, srcLuma) * (0.4 + 0.6 * saturate((src.b - src.r) * 4.0));
        float3 boosted = mix(col, col * float3(0.94, 1.0, 1.08), 0.8);
        boosted = (boosted - 0.5) * 1.18 + 0.5;
        float lb = getLuma(boosted);
        boosted = mix(float3(lb), boosted, 1.2);
        col = mix(col, saturate(boosted), saturate(u.skyBoost * skyMask));
    }

    // Tonemap filmic
    if (u.tonemap > 0.01) {
        col = mix(col, acesFilm(col * 1.08), saturate(u.tonemap));
    }

    // Color grading
    if (u.gradingIntensity > 0.01) {
        float g = u.gradingIntensity;
        float3 graded = (col - 0.5) * (1.0 + 0.18 * g) + 0.5;
        float l = getLuma(col);
        float3 tint = mix(float3(0.96, 1.0, 1.05), float3(1.04, 1.0, 0.95), smoothstep(0.25, 0.75, l));
        graded *= mix(float3(1.0), tint, saturate(0.5 * g));
        col = mix(col, saturate(graded), saturate(g * 0.8));
    }

    // Saturasi
    float lumaNow = getLuma(col);
    col = mix(float3(lumaNow), col, u.saturation);

    // Vignette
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

    ShaderUniforms u = {};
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
    u.timeSec = (float)fmod((double)clock_gettime_nsec_np(CLOCK_MONOTONIC) * 1e-9, 1000.0);
    u.horizon = g_horizon;
    u.reflection = g_reflection;
    u.gloss = g_gloss;
    u.haze = g_haze;
    u.clarity = g_clarity;
    u.skyBoost = g_skyBoost;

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
    if (g_drawnFrames == 1) snprintf(g_statusStr, sizeof(g_statusStr), "Metal v10 Pro");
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
    // Setter baru (v10)
    __attribute__((visibility("default"))) void SetWaterReflection(float val) { g_reflection = val; }
    __attribute__((visibility("default"))) void SetHorizon(float val) { g_horizon = val; }
    __attribute__((visibility("default"))) void SetGloss(float val) { g_gloss = val; }
    __attribute__((visibility("default"))) void SetHaze(float val) { g_haze = val; }
    __attribute__((visibility("default"))) void SetClarity(float val) { g_clarity = val; }
    __attribute__((visibility("default"))) void SetSkyBoost(float val) { g_skyBoost = val; }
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
