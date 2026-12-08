#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>

static bool  g_shaderEnabled = false;
static float g_aoIntensity   = 1.65f;
static float g_aoRadius      = 1.35f;
static float g_bloom         = 0.35f;
static float g_colorMod      = 0.50f;
static float g_toneup        = 0.12f;
static float g_sharpness     = 0.38f;
static float g_contrast      = 1.12f;

static bool  g_ovActive = false;
static float g_ovX = 0.0f, g_ovY = 0.0f, g_ovW = 0.0f, g_ovH = 0.0f;

static volatile int g_drawnFrames = 0;
static int  g_lastW = 0;
static int  g_lastH = 0;
static char g_statusStr[64]    = "Siap";
static char g_debugBuffer[384] = "";

struct ShaderUniforms {
    float aoIntensity;
    float aoRadius;
    float bloom;
    float colorMod;
    float toneup;
    float sharpness;
    float contrast;
    float resX;
    float resY;
    float ovActive;
    float ovX;
    float ovY;
    float ovW;
    float ovH;
    float _pad;
};

static id<MTLDevice>              g_mtlDevice    = nil;
static id<MTLRenderPipelineState> g_aoPipeline   = nil;
static id<MTLRenderPipelineState> g_compPipeline = nil;
static MTLPixelFormat             g_mtlFormat    = MTLPixelFormatInvalid;
static id<MTLTexture>             g_mtlCopyTex   = nil;
static id<MTLTexture>             g_mtlAOTex     = nil;
static NSUInteger                 g_mtlW         = 0;
static NSUInteger                 g_mtlH         = 0;

static const char kMetalShaderSource[] = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float aoIntensity;
    float aoRadius;
    float bloom;
    float colorMod;
    float toneup;
    float sharpness;
    float contrast;
    float resX;
    float resY;
    float ovActive;
    float ovX;
    float ovY;
    float ovW;
    float ovH;
    float _pad;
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

inline bool isInImGuiRect(float2 uv, constant Uniforms& u) {
    if (u.ovActive < 0.5f || u.ovW <= 0.01f || u.ovH <= 0.01f) return false;
    return (uv.x >= u.ovX && uv.x <= (u.ovX + u.ovW) &&
            uv.y >= u.ovY && uv.y <= (u.ovY + u.ovH));
}

inline bool isThinHUDStroke(texture2d<half> tex, sampler s, float2 uv, float2 texel, half cLuma) {
    half nL = getLuma(tex.sample(s, uv + float2(-texel.x, 0.0)).rgb);
    half nR = getLuma(tex.sample(s, uv + float2( texel.x, 0.0)).rgb);
    half nD = getLuma(tex.sample(s, uv + float2(0.0, -texel.y)).rgb);
    half nU = getLuma(tex.sample(s, uv + float2(0.0,  texel.y)).rgb);
    bool horz = (abs(nL - cLuma) > 0.62h && abs(nR - cLuma) > 0.62h);
    bool vert = (abs(nD - cLuma) > 0.62h && abs(nU - cLuma) > 0.62h);
    return (horz || vert);
}

constant float2 kSpiralDirs[14] = {
    float2( 1.0000,  0.0000), float2(-0.7374,  0.6755), float2( 0.0875, -0.9962),
    float2( 0.6083,  0.7937), float2(-0.9847, -0.1743), float2( 0.8434, -0.5373),
    float2(-0.2588,  0.9659), float2(-0.4617, -0.8870), float2( 0.9397,  0.3420),
    float2(-0.9239,  0.3827), float2( 0.3420, -0.9397), float2(-0.3827, -0.9239),
    float2( 0.5000,  0.8660), float2(-0.8660, -0.5000)
};

// PASS 1: Single-Pass SSAO Kuat (Gaya ENB) + Bloom Pre-filter
fragment half4 fs_ao_bloom_pass(VertexOut in [[stage_in]],
                                texture2d<half> colorTex [[texture(0)]],
                                constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    half4 centerCol = colorTex.sample(s, uv);
    half centerLuma = getLuma(centerCol.rgb);

    if (isInImGuiRect(uv, u)) return half4(0.0h, 0.0h, 1.0h, 1.0h);
    half isHUD = isThinHUDStroke(colorTex, s, uv, texel, centerLuma) ? 1.0h : 0.0h;
    if (isHUD > 0.5h) return half4(0.0h, 0.0h, 1.0h, 1.0h);

    // Shadow SSAO lebih pekat & terdefinisi di lipatan (gaya ENB), tanpa menumpuk pass
    half aoVal = 0.0h;
    if (u.aoIntensity > 0.01f && !(uv.y < 0.42 && centerLuma > 0.89h)) {
        float scale = max(u.resY, 1.0) / 1080.0;
        float radFactor = clamp(u.aoRadius, 0.2f, 3.0f);
        float rNear = max(2.0, radFactor * 5.0 * scale);
        float rFar  = max(12.0, radFactor * 28.0 * scale);
        half relNorm = 1.0h / (centerLuma + 0.18h);

        float jitter = ignNoise(in.position.xy) * 6.2831853;
        float cs = cos(jitter);
        float sn = sin(jitter);
        float2x2 rot = float2x2(float2(cs, sn), float2(-sn, cs));

        half occNear = 0.0h;
        half occFar  = 0.0h;

        for (int i = 0; i < 14; i++) {
            float2 dir = rot * kSpiralDirs[i];
            bool nearPass = (i < 7);
            float t = nearPass ? ((float(i) + 0.5) / 7.0) : ((float(i - 7) + 0.5) / 7.0);
            float rad = nearPass ? mix(rNear * 0.4, rNear * 1.4, t) : mix(rNear * 1.5, rFar, t);
            float2 sUV = clamp(uv + dir * texel * rad, float2(0.002), float2(0.998));
            if (isInImGuiRect(sUV, u)) continue;

            half sLuma = getLuma(colorTex.sample(s, sUV).rgb);
            half skyMask = (sUV.y < 0.42) ? smoothstep(0.85h, 0.95h, sLuma) : 0.0h;
            half diff = (sLuma - centerLuma) * relNorm;
            if (diff > 0.035h) {
                half w = smoothstep(0.035h, 0.34h, diff) * (1.0h - skyMask);
                if (nearPass) occNear += w * 1.25h;
                else occFar += w * 0.95h;
            }
        }

        half rawAO = ((occNear + occFar) / 8.5h) * half(u.aoIntensity * 1.65);
        half curvedAO = pow(saturate(rawAO), 0.85h);
        half topFade = smoothstep(0.01h, 0.05h, half(uv.y));
        aoVal = clamp(curvedAO * topFade, 0.0h, 0.88h);
    }

    // Bloom satu kali (non-stacking)
    half bloomLuma = 0.0h;
    if (u.bloom > 0.01f) {
        half3 blur = half3(0.0h);
        float2 bOff = texel * 4.0;
        blur += colorTex.sample(s, clamp(uv + float2(-bOff.x, -bOff.y), 0.001, 0.999)).rgb;
        blur += colorTex.sample(s, clamp(uv + float2( bOff.x, -bOff.y), 0.001, 0.999)).rgb;
        blur += colorTex.sample(s, clamp(uv + float2(-bOff.x,  bOff.y), 0.001, 0.999)).rgb;
        blur += colorTex.sample(s, clamp(uv + float2( bOff.x,  bOff.y), 0.001, 0.999)).rgb;
        blur *= 0.25h;
        bloomLuma = max(getLuma(blur) - 0.65h, 0.0h) * 2.2h;
    }

    return half4(aoVal, bloomLuma, 0.0h, 1.0h);
}

// PASS 2: Komposit Tunggal (Tanpa Lapisan Menumpuk)
fragment half4 fs_composite_pass(VertexOut in [[stage_in]],
                                 texture2d<half> colorTex [[texture(0)]],
                                 texture2d<half> aoBloomTex [[texture(1)]],
                                 constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    half4 base = colorTex.sample(s, uv);
    if (isInImGuiRect(uv, u)) return base;

    half4 aux = aoBloomTex.sample(s, uv);
    if (aux.b > 0.35h) return base;

    half3 col = base.rgb;
    half baseLuma = getLuma(col);

    // 1. Shadow SSAO pekat bergaya ENB
    if (u.aoIntensity > 0.01f) {
        half ao = isfinite(aux.r) ? aux.r : 0.0h;
        half shadowFactor = 1.0h - (ao * 0.82h);
        half3 shadowTint = mix(half3(1.0h), half3(0.88h, 0.92h, 0.99h), ao);
        col = col * shadowFactor * shadowTint;
    }

    // 2. Pertajam Objek (Sharpness)
    if (u.sharpness > 0.01f) {
        half3 nL = colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb;
        half3 nR = colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb;
        half3 nD = colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb;
        half3 nU = colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb;
        half3 avgCross = 0.25h * (nL + nR + nD + nU);
        half localEdge = abs(baseLuma - getLuma(avgCross));
        half edgeGuard = 1.0h - smoothstep(0.18h, 0.50h, localEdge);
        half3 detail = clamp(base.rgb - avgCross, -0.15h, 0.15h);
        col += detail * half(u.sharpness * 1.45) * edgeGuard;
    }

    // 3. Bloom
    if (u.bloom > 0.01f) {
        half bAmt = isfinite(aux.g) ? aux.g : 0.0h;
        half3 bloomTint = mix(col, half3(1.0h, 0.96h, 0.90h), 0.35h);
        col += bloomTint * bAmt * half(u.bloom * 0.80);
    }

    // 4. Toneup
    if (u.toneup > 0.01f) {
        half lift = half(u.toneup * 0.32);
        col = col + lift * (1.0h - col) * (0.4h + 0.6h * col);
    }

    // 5. ColorMod / Tint
    if (u.colorMod > 0.01f) {
        half cm = half(u.colorMod);
        half luma = getLuma(col);
        col = mix(half3(luma), col, 1.0h + cm * 0.35h);
        half3 tint = mix(half3(0.95h, 0.98h, 1.04h), half3(1.05h, 1.00h, 0.94h), luma);
        col = mix(col, col * tint, saturate(cm * 0.65h));
    }

    // 6. Kontras
    if (abs(u.contrast - 1.0f) > 0.01f) {
        half c = half(u.contrast);
        col = (col - 0.5h) * c + 0.5h;
    }

    float noise = ignNoise(in.position.xy);
    col += half((noise - 0.5) / 255.0);
    if (any(!isfinite(col))) col = base.rgb;

    return half4(saturate(col), base.a);
}
)METAL";

static bool BuildPipelines(id<MTLDevice> device, MTLPixelFormat format) {
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:@(kMetalShaderSource) options:nil error:&err];
    if (!lib) {
        snprintf(g_statusStr, sizeof(g_statusStr), "Shader Error");
        return false;
    }

    id<MTLFunction> vs     = [lib newFunctionWithName:@"vs_main"];
    id<MTLFunction> fsAO   = [lib newFunctionWithName:@"fs_ao_bloom_pass"];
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

    return (g_aoPipeline != nil && g_compPipeline != nil);
}

static bool SetupMetalPipelines(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    if (!device || format == MTLPixelFormatInvalid || w < 4 || h < 4) return false;
    if (!g_aoPipeline || !g_compPipeline || g_mtlFormat != format) {
        if (!BuildPipelines(device, format)) return false;
        g_mtlFormat = format;
    }

    if (!g_mtlCopyTex || !g_mtlAOTex || g_mtlW != w || g_mtlH != h) {
        Class tdCls = objc_getClass("MTLTextureDescriptor");
        MTLTextureDescriptor *td = [tdCls texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        g_mtlCopyTex = [device newTextureWithDescriptor:td];

        NSUInteger aoW = (w / 2 > 4) ? (w / 2) : 4;
        NSUInteger aoH = (h / 2 > 4) ? (h / 2) : 4;
        MTLTextureDescriptor *aoTd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:aoW height:aoH mipmapped:NO];
        aoTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        aoTd.storageMode = MTLStorageModePrivate;
        g_mtlAOTex = [device newTextureWithDescriptor:aoTd];

        g_mtlW = w;
        g_mtlH = h;
    }
    return true;
}

static void ProcessMetalDrawable(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawable) {
    bool  ovAct = g_ovActive;
    float ovX = g_ovX, ovY = g_ovY, ovW = g_ovW, ovH = g_ovH;
    g_ovActive = false;

    if (!g_shaderEnabled || !cmdBuf || !drawable || ![(id)drawable respondsToSelector:@selector(texture)]) return;

    @autoreleasepool {
        id<MTLTexture> targetTex = [(id<CAMetalDrawable>)drawable texture];
        if (!targetTex) return;

        NSUInteger w = targetTex.width;
        NSUInteger h = targetTex.height;
        g_lastW = (int)w;
        g_lastH = (int)h;

        if (!SetupMetalPipelines(cmdBuf.device, targetTex.pixelFormat, w, h)) return;

        Class rpdCls = objc_getClass("MTLRenderPassDescriptor");
        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        if (!blit) return;
        [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(w,h,1) toTexture:g_mtlCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
        [blit endEncoding];

        ShaderUniforms u = {};
        u.aoIntensity = g_aoIntensity;
        u.aoRadius    = g_aoRadius;
        u.bloom       = g_bloom;
        u.colorMod    = g_colorMod;
        u.toneup      = g_toneup;
        u.sharpness   = g_sharpness;
        u.contrast    = g_contrast;
        u.resX        = (float)w;
        u.resY        = (float)h;
        u.ovActive    = ovAct ? 1.0f : 0.0f;
        u.ovX         = ovX; u.ovY = ovY; u.ovW = ovW; u.ovH = ovH;

        MTLRenderPassDescriptor *aoRPD = [rpdCls renderPassDescriptor];
        aoRPD.colorAttachments[0].texture = g_mtlAOTex;
        aoRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        aoRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> aoEnc = [cmdBuf renderCommandEncoderWithDescriptor:aoRPD];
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
        [compEnc setRenderPipelineState:g_compPipeline];
        [compEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
        [compEnc setFragmentTexture:g_mtlAOTex atIndex:1];
        [compEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [compEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [compEnc endEncoding];

        g_drawnFrames++;
        snprintf(g_statusStr, sizeof(g_statusStr), "SSAO ENB Aktif");
    }
}

extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled)    { g_shaderEnabled = enabled; }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float val)     { g_aoIntensity = val; }
    __attribute__((visibility("default"))) void SetSSAORadius(float val)        { g_aoRadius = val; }
    __attribute__((visibility("default"))) void SetBloom(float val)             { g_bloom = val; }
    __attribute__((visibility("default"))) void SetColorMod(float val)          { g_colorMod = val; }
    __attribute__((visibility("default"))) void SetToneup(float val)            { g_toneup = val; }
    __attribute__((visibility("default"))) void SetSharpness(float val)         { g_sharpness = val; }
    __attribute__((visibility("default"))) void SetContrast(float val)          { g_contrast = val; }
    __attribute__((visibility("default"))) void SetOverlayRect(bool active, float x, float y, float w, float h) {
        g_ovActive = active; g_ovX = x; g_ovY = y; g_ovW = w; g_ovH = h;
    }
    __attribute__((visibility("default"))) const char* GetSSAODebugInfo() {
        snprintf(g_debugBuffer, sizeof(g_debugBuffer), "Draw:%d | %dx%d | %s", g_drawnFrames, g_lastW, g_lastH, g_statusStr);
        return g_debugBuffer;
    }
}

static IMP orig_presentDrawable = NULL;
static void hooked_presentDrawable(id self, SEL _cmd, id<MTLDrawable> drawable) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawable) ((void (*)(id, SEL, id<MTLDrawable>))orig_presentDrawable)(self, _cmd, drawable);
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
                }
            }
        }
    }
}
