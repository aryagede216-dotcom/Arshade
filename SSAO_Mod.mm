#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>

static bool  g_shaderEnabled = false;
static float g_timecycBoost  = 0.55f;
static float g_bloom         = 0.35f;
static float g_colorMod      = 0.50f;
static float g_toneup        = 0.14f;
static float g_sharpness     = 0.40f;
static float g_contrast      = 1.12f;

static bool  g_ovActive = false;
static float g_ovX = 0.0f, g_ovY = 0.0f, g_ovW = 0.0f, g_ovH = 0.0f;

static volatile int g_drawnFrames = 0;
static int  g_lastW = 0;
static int  g_lastH = 0;
static char g_statusStr[64]    = "Siap";
static char g_debugBuffer[384] = "";

struct ShaderUniforms {
    float timecycBoost;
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
    float _pad0;
    float _pad1;
};

static id<MTLDevice>              g_mtlDevice     = nil;
static id<MTLRenderPipelineState> g_bloomPipeline = nil;
static id<MTLRenderPipelineState> g_compPipeline  = nil;
static MTLPixelFormat             g_mtlFormat     = MTLPixelFormatInvalid;
static id<MTLTexture>             g_mtlCopyTex    = nil;
static id<MTLTexture>             g_mtlBloomTex   = nil;
static NSUInteger                 g_mtlW          = 0;
static NSUInteger                 g_mtlH          = 0;

static const char kSkyGfxShaderSource[] = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float timecycBoost;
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

// PASS 1: Ekstraksi Cahaya Bloom (SkyGfx Glow)
fragment half4 fs_bloom_pass(VertexOut in [[stage_in]],
                             texture2d<half> colorTex [[texture(0)]],
                             constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    half4 base = colorTex.sample(s, uv);
    half cLuma = getLuma(base.rgb);

    if (isInImGuiRect(uv, u) || isThinHUDStroke(colorTex, s, uv, texel, cLuma)) {
        return half4(0.0h, 0.0h, 1.0h, 1.0h);
    }

    if (u.bloom <= 0.01f) {
        return half4(0.0h, 0.0h, 0.0h, 1.0h);
    }

    float scale = max(u.resY, 1.0) / 1080.0;
    float2 r1 = texel * (3.5 * scale);
    float2 r2 = texel * (8.5 * scale);

    half3 glow = half3(0.0h);
    glow += colorTex.sample(s, clamp(uv + float2(-r1.x, -r1.y), 0.001, 0.999)).rgb * 0.20h;
    glow += colorTex.sample(s, clamp(uv + float2( r1.x, -r1.y), 0.001, 0.999)).rgb * 0.20h;
    glow += colorTex.sample(s, clamp(uv + float2(-r1.x,  r1.y), 0.001, 0.999)).rgb * 0.20h;
    glow += colorTex.sample(s, clamp(uv + float2( r1.x,  r1.y), 0.001, 0.999)).rgb * 0.20h;
    glow += colorTex.sample(s, clamp(uv + float2(-r2.x,  0.0),  0.001, 0.999)).rgb * 0.05h;
    glow += colorTex.sample(s, clamp(uv + float2( r2.x,  0.0),  0.001, 0.999)).rgb * 0.05h;
    glow += colorTex.sample(s, clamp(uv + float2( 0.0,  -r2.y), 0.001, 0.999)).rgb * 0.05h;
    glow += colorTex.sample(s, clamp(uv + float2( 0.0,   r2.y), 0.001, 0.999)).rgb * 0.05h;

    half gLuma = getLuma(glow);
    half mask = smoothstep(0.58h, 0.95h, gLuma);
    half3 bloomCol = glow * mask * 1.45h;

    return half4(saturate(bloomCol), 0.0h, 1.0h);
}

// PASS 2: SkyGfx Timecyc HD + Bloom + ColorMod + Toneup + Sharpness + Contrast
fragment half4 fs_skygfx_composite(VertexOut in [[stage_in]],
                                   texture2d<half> colorTex [[texture(0)]],
                                   texture2d<half> bloomTex [[texture(1)]],
                                   constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    half4 base = colorTex.sample(s, uv);
    if (isInImGuiRect(uv, u)) return base;

    half4 bSample = bloomTex.sample(s, uv);
    if (bSample.b > 0.35h) return base;

    half3 col = base.rgb;
    half baseLuma = getLuma(col);

    // 1. Timecyc HD Enhancer (memperkaya warna langit/horizon & kedalaman bayangan timecyc)
    if (u.timecycBoost > 0.01f) {
        half tb = half(u.timecycBoost);
        half skyMask = smoothstep(0.65h, 0.15h, half(uv.y)) * smoothstep(0.30h, 0.85h, baseLuma);
        half3 horizonTint = mix(half3(0.92h, 0.97h, 1.06h), half3(1.08h, 0.96h, 0.82h), saturate(half(uv.y) * 1.35h));
        col = mix(col, col * horizonTint, skyMask * tb * 0.55h);
        // Pertegas gradasi timecyc tanpa menumpuk pass
        half3 tCurve = col * (1.0h + 0.18h * tb) - 0.03h * tb * (1.0h - col);
        col = mix(col, tCurve, saturate(tb * 0.70h));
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
        col += detail * half(u.sharpness * 1.50) * edgeGuard;
    }

    // 3. Bloom (SkyGfx)
    if (u.bloom > 0.01f) {
        half3 bloomGlow = bSample.rgb;
        half3 warmGlow = mix(bloomGlow, bloomGlow * half3(1.06h, 0.98h, 0.90h), 0.45h);
        col += warmGlow * half(u.bloom * 0.85);
    }

    // 4. Toneup (Mengangkat bayangan gelap timecyc agar detail terlihat)
    if (u.toneup > 0.01f) {
        half lift = half(u.toneup * 0.34);
        col = col + lift * (1.0h - col) * (0.45h + 0.55h * col);
    }

    // 5. ColorMod / ColorTint
    if (u.colorMod > 0.01f) {
        half cm = half(u.colorMod);
        half luma = getLuma(col);
        col = mix(half3(luma), col, 1.0h + cm * 0.38h);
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
    id<MTLLibrary> lib = [device newLibraryWithSource:@(kSkyGfxShaderSource) options:nil error:&err];
    if (!lib) {
        snprintf(g_statusStr, sizeof(g_statusStr), "Shader Error");
        return false;
    }

    id<MTLFunction> vs     = [lib newFunctionWithName:@"vs_main"];
    id<MTLFunction> fsBlm  = [lib newFunctionWithName:@"fs_bloom_pass"];
    id<MTLFunction> fsComp = [lib newFunctionWithName:@"fs_skygfx_composite"];
    if (!vs || !fsBlm || !fsComp) return false;

    Class descCls = objc_getClass("MTLRenderPipelineDescriptor");
    if (!descCls) return false;

    MTLRenderPipelineDescriptor *blmDesc = [[descCls alloc] init];
    blmDesc.vertexFunction = vs;
    blmDesc.fragmentFunction = fsBlm;
    blmDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    g_bloomPipeline = [device newRenderPipelineStateWithDescriptor:blmDesc error:&err];

    MTLRenderPipelineDescriptor *compDesc = [[descCls alloc] init];
    compDesc.vertexFunction = vs;
    compDesc.fragmentFunction = fsComp;
    compDesc.colorAttachments[0].pixelFormat = format;
    g_compPipeline = [device newRenderPipelineStateWithDescriptor:compDesc error:&err];

    return (g_bloomPipeline != nil && g_compPipeline != nil);
}

static bool SetupMetalPipelines(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    if (!device || format == MTLPixelFormatInvalid || w < 4 || h < 4) return false;
    if (!g_bloomPipeline || !g_compPipeline || g_mtlFormat != format) {
        if (!BuildPipelines(device, format)) return false;
        g_mtlFormat = format;
    }

    if (!g_mtlCopyTex || !g_mtlBloomTex || g_mtlW != w || g_mtlH != h) {
        Class tdCls = objc_getClass("MTLTextureDescriptor");
        MTLTextureDescriptor *td = [tdCls texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        g_mtlCopyTex = [device newTextureWithDescriptor:td];

        NSUInteger blmW = (w / 2 > 4) ? (w / 2) : 4;
        NSUInteger blmH = (h / 2 > 4) ? (h / 2) : 4;
        MTLTextureDescriptor *blmTd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:blmW height:blmH mipmapped:NO];
        blmTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        blmTd.storageMode = MTLStorageModePrivate;
        g_mtlBloomTex = [device newTextureWithDescriptor:blmTd];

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
        u.timecycBoost = g_timecycBoost;
        u.bloom        = g_bloom;
        u.colorMod     = g_colorMod;
        u.toneup       = g_toneup;
        u.sharpness    = g_sharpness;
        u.contrast     = g_contrast;
        u.resX         = (float)w;
        u.resY         = (float)h;
        u.ovActive     = ovAct ? 1.0f : 0.0f;
        u.ovX          = ovX; u.ovY = ovY; u.ovW = ovW; u.ovH = ovH;

        MTLRenderPassDescriptor *blmRPD = [rpdCls renderPassDescriptor];
        blmRPD.colorAttachments[0].texture = g_mtlBloomTex;
        blmRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        blmRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> blmEnc = [cmdBuf renderCommandEncoderWithDescriptor:blmRPD];
        [blmEnc setRenderPipelineState:g_bloomPipeline];
        [blmEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
        [blmEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [blmEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [blmEnc endEncoding];

        MTLRenderPassDescriptor *compRPD = [rpdCls renderPassDescriptor];
        compRPD.colorAttachments[0].texture = targetTex;
        compRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        compRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> compEnc = [cmdBuf renderCommandEncoderWithDescriptor:compRPD];
        [compEnc setRenderPipelineState:g_compPipeline];
        [compEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
        [compEnc setFragmentTexture:g_mtlBloomTex atIndex:1];
        [compEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [compEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [compEnc endEncoding];

        g_drawnFrames++;
        snprintf(g_statusStr, sizeof(g_statusStr), "SkyGfx Timecyc HD Aktif");
    }
}

extern "C" {
    __attribute__((visibility("default"))) void SetShaderEnabled(bool enabled)    { g_shaderEnabled = enabled; }
    __attribute__((visibility("default"))) void SetTimecycBoost(float val)     { g_timecycBoost = val; }
    __attribute__((visibility("default"))) void SetBloom(float val)             { g_bloom = val; }
    __attribute__((visibility("default"))) void SetColorMod(float val)          { g_colorMod = val; }
    __attribute__((visibility("default"))) void SetToneup(float val)            { g_toneup = val; }
    __attribute__((visibility("default"))) void SetSharpness(float val)         { g_sharpness = val; }
    __attribute__((visibility("default"))) void SetContrast(float val)          { g_contrast = val; }
    __attribute__((visibility("default"))) void SetOverlayRect(bool active, float x, float y, float w, float h) {
        g_ovActive = active; g_ovX = x; g_ovY = y; g_ovW = w; g_ovH = h;
    }
    __attribute__((visibility("default"))) const char* GetShaderDebugInfo() {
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
