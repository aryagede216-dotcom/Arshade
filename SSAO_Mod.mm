#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <os/lock.h>
#include <dlfcn.h>
#include <stdio.h>

static bool  g_shaderEnabled    = false;
static float g_aoIntensity      = 1.20f;
static float g_aoRadius         = 1.00f;
static float g_aoBias           = 0.05f;
static float g_aoFade           = 50.0f;
static int   g_aoSamples        = 16;
static float g_depthNear        = 0.4f;
static float g_depthFar         = 800.0f;
static float g_tanHalfFov       = 0.70f;
static bool  g_depthFlipY       = true;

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
    float aoBias;
    float aoFade;
    int   aoSamples;
    float resX;
    float resY;
    float depthNear;
    float depthFar;
    float tanHalfFov;
    float depthReversed;
    float depthFlipY;
    float ovActive;
    float ovX;
    float ovY;
    float ovW;
    float ovH;
};

static id<MTLDevice>              g_mtlDevice    = nil;
static id<MTLRenderPipelineState> g_aoPipeline   = nil;
static id<MTLRenderPipelineState> g_compPipeline = nil;
static MTLPixelFormat             g_mtlFormat    = MTLPixelFormatInvalid;
static id<MTLTexture>             g_mtlCopyTex   = nil;
static id<MTLTexture>             g_mtlAOTex     = nil;
static id<MTLTexture>             g_depthCopyTex = nil;
static NSUInteger                 g_mtlW         = 0;
static NSUInteger                 g_mtlH         = 0;

static os_unfair_lock g_depthLock          = OS_UNFAIR_LOCK_INIT;
static CFTypeRef      g_pendDepthRef       = NULL;
static NSUInteger     g_pendArea           = 0;
static float          g_pendDepthReversed  = 0.0f;
static Class          g_cbCls              = nil;
static IMP            orig_renderEncDesc   = NULL;
static bool           g_depthHookInstalled = false;

// Terjemahan langsung Shader SSAO Android ke Metal Shading Language (MSL)
static const char kMetalShaderSource[] = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float aoIntensity;
    float aoRadius;
    float aoBias;
    float aoFade;
    int   aoSamples;
    float resX;
    float resY;
    float depthNear;
    float depthFar;
    float tanHalfFov;
    float depthReversed;
    float depthFlipY;
    float ovActive;
    float ovX;
    float ovY;
    float ovW;
    float ovH;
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

inline float linZ(float z, float nearZ, float farZ, float reversed) {
    float d = (reversed > 0.5f) ? (1.0f - z) : z;
    return (nearZ * farZ) / max(farZ - d * (farZ - nearZ), 1e-4f);
}

inline bool isInImGuiRect(float2 uv, constant Uniforms& u) {
    if (u.ovActive < 0.5f || u.ovW <= 0.01f || u.ovH <= 0.01f) return false;
    return (uv.x >= u.ovX && uv.x <= (u.ovX + u.ovW) &&
            uv.y >= u.ovY && uv.y <= (u.ovY + u.ovH));
}

inline float2 mapDepthUV(float2 uv, float flipY) {
    return float2(uv.x, (flipY > 0.5f) ? (1.0f - uv.y) : uv.y);
}

// PASS 1: SSAO Generasi Bayangan berdasarkan Depth (Porting dari versi Android)
fragment half4 fs_ao_pass(VertexOut in [[stage_in]],
                          texture2d<half> colorTex [[texture(0)]],
                          depth2d<float> depthTex [[texture(1)]],
                          constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    constexpr sampler sd(mag_filter::nearest, min_filter::nearest, address::clamp_to_edge);

    float2 uv = in.uv;
    if (isInImGuiRect(uv, u)) return half4(1.0h);

    float rawZ = depthTex.sample(sd, mapDepthUV(uv, u.depthFlipY));
    float d = linZ(rawZ, u.depthNear, u.depthFar, u.depthReversed);

    if (rawZ >= 0.99999f || d > u.depthFar * 0.95f) {
        return half4(1.0h);
    }

    float2 size = float2(max(u.resX, 1.0f), max(u.resY, 1.0f));
    float2 ddxVal = dfdx(d);
    float2 ddyVal = dfdy(d);
    float2 g = float2(ddxVal.x, ddyVal.y) * size;

    float2 radUV = float2(u.aoRadius / max(d, 0.1f));
    if (radUV.y * size.y < 1.5f) {
        return half4(1.0h);
    }

    float ang0 = 6.2831853f * fract(52.9829189f * fract(dot(in.position.xy, float2(0.06711056f, 0.00583715f))));
    float occ = 0.0f, wsum = 0.0f;
    int maxSamples = clamp(u.aoSamples, 4, 24);

    for (int i = 0; i < 24; i++) {
        if (i >= maxSamples) break;
        float fi = (float(i) + 0.5f) / float(maxSamples);
        float r = sqrt(fi);
        float a = ang0 + float(i) * 2.3999632f;
        float2 off = float2(cos(a), sin(a)) * r * radUV;
        
        float2 sampleUV = clamp(uv + off, float2(0.001f), float2(0.999f));
        float rawSd = depthTex.sample(sd, mapDepthUV(sampleUV, u.depthFlipY));
        float sdVal = linZ(rawSd, u.depthNear, u.depthFar, u.depthReversed);

        float expected = d + clamp(dot(g, off), -u.aoRadius, u.aoRadius);
        float diff = expected - sdVal;
        float rangeW = 1.0f - smoothstep(u.aoRadius * 0.5f, u.aoRadius * 2.0f, diff);
        float o = smoothstep(u.aoBias, u.aoBias + u.aoRadius * 0.4f, diff) * rangeW;
        float wt = 1.0f - 0.5f * r;
        occ += o * wt;
        wsum += wt;
    }

    float ao = 1.0f - clamp((occ / max(wsum, 1e-4f)) * u.aoIntensity, 0.0f, 1.0f);
    ao = mix(ao, 1.0f, smoothstep(u.aoFade * 0.5f, u.aoFade, d));
    return half4(half(ao), half(ao), half(ao), 1.0h);
}

// PASS 2: Komposit Warna Layar dengan AO
fragment half4 fs_composite_pass(VertexOut in [[stage_in]],
                                 texture2d<half> colorTex [[texture(0)]],
                                 texture2d<half> aoTex [[texture(1)]],
                                 constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    half4 base = colorTex.sample(s, uv);
    if (isInImGuiRect(uv, u)) return base;

    half ao = aoTex.sample(s, uv).r;
    half3 finalColor = base.rgb * float3(ao);
    return half4(saturate(finalColor), base.a);
}
)METAL";

static void StoreShaderError(NSError *err, const char *tag) {
    const char *msg = err ? [[err localizedDescription] UTF8String] : "tidak diketahui";
    snprintf(g_statusStr, sizeof(g_statusStr), "Err: %.50s", msg);
    if (err) NSLog(@"[ARshade] %s error: %@", tag, err);
}

static bool BuildPipelines(id<MTLDevice> device, MTLPixelFormat format) {
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:@(kMetalShaderSource) options:nil error:&err];
    if (!lib) { StoreShaderError(err, "Metal Library"); return false; }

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

        MTLTextureDescriptor *aoTd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
        aoTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        aoTd.storageMode = MTLStorageModePrivate;
        g_mtlAOTex = [device newTextureWithDescriptor:aoTd];

        g_mtlW = w;
        g_mtlH = h;
    }
    return true;
}

static bool IsSupportedDepthFormat(MTLPixelFormat f) {
    NSUInteger v = (NSUInteger)f;
    return (v == 250 || v == 252 || v == 255 || v == 260);
}

static void ProcessMetalDrawable(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawable) {
    bool  ovAct = g_ovActive;
    float ovX = g_ovX, ovY = g_ovY, ovW = g_ovW, ovH = g_ovH;
    g_ovActive = false;

    os_unfair_lock_lock(&g_depthLock);
    CFTypeRef localDepthRef = g_pendDepthRef;
    float depthRev = g_pendDepthReversed;
    g_pendDepthRef = NULL;
    g_pendArea = 0;
    os_unfair_lock_unlock(&g_depthLock);

    id<MTLTexture> pendDepth = (__bridge id<MTLTexture>)localDepthRef;
    if (!g_shaderEnabled || !cmdBuf || !drawable || ![(id)drawable respondsToSelector:@selector(texture)]) {
        if (localDepthRef) CFRelease(localDepthRef);
        return;
    }

    @autoreleasepool {
        id<MTLTexture> targetTex = [(id<CAMetalDrawable>)drawable texture];
        if (!targetTex) {
            if (localDepthRef) CFRelease(localDepthRef);
            return;
        }

        NSUInteger w = targetTex.width;
        NSUInteger h = targetTex.height;
        g_lastW = (int)w;
        g_lastH = (int)h;

        if (!SetupMetalPipelines(cmdBuf.device, targetTex.pixelFormat, w, h)) {
            if (localDepthRef) CFRelease(localDepthRef);
            return;
        }

        Class rpdCls = objc_getClass("MTLRenderPassDescriptor");
        id<MTLTexture> srcDepth = (pendDepth && pendDepth.device == cmdBuf.device && IsSupportedDepthFormat(pendDepth.pixelFormat)) ? pendDepth : nil;

        if (srcDepth) {
            Class tdCls = objc_getClass("MTLTextureDescriptor");
            if (tdCls && (!g_depthCopyTex || g_depthCopyTex.width != srcDepth.width || g_depthCopyTex.height != srcDepth.height)) {
                MTLTextureDescriptor *dtd = [tdCls texture2DDescriptorWithPixelFormat:srcDepth.pixelFormat width:srcDepth.width height:srcDepth.height mipmapped:NO];
                dtd.usage = MTLTextureUsageShaderRead;
                dtd.storageMode = MTLStorageModePrivate;
                g_depthCopyTex = [cmdBuf.device newTextureWithDescriptor:dtd];
            }
        }

        bool useSSAO = (srcDepth != nil && g_depthCopyTex != nil && g_aoPipeline != nil);

        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        if (!blit) {
            if (localDepthRef) CFRelease(localDepthRef);
            return;
        }
        [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(w,h,1) toTexture:g_mtlCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
        if (srcDepth) {
            [blit copyFromTexture:srcDepth sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(srcDepth.width, srcDepth.height, 1) toTexture:g_depthCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
        }
        [blit endEncoding];

        if (localDepthRef) { CFRelease(localDepthRef); }

        ShaderUniforms u = {};
        u.aoIntensity   = g_aoIntensity;
        u.aoRadius      = g_aoRadius;
        u.aoBias        = g_aoBias;
        u.aoFade        = g_aoFade;
        u.aoSamples     = g_aoSamples;
        u.resX          = (float)w;
        u.resY          = (float)h;
        u.depthNear     = g_depthNear;
        u.depthFar      = g_depthFar;
        u.tanHalfFov    = g_tanHalfFov;
        u.depthReversed = depthRev;
        u.depthFlipY    = g_depthFlipY ? 1.0f : 0.0f;
        u.ovActive      = ovAct ? 1.0f : 0.0f;
        u.ovX           = ovX; u.ovY = ovY; u.ovW = ovW; u.ovH = ovH;

        if (useSSAO) {
            MTLRenderPassDescriptor *aoRPD = [rpdCls renderPassDescriptor];
            aoRPD.colorAttachments[0].texture = g_mtlAOTex;
            aoRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            aoRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> aoEnc = [cmdBuf renderCommandEncoderWithDescriptor:aoRPD];
            [aoEnc setRenderPipelineState:g_aoPipeline];
            [aoEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
            [aoEnc setFragmentTexture:g_depthCopyTex atIndex:1];
            [aoEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
            [aoEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [aoEnc endEncoding];
        }

        MTLRenderPassDescriptor *compRPD = [rpdCls renderPassDescriptor];
        compRPD.colorAttachments[0].texture = targetTex;
        compRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        compRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> compEnc = [cmdBuf renderCommandEncoderWithDescriptor:compRPD];
        [compEnc setRenderPipelineState:g_compPipeline];
        [compEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
        [compEnc setFragmentTexture:useSSAO ? g_mtlAOTex : g_mtlCopyTex atIndex:1];
        [compEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [compEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [compEnc endEncoding];

        g_drawnFrames++;
        snprintf(g_statusStr, sizeof(g_statusStr), "%s", useSSAO ? "SSAO 3D Aktif" : "Menunggu Depth Buffer...");
    }
}

static id hooked_renderEncDesc(id self, SEL _cmd, MTLRenderPassDescriptor *desc) {
    if (__builtin_expect(g_shaderEnabled && desc != nil && g_lastW > 0, 0)) {
        id<MTLTexture> dt = desc.depthAttachment.texture;
        id<MTLTexture> ct = desc.colorAttachments[0].texture;
        if (dt && ct && dt.textureType == MTLTextureType2D && dt.width >= 64 && dt.height >= 64 && dt.sampleCount == 1) {
            NSUInteger area = (NSUInteger)ct.width * (NSUInteger)ct.height;
            os_unfair_lock_lock(&g_depthLock);
            id<MTLTexture> curPend = (__bridge id<MTLTexture>)g_pendDepthRef;
            if (area > g_pendArea || (area == g_pendArea && dt == curPend)) {
                if (desc.depthAttachment.storeAction == MTLStoreActionDontCare) desc.depthAttachment.storeAction = MTLStoreActionStore;
                if (desc.depthAttachment.loadAction == MTLLoadActionClear) g_pendDepthReversed = (desc.depthAttachment.clearDepth < 0.5) ? 1.0f : 0.0f;
                if (dt != curPend) {
                    if (g_pendDepthRef) CFRelease(g_pendDepthRef);
                    g_pendDepthRef = CFRetain((__bridge CFTypeRef)dt);
                }
                g_pendArea = area;
            }
            os_unfair_lock_unlock(&g_depthLock);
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
    }
}

extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled)    { g_shaderEnabled = enabled; }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float val)     { g_aoIntensity = val; }
    __attribute__((visibility("default"))) void SetSSAORadius(float val)        { g_aoRadius = val; }
    __attribute__((visibility("default"))) void SetDepthFlipY(bool flip)        { g_depthFlipY = flip; }
    __attribute__((visibility("default"))) void SetOverlayRect(bool active, float x, float y, float w, float h) {
        g_ovActive = active; g_ovX = x; g_ovY = y; g_ovW = w; g_ovH = h;
    }
    __attribute__((visibility("default"))) const char* GetSSAODebugInfo() {
        snprintf(g_debugBuffer, sizeof(g_debugBuffer), "Frames:%d | %dx%d | %s", g_drawnFrames, g_lastW, g_lastH, g_statusStr);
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
                g_cbCls = cbCls;
                if (cbCls) {
                    InstallDepthHook();
                    Method m1 = class_getInstanceMethod(cbCls, @selector(presentDrawable:));
                    if (m1) { orig_presentDrawable = method_getImplementation(m1); method_setImplementation(m1, (IMP)hooked_presentDrawable); }
                }
            }
        }
    }
}
