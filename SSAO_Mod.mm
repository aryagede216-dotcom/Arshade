#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <OpenGLES/EAGL.h>
#import <OpenGLES/ES3/gl.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>

// Parameter Efek (Default OFF saat login, diaktifkan via /ssao)
static bool g_shaderEnabled = false;
static float g_aoIntensity = 1.65f;
static float g_aoRadius = 1.15f;
static float g_bloomIntensity = 0.65f;
static float g_gradingIntensity = 0.85f;

// Diagnostik
static volatile int g_metalFrames = 0;
static volatile int g_eaglFrames = 0;
static volatile int g_drawnFrames = 0;
static int g_lastW = 0;
static int g_lastH = 0;
static char g_statusStr[64] = "Siap";
static char g_debugBuffer[512] = "";

// --- METAL PIPELINE STATE ---
struct ShaderUniforms {
    float aoIntensity;
    float aoRadius;
    float bloomIntensity;
    float gradingIntensity;
    float resX;
    float resY;
    float pad0;
    float pad1;
};

static id<MTLDevice> g_mtlDevice = nil;
static id<MTLRenderPipelineState> g_mtlPipeline = nil;
static MTLPixelFormat g_mtlFormat = MTLPixelFormatInvalid;
static id<MTLTexture> g_mtlCopyTex = nil;
static NSUInteger g_mtlW = 0;
static NSUInteger g_mtlH = 0;

static NSString* const kMetalShaderSource =
    @"#include <metal_stdlib>\n"
    @"using namespace metal;\n"
    @"struct Uniforms {\n"
    @"    float aoIntensity;\n"
    @"    float aoRadius;\n"
    @"    float bloomIntensity;\n"
    @"    float gradingIntensity;\n"
    @"    float resX;\n"
    @"    float resY;\n"
    @"    float pad0;\n"
    @"    float pad1;\n"
    @"};\n"
    @"struct VertexOut {\n"
    @"    float4 position [[position]];\n"
    @"    float2 uv;\n"
    @"};\n"
    @"vertex VertexOut vs_main(uint vid [[vertex_id]]) {\n"
    @"    float2 pos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };\n"
    @"    float2 uv[3]  = { float2(0.0, 1.0),  float2(2.0, 1.0),  float2(0.0, -1.0) };\n"
    @"    VertexOut out;\n"
    @"    out.position = float4(pos[vid], 0.0, 1.0);\n"
    @"    out.uv = uv[vid];\n"
    @"    return out;\n"
    @"}\n"
    @"inline float getLuma(float3 c) { return dot(c, float3(0.299, 0.587, 0.114)); }\n"
    @"fragment float4 fs_main(VertexOut in [[stage_in]],\n"
    @"                        texture2d<float> colorTex [[texture(0)]],\n"
    @"                        constant Uniforms& u [[buffer(0)]]) {\n"
    @"    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);\n"
    @"    float2 uv = in.uv;\n"
    @"    float4 base = colorTex.sample(s, uv);\n"
    @"    float3 col = base.rgb;\n"
    @"    float centerLuma = getLuma(col);\n"
    @"    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));\n"
    @"    // Deteksi tepi tajam teks HUD/Chat/Radar agar tidak ikut gelap\n"
    @"    float nL = getLuma(colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb);\n"
    @"    float nR = getLuma(colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb);\n"
    @"    float nD = getLuma(colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb);\n"
    @"    float nU = getLuma(colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb);\n"
    @"    float sharpEdge = max(max(abs(nL - centerLuma), abs(nR - centerLuma)), max(abs(nD - centerLuma), abs(nU - centerLuma)));\n"
    @"    bool isHUD = (sharpEdge > 0.52);\n"
    @"    bool isSky = (centerLuma > 0.64 && uv.y < 0.44);\n"
    @"    // 1. AMBIENT SHADOW (16-Sample Multi-Scale SSAO & Contact AO)\n"
    @"    if (!isHUD && !isSky && u.aoIntensity > 0.01) {\n"
    @"        float2 poisson[16] = {\n"
    @"            float2(-0.326, -0.406), float2(-0.840, -0.074),\n"
    @"            float2(-0.696,  0.457), float2(-0.203,  0.621),\n"
    @"            float2( 0.962, -0.195), float2( 0.473, -0.480),\n"
    @"            float2( 0.519,  0.767), float2( 0.185, -0.893),\n"
    @"            float2( 0.507,  0.064), float2( 0.896,  0.412),\n"
    @"            float2(-0.322, -0.933), float2(-0.792, -0.598),\n"
    @"            float2(-0.140,  0.170), float2( 0.200, -0.130),\n"
    @"            float2(-0.220, -0.180), float2( 0.160,  0.210)\n"
    @"        };\n"
    @"        float microAO = 0.0;\n"
    @"        float macroAO = 0.0;\n"
    @"        float baseRadius = max(6.0, u.aoRadius * 30.0);\n"
    @"        float normFactor = 1.0 / max(centerLuma + 0.14, 0.20);\n"
    @"        for (int i = 0; i < 16; i++) {\n"
    @"            float scale = (i >= 12) ? (baseRadius * 0.28) : baseRadius;\n"
    @"            float2 sampleUV = clamp(uv + poisson[i] * texel * scale, float2(0.002), float2(0.998));\n"
    @"            float sampleLuma = getLuma(colorTex.sample(s, sampleUV).rgb);\n"
    @"            float diff = (sampleLuma - centerLuma) * normFactor;\n"
    @"            if (diff > 0.015) {\n"
    @"                float w = clamp(diff * 1.65, 0.0, 1.0) * (1.0 - smoothstep(0.60, 1.40, diff));\n"
    @"                if (i >= 12) microAO += w;\n"
    @"                else macroAO += w;\n"
    @"            }\n"
    @"        }\n"
    @"        float totalAO = ((microAO / 4.0) * 0.45 + (macroAO / 12.0) * 0.85) * u.aoIntensity * 1.35;\n"
    @"        float horizonFade = smoothstep(0.12, 0.55, uv.y);\n"
    @"        float occlusion = clamp(totalAO * mix(0.45, 1.0, horizonFade), 0.0, 0.82);\n"
    @"        col *= (1.0 - occlusion);\n"
    @"        col = mix(col, col * float3(0.92, 0.96, 1.04), occlusion * 0.45);\n"
    @"    }\n"
    @"    // 2. BLOOM (Soft Highlight Glow)\n"
    @"    if (!isHUD && u.bloomIntensity > 0.01) {\n"
    @"        float2 dirs[8] = {\n"
    @"            float2(-1.0, 0.0), float2(1.0, 0.0), float2(0.0, -1.0), float2(0.0, 1.0),\n"
    @"            float2(-0.707, -0.707), float2(0.707, -0.707), float2(-0.707, 0.707), float2(0.707, 0.707)\n"
    @"        };\n"
    @"        float3 bloomSum = float3(0.0);\n"
    @"        for (int i = 0; i < 8; i++) {\n"
    @"            float3 s1 = colorTex.sample(s, clamp(uv + dirs[i] * texel * 6.0, float2(0.002), float2(0.998))).rgb;\n"
    @"            float3 s2 = colorTex.sample(s, clamp(uv + dirs[i] * texel * 16.0, float2(0.002), float2(0.998))).rgb;\n"
    @"            float b1 = smoothstep(0.55, 0.95, getLuma(s1));\n"
    @"            float b2 = smoothstep(0.55, 0.95, getLuma(s2));\n"
    @"            bloomSum += s1 * b1 * 0.6 + s2 * b2 * 0.4;\n"
    @"        }\n"
    @"        bloomSum /= 8.0;\n"
    @"        col += bloomSum * u.bloomIntensity * 0.55;\n"
    @"    }\n"
    @"    // 3. COLOR GRADING (Filmic Contrast, Vibrance & Warm/Cool Tone)\n"
    @"    if (!isHUD && u.gradingIntensity > 0.01) {\n"
    @"        float g = clamp(u.gradingIntensity, 0.0, 2.0);\n"
    @"        // S-Curve kontras lembut\n"
    @"        float3 contrasted = clamp((col - 0.5) * (1.0 + 0.16 * g) + 0.5, 0.0, 1.0);\n"
    @"        // Vibrance cerdas (meningkatkan warna redup tanpa merusak warna kulit)\n"
    @"        float maxC = max(contrasted.r, max(contrasted.g, contrasted.b));\n"
    @"        float minC = min(contrasted.r, min(contrasted.g, contrasted.b));\n"
    @"        float sat = maxC - minC;\n"
    @"        float luma = getLuma(contrasted);\n"
    @"        float vib = (1.0 - sat) * 0.38 * g;\n"
    @"        float3 graded = mix(float3(luma), contrasted, 1.0 + vib);\n"
    @"        // Split toning: bayangan sejuk, cahaya hangat keemasan\n"
    @"        float3 shadows = float3(0.96, 0.99, 1.04);\n"
    @"        float3 highlights = float3(1.04, 1.01, 0.95);\n"
    @"        graded *= mix(shadows, highlights, smoothstep(0.2, 0.8, luma));\n"
    @"        col = mix(col, clamp(graded, 0.0, 1.0), min(g, 1.0));\n"
    @"    }\n"
    @"    return float4(clamp(col, 0.0, 1.0), base.a);\n"
    @"}\n";

static bool SetupMetalPipeline(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    if (!device || format == MTLPixelFormatInvalid || w == 0 || h == 0) return false;

    if (!g_mtlPipeline || g_mtlFormat != format) {
        NSError *err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:kMetalShaderSource options:nil error:&err];
        if (!lib) {
            snprintf(g_statusStr, sizeof(g_statusStr), "MSL Err");
            return false;
        }
        id<MTLFunction> vs = [lib newFunctionWithName:@"vs_main"];
        id<MTLFunction> fs = [lib newFunctionWithName:@"fs_main"];
        if (!vs || !fs) return false;

        MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];
        desc.vertexFunction = vs;
        desc.fragmentFunction = fs;
        desc.colorAttachments[0].pixelFormat = format;

        g_mtlPipeline = [device newRenderPipelineStateWithDescriptor:desc error:&err];
        if (!g_mtlPipeline) {
            snprintf(g_statusStr, sizeof(g_statusStr), "PSO Err");
            return false;
        }
        g_mtlFormat = format;
    }

    if (!g_mtlCopyTex || g_mtlW != w || g_mtlH != h || g_mtlCopyTex.pixelFormat != format) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                      width:w
                                                                                     height:h
                                                                                  mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        g_mtlCopyTex = [device newTextureWithDescriptor:td];
        g_mtlW = w;
        g_mtlH = h;
    }
    return (g_mtlPipeline != nil && g_mtlCopyTex != nil);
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

    if (!SetupMetalPipeline(cmdBuf.device, targetTex.pixelFormat, w, h)) return;

    // 1. Salin frame layar dari targetTex ke g_mtlCopyTex
    id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
    if (!blit) return;
    [blit copyFromTexture:targetTex
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(w, h, 1)
                toTexture:g_mtlCopyTex
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];

    // 2. Render Ambient Shadow + Bloom + Color Grading kembali ke targetTex
    MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = targetTex;
    rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

    id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:rpd];
    if (!enc) return;

    ShaderUniforms u;
    u.aoIntensity = g_aoIntensity;
    u.aoRadius = g_aoRadius;
    u.bloomIntensity = g_bloomIntensity;
    u.gradingIntensity = g_gradingIntensity;
    u.resX = (float)w;
    u.resY = (float)h;
    u.pad0 = 0.0f;
    u.pad1 = 0.0f;

    [enc setRenderPipelineState:g_mtlPipeline];
    [enc setFragmentTexture:g_mtlCopyTex atIndex:0];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];

    g_drawnFrames++;
    snprintf(g_statusStr, sizeof(g_statusStr), "Metal OK");
}

// --- EXPORT UNTUK LUA FFI ---
extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled) { g_shaderEnabled = enabled; }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float val) { g_aoIntensity = val; }
    __attribute__((visibility("default"))) void SetSSAORadius(float val) { g_aoRadius = val; }
    __attribute__((visibility("default"))) void SetBloomIntensity(float val) { g_bloomIntensity = val; }
    __attribute__((visibility("default"))) void SetGradingIntensity(float val) { g_gradingIntensity = val; }
    __attribute__((visibility("default"))) const char* GetSSAODebugInfo() {
        snprintf(g_debugBuffer, sizeof(g_debugBuffer),
                 "Metal:%d | EAGL:%d | Draw:%d | %dx%d | %s",
                 g_metalFrames, g_eaglFrames, g_drawnFrames,
                 g_lastW, g_lastH, g_statusStr);
        return g_debugBuffer;
    }
}

// --- HOOK METAL COMMAND BUFFER ---
static IMP orig_presentDrawable = NULL;
static IMP orig_presentDrawableAtTime = NULL;
static IMP orig_presentDrawableAfterMin = NULL;

static void hooked_presentDrawable(id self, SEL _cmd, id<MTLDrawable> drawable) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawable) {
        ((void (*)(id, SEL, id<MTLDrawable>))orig_presentDrawable)(self, _cmd, drawable);
    }
}

static void hooked_presentDrawableAtTime(id self, SEL _cmd, id<MTLDrawable> drawable, CFTimeInterval time) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawableAtTime) {
        ((void (*)(id, SEL, id<MTLDrawable>, CFTimeInterval))orig_presentDrawableAtTime)(self, _cmd, drawable, time);
    }
}

static void hooked_presentDrawableAfterMin(id self, SEL _cmd, id<MTLDrawable> drawable, CFTimeInterval dur) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawableAfterMin) {
        ((void (*)(id, SEL, id<MTLDrawable>, CFTimeInterval))orig_presentDrawableAfterMin)(self, _cmd, drawable, dur);
    }
}

// --- HOOK EAGL (MONITORING CADANGAN) ---
static IMP orig_eaglPresent = NULL;
static BOOL hooked_eaglPresent(id self, SEL _cmd, NSUInteger target) {
    g_eaglFrames++;
    if (orig_eaglPresent) {
        return ((BOOL (*)(id, SEL, NSUInteger))orig_eaglPresent)(self, _cmd, target);
    }
    return NO;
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
                if (m1) {
                    orig_presentDrawable = method_getImplementation(m1);
                    method_setImplementation(m1, (IMP)hooked_presentDrawable);
                }
                Method m2 = class_getInstanceMethod(cbCls, @selector(presentDrawable:atTime:));
                if (m2) {
                    orig_presentDrawableAtTime = method_getImplementation(m2);
                    method_setImplementation(m2, (IMP)hooked_presentDrawableAtTime);
                }
                Method m3 = class_getInstanceMethod(cbCls, @selector(presentDrawable:afterMinimumDuration:));
                if (m3) {
                    orig_presentDrawableAfterMin = method_getImplementation(m3);
                    method_setImplementation(m3, (IMP)hooked_presentDrawableAfterMin);
                }
            }
        }
    }

    Class eaglCls = objc_getClass("EAGLContext");
    if (eaglCls) {
        Method m = class_getInstanceMethod(eaglCls, @selector(presentRenderbuffer:));
        if (m) {
            orig_eaglPresent = method_getImplementation(m);
            method_setImplementation(m, (IMP)hooked_eaglPresent);
        }
    }
}
