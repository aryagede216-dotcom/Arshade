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
static float g_aoIntensity = 1.45f;
static float g_aoRadius = 1.15f;
static float g_bloomIntensity = 0.50f;
static float g_gradingIntensity = 0.95f;
static float g_saturation = 1.25f;
static float g_vignette = 0.22f;
static float g_sharpness = 0.40f;
static float g_tonemap = 0.50f;
// Parameter baru tambahan untuk FXAA & Colormod
static float g_fxaaIntensity = 0.80f;
static float g_colorTintR = 1.05f;
static float g_colorTintG = 1.02f;
static float g_colorTintB = 0.96f;

static volatile int g_metalFrames = 0;
static volatile int g_drawnFrames = 0;
static int g_lastW = 0;
static int g_lastH = 0;
static char g_statusStr[64] = "Siap";
static char g_debugBuffer[512] = "";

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
    float fxaaIntensity;
    float pad0;
    float tintR;
    float tintG;
    float tintB;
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
    float fxaaIntensity;
    float pad0;
    float tintR;
    float tintG;
    float tintB;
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

// PASS 1: Enhanced Ambient Occlusion (MXAO) dengan 16-tap spiral sampling pekat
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
    float baseRadius = max(4.0, u.aoRadius * 25.0 * scale);
    float normFactor = 1.0 / max(centerLuma + 0.12, 0.18);
    float angle0 = ignNoise(in.position.xy) * 6.2831853;

    float totalAO = 0.0;
    for (int i = 0; i < 16; i++) {
        float r = sqrt((float(i) + 0.5) / 16.0);
        float th = float(i) * 2.3999632 + angle0;
        float2 offs = float2(cos(th), sin(th)) * r;
        float2 sUV = clamp(uv + offs * texel * baseRadius, float2(0.002), float2(0.998));
        float sLuma = getLuma(colorTex.sample(s, sUV).rgb);
        float diff = (sLuma - centerLuma) * normFactor;
        if (diff > 0.015) {
            float w = smoothstep(0.015, 0.45, diff) * (1.0 - smoothstep(0.5, 1.2, diff));
            totalAO += w * (1.0 - 0.4 * r);
        }
    }
    totalAO = (totalAO / 16.0) * u.aoIntensity * 1.5;
    float horizonFade = smoothstep(0.08, 0.52, uv.y);
    float occlusion = clamp(totalAO * horizonFade, 0.0, 0.85);
    return float4(occlusion, centerLuma, isHUD, 1.0);
}

// PASS 2: Composite (MXAO, FXAA, Colormod, Bloom, Sharpen, Tonemap, Grading, Saturasi)
fragment float4 fs_composite_pass(VertexOut in [[stage_in]],
                                  texture2d<float> colorTex [[texture(0)]],
                                  texture2d<float> aoTex [[texture(1)]],
                                  constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
    float scale = max(u.resY, 1.0) / 1080.0;

    float4 aoC = aoTex.sample(s, uv);
    if (aoC.b > 0.35) return colorTex.sample(s, uv);

    float3 col = colorTex.sample(s, uv).rgb;

    // 1. FXAA (Fast Approximate Anti-Aliasing)
    if (u.fxaaIntensity > 0.01) {
        float3 rgbNW = colorTex.sample(s, uv + float2(-texel.x, -texel.y)).rgb;
        float3 rgbNE = colorTex.sample(s, uv + float2( texel.x, -texel.y)).rgb;
        float3 rgbSW = colorTex.sample(s, uv + float2(-texel.x,  texel.y)).rgb;
        float3 rgbSE = colorTex.sample(s, uv + float2( texel.x,  texel.y)).rgb;
        float lumaNW = getLuma(rgbNW);
        float lumaNE = getLuma(rgbNE);
        float lumaSW = getLuma(rgbSW);
        float lumaSE = getLuma(rgbSE);
        float lumaM  = getLuma(col);
        float lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
        float lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
        float lumaRange = lumaMax - lumaMin;
        if (lumaRange > max(0.03, lumaMax * 0.10)) {
            float2 dir;
            dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
            dir.y =  ((lumaNW + lumaSW) - (lumaNE + lumaSE));
            float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * 0.03125, 0.0078125);
            float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
            dir = clamp(dir * rcpDirMin, float2(-8.0), float2(8.0)) * texel;
            float3 rgbA = 0.5 * (colorTex.sample(s, uv + dir * (1.0/3.0 - 0.5)).rgb + colorTex.sample(s, uv + dir * (2.0/3.0 - 0.5)).rgb);
            float3 rgbB = rgbA * 0.5 + 0.25 * (colorTex.sample(s, uv + dir * -0.5).rgb + colorTex.sample(s, uv + dir * 0.5).rgb);
            float lumaB = getLuma(rgbB);
            float3 fxaaCol = ((lumaB < lumaMin) || (lumaB > lumaMax)) ? rgbA : rgbB;
            col = mix(col, fxaaCol, saturate(u.fxaaIntensity));
        }
    }

    float3 src = col;

    // 2. Enhanced Ambient Occlusion (MXAO) Shadowing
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
        col *= (1.0 - (ao / wsum) * 1.15);
    }

    // 3. Sharpening
    if (u.sharpness > 0.01) {
        float3 blur = 0.25 * (colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb +
                              colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb +
                              colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb +
                              colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb);
        float3 detail = clamp(src - blur, -0.2, 0.2);
        col += detail * u.sharpness * 1.3;
    }

    // 4. Bloom
    if (u.bloomIntensity > 0.01) {
        float2 dirs[8] = {
            float2( 1.0,  0.0), float2(-1.0,  0.0), float2( 0.0,  1.0), float2( 0.0, -1.0),
            float2( 0.7071,  0.7071), float2(-0.7071,  0.7071),
            float2( 0.7071, -0.7071), float2(-0.7071, -0.7071)
        };
        float r1 = 6.0 * scale;
        float r2 = 14.0 * scale;
        float3 acc = float3(0.0);
        for (int i = 0; i < 8; i++) {
            float3 c1 = colorTex.sample(s, clamp(uv + dirs[i] * r1 * texel, float2(0.002), float2(0.998))).rgb;
            float3 c2 = colorTex.sample(s, clamp(uv + dirs[i] * r2 * texel, float2(0.002), float2(0.998))).rgb;
            acc += c1 * smoothstep(0.40, 0.95, getLuma(c1));
            acc += c2 * smoothstep(0.40, 0.95, getLuma(c2)) * 0.8;
        }
        float3 bloom = acc / 16.0;
        col += bloom * u.bloomIntensity * 1.3;
    }

    // 5. Filmic Tonemap
    if (u.tonemap > 0.01) {
        col = mix(col, acesFilm(col * 1.18), saturate(u.tonemap));
    }

    // 6. Colormod (Color Tint / Temperature)
    col *= float3(u.tintR, u.tintG, u.tintB);

    // 7. Color Grading
    if (u.gradingIntensity > 0.01) {
        float g = u.gradingIntensity;
        float3 graded = (col - 0.5) * (1.0 + 0.28 * g) + 0.5;
        float l = getLuma(col);
        float3 tint = mix(float3(0.92, 0.96, 1.10), float3(1.10, 1.03, 0.92), smoothstep(0.1, 0.9, l));
        graded *= mix(float3(1.0), tint, saturate(0.7 * g));
        col = mix(col, saturate(graded), saturate(g * 0.95));
    }

    // 8. Saturasi
    float lumaNow = getLuma(col);
    col = mix(float3(lumaNow), col, u.saturation);

    // 9. Vignette
    if (u.vignette > 0.01) {
        float d = length((uv - 0.5) * 1.4142);
        float v = smoothstep(0.35, 1.0, d);
        col *= 1.0 - u.vignette * v * v * 0.7;
    }

    col += (ignNoise(in.position.xy + 17.0) - 0.5) / 255.0;
    return float4(saturate(col), 1.0);
}
)METAL";

static bool SetupMetalPipelines(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    if (!device || format == MTLPixelFormatInvalid || w < 4 || h < 4) return false;

    if (!g_aoPipeline || !g_compPipeline || g_mtlFormat != format) {
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:kMetalShaderCStr];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) return false;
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
    u.fxaaIntensity = g_fxaaIntensity;
    u.pad0 = 0.0f;
    u.tintR = g_colorTintR;
    u.tintG = g_colorTintG;
    u.tintB = g_colorTintB;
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
    if (g_drawnFrames == 1) snprintf(g_statusStr, sizeof(g_statusStr), "Metal v10 Pro+FXAA");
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
    __attribute__((visibility("default"))) void SetFXAAIntensity(float val) { g_fxaaIntensity = val; }
    __attribute__((visibility("default"))) void SetColorTint(float r, float g, float b) {
        g_colorTintR = r; g_colorTintG = g; g_colorTintB = b;
    }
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
